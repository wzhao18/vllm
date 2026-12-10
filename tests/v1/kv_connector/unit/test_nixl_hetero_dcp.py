# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL pulls between prefill and decode of different TP and DCP sizes, for a
hybrid model whose blocks shrink as TP grows: MLA and indexer caches that DCP
shares out by block, recurrent state sharded across TP, and a sliding-window
draft that a DCP rank holds whole, its KV heads sharded across TP.

Each DCP rank holds whole logical blocks of a request (the interleave is the
logical block), so the two sides own tokens in chunks of different sizes."""

import functools
import math
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.test_nixl_desc_geometry import (
    _RecordingNixl,
    _run_recorded_copies,
)
from tests.v1.kv_connector.unit.utils import (
    create_vllm_config,
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineTransferInfo,
    TransferTopology,
    dcp_shared_rank_pairs,
    expand_block_ids,
    transfer_block_positions,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

_ENGINE = "remote-engine"
# Block sizes are 64 tokens at TP16, scaled by 16 / TP, so those of the
# power-of-two TP sizes up to 16 divide one another.
_ALIGNMENT = 64
_REFERENCE_TP = 16
_KDA_HEADS = 16
_DRAFT_HEADS = 4
# Prompts shorter than a block and crossing block and DCP-chunk boundaries.
_NUM_TOKENS = (100, 8391)
# Draft windows within a few blocks and across many.
_WINDOWS = (3 * 64 + 5, 32 * 64 + 5)
# Past the bytes a side holds of the prompt.
_NO_LIMIT = 1 << 40


def _block_size(tp: int) -> int:
    return _ALIGNMENT * _REFERENCE_TP // tp


def _interleave(tp: int, dcp: int) -> int | None:
    """The interleave NIXL resolves for DCP: the logical block."""
    return _block_size(tp) if dcp > 1 else None


def _kda_spec(tp: int, block_size: int) -> MambaSpec:
    """Recurrent state sharded across TP by head."""
    heads = _KDA_HEADS // tp
    state = ComponentSpec(block_size=block_size, num_heads=heads, state_content_bytes=3)
    return MambaSpec(
        block_size=block_size,
        shapes=((heads * 3,),),
        dtypes=(torch.uint8,),
        component_specs=(("0", state),),
    )


def _draft_spec(
    tp: int, dcp: int, block_size: int, dcp_sharded: bool | None = None
) -> AttentionSpec:
    """The draft runs at DCP 1, so a DCP target holds it whole."""
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=max(1, _DRAFT_HEADS // tp),
        head_size=2,
        head_size_v=2,
        dtype=torch.uint8,
        max_tp_shards=_DRAFT_HEADS,
        dcp_sharded=dcp == 1 if dcp_sharded is None else dcp_sharded,
    )


def _draft_head(tp: int, rank: int, head: int) -> int:
    """The model's KV head a rank holds as its `head`-th."""
    if tp <= _DRAFT_HEADS:
        return rank * (_DRAFT_HEADS // tp) + head
    return rank * _DRAFT_HEADS // tp


def _draft_sources(p_tp: int, d_tp: int, rank: int) -> set[int]:
    """The prefill ranks a decode rank reads its draft heads from: of the
    copies of each head, the one at the decode rank's place among its own."""
    p_copies = max(1, p_tp // _DRAFT_HEADS)
    d_copies = max(1, d_tp // _DRAFT_HEADS)
    copy = rank % d_copies
    return {
        _draft_head(d_tp, rank, head) * p_tp // _DRAFT_HEADS
        + copy * p_copies // d_copies
        for head in range(max(1, _DRAFT_HEADS // d_tp))
    }


# ======================================================================
# Ranks: who owns which tokens, who handshakes with whom
# ======================================================================

_MLA = "model.layers.1.self_attn.attn"
_KDA = "model.layers.0.linear_attn"
_DRAFT = "model.layers.4.self_attn.attn"


def _routing_specs(tp: int, dcp: int) -> dict:
    return {
        _MLA: MLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.uint8,
            max_tp_shards=1,
        ),
        _KDA: _kda_spec(tp, 4),
        _DRAFT: _draft_spec(tp, dcp, 4),
    }


def _topology(tp_rank: int, tp: int, dcp: int, block_size: int) -> TransferTopology:
    return TransferTopology(
        tp_rank=tp_rank,
        tp_size=tp,
        block_size=block_size,
        engine_id="local-engine",
        is_mla=True,
        is_mamba=True,
        total_num_kv_heads=1,
        attn_backends=[],
        dcp_size=dcp,
        cp_interleave=_interleave(tp, dcp),
        has_tp_only_shards=True,
    )


def _routing_worker(tp_rank: int, tp: int, dcp: int) -> NixlConnectorWorker:
    """A worker with one region and cache group per layer of `_routing_specs`.
    Its blocks are 4 tokens, but its DCP interleave is the model's block."""
    specs = _routing_specs(tp, dcp)
    worker = object.__new__(NixlConnectorWorker)
    worker.transfer_tp_rank, worker.transfer_tp_size = tp_rank, tp
    worker.transfer_topo = _topology(tp_rank, tp, dcp, 4)
    worker._layer_specs = specs
    worker.kv_cache_config = SimpleNamespace(
        transfer_group_index_by_layer={name: i for i, name in enumerate(specs)}
    )
    worker.region_members = [[name] for name in specs]
    worker._region_by_layer = {name: i for i, name in enumerate(specs)}
    worker.block_len_per_layer = [spec.page_size_bytes for spec in specs.values()]
    worker._physical_blocks_per_group = [1] * len(specs)
    worker._group_spec_types = tuple(type(spec) for spec in specs.values())
    worker.kv_cache_layout = "LBHNC"
    worker.use_host_buffer = False
    worker.use_mla = True
    worker._layer_views = {}
    return worker


def _routing_meta(
    worker: NixlConnectorWorker, tp: int, dcp: int
) -> NixlAgentMetadata:
    """Metadata of a remote rank at TP `tp` and DCP `dcp` holding the same
    layers. Its views come from `fake_remote_layer_meta_tensors`."""
    specs = _routing_specs(tp, dcp)
    worker._fake_remote_kv_heads = {  # type: ignore[attr-defined]
        _ENGINE: {_DRAFT: specs[_DRAFT].num_kv_heads}
    }
    block_lens = [spec.page_size_bytes for spec in specs.values()]
    return NixlAgentMetadata(
        engine_id=_ENGINE,
        agent_metadata=b"",
        kv_caches_base_addr=[0x10_000 * (i + 1) for i in range(len(specs))],
        device_id=0,
        num_blocks=8,
        block_lens=block_lens,
        block_strides=block_lens,
        kv_cache_layout="LBHNC",
        block_size=4,
        attn_backend_name="",
        physical_blocks_per_group=[1] * len(specs),
        dcp_size=dcp,
        region_members=[[name] for name in specs],
        layer_group_ids={name: i for i, name in enumerate(specs)},
        cp_kv_cache_interleave_size=_interleave(tp, dcp) or 0,
        group_dcp_sharded=[spec.dcp_sharded for spec in specs.values()],
    )


def _sources(worker: NixlConnectorWorker, tp: int, dcp: int) -> list[set[int]]:
    """Per layer of `_routing_specs`, the remote ranks the worker reads."""
    ranges = worker._tp_byte_ranges(
        _routing_meta(worker, tp, dcp),
        [(i, i) for i in range(len(worker.region_members))],
        tp,
        dcp,
        receiving=True,
    )
    return [set(ranks) for ranks in ranges]


@pytest.mark.cpu_test
@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("remote_dcp_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("interleave", [64, 128, 256, 512])
@pytest.mark.parametrize("remote_interleave", [64, 128, 256, 512])
def test_dcp_shared_rank_pairs_match_token_owners(
    dcp_size, remote_dcp_size, interleave, remote_interleave
):
    """The ranks holding a token in common, from one period of both chunk
    patterns, are those of every token."""
    period = np.lcm(interleave * dcp_size, remote_interleave * remote_dcp_size)
    tokens = np.arange(4 * period)
    owners = tokens // interleave % dcp_size
    remote_owners = tokens // remote_interleave % remote_dcp_size
    expected = set(
        zip(*np.unique(np.stack((owners, remote_owners)), axis=1).tolist())
    )
    assert expected == dcp_shared_rank_pairs(
        dcp_size, interleave, remote_dcp_size, remote_interleave
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "prefill,decode,reads",
    [
        # Decode blocks half the prefill's: rank r holds the blocks of r // 2.
        ((8, 8), (16, 16), lambda r: [r // 2]),
        ((16, 16), (8, 8), lambda r: [2 * r, 2 * r + 1]),
        # TP1 prefill blocks are four times those of a TP4 decode.
        ((1, 1), (4, 4), lambda r: [0]),
        ((4, 4), (1, 1), lambda r: [0, 1, 2, 3]),
    ],
)
def test_t1_t2_targets_and_reader_counts(prefill, decode, reads):
    """Every cache of a decode rank, sharded by DCP or by TP alone, comes from
    the prefill ranks holding its blocks, which are those it handshakes with,
    and each prefill rank waits for as many readers as handshake with it."""
    (p_tp, p_dcp), (d_tp, d_dcp) = prefill, decode
    remote = (p_tp, p_dcp, _block_size(p_tp))
    readers: Counter[int] = Counter()
    worker = None
    for rank in range(d_tp):
        worker = _routing_worker(rank, d_tp, d_dcp)
        targets = worker.transfer_topo.handshake_target_ranks(*remote)
        assert targets == reads(rank)
        mla, kda, draft = _sources(worker, p_tp, p_dcp)
        assert mla == kda == set(targets)
        assert draft and draft <= set(targets)
        readers.update(targets)
    num_readers = d_tp * len(reads(0)) // p_tp
    assert readers == dict.fromkeys(range(p_tp), num_readers)
    assert worker is not None
    for rank in range(p_tp):
        assert (
            worker.transfer_topo.dcp_consumer_count(
                p_tp, p_dcp, remote_rank=rank, remote_interleave=remote[2]
            )
            == num_readers
        )


# Power-of-two TP sizes up to 16, whose block sizes nest.
_GRID = [(tp, dcp) for tp in (1, 2, 4, 8, 16) for dcp in (1, 2, 4, 8, 16) if dcp <= tp]


def _held(tp: int, dcp: int, rank: int, unit: int, period: int) -> set[tuple]:
    """What a rank holds of a request, by brute force: the `unit`-token chunks
    of one `period` that its DCP rank owns of the MLA cache (a block of
    tokens to a DCP rank in turn), its heads of the recurrent state, and its
    draft heads (a DCP rank holds the draft whole)."""
    block = _block_size(tp)
    held: set[tuple] = {
        ("mla", token)
        for token in range(0, period, unit)
        if token // block % dcp == rank % dcp
    }
    heads = _KDA_HEADS // tp
    held |= {("kda", head) for head in range(rank * heads, (rank + 1) * heads)}
    held |= {
        ("draft", _draft_head(tp, rank, head))
        for head in range(max(1, _DRAFT_HEADS // tp))
    }
    return held


@pytest.mark.cpu_test
@pytest.mark.parametrize("local", _GRID)
@pytest.mark.parametrize("remote", _GRID)
def test_targets_match_brute_force_owners(local, remote):
    """Against owners enumerated token by token and head by head: a rank
    handshakes with remote ranks that together hold all it holds, each of
    them some of it. Every remote rank hears from some rank and waits for as
    many as handshake with it, and a rank reads only from its targets."""
    (tp, dcp), (remote_tp, remote_dcp) = local, remote
    block, remote_block = _block_size(tp), _block_size(remote_tp)
    unit = math.gcd(block, remote_block)
    period = math.lcm(block * dcp, remote_block * remote_dcp)
    remote_held = [
        _held(remote_tp, remote_dcp, rank, unit, period) for rank in range(remote_tp)
    ]
    sizes = (remote_tp, remote_dcp)
    topologies = [_topology(rank, tp, dcp, block) for rank in range(tp)]
    readers: Counter[int] = Counter()
    for rank, topo in enumerate(topologies):
        held = _held(tp, dcp, rank, unit, period)
        targets = topo.handshake_target_ranks(*sizes, remote_block)
        missing = held - set().union(*(remote_held[target] for target in targets))
        assert not missing, (rank, targets, sorted(missing)[:4])
        idle = [target for target in targets if not held & remote_held[target]]
        assert not idle, (rank, targets, idle)
        readers.update(targets)
        worker = _routing_worker(rank, tp, dcp)
        assert set().union(*_sources(worker, *sizes)) <= set(targets)
    assert set(readers) == set(range(remote_tp))
    for remote_rank in range(remote_tp):
        for topo in (topologies[0], topologies[-1]):
            assert (
                topo.dcp_consumer_count(
                    *sizes, remote_rank=remote_rank, remote_interleave=remote_block
                )
                == readers[remote_rank]
            )


@pytest.mark.cpu_test
@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("remote_dcp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("per_block,remote_per_block", [(2, 1), (4, 1), (1, 2), (1, 4)])
@pytest.mark.parametrize("num_computed_blocks", [0, 2])
def test_pair_blocks_reads_each_block_once_across_block_sizes(
    dcp_size, remote_dcp_size, per_block, remote_per_block, num_computed_blocks
):
    """With blocks of different sizes, a rank reads each transfer block it
    lacks below what the remote side holds exactly once, from the remote rank
    holding it at the same position, and reports those as covered."""
    if dcp_size == remote_dcp_size == 1:
        pytest.skip("pairs by position only under DCP")
    # In transfer blocks of 4 tokens, the smaller of the two blocks.
    num_units = 8 * 4 * 4 + 5
    num_local = cdiv(num_units, per_block * dcp_size)
    num_remote = cdiv(num_units, remote_per_block * remote_dcp_size)
    covered_units = num_remote * remote_per_block * remote_dcp_size
    remote_ids = expand_block_ids(range(100, 100 + num_remote), remote_per_block)
    local_ids = list(range(num_computed_blocks, num_local))
    for rank in range(dcp_size):
        worker = object.__new__(NixlConnectorWorker)
        worker.dcp_size, worker.dcp_rank = dcp_size, rank
        worker._physical_blocks_per_group = [1]
        worker._remote_physical_blocks_per_group = {_ENGINE: [remote_per_block]}
        worker.transfer_topo = _topology(rank, dcp_size, dcp_size, 4 * per_block)
        worker.transfer_topo.register_remote_engine(
            _ENGINE,
            EngineTransferInfo(
                remote_tp_size=remote_dcp_size,
                remote_block_len=1,
                remote_block_size=4,
                remote_physical_blocks_per_logical=remote_per_block,
                remote_dcp_size=remote_dcp_size,
            ),
        )
        positions = dict(
            zip(
                expand_block_ids(local_ids, per_block).tolist(),
                transfer_block_positions(
                    len(local_ids) * per_block,
                    per_block,
                    dcp_size=dcp_size,
                    dcp_rank=rank,
                    num_computed_blocks=num_computed_blocks,
                ).tolist(),
            )
        )
        read: Counter[int] = Counter()
        for remote_rank in range(remote_dcp_size):
            remote_positions = transfer_block_positions(
                len(remote_ids),
                remote_per_block,
                dcp_size=remote_dcp_size,
                dcp_rank=remote_rank,
            )
            remote_position = dict(zip(remote_ids.tolist(), remote_positions.tolist()))
            local, remote, covered = worker._pair_blocks(
                _ENGINE,
                remote_rank,
                0,
                local_ids,
                0,
                remote_ids.tolist(),
                num_computed_blocks=num_computed_blocks,
            )
            assert [positions[u] for u in local] == [remote_position[u] for u in remote]
            read.update(positions[u] for u in local)
            lacked = [p for p in positions.values() if p < covered_units]
            assert covered == range(len(lacked))
        assert all(count == 1 for count in read.values())
        assert set(read) == {p for p in positions.values() if p < covered_units}


@pytest.mark.cpu_test
def test_nixl_interleave_resolves_from_dcp_sharded_groups():
    """Recurrent state and a draft DCP does not split have their own block
    sizes: the NIXL interleave is the block of the groups DCP shares out."""
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=4,
        dcp_kv_cache_interleave_size=1,
        cp_kv_cache_interleave_size=1,
        _allow_auto_resolve_cp_interleave_size=True,
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_transfer_instance=True,
            has_connector=lambda name: name == "NixlPullConnector",
        ),
        parallel_config=parallel_config,
        speculative_config=None,
    )
    groups = [
        SimpleNamespace(block_size=256, dcp_sharded=True),
        SimpleNamespace(block_size=64, dcp_sharded=False),
        SimpleNamespace(block_size=48, dcp_sharded=False),
    ]
    adjust = VllmConfig.adjust_dcp_kv_cache_interleave_size
    adjust(config, groups)  # type: ignore[arg-type]
    assert parallel_config.cp_kv_cache_interleave_size == 256


@pytest.mark.cpu_test
def test_split_keeps_head_runs():
    """Splitting a remote block into smaller units cuts the tokens of the
    whole block when its tokens are outer, and of each head when it keeps its
    heads apart (HND)."""
    worker = object.__new__(NixlConnectorWorker)
    worker.block_size = 4
    worker._layer_specs = {
        "mla": MLAAttentionSpec(
            block_size=4, num_kv_heads=1, head_size=8, dtype=torch.uint8
        ),
        "draft": AttentionSpec(
            block_size=4, num_kv_heads=1, head_size=2, head_size_v=2, dtype=torch.uint8
        ),
    }
    worker.kv_cache_config = SimpleNamespace(
        transfer_group_index_by_layer={"mla": 0, "draft": 1}
    )
    worker._group_spec_types = (MLAAttentionSpec, AttentionSpec)
    worker._remote_block_splits = {}
    # Remote blocks of 16 tokens: the latent's, then four draft heads apart.
    meta = NixlAgentMetadata(
        engine_id=_ENGINE,
        agent_metadata=b"",
        kv_caches_base_addr=[0, 0],
        device_id=0,
        num_blocks=8,
        block_lens=[16 * 8, 4 * 16 * 4],
        block_strides=[1024, 1024],
        kv_cache_layout="BLHNC",
        block_size=16,
        attn_backend_name="",
        physical_blocks_per_group=[1, 1],
        region_members=[["mla"], ["draft"]],
        layer_meta_tensors={
            "mla": {"": (0, (1, 1, 16, 8), (1024, 128, 8, 1))},
            "draft": {"": (0, (1, 4, 16, 4), (1024, 64, 4, 1))},
        },
    )
    worker._split_remote_blocks(meta)
    assert worker._remote_block_splits[_ENGINE] == 4
    assert meta.block_size == 4
    assert meta.physical_blocks_per_group == [4, 4]
    assert meta.layer_meta_tensors["mla"][""] == (0, (1, 1, 4, 8), (256, 128, 8, 1))
    # A unit of each head: 4 tokens of 4 bytes, from the head's first byte.
    assert meta.layer_meta_tensors["draft"][""] == (0, (1, 4, 4, 4), (16, 64, 4, 1))
    # Units are a quarter of the block apart, or of a head's run of tokens.
    run_lens = worker._token_run_lens(
        meta.region_members, meta.block_lens, meta.layer_meta_tensors, 4
    )
    assert run_lens == [16 * 8, 16 * 4]
    # Head slot views (`[B, H, N, slots, C]`) keep the block.
    slots = {"draft": {"": (0, (1, 4, 16, 2, 2), (1024, 64, 4, 2, 1))}}
    assert worker._token_run_lens([["draft"]], [256], slots, 4) == [256]


# ======================================================================
# Byte-exact pulls between real workers
# ======================================================================

_DSA_LAYERS = (1, 3)
_KDA_LAYERS = (0, 2)
_MLA_KIND, _INDEXER_KIND, _KDA_KIND, _DRAFT_KIND = range(4)


def _mla_name(layer: int) -> str:
    return f"model.layers.{layer}.self_attn.attn"


def _indexer_name(layer: int) -> str:
    return f"model.layers.{layer}.self_attn.indexer"


def _kda_name(layer: int) -> str:
    return f"model.layers.{layer}.linear_attn"


class _OracleNixl(_RecordingNixl):
    """Records the agent of every prepared list and the notifications sent to
    each agent; a remote agent is named by its metadata."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_name = "agent"
        self.list_agents: dict[int, str] = {}
        self.notifs: list[tuple[str, bytes]] = []

    def get_agent_metadata(self):
        return self.agent_name.encode()

    def add_remote_agent(self, metadata):
        return bytes(metadata).decode()

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        handle = super().prep_xfer_dlist(agent, descs, mem_type)
        self.list_agents[handle] = agent
        return handle

    def make_prepped_xfer(
        self, op, local_handle, local_ids, remote_handle, remote_ids, notif_msg=None
    ):
        self.notifs.append((self.list_agents[remote_handle], notif_msg))
        return super().make_prepped_xfer(
            op, local_handle, local_ids, remote_handle, remote_ids, notif_msg
        )

    def send_notif(self, agent, notif_msg=None):
        self.notifs.append((agent, notif_msg))


@dataclass
class _Side:
    """The ranks of one engine and the blocks of the request they hold."""

    tp: int
    dcp: int
    block_size: int
    engine_id: str
    num_tokens: int
    dsa_ids: list[int]
    kda_id: int
    draft_ids: list[int]
    # A block the request does not list on a prefill, for a second state block
    # on a decode.
    spare_id: int
    workers: dict[int, NixlConnectorWorker] = field(default_factory=dict)
    raws: dict[int, torch.Tensor] = field(default_factory=dict)
    caches: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)

    def draft_positions(self) -> np.ndarray:
        """Where in the request the listed draft blocks sit: the last ones,
        covering the window."""
        end = cdiv(self.num_tokens, self.block_size)
        return np.arange(end - len(self.draft_ids), end)


def _code(kind: int, layer: int, index: np.ndarray, channels: int) -> torch.Tensor:
    """`[len(index), channels]` bytes in 1..169, never 0 or 0xAA."""
    index = np.asarray(index, dtype=np.uint64).reshape(-1, 1)
    channel = np.arange(channels, dtype=np.uint64).reshape(1, -1)
    salt = np.uint64(layer * 104_729 + kind * 15_485_863)
    mixed = (index * np.uint64(1_000_003) + channel * np.uint64(7_919) + salt) * (
        np.uint64(2_654_435_761)
    )
    return torch.from_numpy(
        ((mixed >> np.uint64(15)) % np.uint64(169) + np.uint64(1)).astype(np.uint8)
    )


def _token_bytes(
    kind: int,
    layer: int,
    index: np.ndarray,
    tokens: np.ndarray,
    channels: int,
    num_tokens: int,
    limit: int,
    start: int = 0,
) -> torch.Tensor:
    """`[*index.shape, channels]` bytes, of each index at its token: its code
    in the prompt, other nonzero bytes past it up to `limit` (what a block
    holds past the prompt), and zero before `start` and from `limit`."""
    tokens = torch.from_numpy(np.array(tokens, dtype=np.int64).reshape(-1, 1))
    codes = torch.where(
        tokens < num_tokens,
        _code(kind, layer, index, channels),
        _code(kind + 4, layer, index, channels),
    )
    codes = codes * ((tokens >= start) & (tokens < limit))
    return codes.view(*np.shape(index), channels)


def _dsa_pages(
    side: _Side, rank: int, kind: int, layer: int, num: int, limit: int
) -> torch.Tensor:
    """The first `num` pages a DCP rank holds of a DSA layer, a block of
    tokens of a DCP rank in turn."""
    block_size = side.block_size
    blocks = np.arange(num).reshape(-1, 1) * side.dcp + rank % side.dcp
    tokens = blocks * block_size + np.arange(block_size).reshape(1, -1)
    channels = 8 if kind == _MLA_KIND else 5
    codes = _token_bytes(kind, layer, tokens, tokens, channels, side.num_tokens, limit)
    return codes.reshape(num, block_size * channels)


def _kda_page(side: _Side, rank: int, layer: int) -> torch.Tensor:
    heads = _KDA_HEADS // side.tp
    return _code(_KDA_KIND, layer, np.arange(rank * heads, (rank + 1) * heads), 3).view(
        1, -1
    )


def _draft_pages(side: _Side, rank: int, start: int, limit: int) -> torch.Tensor:
    """The listed draft pages of a rank, `[heads, tokens, K|V]` each, holding
    the tokens from `start`."""
    block_size = side.block_size
    heads = [
        _draft_head(side.tp, rank, head)
        for head in range(max(1, _DRAFT_HEADS // side.tp))
    ]
    positions = side.draft_positions()
    tokens = positions.reshape(-1, 1, 1) * block_size + np.arange(
        block_size
    ).reshape(1, 1, -1)
    index = tokens * _DRAFT_HEADS + np.array(heads).reshape(1, -1, 1)
    tokens = np.broadcast_to(tokens, index.shape)
    codes = _token_bytes(
        _DRAFT_KIND, 0, index, tokens, 4, side.num_tokens, limit, start
    )
    return codes.reshape(len(positions), len(heads) * block_size * 4)


def _pages(cache: torch.Tensor) -> torch.Tensor:
    """A layer's pages, one row of bytes per block."""
    return cache.view(cache.shape[0], -1)


def _ids(ids: list[int]) -> torch.Tensor:
    return torch.tensor(ids, dtype=torch.long)


@functools.cache
def _vllm_config(tp: int, dcp: int, block_size: int) -> VllmConfig:
    config = create_vllm_config(
        block_size=block_size, max_model_len=2 * max(_NUM_TOKENS), kv_role="kv_both"
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cuda"
    parallel_config = config.parallel_config
    object.__setattr__(parallel_config, "decode_context_parallel_size", dcp)
    # The interleave NIXL resolves: the logical block.
    object.__setattr__(
        parallel_config, "cp_kv_cache_interleave_size", block_size if dcp > 1 else 1
    )
    return config


def _kv_cache(
    tp: int,
    dcp: int,
    block_size: int,
    num_blocks: int,
    draft_sharded: bool | None,
    window: int,
) -> tuple[KVCacheConfig, torch.Tensor, dict[str, torch.Tensor]]:
    """A rank's KV cache config and caches: each block one row holding every
    layer's page, heads apart in the draft's (BLHNC)."""
    mla = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        max_tp_shards=1,
        is_index_group_leader=True,
    )
    indexer = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=5,
        dtype=torch.uint8,
        max_tp_shards=1,
        cache_role=SparseCacheRole.INDEXER,
    )
    dsa = {}
    for layer in _DSA_LAYERS:
        dsa[_mla_name(layer)] = mla
        dsa[_indexer_name(layer)] = indexer
    draft = _draft_spec(tp, dcp, block_size, draft_sharded)
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group_from_specs(dsa),
            make_kv_cache_group(
                [_kda_name(layer) for layer in _KDA_LAYERS], _kda_spec(tp, block_size)
            ),
            make_kv_cache_group(
                [_DRAFT],
                SlidingWindowManager.layer_config(draft, sliding_window=window),
            ),
        ],
    )
    config.kv_cache_layout = "BLHNC"
    specs = {
        name: spec
        for group in config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
    }
    row = sum(spec.page_size_bytes for spec in specs.values())
    raw = torch.zeros(num_blocks * row, dtype=torch.uint8)
    caches = {}
    offset = 0
    for name, spec in specs.items():
        page = spec.page_size_bytes
        if isinstance(spec, MambaSpec):
            shape, strides = (num_blocks, 1, 1, page), (row, page, page, 1)
        else:
            heads, tokens = spec.num_kv_heads, spec.block_size
            width = page // (heads * tokens)
            shape = (num_blocks, heads, tokens, width)
            strides = (row, tokens * width, width, 1)
        caches[name] = raw.as_strided(shape, strides, offset)
        offset += page
    return config, raw, caches


def _worker(
    engine_id: str,
    rank: int,
    tp: int,
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    caches: dict[str, torch.Tensor],
) -> NixlConnectorWorker:
    fake_backend = MagicMock()
    fake_backend.get_name.return_value = "FLASHMLA"
    fake_backend.full_cls_name.return_value = "fake.FLASHMLA"
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"
    with (
        patch.object(bw, "NixlWrapper", _OracleNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=rank),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=tp),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "select_common_block_size", lambda size, *_: size),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(vllm_config, engine_id, kv_cache_config)
        worker.use_mla = True
        worker.nixl_wrapper.agent_name = f"{engine_id}:{rank}"
        worker.register_kv_caches(caches)
    return worker


def _build_side(
    tp: int,
    dcp: int,
    engine_id: str,
    ranks: list[int] | None = None,
    block_size: int | None = None,
    draft_sharded: bool | None = None,
    num_tokens: int = _NUM_TOKENS[-1],
    window: int = _WINDOWS[0],
) -> _Side:
    """The workers of one engine, with distinct block ids for the request in
    an order of its own: its DSA blocks, one state block, and the last
    blocks of the prompt for the draft's window."""
    block_size = block_size or _block_size(tp)
    num_dsa = cdiv(num_tokens, block_size * dcp)
    num_draft = min(cdiv(window, block_size) + 1, cdiv(num_tokens, block_size))
    num_blocks = num_dsa + num_draft + 3
    # Seeded by engine, so two engines of the same shape list other blocks.
    rng = np.random.default_rng(zlib.crc32(engine_id.encode()))
    ids = rng.permutation(num_blocks).tolist()
    side = _Side(
        tp,
        dcp,
        block_size,
        engine_id,
        num_tokens,
        dsa_ids=ids[:num_dsa],
        kda_id=ids[num_dsa],
        draft_ids=ids[num_dsa + 1 : num_dsa + 1 + num_draft],
        spare_id=ids[num_dsa + 1 + num_draft],
    )
    vllm_config = _vllm_config(tp, dcp, block_size)
    for rank in range(tp) if ranks is None else ranks:
        kv_cache_config, raw, caches = _kv_cache(
            tp, dcp, block_size, num_blocks, draft_sharded, window
        )
        side.workers[rank] = _worker(
            engine_id, rank, tp, vllm_config, kv_cache_config, caches
        )
        side.raws[rank], side.caches[rank] = raw, caches
    return side


def _name(role: str, tp: int, dcp: int, num_tokens: int, window: int) -> str:
    return f"{role}-tp{tp}-dcp{dcp}-n{num_tokens}-w{window}"


@functools.cache
def _prefill(tp: int, dcp: int, num_tokens: int, window: int) -> _Side:
    """A prefill engine holding the request: every rank writes its own blocks,
    other nonzero bytes past the prompt, and the rest of its caches is
    zero."""
    side = _build_side(
        tp,
        dcp,
        _name("P", tp, dcp, num_tokens, window),
        num_tokens=num_tokens,
        window=window,
    )
    for rank, caches in side.caches.items():
        for layer in _DSA_LAYERS:
            for kind, name in (
                (_MLA_KIND, _mla_name(layer)),
                (_INDEXER_KIND, _indexer_name(layer)),
            ):
                _pages(caches[name])[_ids(side.dsa_ids)] = _dsa_pages(
                    side, rank, kind, layer, len(side.dsa_ids), _NO_LIMIT
                )
        for layer in _KDA_LAYERS:
            _pages(caches[_kda_name(layer)])[_ids([side.kda_id])] = _kda_page(
                side, rank, layer
            )
        _pages(caches[_DRAFT])[_ids(side.draft_ids)] = _draft_pages(
            side, rank, 0, _NO_LIMIT
        )
    return side


@functools.cache
def _decode(tp: int, dcp: int, num_tokens: int, window: int) -> _Side:
    return _build_side(
        tp,
        dcp,
        _name("D", tp, dcp, num_tokens, window),
        num_tokens=num_tokens,
        window=window,
    )


def _limit(prefill: _Side, decode: _Side) -> int:
    """Where the bytes a decode holds from the prefill end. Peers of the same
    geometry pair their blocks one to one and read them whole. Otherwise a
    pull reads the units of the smaller block holding the prompt and zeroes
    the rest."""
    if (prefill.tp, prefill.dcp, prefill.block_size) == (
        decode.tp,
        decode.dcp,
        decode.block_size,
    ):
        return _NO_LIMIT
    unit = min(prefill.block_size, decode.block_size)
    return cdiv(decode.num_tokens, unit) * unit


def _metadata(side: _Side, rank: int) -> NixlAgentMetadata:
    """A rank's handshake metadata, as a peer decodes it."""
    payload = side.workers[rank].xfer_handshake_metadata
    assert payload is not None
    return msgspec.msgpack.decode(payload.agent_metadata_bytes, type=NixlAgentMetadata)


def _handshake(worker: NixlConnectorWorker, prefill: _Side) -> list[int]:
    """What `_nixl_handshake` does: learn the prefill's interleave from a
    rank, then load the ranks holding what this rank holds."""
    targets = worker._handshake_target_ranks(
        prefill.tp, prefill.dcp, _metadata(prefill, 0)
    )
    if prefill.engine_id not in worker._remote_agents:
        worker._remote_agents[prefill.engine_id] = {
            (0, rank): worker.add_remote_agent(
                _metadata(prefill, rank), rank, prefill.tp, prefill.dcp
            )
            for rank in targets
        }
    return targets


def _pull(
    prefill: _Side, decode: _Side, hit: int, extra_state: bool = False
) -> dict[str, list[bytes]]:
    """Every decode rank pulls the request, its prefix cache holding the
    first `hit` DSA blocks of each DCP rank. With `extra_state`, the decode
    lists a second state block, for the token it recomputes. Returns the
    notifications sent to each prefill rank's agent."""
    request = f"{prefill.engine_id}->{decode.engine_id}:{hit}:{extra_state}"
    limit = _limit(prefill, decode)
    notifs: dict[str, list[bytes]] = defaultdict(list)
    for rank, worker in decode.workers.items():
        decode.raws[rank].fill_(0xAA)
        caches = decode.caches[rank]
        for layer in _DSA_LAYERS:
            for kind, name in (
                (_MLA_KIND, _mla_name(layer)),
                (_INDEXER_KIND, _indexer_name(layer)),
            ):
                _pages(caches[name])[_ids(decode.dsa_ids[:hit])] = _dsa_pages(
                    decode, rank, kind, layer, hit, limit
                )
        targets = _handshake(worker, prefill)
        sources = worker.source_ranks[prefill.engine_id]
        assert set().union(*sources) <= set(targets)
        # The draft is read from the prefill rank holding each of its heads.
        assert set(sources[2]) == _draft_sources(prefill.tp, decode.tp, rank)
        nixl = worker.nixl_wrapper
        nixl.xfers.clear()
        nixl.notifs.clear()
        kda_ids = [decode.kda_id, decode.spare_id] if extra_state else [decode.kda_id]
        metadata = NixlConnectorMetadata()
        metadata.add_new_req_to_recv(
            request_id=request,
            local_block_ids=(decode.dsa_ids[hit:], kda_ids, decode.draft_ids),
            kv_transfer_params={
                "remote_block_ids": [
                    prefill.dsa_ids,
                    [prefill.kda_id],
                    prefill.draft_ids,
                ],
                "remote_engine_id": prefill.engine_id,
                "remote_request_id": request,
                "remote_host": "remote-host",
                "remote_port": 1234,
                "tp_size": prefill.tp,
                "dcp_size": prefill.dcp,
                "remote_num_tokens": decode.num_tokens,
            },
            local_num_computed_blocks=(hit, 0, 0),
        )
        req = metadata.reqs_to_recv[request]
        req.local_physical_block_ids = worker._logical_to_kernel_block_ids(
            req.local_block_ids, worker._physical_blocks_per_group
        )
        worker._recving_metadata[request] = req
        worker._read_blocks_for_req(request, req)
        _run_recorded_copies(nixl)
        assert request in worker.get_finished()[1]
        for agent, msg in nixl.notifs:
            notifs[agent].append(msg)
    return notifs


def _check_decode(prefill: _Side, decode: _Side) -> None:
    """Every page of the request holds what the prefill holds of it, zeros
    where the pull reads nothing (past the units holding the prompt, and
    before the prefill's draft window), and nothing else changed: a second
    state block on the decode, for the token it recomputes, gets nothing."""
    prefill_start = int(prefill.draft_positions()[0]) * prefill.block_size
    limit = _limit(prefill, decode)
    for rank, caches in decode.caches.items():
        expected = []
        for layer in _DSA_LAYERS:
            for kind, name in (
                (_MLA_KIND, _mla_name(layer)),
                (_INDEXER_KIND, _indexer_name(layer)),
            ):
                pages = _dsa_pages(
                    decode, rank, kind, layer, len(decode.dsa_ids), limit
                )
                expected.append((name, decode.dsa_ids, pages))
        for layer in _KDA_LAYERS:
            pages = _kda_page(decode, rank, layer)
            expected.append((_kda_name(layer), [decode.kda_id], pages))
        pages = _draft_pages(decode, rank, prefill_start, limit)
        expected.append((_DRAFT, decode.draft_ids, pages))
        for name, ids, pages in expected:
            got = _pages(caches[name])[_ids(ids)]
            assert torch.equal(got, pages), (
                f"{name} on decode rank {rank}: "
                f"{int((got != pages).sum())} of {pages.numel()} bytes differ"
            )
            _pages(caches[name])[_ids(ids)] = 0xAA
        assert bool((decode.raws[rank] == 0xAA).all()), (
            f"decode rank {rank} changed bytes outside the request's pages"
        )


def _check_notifs(prefill: _Side, decode: _Side, notifs: dict[str, list[bytes]]):
    """Each prefill rank hears from exactly the decode ranks it counts on."""
    topo = decode.workers[0].transfer_topo
    assert topo is not None
    for rank in range(prefill.tp):
        messages = notifs[f"{prefill.engine_id}:{rank}"]
        counts = {int(msg.decode().rsplit(":", 1)[1]) for msg in messages}
        assert counts == {len(messages)}, (rank, counts, len(messages))
        assert len(messages) == topo.remote_consumer_count(prefill.engine_id, rank)


def _run_pull(p_cfg, d_cfg, num_tokens, window, hit, extra_state=False) -> None:
    d_tp, d_dcp = d_cfg
    if hit * _block_size(d_tp) * d_dcp >= num_tokens:
        pytest.skip("a prefix cache hit of a block would cover the prompt")
    prefill = _prefill(*p_cfg, num_tokens, window)
    decode = _decode(*d_cfg, num_tokens, window)
    notifs = _pull(prefill, decode, hit, extra_state)
    _check_decode(prefill, decode)
    _check_notifs(prefill, decode, notifs)


# T1: P TP8 DCP8 -> D TP16 DCP16, T2: P TP1 -> D TP4 DCP4, and the reverses.
_T1 = ((8, 8), (16, 16))
_T2 = ((1, 1), (4, 4))
_T_SHAPES = [_T1, _T1[::-1], _T2, _T2[::-1]]
_MAIN_SHAPES = [
    *_T_SHAPES,
    # TP != DCP on one side or both.
    ((8, 4), (16, 8)),
    ((2, 1), (8, 4)),
    ((16, 8), (4, 1)),
    # The same geometry: blocks pair one to one and are read whole.
    ((8, 8), (8, 8)),
]


def _shape_id(shape) -> str:
    (p_tp, p_dcp), (d_tp, d_dcp) = shape
    return f"P-tp{p_tp}dcp{p_dcp}-D-tp{d_tp}dcp{d_dcp}"


@pytest.mark.cpu_test
@pytest.mark.parametrize("hit", [0, 1])
@pytest.mark.parametrize("num_tokens", _NUM_TOKENS)
@pytest.mark.parametrize(
    "shape,window",
    # Both draft windows for T1, T2 and their reverses.
    [
        (shape, window)
        for shape in _MAIN_SHAPES
        for window in _WINDOWS
        if window == _WINDOWS[0] or shape in _T_SHAPES
    ],
    ids=lambda value: _shape_id(value) if isinstance(value, tuple) else f"w{value}",
)
def test_hetero_dcp_pull_is_byte_exact(shape, window, num_tokens, hit):
    """Decode ranks pull a request from prefill ranks of other TP and DCP
    sizes and block sizes, then run the reads as memory copies: every byte
    lands where the decode rank holds it, and each prefill rank hears from
    exactly the decode ranks it counts on."""
    _run_pull(*shape, num_tokens, window, hit)


@pytest.mark.cpu_test
@pytest.mark.parametrize("hit", [0, 1])
@pytest.mark.parametrize("shape", _T_SHAPES, ids=_shape_id)
def test_hetero_dcp_pull_state_lands_at_prefill_position(shape, hit):
    """A decode lists one more state block than its prefill, for the token it
    recomputes: as without DCP, the prefill's last state lands in the decode
    block at its position, the one before, and the last stays untouched."""
    _run_pull(*shape, _NUM_TOKENS[-1], _WINDOWS[0], hit, extra_state=True)


_SIDES = [
    (1, 1),
    (2, 2),
    (4, 1),
    (4, 4),
    (8, 4),
    (8, 8),
    (16, 1),
    (16, 8),
    (16, 16),
    (2, 1),
    (8, 1),
]


@pytest.mark.slow_test
@pytest.mark.cpu_test
@pytest.mark.parametrize("hit", [0, 1])
@pytest.mark.parametrize("num_tokens", _NUM_TOKENS)
@pytest.mark.parametrize(
    "shape",
    [(p, d) for p in _SIDES for d in _SIDES if p[1] > 1 or d[1] > 1],
    ids=_shape_id,
)
def test_hetero_dcp_pull_is_byte_exact_all_shapes(shape, num_tokens, hit):
    """`test_hetero_dcp_pull_is_byte_exact` over every pair of shapes."""
    _run_pull(*shape, num_tokens, _WINDOWS[0], hit)


@pytest.mark.cpu_test
def test_hetero_dcp_handshake_guards():
    """Pulls between different DCP sizes are accepted with prefix caching on;
    pushes, interleaves other than the logical block, blocks that do not
    divide one another, draft caches sharded on one side only and sources
    outside the handshake targets are refused."""
    prefill = _prefill(8, 8, _NUM_TOKENS[-1], _WINDOWS[0])

    def decode(tp=16, dcp=16):
        return _build_side(tp, dcp, f"D-guard-tp{tp}-dcp{dcp}", ranks=[0]).workers[0]

    def pull(worker, side=prefill, **changes):
        meta = _metadata(side, 0)
        for key, value in changes.items():
            setattr(meta, key, value)
        return worker.add_remote_agent(meta, 0, side.tp, side.dcp)

    # Accepted: the prefill blocks split in two, with prefix caching on.
    worker = decode()
    assert worker.vllm_config.cache_config.enable_prefix_caching
    pull(worker)

    # A remote rank the pull reads from must be one handshaken with.
    worker = decode()
    with (
        patch.object(worker, "_handshake_target_ranks", return_value=[]),
        pytest.raises(RuntimeError, match="not among the ranks it handshakes with"),
    ):
        pull(worker)

    worker = decode()
    worker._TRANSFER_MODE = "push"
    with pytest.raises(NotImplementedError, match="same DCP size"):
        pull(worker)

    worker = decode()
    assert worker.transfer_topo is not None
    worker.transfer_topo.cp_interleave = _block_size(16) // 2
    with pytest.raises(NotImplementedError, match="interleave of a logical block"):
        pull(worker)

    with pytest.raises(NotImplementedError, match="remote's interleave"):
        pull(decode(), cp_kv_cache_interleave_size=_block_size(8) // 2)

    with pytest.raises(NotImplementedError, match="same interleave"):
        pull(decode(8, 8), cp_kv_cache_interleave_size=_block_size(8) // 2)

    # Blocks that do not nest: 192 tokens against 128.
    odd_block = 3 * _block_size(8) // 2
    odd = _build_side(4, 4, "P-guard-odd", ranks=[0], block_size=odd_block)
    with pytest.raises(NotImplementedError, match="divide one another"):
        pull(decode(8, 8), side=odd)

    sharded = _build_side(8, 8, "P-guard-sharded", ranks=[0], draft_sharded=True)
    with pytest.raises(NotImplementedError, match="differently across DCP"):
        pull(decode(), side=sharded)
