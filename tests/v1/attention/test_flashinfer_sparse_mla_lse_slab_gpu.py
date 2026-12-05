# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The trtllm-gen sparse MLA decode with LSE (the DCP path) over more rows than
the workspace's softmax-stats slab holds splits into launches that match one
launch over a slab that holds every row, bit for bit."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="trtllm-gen sparse MLA decode requires SM100",
)

HEADS = 128  # 8 heads per rank under DCP16
TOPK = 2048
BLOCK = 64
NUM_BLOCKS = 1024


@pytest.fixture(autouse=True)
def _fresh_workspace_state(monkeypatch):
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    monkeypatch.setattr(fi, "_fi_sparse_kv_counters", None)


def _impl(slab_rows: int):
    nbytes = fi._required_workspace_bytes(16, HEADS // 16, slab_rows)
    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=False,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        is_nope_mla=False,
        need_to_return_lse_for_decode=True,
        index_group=None,
        _workspace_buffer=torch.zeros(nbytes, dtype=torch.int8, device="cuda"),
        bmm1_scale=1.0 / math.sqrt(192),
        bmm2_scale=1.0,
    )
    return impl


def _case(rows: int):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    q = torch.randn(rows, HEADS, 576, device="cuda", generator=gen) * 0.5
    kv = torch.randn(NUM_BLOCKS, BLOCK, 576, device="cuda", generator=gen) * 0.5
    topk = torch.randint(
        0, NUM_BLOCKS * BLOCK, (rows, TOPK), device="cuda", generator=gen
    ).int()
    counts = torch.randint(0, TOPK + 1, (rows,), device="cuda", generator=gen).int()
    counts[::97] = 0  # rows this rank owns none of
    counts[1::89] = TOPK
    topk[torch.arange(TOPK, device="cuda") >= counts[:, None]] = -1
    return q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn), topk, counts


def _run(impl, case):
    import flashinfer.decode

    q, kv, topk, counts = case
    launches = []
    kernel = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla

    def counted(**kwargs):
        launches.append(kwargs["query"].shape[0])
        return kernel(**kwargs)

    fi._reserve_kv_counters(q.device, q.shape[0], HEADS)
    with patch.object(
        flashinfer.decode, "trtllm_batch_decode_with_kv_cache_mla", counted
    ):
        out, lse = impl._forward_mqa_kernel(
            q,
            kv,
            topk,
            counts,
            layer=SimpleNamespace(),
            block_size=BLOCK,
            is_decode=True,
        )
    return out, lse, launches


@pytest.mark.parametrize(
    "rows, slab_rows, launches",
    [(1025, 1024, [513, 512]), (2049, 1024, [683] * 3)],
)
def test_lse_launches_beyond_slab_match_single_launch(rows, slab_rows, launches):
    case = _case(rows)
    ref_out, ref_lse, ref_launches = _run(_impl(rows), case)
    out, lse, split_launches = _run(_impl(slab_rows), case)
    assert ref_launches == [rows]
    assert split_launches == launches
    assert torch.isfinite(ref_out).all()
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32))
