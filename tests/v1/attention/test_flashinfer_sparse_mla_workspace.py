# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for FlashInfer sparse MLA backend constraints."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    _DEFAULT_WORKSPACE_BUFFER_SIZE,
    FlashInferMLASparseTRTLLMBackend,
    _required_workspace_bytes,
    compute_trtllm_sparse_mla_workspace_bytes,
)

# Reporter config from vllm#50781: GLM-5.2 (64 q heads), TP=8, DCP=8,
# max_num_batched_tokens=16384, FlashInfer 0.6.14.
_REPORTER_HEADS_PER_RANK = 64 // 8
_REPORTER_DCP = 8
_REPORTER_MAX_TOKENS = 16384
# From the reported crash: trtllm-gen requested exactly this many bytes for
# trtllm_gen_softmax_workspace after an 8 MiB counter carve had left
# 404,750,336 of the 413,138,944-byte default buffer.
_REPORTER_OBSERVED_SOFTMAX_BYTES = 1_611_661_312
_REPORTER_OBSERVED_PRECARVE_BYTES = 8_388_608

_MAX_TOKENS = 32768
_TOPK = 2048


def test_reporter_softmax_carve_is_reproduced_byte_exactly():
    # The crashing step scheduled 12288 tokens (a single 12K-token request);
    # the softmax slab formula must reproduce the kernel's request exactly:
    # 8 * (8 heads/rank * 8 dcp) * 12288 tokens * 256 + 1 MiB guard.
    softmax_bytes = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=0,
        dcp_world_size=_REPORTER_DCP,
        num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
        max_num_batched_tokens=12288,
    )
    assert softmax_bytes == _REPORTER_OBSERVED_SOFTMAX_BYTES


def test_reporter_config_covers_observed_overflow():
    computed = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=_DEFAULT_WORKSPACE_BUFFER_SIZE,
        dcp_world_size=_REPORTER_DCP,
        num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
        max_num_batched_tokens=_REPORTER_MAX_TOKENS,
    )
    assert computed >= (
        _REPORTER_OBSERVED_SOFTMAX_BYTES + _REPORTER_OBSERVED_PRECARVE_BYTES
    )


def test_non_dcp_size_is_unchanged():
    computed = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=_DEFAULT_WORKSPACE_BUFFER_SIZE,
        dcp_world_size=1,
        num_heads_per_rank=128,
        max_num_batched_tokens=65536,
    )
    assert computed == _DEFAULT_WORKSPACE_BUFFER_SIZE


def test_dcp_size_is_capped_at_one_launch():
    # Launches cover at most 65535 tokens, so larger token budgets reuse the slab.
    at_limit = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=0,
        dcp_world_size=2,
        num_heads_per_rank=8,
        max_num_batched_tokens=65535,
    )
    above_limit = compute_trtllm_sparse_mla_workspace_bytes(
        base_workspace_bytes=0,
        dcp_world_size=2,
        num_heads_per_rank=8,
        max_num_batched_tokens=131072,
    )
    assert above_limit == at_limit


def test_combined_pcp_dcp_rejects_flashinfer_sparse():
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=4,
            decode_context_parallel_size=4,
        ),
        model_config=None,
    )
    with patch("vllm.config.get_current_vllm_config", return_value=config):
        reason = FlashInferMLASparseTRTLLMBackend.supports_combination(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=64,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=SimpleNamespace(major=10),
        )

    assert reason is not None
    assert "use FLASHMLA_SPARSE" in reason


@pytest.mark.parametrize("pcp_size,dcp_size", [(4, 1), (1, 4)])
def test_single_context_parallel_mode_allows_flashinfer_sparse(
    pcp_size: int, dcp_size: int
):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
        model_config=None,
    )
    with patch("vllm.config.get_current_vllm_config", return_value=config):
        reason = FlashInferMLASparseTRTLLMBackend.supports_combination(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=64,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=SimpleNamespace(major=10),
        )

    assert reason is None


def test_default_constant_matches_envs_default(monkeypatch):
    from vllm import envs

    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    assert _DEFAULT_WORKSPACE_BUFFER_SIZE == envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE


def test_env_unset_returns_computed(monkeypatch):
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    required = _required_workspace_bytes(
        dcp_world_size=_REPORTER_DCP,
        num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
        max_num_batched_tokens=_REPORTER_MAX_TOKENS,
    )
    assert required == compute_trtllm_sparse_mla_workspace_bytes(
        _DEFAULT_WORKSPACE_BUFFER_SIZE,
        _REPORTER_DCP,
        _REPORTER_HEADS_PER_RANK,
        _REPORTER_MAX_TOKENS,
    )


def test_env_override_below_computed_is_respected_with_warning(monkeypatch):
    # A slab for 1024 of the 16384 tokens: DCP attention runs in smaller launches.
    override = compute_trtllm_sparse_mla_workspace_bytes(
        _DEFAULT_WORKSPACE_BUFFER_SIZE, _REPORTER_DCP, _REPORTER_HEADS_PER_RANK, 1024
    )
    monkeypatch.setenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(override))
    with patch(
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse.logger"
    ) as mock_logger:
        required = _required_workspace_bytes(
            dcp_world_size=_REPORTER_DCP,
            num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
            max_num_batched_tokens=_REPORTER_MAX_TOKENS,
        )
    assert required == override
    mock_logger.warning_once.assert_called_once()


def test_env_override_without_softmax_slab_raises(monkeypatch):
    monkeypatch.setenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(100 * 1024 * 1024))
    with pytest.raises(ValueError, match="leaves no softmax-stats slab"):
        _required_workspace_bytes(
            dcp_world_size=_REPORTER_DCP,
            num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
            max_num_batched_tokens=_REPORTER_MAX_TOKENS,
        )


def test_env_override_above_computed_is_respected_without_warning(monkeypatch):
    override = 8 * 1024 * 1024 * 1024
    monkeypatch.setenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(override))
    with patch(
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse.logger"
    ) as mock_logger:
        required = _required_workspace_bytes(
            dcp_world_size=_REPORTER_DCP,
            num_heads_per_rank=_REPORTER_HEADS_PER_RANK,
            max_num_batched_tokens=_REPORTER_MAX_TOKENS,
        )
    assert required == override
    mock_logger.warning_once.assert_not_called()


def test_prims_ts_shardq_reserves_the_rank_slice():
    """A prims_ts ShardQ step attends cdiv(T, tp) + 2 * max_num_seqs tokens
    with every head; the profile reservation covers that slice, not all T
    tokens with every head."""
    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=True,
        use_shardq=True,
        num_heads=12,
        dcp_world_size=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        topk_indices_buffer=None,
        prims_ts_buckets=(1024, 2048, 4096),
    )
    scheduler = SimpleNamespace(max_num_batched_tokens=32768, max_num_seqs=64)
    reserved = []
    with (
        patch.object(
            fi,
            "get_current_vllm_config",
            return_value=SimpleNamespace(scheduler_config=scheduler),
        ),
        patch.object(fi, "get_tensor_model_parallel_world_size", return_value=8),
        patch.object(fi.torch, "empty", side_effect=lambda n, **_: reserved.append(n)),
    ):
        impl.reserve_workspace()

    # 96 heads in 4096-row chunks; the step output holds the rank's
    # 4096 + 2 * 64 tokens.
    shardq_peak = 4096 * 96 * (512 + 64 + 1024 + 4) + 4224 * 96 * 512 * 2
    head_sharded_peak = 4096 * 12 * (512 + 64 + 1024 + 4) + 32768 * 12 * 512 * 2
    assert reserved == [max(shardq_peak, head_sharded_peak)]
    assert reserved[0] < 4096 * 96 * 1604 + 32768 * 96 * 512 * 2


@pytest.mark.parametrize(
    "num_heads, dcp, tp, max_num_seqs, use_shardq, kernel_bytes",
    [
        # DCP4 at 24 heads per rank: output and top-k of 128 padded heads, the
        # gathered (96) and head-padded (128) fp8 query, and the fp32 LSE.
        (
            24,
            4,
            4,
            64,
            False,
            _MAX_TOKENS * (128 * 1024 + _TOPK * 4 + (96 + 128) * 576 + 128 * 4),
        ),
        # TP8 ShardQ at 12 heads per rank: the rank's 4096 + 2 * 1024 tokens
        # with 96 heads padded to 128, plus the padded query copy, outweigh a
        # head-sharded step.
        (
            12,
            1,
            8,
            1024,
            True,
            (4096 + 2 * 1024) * (128 * 1024 + _TOPK * 4 + 128 * 576),
        ),
        # Head-sharded without padding: output and top-k only.
        (16, 1, 8, 64, False, _MAX_TOKENS * (16 * 1024 + _TOPK * 4)),
    ],
)
def test_trtllm_gen_profile_reservation(
    num_heads, dcp, tp, max_num_seqs, use_shardq, kernel_bytes
):
    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=False,
        use_shardq=use_shardq,
        num_heads=num_heads,
        dcp_world_size=dcp,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dtype="fp8",
        _topk_indices_buffer=torch.empty(1, _TOPK, dtype=torch.int32),
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=_MAX_TOKENS, max_num_seqs=max_num_seqs
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    buffers, claims = [], []
    with (
        patch.object(fi, "get_current_vllm_config", return_value=config),
        patch.object(fi, "get_tensor_model_parallel_world_size", return_value=tp),
        patch.object(
            fi,
            "_reserve_trtllm_gen_buffers",
            side_effect=lambda cfg, device, dcp: buffers.append(dcp),
        ),
        patch.object(fi.torch.accelerator, "current_device_index", return_value=0),
        patch.object(fi.torch, "empty", side_effect=lambda n, **_: claims.append(n)),
    ):
        impl.reserve_workspace()

    assert buffers == [dcp]
    # The layer's bf16 query and its fp8 copy, plus the kernel's buffers.
    assert claims == [_MAX_TOKENS * num_heads * 576 * 3 + kernel_bytes]


def test_trtllm_gen_workspace_is_allocated_once(monkeypatch):
    """The profile allocates the workspace with its softmax-stats slab; the
    metadata builders' later call reuses it."""
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    monkeypatch.setattr(fi, "_fi_sparse_workspace", None)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=_MAX_TOKENS),
        model_config=SimpleNamespace(get_num_attention_heads=lambda _: 24),
        parallel_config=None,
    )
    with patch.object(fi, "_reserve_kv_counters"):
        fi._reserve_trtllm_gen_buffers(config, torch.device("meta"), 4)
        first = fi._fi_sparse_workspace
        fi._reserve_trtllm_gen_buffers(config, torch.device("meta"), 4)

    assert fi._fi_sparse_workspace is first
    # 8 B x 128 padded heads x 256 slots per row, a 1 MiB guard and the base.
    slab = 8 * 128 * 256 * _MAX_TOKENS + 2**20
    assert first is not None
    assert first.numel() == slab + _DEFAULT_WORKSPACE_BUFFER_SIZE


@pytest.mark.parametrize("rows", [1, 2303, 32768])
def test_lse_rows_inverts_the_workspace_size(rows, monkeypatch):
    monkeypatch.delenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", raising=False)
    nbytes = _required_workspace_bytes(4, 24, rows)
    assert fi._trtllm_gen_lse_rows(nbytes, 128) == rows
    assert fi._trtllm_gen_lse_rows(nbytes - 1, 128) == rows - 1
    assert fi._trtllm_gen_lse_rows(_DEFAULT_WORKSPACE_BUFFER_SIZE, 128) == 0


@pytest.mark.parametrize(
    "rows, max_rows, launches",
    [
        (0, 1024, []),
        (1024, 1024, [1024]),
        (1025, 1024, [513, 512]),
        (2049, 1024, [683, 683, 683]),
        (8193, 1024, [911] * 8 + [905]),
    ],
)
def test_lse_launch_rows_are_fewest_and_balanced(rows, max_rows, launches):
    step = fi._trtllm_gen_lse_launch_rows(rows, max_rows)
    assert [min(step, rows - s) for s in range(0, rows, step)] == launches
