# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store `store_tail_rows`: a partial tail block is stored and
loaded as the runs holding its first rows only."""

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (  # noqa: E501
    KeyMetadata,
    RankLocalStoreLayout,
)


def _layout(block_size: int, hash_block_size: int) -> RankLocalStoreLayout:
    return RankLocalStoreLayout(
        KeyMetadata("test-model", 0, 0, 0, (0, 1)), block_size, hash_block_size
    )


def test_tail_rows_of_padded_kernel_blocks():
    # Merged DSA cache: 64-token kernel blocks of 64 x 788 B, each padded to
    # 50512 B, 17 per 1088-token manager block.
    num_blocks, ratio, unit, padded = 4, 17, 64 * 788, 50_512
    raw = torch.zeros(num_blocks * ratio * padded, dtype=torch.uint8)
    cache = raw.as_strided((num_blocks * ratio, 1, 64, 788), (padded, unit, 788, 1))
    layout = _layout(1088, 64)
    layout.register_kv_caches([cache], num_blocks)

    assert layout.enable_tail_rows()
    assert layout.tail_unit_tokens() == 64
    # 100 rows: the first two kernel blocks, without the padding between them.
    addrs, sizes = layout.prepare_value_for_block_rows(2, 100)
    block_addr = raw.data_ptr() + 2 * ratio * padded
    assert addrs == [block_addr, block_addr + padded]
    assert sizes == [unit, unit]
    # 64 rows: one kernel block.
    assert layout.prepare_value_for_block_rows(0, 64) == ([raw.data_ptr()], [unit])


def test_tail_rows_of_dense_block_rows_merge():
    # Manager-block view with dense rows: 64-row units merge into one run.
    num_blocks, block_size, width = 3, 256, 32
    cache = torch.zeros(num_blocks, block_size, width, dtype=torch.bfloat16)
    layout = _layout(block_size, 64)
    layout.register_kv_caches([cache], num_blocks)

    assert layout.enable_tail_rows()
    row_bytes = width * cache.element_size()
    addrs, sizes = layout.prepare_value_for_block_rows(1, 100)
    assert addrs == [cache.data_ptr() + block_size * row_bytes]
    assert sizes == [128 * row_bytes]


def test_tail_rows_off_for_per_head_regions():
    # K and V of all blocks in separate planes: not addressable by token runs.
    num_blocks = 4
    kv = torch.zeros(2, num_blocks, 256, 64, dtype=torch.uint8)
    layout = _layout(256, 64)
    layout.register_kv_caches([kv.permute(1, 0, 2, 3)], num_blocks)

    assert not layout.enable_tail_rows()
    assert not layout.tail_rows_on
