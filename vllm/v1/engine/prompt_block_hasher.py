# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt block hashes computed incrementally in the Python frontend.

EngineCore hashes every prompt block for prefix caching on its input thread,
in time proportional to the prompt. A frontend can send these hashes instead
in `EngineCoreRequest.block_hashes` (see `frontend_block_hashes`).

In a multi-turn conversation each prompt usually extends the previous one.
`PromptBlockHasher` keeps recent long prompts with their block hashes, and
reuses the hashes of the blocks a new prompt shares with one of them, hashing
only the blocks after, chained from the cached hashes. The result equals the
engine's hashes: a reused hash covers only ids (block and lookahead) inside the
common prefix, and the cache salt, the only other hash input, is part of the
lookup key. Prompts with other hash inputs (multi-modal features, LoRA,
prompt embeddings), streaming-input requests and PrefixLM requests (which the
engine re-salts) are left to the engine.
"""

import asyncio
import dataclasses
import itertools
import zlib
from collections import OrderedDict
from dataclasses import dataclass

import msgspec
import numpy as np

from vllm.config.aux_output import AuxOutputConfig
from vllm.logger import init_logger
from vllm.utils.gc_utils import gc_untrack
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.core.kv_cache_utils import BlockHash, hash_block_tokens
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig

logger = init_logger(__name__)

# Shorter prompts are left to the engine: they take it a few ms or less to
# hash and are rarely worth caching.
MIN_PROMPT_TOKENS = 8192

# The async path hashes new ids in slices of this many (about 0.5-1 ms each
# at block size 16, CPU-dependent), yielding to the event loop between them.
_SLICE_TOKENS = 4096

# Cached prompts are indexed by a hash (CRC-32) of all the ids before each
# anchor: every multiple of _ANCHOR_TOKENS, and the prompt's length rounded
# down to a multiple of _END_ANCHOR_TOKENS. A lookup probes the new prompt's
# positions from its end (multiples of _END_ANCHOR_TOKENS over its last
# 2 * _ANCHOR_TOKENS + _END_ANCHOR_TOKENS ids, then of _ANCHOR_TOKENS). At the
# first anchor that matches any prompt, all of them share the new prompt's ids
# up to there (barring a hash collision, which a comparison rules out), and it
# compares, id by id, at most _MAX_CANDIDATES of the most recently used ones.
# So the prompt that a new one extends by at most 2 * _ANCHOR_TOKENS ids is
# found however many others share its head.
_ANCHOR_TOKENS = 4096
_END_ANCHOR_TOKENS = 512
_MAX_CANDIDATES = 16

# Lookup compares prompt ids in chunks, the first of this many and each next
# one twice as long, stopping at the first chunk that differs.
_COMPARE_TOKENS = 4096

# Approximate memory per cached hash (a 32-byte `bytes`, 80 B after
# allocator rounding, plus its list slot) and per anchor (its key and set).
_HASH_BYTES = 88
_ANCHOR_BYTES = 400

# Cache salt, anchor position and a hash of the ids before it.
_Anchor = tuple[str | None, int, int]

# A request's prompt ids, the hashes it reuses (extended in place), the cached
# prompt it supersedes and its anchor keys.
_Start = tuple[np.ndarray, list[bytes], int | None, list[_Anchor]]


@dataclass(slots=True)
class _CachedPrompt:
    token_ids: np.ndarray
    block_hashes: list[bytes]
    anchors: list[_Anchor]
    num_bytes: int


class PromptBlockHasher:
    """Sets the prompt block hashes of long requests, reusing those of the
    cached prompt each one extends. Not thread-safe: call it from the thread
    or event loop that sends requests."""

    def __init__(self, config: PrefixHashConfig, max_bytes: int):
        # The scheduler's module, imported only when the frontend hashes.
        from vllm.v1.core.sched.prefix_lm_scheduler import (
            PREFIX_LM_LEN,
            PREFIX_LM_SALT,
        )

        self.config = config
        self.max_bytes = max_bytes
        # PrefixLMScheduler re-salts and rehashes requests that carry this
        # extra arg or salt.
        self._prefix_lm_len = PREFIX_LM_LEN
        self._prefix_lm_salt = PREFIX_LM_SALT
        self._hash_fn = get_hash_fn_by_name(config.hash_algo)
        # Least recently used first.
        self._prompts: OrderedDict[int, _CachedPrompt] = OrderedDict()
        # The ids of the prompts at each anchor, least recently used first.
        self._anchors: dict[_Anchor, dict[int, None]] = {}
        self._next_id = 0
        self._num_bytes = 0
        self._failed = False

    @classmethod
    def create(
        cls,
        configs: list[PrefixHashConfig | None],
        cache_gb: float,
        aux_config: AuxOutputConfig,
    ) -> "PromptBlockHasher | None":
        """Return a hasher if enabled and every engine hashes alike, since a
        request may go to any of them."""
        if cache_gb <= 0:
            return None
        flag = "--frontend-prompt-hash-cache-gb"
        if aux_config.enabled and aux_config.object_key_prefix is not None:
            # The engine would discard the hashes (prepare_object_request).
            logger.warning(
                "Ignoring %s: the aux output object_key_prefix re-salts every "
                "request, so the engines hash prompts themselves.",
                flag,
            )
            return None
        if not configs or configs[0] is None:
            logger.warning(
                "Ignoring %s: the engines do not hash prompt blocks (prefix "
                "caching off, no KV connector).",
                flag,
            )
            return None
        if any(c != configs[0] for c in configs):
            if all(
                c is not None
                and dataclasses.replace(c, none_hash=b"")
                == dataclasses.replace(configs[0], none_hash=b"")
                for c in configs
            ):
                logger.warning(
                    "Ignoring %s: the engines use different random "
                    "per-process NONE_HASH values (a non-cryptographic "
                    "--prefix-caching-hash-algo without PYTHONHASHSEED). Set "
                    "PYTHONHASHSEED to a shared value or use sha256.",
                    flag,
                )
            else:
                logger.warning(
                    "Ignoring %s: the engines hash prompts differently.", flag
                )
            return None
        return cls(configs[0], int(cache_gb * GiB_bytes))

    def add_block_hashes(
        self, request: EngineCoreRequest, copy_ids: bool = True
    ) -> EngineCoreRequest:
        """Return `request` with its prompt block hashes set, or unchanged if
        it is not eligible or hashing fails. Its prompt ids must be a numpy
        array, which is cached as is if `copy_ids` is False (the caller made
        it for this request and nothing changes it)."""
        try:
            if (start := self._start(request)) is None:
                return request
            token_ids, block_hashes, _, _ = start
            self._extend(block_hashes, token_ids, request.cache_salt)
            return self._finish(request, start, copy_ids)
        except Exception:
            self._log_failure()
            return request

    async def add_block_hashes_async(
        self, request: EngineCoreRequest, copy_ids: bool = True
    ) -> EngineCoreRequest:
        """`add_block_hashes` that yields to the event loop while it hashes
        many new ids (e.g. a long prompt it has not seen)."""
        try:
            if (start := self._start(request)) is None:
                return request
            token_ids, block_hashes, _, _ = start
            begin = len(block_hashes) * self.config.hash_block_size
            # Each slice hashes the blocks whose ids (lookahead included) end
            # in it. Cached entries are only reordered (LRU), never added or
            # removed, until `_finish`, so other requests may use the hasher
            # meanwhile.
            for end in range(begin + _SLICE_TOKENS, len(token_ids), _SLICE_TOKENS):
                self._extend(block_hashes, token_ids[:end], request.cache_salt)
                await asyncio.sleep(0)
            self._extend(block_hashes, token_ids, request.cache_salt)
            return self._finish(request, start, copy_ids)
        except Exception:
            self._log_failure()
            return request

    def _log_failure(self) -> None:
        if self._failed:
            logger.debug("Frontend prompt hashing failed again.", exc_info=True)
            return
        self._failed = True
        logger.exception(
            "Frontend prompt hashing failed; requests it fails on are sent "
            "without hashes, and the engine hashes them."
        )

    def _start(self, request: EngineCoreRequest) -> _Start | None:
        """The prompt ids, reusable hashes, superseded cached prompt and
        anchor keys of an eligible request."""
        token_ids = request.prompt_token_ids
        params = request.sampling_params
        if (
            not isinstance(token_ids, np.ndarray)
            or len(token_ids) < MIN_PROMPT_TOKENS
            or request.block_hashes is not None
            or request.mm_features
            or request.lora_request is not None
            or request.prompt_embeds is not None
            or request.resumable
            or (params is not None and self._prefix_lm_len in (params.extra_args or {}))
            or (request.cache_salt or "").startswith(self._prefix_lm_salt)
        ):
            return None
        n = len(token_ids)
        # The engine salts only with a non-empty salt, so "" and None hash alike.
        salt = request.cache_salt or None
        prefix_hashes = _prefix_hashes(token_ids)
        block_hashes, superseded = self._longest_prefix(
            token_ids, [(salt, p, prefix_hashes[p]) for p in _probe_positions(n)]
        )
        anchors = [(salt, p, prefix_hashes[p]) for p in _anchor_positions(n)]
        return token_ids, block_hashes, superseded, anchors

    def _finish(
        self, request: EngineCoreRequest, start: _Start, copy_ids: bool
    ) -> EngineCoreRequest:
        token_ids, block_hashes, superseded, anchors = start
        if superseded is not None and superseded in self._prompts:
            self._remove(superseded)
        if copy_ids:
            token_ids = token_ids.copy()
        # The list is shared with the request: cached lists are never changed.
        self._insert(token_ids, block_hashes, anchors)
        return msgspec.structs.replace(request, block_hashes=block_hashes)

    def _longest_prefix(
        self, token_ids: np.ndarray, probes: list[_Anchor]
    ) -> tuple[list[bytes], int | None]:
        """Return a new list of the hashes of the most whole blocks `token_ids`
        shares with a cached prompt (or []), whether or not that prompt is a
        prefix of it, and the prompt's id if it is a prefix (superseded).
        `probes` are its anchor keys at the positions a lookup probes."""
        n = len(token_ids)
        budget = _MAX_CANDIDATES
        for key in probes:
            if budget <= 0:
                break
            if not (prompt_ids := self._anchors.get(key)):
                continue
            # They share the ids before the anchor: rank the most recently
            # used ones by the ids they share after it.
            anchor = key[1]
            ranked = []
            for prompt_id in itertools.islice(reversed(prompt_ids), budget):
                old = self._prompts[prompt_id].token_ids
                common = _first_diff(token_ids, old, anchor, min(len(old), n))
                num_blocks = self._num_blocks(prompt_id, common)
                ranked.append((num_blocks, common == len(old), prompt_id))
            budget -= len(ranked)
            for num_blocks, is_prefix, prompt_id in sorted(ranked, reverse=True):
                # Rule out a hash collision: compare the ids before the anchor.
                old = self._prompts[prompt_id].token_ids
                if num_blocks == 0 or _first_diff(token_ids, old, 0, anchor) < anchor:
                    continue
                # The most whole blocks among the most recently used prompts
                # at the first matching probe. A prompt found only at a lower
                # anchor (and so not ranked) may share up to _ANCHOR_TOKENS
                # more ids.
                self._touch(prompt_id)
                superseded = prompt_id if is_prefix else None
                return self._prompts[prompt_id].block_hashes[:num_blocks], superseded
        return [], None

    def _touch(self, prompt_id: int) -> None:
        """Make a cached prompt the most recently used, in the LRU and at each
        of its anchors."""
        self._prompts.move_to_end(prompt_id)
        for key in self._prompts[prompt_id].anchors:
            prompt_ids = self._anchors[key]
            del prompt_ids[prompt_id]
            prompt_ids[prompt_id] = None

    def _num_blocks(self, prompt_id: int, common: int) -> int:
        """The cached prompt's hashes that cover only its first `common` ids:
        block i's covers ids up to (i + 1) * block_size + lookahead."""
        lookahead = self.config.num_lookahead_tokens
        num_blocks = max(common - lookahead, 0) // self.config.hash_block_size
        return min(len(self._prompts[prompt_id].block_hashes), num_blocks)

    def _extend(
        self, block_hashes: list[bytes], token_ids: np.ndarray, cache_salt: str | None
    ) -> None:
        """Append the hashes of the blocks after `block_hashes`, as the
        engine's `get_request_block_hasher` computes them."""
        block_size = self.config.hash_block_size
        lookahead = self.config.num_lookahead_tokens
        num_blocks = max(len(token_ids) - lookahead, 0) // block_size
        start = len(block_hashes)
        if start >= num_blocks:
            return
        # Python ints, as the engine hashes them.
        ids = token_ids[start * block_size : num_blocks * block_size + lookahead]
        ids = ids.tolist()
        parent = BlockHash(block_hashes[-1] if block_hashes else self.config.none_hash)
        for i in range(num_blocks - start):
            begin, end = i * block_size, (i + 1) * block_size
            # Extra keys as get_request_block_hasher builds them for a text
            # prompt: the cache salt keys the first block only.
            extra_keys = (
                (("cache_salt", cache_salt),) if cache_salt and start + i == 0 else None
            )
            if lookahead:
                extra_keys = (extra_keys, *ids[end : end + lookahead])
            # A non-empty `parent` keeps it from using this process's NONE_HASH.
            parent = hash_block_tokens(
                self._hash_fn, parent, ids[begin:end], extra_keys
            )
            block_hashes.append(parent)

    def _insert(
        self, token_ids: np.ndarray, block_hashes: list[bytes], anchors: list[_Anchor]
    ) -> None:
        size = (
            token_ids.nbytes
            + len(block_hashes) * _HASH_BYTES
            + len(anchors) * _ANCHOR_BYTES
        )
        if size > self.max_bytes:
            return
        prompt_id = self._next_id
        self._next_id += 1
        # Only `bytes` inside, so it cannot form a cycle (as `Request` does).
        gc_untrack(block_hashes)
        self._prompts[prompt_id] = _CachedPrompt(token_ids, block_hashes, anchors, size)
        for key in anchors:
            self._anchors.setdefault(key, {})[prompt_id] = None
        self._num_bytes += size
        while self._num_bytes > self.max_bytes:
            self._remove(next(iter(self._prompts)))

    def _remove(self, prompt_id: int) -> None:
        cached = self._prompts.pop(prompt_id)
        self._num_bytes -= cached.num_bytes
        for key in cached.anchors:
            prompt_ids = self._anchors[key]
            del prompt_ids[prompt_id]
            if not prompt_ids:
                del self._anchors[key]


def _anchor_positions(num_ids: int) -> list[int]:
    """The positions a prompt is indexed at."""
    positions = list(range(_ANCHOR_TOKENS, num_ids + 1, _ANCHOR_TOKENS))
    end = num_ids // _END_ANCHOR_TOKENS * _END_ANCHOR_TOKENS
    if end % _ANCHOR_TOKENS:
        positions.append(end)
    return positions


def _probe_positions(num_ids: int) -> list[int]:
    """The positions a lookup probes, from the end. They include the end
    anchor of every prompt it extends by at most 2 * _ANCHOR_TOKENS ids."""
    fine_stop = max(num_ids - 2 * _ANCHOR_TOKENS - _END_ANCHOR_TOKENS, 0)
    end = num_ids // _END_ANCHOR_TOKENS * _END_ANCHOR_TOKENS
    return [
        *range(end, fine_stop, -_END_ANCHOR_TOKENS),
        *range(fine_stop // _ANCHOR_TOKENS * _ANCHOR_TOKENS, 0, -_ANCHOR_TOKENS),
    ]


def _prefix_hashes(token_ids: np.ndarray) -> dict[int, int]:
    """CRC-32 of the ids before each position a prompt is indexed at or a
    lookup probes, in one pass."""
    n = len(token_ids)
    hashes = {}
    crc = begin = 0
    for end in sorted({*_anchor_positions(n), *_probe_positions(n)}):
        crc = zlib.crc32(token_ids[begin:end], crc)
        hashes[end] = crc
        begin = end
    return hashes


def _first_diff(a: np.ndarray, b: np.ndarray, begin: int, end: int) -> int:
    """The first index in [begin, end) where `a` and `b` differ, or `end`.
    Compares in growing chunks, so that it compares at most about twice the
    ids before the first difference (plus one chunk), in few calls."""
    start, size = begin, _COMPARE_TOKENS
    while start < end:
        stop = min(start + size, end)
        diff = np.flatnonzero(a[start:stop] != b[start:stop])
        if diff.size:
            return start + int(diff[0])
        start, size = stop, size * 2
    return end
