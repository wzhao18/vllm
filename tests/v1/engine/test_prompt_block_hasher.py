# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import os
import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import SamplingParams
from vllm.config.aux_output import AuxOutputConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.exceptions import QueueOverflowError
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.sched.prefix_lm_scheduler import PREFIX_LM_LEN, PREFIX_LM_SALT
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.engine import prompt_block_hasher as pbh
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import AsyncMPClient, DPLBAsyncMPClient, SyncMPClient
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.prompt_block_hasher import PromptBlockHasher
from vllm.v1.request import Request

BLOCK_SIZE = 4
ANCHOR_TOKENS = 8


@pytest.fixture(autouse=True)
def small_prompts(monkeypatch):
    """Test prompts of 32+ ids are eligible and indexed."""
    monkeypatch.setattr(pbh, "MIN_PROMPT_TOKENS", 32)
    monkeypatch.setattr(pbh, "_ANCHOR_TOKENS", ANCHOR_TOKENS)
    monkeypatch.setattr(pbh, "_END_ANCHOR_TOKENS", 4)


@pytest.fixture
def hash_calls(monkeypatch) -> list:
    """Keys hashed by the hashers the test creates."""
    calls: list = []

    def counting_hash_fn(name):
        return lambda key: calls.append(key) or get_hash_fn_by_name(name)(key)

    monkeypatch.setattr(pbh, "get_hash_fn_by_name", counting_hash_fn)
    return calls


def make_config(hash_algo: str = "sha256", lookahead: int = 0) -> PrefixHashConfig:
    kv_cache_utils.init_none_hash(get_hash_fn_by_name(hash_algo))
    return PrefixHashConfig(hash_algo, BLOCK_SIZE, kv_cache_utils.NONE_HASH, lookahead)


def make_request(token_ids: list[int], cache_salt=None, **kwargs) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="r",
        prompt_token_ids=np.array(token_ids, dtype=np.int32),
        mm_features=kwargs.pop("mm_features", None),
        sampling_params=kwargs.pop("sampling_params", SamplingParams(max_tokens=1)),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=kwargs.pop("lora_request", None),
        cache_salt=cache_salt,
        data_parallel_rank=None,
        **kwargs,
    )


def engine_hashes(config: PrefixHashConfig, token_ids, cache_salt=None) -> list:
    engine_hasher = kv_cache_utils.get_request_block_hasher(
        BLOCK_SIZE, get_hash_fn_by_name(config.hash_algo), config.num_lookahead_tokens
    )
    request = make_request(token_ids, cache_salt)
    return Request.from_engine_core_request(request, engine_hasher).block_hashes


def check_sent(hasher, calls, token_ids, cache_salt, num_new_blocks) -> None:
    """Send a prompt: its hashes are the engine's, and only `num_new_blocks`
    of them were hashed."""
    expected = engine_hashes(hasher.config, token_ids, cache_salt)
    calls.clear()
    # The frontend chains from the engine's none_hash, not its own NONE_HASH.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kv_cache_utils, "NONE_HASH", b"x" * 32)
        sent = hasher.add_block_hashes(make_request(token_ids, cache_salt))
    assert kv_cache_utils.frontend_block_hashes(sent, hasher.config) == expected
    assert len(calls) == num_new_blocks
    # Every cached prompt is indexed, and only those.
    assert set().union(*hasher._anchors.values()) == set(hasher._prompts)


@pytest.mark.parametrize(
    "hash_algo", ["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"]
)
@pytest.mark.parametrize("lookahead", [0, 3])
@pytest.mark.parametrize("salt", [None, "x"])
def test_multi_turn_hashes_only_new_blocks(hash_calls, hash_algo, lookahead, salt):
    if hash_algo.startswith("xxhash"):
        pytest.importorskip("xxhash")
    hasher = PromptBlockHasher(make_config(hash_algo, lookahead), max_bytes=1 << 20)
    rng = random.Random(0)
    head = [rng.randrange(1, 50_000) for _ in range(40)]
    # Two conversations with the same first prompt but different salts, growing
    # by non-multiples of the block size; the third send repeats a prompt.
    salts = {"a": salt, "b": f"{salt}-b"}
    conversations = {"a": list(head), "b": list(head)}
    num_hashed = {"a": 0, "b": 0}
    schedule = [("a", 0), ("b", 0), ("a", 0), ("a", 37), ("a", 1), ("b", 7), ("a", 9)]
    for name, growth in schedule:
        conversations[name] += [rng.randrange(1, 50_000) for _ in range(growth)]
        num_blocks = (len(conversations[name]) - lookahead) // BLOCK_SIZE
        new_blocks = num_blocks - num_hashed[name]
        check_sent(hasher, hash_calls, conversations[name], salts[name], new_blocks)
        num_hashed[name] = num_blocks
    # A prompt that diverges from the cached one reuses the blocks before.
    conversations["a"][35] += 1
    reused = (35 - lookahead) // BLOCK_SIZE
    check_sent(hasher, hash_calls, conversations["a"], salt, num_hashed["a"] - reused)


def test_longest_common_block_prefix_is_reused(hash_calls):
    """The cached prompt sharing the most blocks is reused, prefix or not; one
    that is not a prefix of the new prompt stays cached."""
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 20)
    old = list(range(1, 61))
    side = old[:36] + [999] * 24
    check_sent(hasher, hash_calls, old, None, 15)
    check_sent(hasher, hash_calls, side, None, 15 - 9)
    # Shares 36 ids with the newer prompt and 44 with the older one.
    check_sent(hasher, hash_calls, old[:44] + [5] * 16, None, 15 - 11)
    # Neither is a prefix of it, so both are still cached.
    check_sent(hasher, hash_calls, old, None, 0)
    check_sent(hasher, hash_calls, side + [7] * 9, None, 17 - 15)


@pytest.fixture
def compared(monkeypatch) -> list[int]:
    """Counts the id comparisons of lookups."""
    count = [0]
    first_diff = pbh._first_diff

    def counting_first_diff(*args):
        count[0] += 1
        return first_diff(*args)

    monkeypatch.setattr(pbh, "_first_diff", counting_first_diff)
    return count


def test_lookup_compares_few_cached_prompts(hash_calls, compared):
    """Of many cached prompts that share a long head, a lookup compares only a
    few, and still reuses the most blocks."""
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 22)
    head = list(range(1, 41))
    # Its end anchor, 44, is not a multiple of ANCHOR_TOKENS.
    check_sent(hasher, hash_calls, head + [100] * 6, None, 11)
    for i in range(200):
        hasher.add_block_hashes(make_request(head + [1000 + i] * 20))
    # The oldest conversation's next turn, 2 * ANCHOR_TOKENS - 1 ids longer,
    # reuses all of its blocks: one ranking and one verifying comparison.
    compared[0] = 0
    check_sent(hasher, hash_calls, head + [100] * 6 + [7] * 15, None, 4)
    assert compared[0] == 2
    # A new conversation reuses the head's blocks, ranking _MAX_CANDIDATES
    # prompts and verifying one (more only on anchor hash collisions).
    compared[0] = 0
    check_sent(hasher, hash_calls, head + [5000] * 20, None, 5)
    assert compared[0] == pbh._MAX_CANDIDATES + 1


def test_many_prompts_sharing_all_but_a_header(hash_calls, compared):
    """Prompts that differ only in a same-length header do not compete with
    the prompt a new one extends, however many there are and however long the
    extension."""
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 22)
    template = list(range(1, 31))
    prompt = [1, 2, 3, 4] + template + [100] * 4
    check_sent(hasher, hash_calls, prompt, None, 9)
    for i in range(20):
        hasher.add_block_hashes(make_request([i + 5] * 4 + template + [i + 5] * 4))
    # Longer than 2 * ANCHOR_TOKENS: found at an anchor inside the template.
    compared[0] = 0
    check_sent(hasher, hash_calls, prompt + [7] * 21, None, 14 - 9)
    assert compared[0] == 2


def test_lookup_rules_out_anchor_hash_collisions(monkeypatch, hash_calls):
    """With every anchor hash colliding, a prompt that differs in its first
    block reuses nothing, and the candidate ruled out does not hide the
    cached prompt that a later one extends."""

    def colliding_prefix_hashes(ids) -> dict[int, int]:
        n = len(ids)
        return dict.fromkeys({*pbh._anchor_positions(n), *pbh._probe_positions(n)}, 0)

    monkeypatch.setattr(pbh, "_prefix_hashes", colliding_prefix_hashes)
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 20)
    a = list(range(1, 41))
    check_sent(hasher, hash_calls, a, None, 10)
    check_sent(hasher, hash_calls, [999] * 4 + a[4:], None, 10)
    # Both prompts are at the colliding end anchor.
    assert len(hasher._anchors[(None, 40, 0)]) == 2
    check_sent(hasher, hash_calls, a + [7] * 8, None, 12 - 10)


def test_reused_prompt_is_ranked_first_at_its_anchors(hash_calls):
    """A cached prompt a lookup reuses becomes the most recently used at each
    of its anchors, ahead of newer prompts that share one of them."""
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 20)
    head = list(range(1, 41))
    hasher.add_block_hashes(make_request(head + [1000] * 20))
    for i in range(pbh._MAX_CANDIDATES):
        hasher.add_block_hashes(make_request(head + [2000 + i] * 20))
    # Reuses 14 blocks, found at the first prompt's own anchor 56; not cached
    # itself (it would tie with the first prompt below).
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hasher, "_insert", lambda *args: None)
        check_sent(hasher, hash_calls, head + [1000] * 16 + [3] * 4, None, 1)
    assert len(hasher._prompts) == pbh._MAX_CANDIDATES + 1
    # Found only at anchor 40, which all 17 prompts share: the first one is
    # among the _MAX_CANDIDATES ranked, and its 11 blocks are reused.
    check_sent(hasher, hash_calls, head + [1000] * 4 + [9] * 20, None, 16 - 11)


IMAGE = MultiModalFeatureSpec(None, "image", "img", PlaceholderRange(0, 8))


@pytest.mark.parametrize(
    ("num_tokens", "kwargs"),
    [
        (31, {}),
        (40, {"lora_request": LoRARequest("lora", 1, "/lora")}),
        (40, {"mm_features": [IMAGE]}),
        (40, {"prompt_embeds": torch.zeros(40, 8)}),
        (40, {"resumable": True}),
        (40, {"block_hashes": []}),
        # PrefixLMScheduler re-salts and rehashes these.
        (40, {"sampling_params": SamplingParams(extra_args={PREFIX_LM_LEN: 8})}),
        (40, {"cache_salt": PREFIX_LM_SALT + "x"}),
    ],
)
def test_ineligible_request_is_unchanged(hash_calls, num_tokens, kwargs):
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 20)
    request = make_request(list(range(num_tokens)), **kwargs)
    assert hasher.add_block_hashes(request) is request
    # The async client returns a list prompt unpacked, to be packed once at send.
    client = object.__new__(AsyncMPClient)
    client._prompt_block_hasher = hasher
    request.prompt_token_ids = list(range(num_tokens))
    assert asyncio.run(client.prepare_request_async(request)) is request
    assert not hash_calls


def test_empty_salt_is_no_salt(hash_calls):
    """The engine hashes a "" salt as no salt, so they share cached hashes."""
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 20)
    prompt = list(range(1, 41))
    check_sent(hasher, hash_calls, prompt, None, 10)
    check_sent(hasher, hash_calls, prompt + [7] * 4, "", 1)
    check_sent(hasher, hash_calls, prompt + [7] * 8, None, 1)


def test_memory_bound(hash_calls):
    # Room for one 40-token prompt (ids, hashes, anchors), not two.
    num_anchors = len(pbh._anchor_positions(40))
    size = 40 * 4 + 10 * pbh._HASH_BYTES + num_anchors * pbh._ANCHOR_BYTES
    hasher = PromptBlockHasher(make_config(), max_bytes=2 * size - 1)
    a, b = list(range(1, 41)), list(range(101, 141))
    check_sent(hasher, hash_calls, a, None, 10)
    check_sent(hasher, hash_calls, b, None, 10)  # Evicts a.
    check_sent(hasher, hash_calls, a + [1] * 4, None, 11)  # Evicts b.
    check_sent(hasher, hash_calls, b + [1] * 4, None, 11)
    # A prompt over the budget is not cached and evicts nothing.
    check_sent(hasher, hash_calls, list(range(100)), None, 25)
    check_sent(hasher, hash_calls, list(range(104)), None, 26)
    check_sent(hasher, hash_calls, b + [1] * 8, None, 1)
    for prompt_id in list(hasher._prompts):
        hasher._remove(prompt_id)
    assert not hasher._anchors


def test_hashing_error_sends_request_unhashed(monkeypatch):
    monkeypatch.setattr(pbh, "get_hash_fn_by_name", lambda name: lambda key: 1 / 0)
    hasher = PromptBlockHasher(make_config(), max_bytes=1 << 20)
    request = make_request(list(range(40)))
    assert hasher.add_block_hashes(request) is request
    assert asyncio.run(hasher.add_block_hashes_async(request)) is request


def test_create():
    config = make_config()
    aux = AuxOutputConfig()
    create = PromptBlockHasher.create
    assert create([config], 0, aux) is None
    assert create([None], 1, aux) is None
    assert create([config, make_config("sha256_cbor")], 1, aux) is None
    # Engines that differ only in a random per-process NONE_HASH.
    assert create([config, replace(config, none_hash=b"y" * 32)], 1, aux) is None
    assert create([config, config], 1, aux) is not None
    # Aux output objects re-salt every request, so the engines hash prompts
    # themselves; a key prefix with no aux output enabled does not.
    assert create([config], 1, AuxOutputConfig(object_key_prefix="p")) is not None
    aux_objects = AuxOutputConfig(
        enable_return_routed_experts=True, object_key_prefix="p"
    )
    assert create([config], 1, aux_objects) is None


def test_scale_up_engine_hashing_differently_turns_hashing_off():
    config = make_config()
    client = object.__new__(DPLBAsyncMPClient)
    client._prompt_block_hasher = PromptBlockHasher(config, max_bytes=1 << 20)
    hashed = asyncio.run(client.prepare_request_async(make_request(list(range(40)))))
    assert hashed.block_hashes
    client._check_new_engine_hashing(config)
    assert client._prompt_block_hasher is not None
    client._check_new_engine_hashing(replace(config, num_lookahead_tokens=1))
    assert client._prompt_block_hasher is None
    # A request hashed before is sent without its hashes.
    sent: list = []
    client.current_wave = client.client_index = 0
    client._ensure_stats_update_task = lambda: None
    client._ensure_output_queue_task = lambda: None
    client.get_core_engine_for_request = lambda request: None
    client._send_input = lambda *args: asyncio.sleep(0, sent.append(args[1]))
    asyncio.run(client.add_request_async(hashed))
    assert sent[0].block_hashes is None


def test_sync_client_sends_hashes():
    config = make_config()
    client = object.__new__(SyncMPClient)
    client.is_dp = False
    client._prompt_block_hasher = PromptBlockHasher(config, max_bytes=1 << 20)
    sent: list = []
    client._send_input = lambda request_type, request: sent.append(request)
    token_ids = list(range(1, 41))
    request = make_request(token_ids)
    request.prompt_token_ids = token_ids
    client.add_request(request)
    assert sent[0].block_hashes == engine_hashes(config, token_ids)


def make_async_llm(config, max_num_queued_reqs=None):
    """An AsyncLLM on an AsyncMPClient that hashes, with the attributes that
    `add_request` reads. Returns it with the requests the client sent and the
    output processor registered."""
    client = object.__new__(AsyncMPClient)
    client.client_index = 0
    client.resources = SimpleNamespace(engine_dead=False)
    client.shutdown = lambda timeout=None: None
    client._ensure_output_queue_task = lambda: None
    client._prompt_block_hasher = PromptBlockHasher(config, max_bytes=1 << 20)
    sent: list = []

    async def send_input(request_type, request, engine=None):
        sent.append(request)

    client._send_input = send_input  # type: ignore[method-assign]
    registered: dict = {}
    llm = object.__new__(AsyncLLM)
    llm.engine_core = client
    llm.output_handler = None
    llm.log_requests = False
    llm.logger_manager = None
    llm.admission_stats = None
    llm.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        parallel_config=SimpleNamespace(enable_fault_tolerance=False),
    )
    llm.scheduler_config = SimpleNamespace(
        max_num_queued_reqs=max_num_queued_reqs, max_num_queued_tokens=None
    )
    llm.input_processor = SimpleNamespace(
        apply_watermarking=lambda *args: None,
        resolve_watermarking=lambda params: None,
        assign_request_id=InputProcessor.assign_request_id,
    )
    llm._run_output_handler = lambda: None  # type: ignore[method-assign]
    llm.output_processor = SimpleNamespace(
        add_request=lambda request, *args: registered.update(
            {request.request_id: request}
        ),
        has_request=lambda request_id: request_id in registered,
        get_num_unfinished_requests=lambda: len(registered),
    )
    return llm, sent, registered


@pytest.mark.parametrize(("n", "cancel"), [(1, False), (2, False), (2, True)])
def test_async_llm_hashes_before_registering(monkeypatch, hash_calls, n, cancel):
    """AsyncLLM has a long prompt hashed (in slices, letting other tasks run)
    before it registers the request, once for all n samples, and sends each
    sample as registered but with the packed prompt and its hashes. A cancel
    meanwhile (e.g. a client disconnect) leaves nothing behind."""
    monkeypatch.setattr(pbh, "_SLICE_TOKENS", 10)
    config = make_config()
    llm, sent, registered = make_async_llm(config)
    token_ids = list(range(1, 61))
    request = make_request(token_ids, sampling_params=SamplingParams(n=n))
    request.prompt_token_ids = token_ids

    async def run() -> None:
        task = asyncio.create_task(llm.add_request("r", request, request.params))
        await asyncio.sleep(0)
        # Mid-hash: 15 blocks in slices of 10 ids.
        assert 0 < len(hash_calls) < 15
        assert not task.done() and not registered and not sent
        if cancel:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    if cancel:
        assert not registered and not sent
        assert not llm.engine_core._prompt_block_hasher._prompts
        return
    assert len(hash_calls) == 15
    assert [r.request_id for r in sent] == list(registered)
    assert len(sent) == n
    differ = {"prompt_token_ids", "block_hashes", "client_index"}
    for to_engine, kept in zip(sent, registered.values()):
        assert to_engine.block_hashes == engine_hashes(config, token_ids)
        # The output processor keeps the prompt as a list.
        assert kept.prompt_token_ids == token_ids
        assert list(to_engine.prompt_token_ids) == token_ids
        assert to_engine.sampling_params is kept.sampling_params
        for field in EngineCoreRequest.__struct_fields__:
            if field not in differ:
                assert getattr(to_engine, field) == getattr(kept, field), field


def test_async_llm_rejects_before_hashing(hash_calls):
    """A request that admission control rejects is not hashed or cached."""
    llm, sent, registered = make_async_llm(make_config(), max_num_queued_reqs=0)
    request = make_request(list(range(1, 61)))
    request.prompt_token_ids = list(range(1, 61))
    with pytest.raises(QueueOverflowError):
        asyncio.run(llm.add_request("r", request, request.params))
    assert not hash_calls and not sent and not registered
    assert not llm.engine_core._prompt_block_hasher._prompts


@pytest.mark.parametrize("n", [1, 2])
def test_async_llm_rechecks_admission_after_hashing(monkeypatch, hash_calls, n):
    """Two requests admitted while there is room for one are both hashed
    (and cached); the one registered second is rejected."""
    monkeypatch.setattr(pbh, "_SLICE_TOKENS", 10)
    llm, sent, registered = make_async_llm(make_config(), max_num_queued_reqs=n)
    requests = []
    for i in range(2):
        token_ids = list(range(100 * i + 1, 100 * i + 61))
        request = make_request(token_ids, sampling_params=SamplingParams(n=n))
        request.request_id = f"r{i}"
        request.prompt_token_ids = token_ids
        requests.append(request)

    async def run() -> list:
        adds = (llm.add_request(r.request_id, r, r.params) for r in requests)
        return await asyncio.gather(*adds, return_exceptions=True)

    results = asyncio.run(run())
    assert sum(isinstance(r, QueueOverflowError) for r in results) == 1
    assert len(sent) == len(registered) == n
    assert len(hash_calls) == 2 * 15
    # The rejected prompt stays cached.
    assert len(llm.engine_core._prompt_block_hasher._prompts) == 2


@pytest.mark.parametrize("n", [1, 2])
def test_async_llm_without_hashing_checks_admission_once(monkeypatch, n):
    """With frontend hashing off, admission is checked once per request and
    the registered request is sent as is."""
    llm, sent, registered = make_async_llm(make_config(), max_num_queued_reqs=n)
    llm.engine_core._prompt_block_hasher = None
    checks: list = []
    check_admission = llm.check_admission

    def counting_check_admission(*args) -> None:
        checks.append(args)
        check_admission(*args)

    monkeypatch.setattr(llm, "check_admission", counting_check_admission)
    request = make_request(list(range(1, 61)), sampling_params=SamplingParams(n=n))
    asyncio.run(llm.add_request("r", request, request.params))
    assert len(checks) == 1
    assert len(sent) == n
    assert all(s is r for s, r in zip(sent, registered.values()))


@pytest.mark.asyncio
async def test_async_llm_outputs_match(monkeypatch):
    """A greedy multi-turn conversation gives the same tokens and prefix-cache
    hits with frontend hashing off and on; and none if the frontend hashes are
    replaced (so the engine uses them)."""
    monkeypatch.setattr(pbh, "_SLICE_TOKENS", 64)
    corrupt = [False]
    add_block_hashes = PromptBlockHasher.add_block_hashes_async

    async def maybe_corrupt(self, request, **kwargs):
        request = await add_block_hashes(self, request, **kwargs)
        if corrupt[0]:
            assert request.block_hashes is not None
            request.block_hashes = [os.urandom(32) for _ in request.block_hashes]
        return request

    monkeypatch.setattr(PromptBlockHasher, "add_block_hashes_async", maybe_corrupt)
    rng = random.Random(0)
    turns, control = (
        [[rng.randrange(100, 20_000) for _ in range(n)] for n in (300, 50, 70)]
        for _ in range(2)
    )
    params = SamplingParams(temperature=0, max_tokens=20, ignore_eos=True)

    async def converse(engine, user_turns: list, name: str) -> list:
        results, prompt = [], []
        for i, user_turn in enumerate(user_turns):
            prompt += user_turn
            tokens_prompt = TokensPrompt(prompt_token_ids=prompt)
            outputs = engine.generate(tokens_prompt, params, f"{name}{i}")
            output = [output async for output in outputs][-1]
            assert output.prompt_token_ids == prompt
            prompt += output.outputs[0].token_ids
            results.append((list(prompt), output.num_cached_tokens))
        return results

    results, corrupted = [], []
    for cache_gb in (0, 0.1):
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                "Qwen/Qwen3-0.6B",
                enforce_eager=True,
                max_model_len=2048,
                gpu_memory_utilization=0.4,
                frontend_prompt_hash_cache_gb=cache_gb,
            )
        )
        try:
            results.append(await converse(engine, turns, "r"))
            if cache_gb:
                corrupt[0] = True
                corrupted = await converse(engine, control, "c")
        finally:
            corrupt[0] = False
            engine.shutdown()
    assert results[1] == results[0]
    assert all(num_cached > 0 for _, num_cached in results[0][1:])
    assert [num_cached for _, num_cached in corrupted] == [0, 0, 0]
