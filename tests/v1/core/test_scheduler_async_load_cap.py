# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""--max-async-kv-loads-per-step on requests in the ordinary waiting queue.

A connector whose `may_load_async` is False (e.g. a host KV store) leaves its
loading requests in `self.waiting`. A request there held back only by the
per-step load-start cap is skipped for the step: requests behind it that need
no load still run, and it starts its load on a later step.
"""

import time

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

pytestmark = pytest.mark.cpu_test

MNBT = 1024
STORE_PROMPT = 1100
STORE_HIT = 1024
COLD_PROMPT = 1500


def _req(rid: str, num_tokens: int, waited_s: float) -> Request:
    (r,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=[rid]
    )
    r.arrival_time = time.time() - waited_s
    return r


def _capped_store_scheduler(cap: int = 2) -> tuple[Scheduler, dict[str, int]]:
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT,
        max_model_len=2048,
        block_size=16,
        prefill_admission="hrrn",
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    cfg = scheduler.scheduler_config
    cfg.max_async_kv_loads_per_step = cap
    # Time cap / DP deferral and the in-flight load limit stay off.
    assert cfg.max_num_inflight_kv_loads is None
    assert cfg.dp_prefill_balance == "off"
    hits = {f"store{i}": STORE_HIT for i in range(3)}
    connector = scheduler.connector
    # A host-store load: async, but not one the connector routes to the
    # async-load queue.
    connector.may_load_async = lambda r: False
    connector.peek_external_hit = lambda r: hits.get(r.request_id)
    connector.get_num_new_matched_tokens = lambda r, n: (
        (hits[r.request_id] - n, True) if r.request_id in hits else (0, False)
    )
    return scheduler, hits


def _add_requests(scheduler: Scheduler) -> dict[str, Request]:
    reqs = {}
    # Same wait class; HRRN ranks the store hits (small uncached work) first,
    # in arrival order, then the no-load request.
    for i in range(3):
        reqs[f"store{i}"] = _req(f"store{i}", STORE_PROMPT, waited_s=1.03 - 0.01 * i)
    reqs["cold"] = _req("cold", COLD_PROMPT, waited_s=1.0)
    for r in reqs.values():
        scheduler.add_request(r)
    return reqs


def test_waiting_order_puts_the_store_hits_first():
    scheduler, _ = _capped_store_scheduler()
    _add_requests(scheduler)
    scheduler._order_waiting_for_admission()
    assert [r.request_id for r in scheduler.waiting] == [
        "store0",
        "store1",
        "store2",
        "cold",
    ]
    # Store loads wait in the ordinary queue, not the async-load queue.
    assert len(scheduler.async_kv_waiting) == 0


def test_capped_store_load_does_not_block_a_no_load_request_behind_it():
    scheduler, _ = _capped_store_scheduler(cap=2)
    reqs = _add_requests(scheduler)
    out = scheduler.schedule()
    # Two loads start (the cap), the third waits for a later step...
    assert reqs["store0"].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert reqs["store1"].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert reqs["store2"].status == RequestStatus.WAITING
    # ...and the no-load request behind it runs in the same step.
    assert out.num_scheduled_tokens == {"cold": MNBT}
    assert reqs["cold"].status == RequestStatus.RUNNING


def test_capped_store_load_starts_on_the_next_step():
    scheduler, _ = _capped_store_scheduler(cap=2)
    reqs = _add_requests(scheduler)
    out = scheduler.schedule()
    assert reqs["store2"].status == RequestStatus.WAITING
    ids = list(out.num_scheduled_tokens)
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[] for _ in ids]),
    )
    out2 = scheduler.schedule()
    assert reqs["store2"].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert "store2" not in out2.num_scheduled_tokens
    # The no-load request keeps its prefill going.
    assert out2.num_scheduled_tokens.get("cold") == COLD_PROMPT - MNBT
