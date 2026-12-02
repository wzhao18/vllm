# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-core side: one `S` record per scheduled batch and the request lifecycle.

Port of the dev branch's `EngineIterLog` (`vllm/v1/metrics/iterlog.py`) without its
in-tree hooks: the engine class is wrapped from outside (`patch_engine_core`), and
the scheduler's `schedule` / `update_from_output` are wrapped on the engine's own
scheduler instance at its first request or step.

Kept (same fields and positions as the dev branch): `S`, `RA`, `RT`, `RF`, `RX`,
`RC`. Not provided (they needed hooks inside the scheduler or the busy loop, and no
step-time analysis reads them): `I` idle gaps, `X` DP prefill exchange, `RK` KV
connector loads, `KB` KV block accounting. `S.t_disp` is the end of `schedule()`
(the dev branch stamped it after the batch was dispatched to the executor).
"""

import functools
import time
from collections import deque
from typing import Any

from .writer import Writer

ENGINE_FIELDS = {
    "S": (
        "k t_sched0 t_sched1 t_disp n_running n_waiting n_reqs n_tokens "
        "n_decode n_decode_tokens n_prefill n_prefill_tokens n_preempted "
        "kv_usage prefills t_result t_update n_out_tokens n_finished"
    ),
    "RA": "idx req_id session_id t_add arrival_wall prompt_tokens max_tokens",
    "RT": "idx t k",
    "RF": "idx t k finish_reason n_out_tokens",
    "RX": "idx t",
    "RC": "idx t n_cached n_local_cached n_external_cached",
}

ENGINE_META = {
    "source": "k31_steptimer (out-of-tree; dev-branch iterlog format)",
    "t_disp": "end of schedule() (the dev branch: after the executor dispatch)",
    "not_provided": "I X RK KB",
}


class EngineStepLog:
    """Batches and request lifecycle of one engine core."""

    def __init__(self, out_dir: str, meta: dict[str, Any], writer_cls=Writer):
        self._w = writer_cls(out_dir, "engine", ENGINE_FIELDS, {**ENGINE_META, **meta})
        self._put = self._w.put
        self._k = 0
        self._pending: deque = deque()
        # request_id -> [idx, n_out_tokens]
        self._reqs: dict[str, list[int]] = {}
        self._next_idx = 0

    @staticmethod
    def meta_of(vllm_config) -> dict[str, Any]:
        if vllm_config is None:
            return {}
        spec = vllm_config.speculative_config
        pc = vllm_config.parallel_config
        return {
            "max_num_seqs": vllm_config.scheduler_config.max_num_seqs,
            "max_num_batched_tokens": vllm_config.scheduler_config.max_num_batched_tokens,
            "async_scheduling": vllm_config.scheduler_config.async_scheduling,
            "num_spec_tokens": spec.num_speculative_tokens if spec else 0,
            "tp": pc.tensor_parallel_size,
            "dcp": pc.decode_context_parallel_size,
            "dp": pc.data_parallel_size,
            "dp_rank": pc.data_parallel_rank,
        }

    def add_request(self, request) -> None:
        idx = self._next_idx
        self._next_idx = idx + 1
        self._reqs[request.request_id] = [idx, 0]
        self._put(
            (
                "RA",
                idx,
                request.request_id,
                getattr(request, "session_id", None),
                time.perf_counter(),
                request.arrival_time,
                request.num_prompt_tokens,
                request.max_tokens,
            )
        )

    def abort(self, request_ids) -> None:
        t = time.perf_counter()
        for rid in request_ids:
            r = self._reqs.pop(rid, None)
            if r is not None:
                self._put(("RX", r[0], t))

    def on_schedule(self, so, t0: float, t1: float, t2: float, scheduler) -> None:
        requests = scheduler.requests
        reqs = self._reqs
        n_dec = n_dec_tok = n_pf = n_pf_tok = 0
        prefills = None
        for rid, n in so.num_scheduled_tokens.items():
            r = requests.get(rid)
            if r is None:
                continue
            before = r.num_computed_tokens - n
            if before < r.num_prompt_tokens:
                n_pf += 1
                n_pf_tok += n
                ri = reqs.get(rid)
                if prefills is None:
                    prefills = []
                prefills.append((ri[0] if ri else -1, n, before, r.num_prompt_tokens))
            else:
                n_dec += 1
                n_dec_tok += n
        preempted = getattr(so, "preempted_req_ids", None)
        try:
            usage = scheduler.kv_cache_manager.usage
        except AttributeError:
            usage = -1.0
        self._pending.append(
            [
                so,
                self._k,
                t0,
                t1,
                t2,
                len(scheduler.running),
                len(scheduler.waiting),
                len(so.num_scheduled_tokens),
                so.total_num_scheduled_tokens,
                n_dec,
                n_dec_tok,
                n_pf,
                n_pf_tok,
                len(preempted) if preempted else 0,
                usage,
                prefills,
            ]
        )
        self._k += 1

    def on_update(self, so, t3: float, t4: float, outputs) -> None:
        pending = self._pending
        if not pending:
            return
        rec = pending.popleft()
        if rec[0] is not so:  # out of order (not expected): find it
            pending.appendleft(rec)
            for i, cand in enumerate(pending):
                if cand[0] is so:
                    rec = cand
                    # batches are updated in schedule order: the ones scheduled
                    # before this one never get an update (empty schedules)
                    for _ in range(i + 1):
                        pending.popleft()
                    break
            else:
                return
        k = rec[1]
        n_out = n_fin = 0
        reqs, put = self._reqs, self._put
        for eco in (outputs or {}).values():
            for o in eco.outputs:
                nt = len(o.new_token_ids)
                n_out += nt
                r = reqs.get(o.request_id)
                if r is None:
                    continue
                ps = getattr(o, "prefill_stats", None)
                if ps is not None:
                    put(
                        (
                            "RC",
                            r[0],
                            t4,
                            ps.num_cached_tokens,
                            ps.num_local_cached_tokens,
                            ps.num_external_cached_tokens,
                        )
                    )
                if nt and r[1] == 0:
                    put(("RT", r[0], t4, k))
                r[1] += nt
                if o.finish_reason is not None:
                    put(("RF", r[0], t4, k, int(o.finish_reason), r[1]))
                    del reqs[o.request_id]
                    n_fin += 1
        rec[0] = "S"
        rec.extend((t3, t4, n_out, n_fin))
        put(tuple(rec))


_ATTR = "_k31_steptimer"


def _log_of(engine, out_dir: str, writer_cls=Writer) -> EngineStepLog:
    """The engine's log; wraps its scheduler instance on first use."""
    log = engine.__dict__.get(_ATTR)
    if log is not None:
        return log
    log = EngineStepLog(
        out_dir,
        EngineStepLog.meta_of(getattr(engine, "vllm_config", None)),
        writer_cls,
    )
    engine.__dict__[_ATTR] = log
    sched = engine.scheduler
    schedule = sched.schedule
    update = sched.update_from_output

    @functools.wraps(schedule)
    def timed_schedule(*args, **kwargs):
        t0 = time.perf_counter()
        so = schedule(*args, **kwargs)
        t1 = time.perf_counter()
        log.on_schedule(so, t0, t1, t1, sched)
        return so

    @functools.wraps(update)
    def timed_update(scheduler_output, *args, **kwargs):
        t3 = time.perf_counter()
        out = update(scheduler_output, *args, **kwargs)
        log.on_update(scheduler_output, t3, time.perf_counter(), out)
        return out

    sched.schedule = timed_schedule
    sched.update_from_output = timed_update
    return log


def patch_engine_core(cls, out_dir: str, writer_cls=Writer) -> bool:
    """Wrap `cls` (vLLM's `EngineCore`): request lifecycle and per-batch records.

    Must run before the engine binds `step_fn` (vLLM loads general plugins at the
    top of `EngineCore.__init__`, so a plugin's `register()` is early enough).
    Returns False when `cls` was already wrapped."""
    if cls.__dict__.get("_k31_steptimer_patched"):
        return False
    add_request = cls.add_request
    abort_requests = cls.abort_requests

    @functools.wraps(add_request)
    def k31_add_request(self, request, *args, **kwargs):
        _log_of(self, out_dir, writer_cls).add_request(request)
        return add_request(self, request, *args, **kwargs)

    @functools.wraps(abort_requests)
    def k31_abort_requests(self, request_ids, *args, **kwargs):
        _log_of(self, out_dir, writer_cls).abort(request_ids)
        return abort_requests(self, request_ids, *args, **kwargs)

    cls.add_request = k31_add_request
    cls.abort_requests = k31_abort_requests
    for name in ("step", "step_with_batch_queue"):
        fn = cls.__dict__.get(name)
        if fn is None:
            continue

        def make(fn):
            @functools.wraps(fn)
            def k31_step(self, *args, **kwargs):
                if self.__dict__.get(_ATTR) is None:
                    _log_of(self, out_dir, writer_cls)
                return fn(self, *args, **kwargs)

            return k31_step

        setattr(cls, name, make(fn))
    cls._k31_steptimer_patched = True
    return True
