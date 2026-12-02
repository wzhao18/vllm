# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker side: per-rank host times and the GPU step period of every executed batch.

Port of the dev branch's `WorkerIterLog` at GPU level 1 (two CUDA events per step),
attached from outside the model runner (`patch_model_runner`, the V2 runner in
`vllm/v1/worker/gpu/model_runner.py`):

* begin: right after `dispatch_cg_and_sync_dp` returns inside `execute_model` (the
  batch descriptor is known; the dev branch's `begin` sat at the same point),
  event 0 is recorded on the current stream;
* end: when `sample_tokens` returns (sampling, rejection and the drafter are done),
  the last event is recorded.

`g` (field `g_fwd`) is the GPU time from begin to end and `gap` (`g_gap_prev`) the
GPU idle time from the previous step's end to this begin, so `g + gap` is the GPU
step period. `cg_mode` is the dispatched CUDA-graph mode value (2 = FULL) and
`has_prefill` comes from the runner's batch request state, so a step is uniform when
every rank runs a FULL graph without prefill rows. Dummy batches (DP ranks with no
work) are not logged, as on the dev branch. One difference: when dynamic EPLB
rearranges after `sample_tokens` (`step_eplb_after`), that time is in this step's
`g` here and in the next step's `gap` on the dev branch; `g + gap` is unchanged.

Record `W`: seq h_entry h_begin h_fwd0 h_fwd1 h_samp0 h_draft0 h_end n_reqs n_tokens
n_tokens_padded cg_mode has_prefill g_prep g_fwd g_mid g_samp g_draft g_gap_prev,
exactly the dev branch's layout: h_fwd0 / h_fwd1 / h_draft0 are 0.0, h_samp0 is the
`sample_tokens` entry, and at level 1 the GPU tuple is (-1, g, -1, -1, -1, gap).
"""

import functools
import os
import time
from collections import deque

from .writer import Writer

WORKER_FIELDS = {
    "W": (
        "seq h_entry h_begin h_fwd0 h_fwd1 h_samp0 h_draft0 h_end n_reqs n_tokens "
        "n_tokens_padded cg_mode has_prefill g_prep g_fwd g_mid g_samp g_draft "
        "g_gap_prev"
    ),
}


def _ranks() -> tuple[int, int]:
    """(global rank, local rank) of this worker; (0, 0) without torch.distributed."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            return 0, 0
    except ImportError:
        return 0, 0
    try:
        from vllm.distributed.parallel_state import get_world_group

        local = get_world_group().local_rank
    except Exception:
        local = int(os.environ.get("LOCAL_RANK", rank))
    return rank, local


def rank_selected(spec: str, rank: int, local_rank: int) -> bool:
    """`spec`: "node0" (the lowest local rank of every node: what the step split
    reads), "all", or a comma list of global ranks."""
    spec = (spec or "node0").strip()
    if spec == "all":
        return True
    if spec == "node0":
        return local_rank == 0
    return str(rank) in {s.strip() for s in spec.split(",") if s.strip()}


class WorkerStepTimer:
    RING = 64

    def __init__(self, out_dir: str, level: int, rank: int, local_rank: int,
                 event_factory=None, writer_cls=Writer):
        if event_factory is None:
            import torch

            def event_factory():
                return torch.cuda.Event(enable_timing=True)

        self._level = 1 if level >= 1 else 0
        self._w = writer_cls(
            out_dir,
            f"worker-r{rank}",
            WORKER_FIELDS,
            {"gpu_level": self._level, "rank": rank, "local_rank": local_rank,
             "source": "k31_steptimer (out-of-tree; dev-branch iterlog format)"},
        )
        self._put = self._w.put
        self._ring = [[event_factory(), event_factory()] for _ in range(self.RING)] \
            if self._level else []
        self._pos = 0
        self._seq = 0
        self._cur: list | None = None
        self._inflight: deque = deque()
        self._last_end = None
        # per-step context set by the execute_model wrapper
        self.armed = False
        self.h_entry = 0.0
        self.n_reqs = 0
        self.n_tokens = 0
        self.has_prefill = 0

    def arm(self, scheduler_output) -> None:
        self.armed = True
        self.h_entry = time.perf_counter()
        self.n_reqs = len(scheduler_output.num_scheduled_tokens)
        self.n_tokens = scheduler_output.total_num_scheduled_tokens
        self.has_prefill = 0

    def begin(self, batch_desc) -> None:
        """After the CUDA-graph dispatch of an armed (non-dummy) step."""
        self.armed = False
        if batch_desc.num_tokens == 0:  # every DP rank idle: no forward follows
            return
        if self._cur is not None:  # previous step never reached sample_tokens
            self.end()
        if self._inflight:
            self._resolve()
        ev = None
        if self._level and len(self._inflight) < self.RING - 2:
            ev = self._ring[self._pos]
            self._pos = (self._pos + 1) % self.RING
            ev[0].record()
        cg = getattr(batch_desc.cg_mode, "value", -1)
        h = [self.h_entry, time.perf_counter(), 0.0, 0.0, 0.0, 0.0, 0.0]
        meta = (self.n_reqs, self.n_tokens, batch_desc.num_tokens,
                cg if isinstance(cg, int) else -1, self.has_prefill)
        self._cur = [self._seq, ev, h, meta]
        self._seq += 1

    def sample_entry(self) -> None:
        if self._cur is not None:
            self._cur[2][4] = time.perf_counter()

    def end(self) -> None:
        cur = self._cur
        if cur is None:
            return
        self._cur = None
        ev = cur[1]
        if ev is not None:
            ev[-1].record()
        cur[2][6] = time.perf_counter()
        if ev is None:
            self._emit(cur, (-1.0,) * 6)
        else:
            self._inflight.append(cur)

    def flush(self, wait: bool = False) -> None:
        """Resolve finished steps (all of them, synchronizing, when `wait`)."""
        if wait:
            for cur in self._inflight:
                cur[1][-1].synchronize()
        self._resolve()

    def _emit(self, cur: list, gpu: tuple) -> None:
        self._put(("W", cur[0], *cur[2], *cur[3], *gpu))

    def _resolve(self) -> None:
        inflight = self._inflight
        while inflight:
            cur = inflight[0]
            ev = cur[1]
            if not ev[-1].query():
                return
            inflight.popleft()
            last = self._last_end
            gap = last.elapsed_time(ev[0]) if last is not None else -1.0
            self._last_end = ev[-1]
            self._emit(cur, (-1.0, ev[0].elapsed_time(ev[1]), -1.0, -1.0, -1.0, gap))


class _Slot:
    """The process's timer, created on the first armed step (distributed is up)."""

    def __init__(self, out_dir: str, ranks: str, level: int, writer_cls=Writer,
                 event_factory=None, rank_fn=_ranks):
        self.out_dir, self.ranks, self.level = out_dir, ranks, level
        self.writer_cls, self.event_factory, self.rank_fn = writer_cls, event_factory, rank_fn
        self.timer: WorkerStepTimer | None = None
        self.decided = False

    def get(self) -> WorkerStepTimer | None:
        if not self.decided:
            self.decided = True
            rank, local = self.rank_fn()
            if rank_selected(self.ranks, rank, local):
                self.timer = WorkerStepTimer(self.out_dir, self.level, rank, local,
                                             self.event_factory, self.writer_cls)
        return self.timer


def patch_model_runner(mod, out_dir: str, ranks: str = "node0", level: int = 1,
                       writer_cls=Writer, event_factory=None, rank_fn=_ranks):
    """Wrap the V2 runner module `mod` (`vllm.v1.worker.gpu.model_runner`).

    Returns the process slot, or None when `mod` was already wrapped or lacks a
    hook point (then nothing is changed)."""
    cls = getattr(mod, "GPUModelRunner", None)
    dispatch = getattr(mod, "dispatch_cg_and_sync_dp", None)
    if cls is None or dispatch is None or cls.__dict__.get("_k31_steptimer_patched"):
        return None
    for name in ("execute_model", "sample_tokens", "gather_batch_req_state"):
        if not callable(getattr(cls, name, None)):
            return None
    slot = _Slot(out_dir, ranks, level, writer_cls, event_factory, rank_fn)
    execute_model = cls.execute_model
    sample_tokens = cls.sample_tokens
    gather = cls.gather_batch_req_state

    @functools.wraps(dispatch)
    def k31_dispatch(*args, **kwargs):
        out = dispatch(*args, **kwargs)
        t = slot.timer
        if t is not None and t.armed:
            t.begin(out[0])
        return out

    @functools.wraps(gather)
    def k31_gather(self, *args, **kwargs):
        out = gather(self, *args, **kwargs)
        t = slot.timer
        if t is not None and t.armed:
            state = out[0] if isinstance(out, tuple) else out
            t.has_prefill = int(bool(getattr(state, "has_prefill", False)))
        return out

    @functools.wraps(execute_model)
    def k31_execute_model(self, scheduler_output, *args, **kwargs):
        dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        t = None if dummy else slot.get()
        if t is not None:
            t.arm(scheduler_output)
        try:
            return execute_model(self, scheduler_output, *args, **kwargs)
        finally:
            if t is not None:
                t.armed = False

    @functools.wraps(sample_tokens)
    def k31_sample_tokens(self, *args, **kwargs):
        t = slot.timer
        if t is not None:
            t.sample_entry()
        out = sample_tokens(self, *args, **kwargs)
        if t is not None:
            t.end()
        return out

    mod.dispatch_cg_and_sync_dp = k31_dispatch
    cls.gather_batch_req_state = k31_gather
    cls.execute_model = k31_execute_model
    cls.sample_tokens = k31_sample_tokens
    cls._k31_steptimer_patched = True
    return slot
