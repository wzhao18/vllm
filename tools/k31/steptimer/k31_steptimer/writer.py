# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Buffered JSONL writer (the dev branch's `vllm/v1/metrics/iterlog.py` `_Writer`).

Every line is a JSON array whose first element is the record type. `H` lines name
the fields of each type, `A` lines anchor `time.perf_counter()` (CLOCK_MONOTONIC,
shared by all processes of a node) to wall time. The hot path only appends a tuple
to a deque; a daemon thread encodes and writes every 0.25 s and yields the GIL every
16 records. The file layout is the dev branch's, so its analysis tools read these
files unchanged.
"""

import atexit
import json
import os
import socket
import threading
import time
from collections import deque
from typing import Any


def host_name() -> str:
    return socket.gethostname().split(".")[0]


class Writer:
    """`<out_dir>/<kind>-<host>-<pid>.jsonl`; `put` is the only hot-path call."""

    def __init__(
        self,
        out_dir: str,
        kind: str,
        fields: dict[str, str],
        meta: dict[str, Any],
        interval_s: float = 0.25,
    ):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"{kind}-{host_name()}-{os.getpid()}.jsonl")
        self._q: deque = deque()
        self._f = open(self.path, "w", buffering=1 << 20)  # noqa: SIM115
        self._enc = json.JSONEncoder(separators=(",", ":")).encode
        self._f.write(self._enc(["H", {"kind": kind, "fields": fields, **meta}]))
        self._f.write("\n")
        self._anchor()
        self._f.flush()
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"k31-steptimer-{kind}", daemon=True
        )
        self._thread.start()
        atexit.register(self.close)

    def put(self, rec: tuple) -> None:
        self._q.append(rec)

    def _anchor(self) -> None:
        self._f.write(self._enc(["A", time.perf_counter(), time.time()]))
        self._f.write("\n")

    def _drain(self) -> None:
        q, enc, lines = self._q, self._enc, []
        while q:
            lines.append(enc(q.popleft()))
            if len(lines) == 16:
                self._f.write("\n".join(lines))
                self._f.write("\n")
                lines = []
                time.sleep(0)  # let the engine / worker loop take the GIL
        if lines:
            self._f.write("\n".join(lines))
            self._f.write("\n")

    def _run(self) -> None:
        last_anchor = time.perf_counter()
        while not self._stop.wait(self._interval):
            self._drain()
            if time.perf_counter() - last_anchor > 30.0:
                self._anchor()
                last_anchor = time.perf_counter()
            self._f.flush()

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join(timeout=5)
        self._drain()
        self._anchor()
        self._f.flush()
        self._f.close()
