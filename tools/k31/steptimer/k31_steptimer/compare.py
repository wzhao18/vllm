# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step agreement of two step logs of the SAME server (CPU only, read-only).

Validation of the out-of-tree timer on the frozen dev branch: run one D server with
both the in-tree iterlog (VLLM_ITERLOG_DIR=<a>, VLLM_ITERLOG_ALL_RANKS=1,
VLLM_ITERLOG_GPU=1) and this plugin (K31_STEPTIMER_DIR=<b>, K31_STEPTIMER_RANKS=all),
then

  python -m k31_steptimer.compare <a> <b> [--json OUT] [--tol-ms 0.01]

Worker files are paired by (host, rank, pid); their `W` records by h_begin (the
same process clock; nearest within 2 ms). Per pair: matched share, identical
(n_reqs, n_tokens, n_tokens_padded, cg_mode, has_prefill) share, and |delta| of the
GPU step period g + gap (p50 / p99 / max). Engine files: RA / RT / RF counts.
PASS when every pair has matched >= 0.99 of the plugin's steps, identical metadata
on >= 0.999 of them and period |delta| p99 <= tol.
"""

import argparse
import bisect
import glob
import json
import os
import sys

from .split import parse_name, q


def _records(path, kinds):
    anc = None
    out = {k: [] for k in kinds}
    with open(path) as f:
        for line in f:
            if line.startswith('["A"'):
                if anc is None:
                    r = json.loads(line)
                    anc = r[2] - r[1]
                continue
            for k in kinds:
                if line.startswith('["%s"' % k):
                    out[k].append(json.loads(line))
                    break
    return out


def _files(d):
    res = {}
    for p in glob.glob(os.path.join(d, "*.jsonl")):
        k = parse_name(p)
        if k is None:
            continue
        pid = os.path.basename(p)[:-6].rsplit("-", 1)[1]
        res[(k[0], k[1], k[2], pid)] = p
    return res


def compare_workers(pa, pb, tol_ms=0.01, match_s=0.002):
    wa = _records(pa, ("W",))["W"]
    wb = _records(pb, ("W",))["W"]
    ta = sorted((r[3], i) for i, r in enumerate(wa))
    keys = [t for t, _ in ta]
    matched, same, dper = 0, 0, []
    for r in wb:
        j = bisect.bisect_left(keys, r[3])
        best = None
        for jj in (j - 1, j):
            if 0 <= jj < len(keys):
                d = abs(keys[jj] - r[3])
                if d <= match_s and (best is None or d < best[0]):
                    best = (d, ta[jj][1])
        if best is None:
            continue
        a = wa[best[1]]
        matched += 1
        if tuple(a[9:14]) == tuple(r[9:14]):
            same += 1
        if a[15] >= 0 and r[15] >= 0 and a[19] >= 0 and r[19] >= 0:
            dper.append(abs((a[15] + a[19]) - (r[15] + r[19])))
    n = len(wb)
    res = dict(n_a=len(wa), n_b=n, matched=round(matched / n, 5) if n else None,
               same_meta=round(same / matched, 5) if matched else None,
               period_absdiff_p50=round(q(dper, .5), 4) if dper else None,
               period_absdiff_p99=round(q(dper, .99), 4) if dper else None,
               period_absdiff_max=round(max(dper), 4) if dper else None, n_period=len(dper))
    res["ok"] = bool(n and res["matched"] >= 0.99 and res["same_meta"] is not None
                     and res["same_meta"] >= 0.999 and dper and res["period_absdiff_p99"] <= tol_ms)
    return res


def compare_dirs(da, db, tol_ms=0.01):
    fa, fb = _files(da), _files(db)
    out = {"workers": {}, "engines": {}}
    for key, pb in sorted(fb.items()):
        if key[0] != "worker":
            continue
        pa = fa.get(key)
        name = f"{key[1]} r{key[2]} pid {key[3]}"
        out["workers"][name] = (compare_workers(pa, pb, tol_ms) if pa
                                else {"ok": False, "why": "no in-tree file for this rank/pid"})
    for key, pb in sorted(fb.items()):
        if key[0] != "engine":
            continue
        pa = fa.get(key)
        cb = {k: len(v) for k, v in _records(pb, ("RA", "RT", "RF", "S")).items()}
        ca = {k: len(v) for k, v in _records(pa, ("RA", "RT", "RF", "S")).items()} if pa else None
        out["engines"][f"{key[1]} pid {key[3]}"] = dict(in_tree=ca, plugin=cb,
                                                        ok=bool(ca and all(ca[k] == cb[k] for k in ("RA", "RF"))))
    w = out["workers"].values()
    out["ok"] = bool(w) and all(v["ok"] for v in w)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("in_tree", help="the dev branch's VLLM_ITERLOG_DIR")
    ap.add_argument("plugin", help="this plugin's K31_STEPTIMER_DIR")
    ap.add_argument("--tol-ms", type=float, default=0.01)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = compare_dirs(a.in_tree, a.plugin, a.tol_ms)
    for name, r in res["workers"].items():
        print(name, json.dumps(r))
    for name, r in res["engines"].items():
        print("engine", name, json.dumps(r))
    print("COMPARE", "PASS" if res["ok"] else "FAIL")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
