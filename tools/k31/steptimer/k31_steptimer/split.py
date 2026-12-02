# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Served decode step split per lockstep Bmax bin (CPU only, read-only).

The campaign's `tools/kstepfz/bmax_split.py` (md5 8c6d80b1bd84cd430d5301837619b212,
the source of `data/kstepfz/split_c1.txt` and `split_c768.txt`), restructured into
functions with the same arithmetic, reading either the dev branch's in-tree iterlog
or this plugin's files (same format):

  python -m k31_steptimer.split --run RUN_DIR [--dir LOGDIR] [--hosts h1,h2,...]
         [--export profile_export.jsonl] [--settle 360] [--json OUT]

`--run` alone reproduces bmax_split: LOGDIR = RUN/logs/iterlog, the decode hosts are
the hosts of RUN/logs/*_decode_w*.out and the measured window comes from the client
export under RUN/logs/agentic. `--dir` points at another directory (the plugin's
K31_STEPTIMER_DIR); `--hosts` names the hosts (an aggregated engine has no decode
role files); with neither, every host with worker files is used.

Per DP rank (one per host), the lowest-rank worker's `W` records give per executed
step the GPU time g (begin to end of the step) and the GPU gap before it. Steps are
aligned across hosts (nearest h_begin within 15 ms). Per aligned step:
period = g + gap on the reference (first) host's timeline, gapmax = largest gap over
the hosts (the late host), non-uniform = any host not on a FULL graph (cg 2) or
carrying prefill rows. Per Bmax bin: n, non-uniform share, period mean / p50 / p90 /
p99 and the decomposition of mean - p50 into nonuni + gap + ctx + tail (see the
row keys); last, the Bmax distribution over the window (`KSTEPFZ_DIST`).
"""

import argparse
import bisect
import collections
import glob
import json
import os
import statistics
import sys

BINS = [(1, 1), (2, 3), (4, 7), (8, 10), (11, 11), (12, 14), (15, 18), (19, 22),
        (23, 30), (31, 38), (39, 44), (45, 48), (49, 51), (52, 56), (57, 64),
        (65, 72), (73, 90)]


def q(a, p):
    return sorted(a)[min(len(a) - 1, int(p * len(a)))] if a else float("nan")


def mean(a):
    return sum(a) / len(a) if a else float("nan")


def ols(xs, ys):
    mx = mean(xs)
    my = mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


# ---------------------------------------------------------------- file names
def parse_name(path):
    """('worker', host, rank) / ('engine', host, None) / None for other files.

    `worker-r<rank>-<host>-<pid>.jsonl`, `engine-<host>-<pid>.jsonl`."""
    base = os.path.basename(path)
    if not base.endswith(".jsonl"):
        return None
    parts = base[:-6].split("-")
    if parts[0] == "worker" and len(parts) >= 4 and parts[1][:1] == "r" \
            and parts[1][1:].isdigit() and parts[-1].isdigit():
        return "worker", "-".join(parts[2:-1]), int(parts[1][1:])
    if parts[0] == "engine" and len(parts) >= 3 and parts[-1].isdigit():
        return "engine", "-".join(parts[1:-1]), None
    return None


def decode_hosts_of_run(run):
    return sorted({os.path.basename(p).split("_")[0]
                   for p in glob.glob(os.path.join(run, "logs", "*_decode_w*.out"))})


def window_of_export(path):
    w0 = w1 = None
    if not path or not os.path.exists(path):
        return None, None
    with open(path) as f:
        for line in f:
            if '"profiling"' not in line:
                continue
            r = json.loads(line)
            m = r["metadata"]
            if m.get("benchmark_phase") != "profiling":
                continue
            s = m["request_start_ns"] / 1e9
            e = m["request_end_ns"] / 1e9
            w0 = s if w0 is None else min(w0, s)
            w1 = e if w1 is None else max(w1, e)
    return w0, w1


# ---------------------------------------------------------------- readers
def read_engine_ctx(path):
    """(times, cumulative context) of one engine: prompt at the first token plus half
    the decoded tokens, from first token to finish (bmax_split's approximation)."""
    anc = None
    ra, rt, rf = {}, {}, {}
    with open(path) as f:
        for line in f:
            c = line[:6]
            if not (c.startswith('["RA"') or c.startswith('["RT"') or c.startswith('["RF"')
                    or c.startswith('["A"')):
                continue
            r = json.loads(line)
            if r[0] == "A":
                if anc is None:
                    anc = r[2] - r[1]
            elif r[0] == "RA":
                ra[r[1]] = r[6]
            elif r[0] == "RT":
                rt[r[1]] = r[2]
            elif r[0] == "RF":
                rf[r[1]] = (r[2], r[5] or 0)
    ev = []
    for i, t in rt.items():
        if i in rf and i in ra:
            tf, n = rf[i]
            if tf <= t:
                continue
            ev.append((t + anc, ra[i] + n / 2.0))
            ev.append((tf + anc, -(ra[i] + n / 2.0)))
    ev.sort()
    ts = [e[0] for e in ev]
    cum = []
    s_ = 0.0
    for e in ev:
        s_ += e[1]
        cum.append(s_)
    return ts, cum


def read_worker(path):
    """(gpu_level, rows) of one worker file; rows sorted by wall time of h_begin."""
    anc = None
    level = 1
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('["H"'):
                level = json.loads(line)[1].get("gpu_level", 1)
                continue
            if not (line.startswith('["W"') or line.startswith('["A"')):
                continue
            r = json.loads(line)
            if r[0] == "A":
                if anc is None:
                    anc = r[2] - r[1]
                continue
            rows.append(dict(t=r[3] + anc, B=r[9], tok=r[10], cg=r[12], hp=r[13], prep=r[14],
                             g=r[15], mid=r[16], samp=r[17], draft=r[18], gap=r[19],
                             hdur=(r[8] - r[2]) * 1e3))
    rows.sort(key=lambda x: x["t"])
    return level, rows


def load(logdir, hosts=None):
    """{host: ctx}, {host: (rank, rows)}, gpu level. Lowest-rank worker per host."""
    ctx, workers = {}, {}
    for p in glob.glob(os.path.join(logdir, "*.jsonl")):
        k = parse_name(p)
        if k is None or (hosts and k[1] not in hosts):
            continue
        if k[0] == "engine":
            ctx[k[1]] = read_engine_ctx(p)
        elif k[1] not in workers or k[2] < workers[k[1]][0]:
            workers[k[1]] = (k[2], p)
    level = 1
    ser = {}
    for h, (rk, p) in workers.items():
        level, rows = read_worker(p)
        ser[h] = (rk, rows)
    return ctx, ser, level


def ctx_at(ctx, h, t):
    ts, cum = ctx.get(h, ([], []))
    j = bisect.bisect_right(ts, t) - 1
    return cum[j] if j >= 0 else 0.0


# ---------------------------------------------------------------- alignment
def align(ctx, ser, level, t0=-1e18, t1=1e18, tol_s=0.015, idle_gap_ms=50.0):
    """Aligned lockstep steps inside [t0, t1]."""
    hosts = sorted(ser)
    ref, others = hosts[0], hosts[1:]
    bt = {h: [w["t"] for w in ser[h][1]] for h in others}
    steps = []
    prev_nonuni = False
    for w in ser[ref][1]:
        grp = [w]
        for h in others:
            j = bisect.bisect_left(bt[h], w["t"])
            best = None
            for jj in (j - 1, j):
                if 0 <= jj < len(bt[h]):
                    d = abs(bt[h][jj] - w["t"])
                    if d < tol_s and (best is None or d < best[0]):
                        best = (d, jj)
            if best is None:
                break
            grp.append(ser[h][1][best[1]])
        if len(grp) != len(hosts):
            prev_nonuni = True
            continue
        if any(x["g"] is None or x["g"] < 0 for x in grp):
            continue
        nonuni = any(x["hp"] or x["cg"] != 2 for x in grp)
        gaps = [x["gap"] if (x["gap"] is not None and 0 <= x["gap"]) else 0.0 for x in grp]
        if gaps[0] > idle_gap_ms:  # engine idle / no work: not a step-to-step period
            prev_nonuni = nonuni
            continue
        if t0 <= w["t"] <= t1:
            cx = [ctx_at(ctx, h, w["t"]) for h in hosts]
            il = max(range(len(grp)), key=lambda i: gaps[i])
            s = dict(t=w["t"], Bmax=max(x["B"] for x in grp), glate=grp[il]["g"],
                     cgs=tuple(x["cg"] for x in grp), hps=tuple(int(bool(x["hp"])) for x in grp),
                     toks=tuple(x["tok"] - 8 * x["B"] for x in grp), Bsum=sum(x["B"] for x in grp),
                     nonuni=nonuni, after_nonuni=prev_nonuni, g=grp[0]["g"], gap=gaps[0],
                     gapmax=max(gaps), gsp=max(x["g"] for x in grp) - min(x["g"] for x in grp),
                     ctxmax=max(cx), ctxmean=mean(cx), hdur=grp[0]["hdur"])
            if level >= 2:
                for k in ("prep", "mid", "samp", "draft"):
                    s[k] = grp[0][k]
                    s[k + "_max"] = max(x[k] for x in grp)
                s["fwd_max"] = max(x["g"] for x in grp)
            s["period"] = s["g"] + s["gap"]
            steps.append(s)
        prev_nonuni = nonuni
    return steps


# ---------------------------------------------------------------- per-bin rows
def bin_row(S, lo, hi, n_hosts, level=1):
    U = [s for s in S if not s["nonuni"]]
    N = [s for s in S if s["nonuni"]]
    per = [s["period"] for s in S]
    pm, p50 = mean(per), q(per, .5)
    shn = len(N) / len(S)
    mu = mean([s["period"] for s in U])
    mn = mean([s["period"] for s in N]) if N else mu
    e_non = shn * (mn - mu)
    gu = [s["g"] for s in U]
    e_gap = (1 - shn) * mean([s["gap"] for s in U])
    a, b = ols([s["ctxmax"] / 1e6 for s in U], gu)
    cmed = q([s["ctxmax"] / 1e6 for s in U], .5)
    fit = [a + b * s["ctxmax"] / 1e6 for s in U]
    e_ctx = (1 - shn) * (mean(fit) - (a + b * cmed))
    e_tail = pm - p50 - e_non - e_gap - e_ctx
    res = [g - f for g, f in zip(gu, fit)]
    rp50 = q(res, .5)
    exc = [r - rp50 for r in res]
    tot = sum(x for x in exc if x > 0) or 1e-9
    p95 = q(res, .95)
    top5 = sum(r - rp50 for r in res if r >= p95) / tot
    aft = [s for s in U if s["after_nonuni"]]
    aft_sh = sum(max(0, (s["g"] - (a + b * s["ctxmax"] / 1e6)) - rp50) for s in aft) / tot
    row = dict(B=[lo, hi], n=len(S), nonuni_share=round(shn, 4), period_mean=round(pm, 3),
               period_p50=round(p50, 3), period_p90=round(q(per, .9), 3),
               period_p99=round(q(per, .99), 3), excess=round(pm - p50, 3),
               e_nonuni=round(e_non, 3), e_gap=round(e_gap, 3), e_ctx=round(e_ctx, 3),
               e_tail=round(e_tail, 3), nonuni_minus_uni=round(mn - mu, 3),
               g_u_mean=round(mean(gu), 3), g_u_p50=round(q(gu, .5), 3), ctx_slope=round(b, 4),
               ctxmax_p50_M=round(cmed, 3),
               ctxmax_p10_p90_M=[round(q([s["ctxmax"] / 1e6 for s in U], x), 3) for x in (.1, .9)],
               tail_after_nonuni_share=round(aft_sh, 3), after_nonuni_steps=len(aft),
               tail_top5_share=round(top5, 3), res_p90=round(q(res, .9) - rp50, 3),
               res_p99=round(q(res, .99) - rp50, 3),
               gapmax_mean=round(mean([s["gapmax"] for s in U]), 4),
               gap_mean=round(mean([s["gap"] for s in U]), 4),
               g_spread_p50=round(q([s["gsp"] for s in U], .5), 3),
               meanBsum=round(mean([s["Bsum"] for s in S]) / n_hosts, 2),
               host_step_ms_p50=round(q([s["hdur"] for s in U], .5), 3),
               gapmax_all_mean=round(mean([s["gapmax"] for s in S]), 3),
               glate_mean=round(mean([s["glate"] for s in S]), 3),
               glate_p50=round(q([s["glate"] for s in S], .5), 3),
               glate_p90=round(q([s["glate"] for s in S], .9), 3))
    if level >= 2:
        for k in ("prep", "mid", "samp", "draft"):
            row[k + "_p50"] = round(q([s[k] for s in U], .5), 3)
            row[k + "_mean"] = round(mean([s[k] for s in U]), 3)
    return row


def rows(steps, n_hosts, level=1, bins=BINS, min_n=100):
    out = []
    for lo, hi in bins:
        S = [s for s in steps if lo <= s["Bmax"] <= hi]
        if len(S) >= min_n:
            out.append(bin_row(S, lo, hi, n_hosts, level))
    return out


def time_bins(steps, w0):
    TB = {}
    for lo, hi in ((12, 14), (49, 51)):
        U = [s for s in steps if lo <= s["Bmax"] <= hi and not s["nonuni"]]
        if len(U) < 200:
            continue
        a, b = ols([s["ctxmax"] / 1e6 for s in U], [s["g"] for s in U])
        tb = collections.defaultdict(list)
        for s in U:
            tb[int((s["t"] - (w0 or 0)) // 300)].append(s["g"] - a - b * s["ctxmax"] / 1e6)
        TB["B%d-%d" % (lo, hi)] = {k: [len(v), round(statistics.median(v), 3), round(mean(v), 3)]
                                   for k, v in sorted(tb.items())}
    return TB


def dist(steps, hosts, level=1):
    """Bmax distribution over the window (step- and time-weighted) and the step period."""
    bm = sorted(s["Bmax"] for s in steps)
    tw = sorted((s["Bmax"], s["period"]) for s in steps)

    def twq(p):
        tot = sum(x[1] for x in tw)
        c = 0.0
        for b, w in tw:
            c += w
            if c >= p * tot:
                return b
        return tw[-1][0] if tw else None

    d = dict(n=len(bm), Bmax_p10=q(bm, .1), Bmax_p50=q(bm, .5), Bmax_p90=q(bm, .9),
             Bmax_mean=round(mean(bm), 2), Bmax_tw_p50=twq(.5), Bmax_tw_p90=twq(.9),
             Bmean_rank=round(mean([s["Bsum"] for s in steps]) / max(1, len(hosts)), 2),
             period_p50_all=round(q([s["period"] for s in steps], .5), 3),
             period_mean_all=round(mean([s["period"] for s in steps]), 3),
             g_p50_all=round(q([s["g"] for s in steps], .5), 3), hosts=hosts)
    d["Bmax_mode"] = collections.Counter(bm).most_common(1)[0][0] if bm else None
    M = [s for s in steps if s["Bmax"] == d["Bmax_p50"] and not s["nonuni"]]
    if M:
        d["at_p50"] = dict(n=len(M), period_p50=round(q([s["period"] for s in M], .5), 3),
                           g_p50=round(q([s["g"] for s in M], .5), 3),
                           gapmax_mean=round(mean([s["gapmax"] for s in M]), 4))
        if level >= 2:
            for k in ("prep", "mid", "samp", "draft"):
                d["at_p50"][k + "_p50"] = round(q([s[k] for s in M], .5), 3)
    d["nonuni_share_all"] = round(mean([1.0 if s["nonuni"] else 0.0 for s in steps]), 4)
    d["gapmax_mean_all"] = round(mean([s["gapmax"] for s in steps]), 4)
    return d


def split(logdir, hosts=None, window=(None, None), settle=360.0):
    ctx, ser, level = load(logdir, hosts)
    if not ser:
        raise SystemExit(f"split: no worker files in {logdir} for hosts {hosts}")
    w0, w1 = window
    t0 = (w0 + settle) if w0 else -1e18
    t1 = w1 if w1 else 1e18
    steps = align(ctx, ser, level, t0, t1)
    hs = sorted(ser)
    return dict(level=level, settle=settle, window=[w0, w1], workers={h: ser[h][0] for h in hs},
                steps_per_host={h: len(ser[h][1]) for h in hs}, aligned=len(steps),
                rows=rows(steps, len(hs), level), time_bins=time_bins(steps, w0),
                dist=dist(steps, hs, level))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", help="srt run dir (bmax_split's RUN_DIR)")
    ap.add_argument("--dir", help="iterlog / steptimer directory (default RUN/logs/iterlog)")
    ap.add_argument("--hosts", help="comma list of hosts (default: RUN's decode hosts, else all)")
    ap.add_argument("--export", help="client profile_export.jsonl (default: under RUN/logs/agentic)")
    ap.add_argument("--settle", type=float, default=360.0)
    ap.add_argument("--json", help="write the result here")
    a = ap.parse_args(argv)
    if not a.run and not a.dir:
        ap.error("--run or --dir")
    logdir = a.dir or os.path.join(a.run, "logs", "iterlog")
    hosts = [h for h in (a.hosts or "").split(",") if h] or (decode_hosts_of_run(a.run) if a.run else [])
    export = a.export
    if not export and a.run:
        pe = glob.glob(os.path.join(a.run, "logs", "agentic", "conc_*", "aiperf_artifacts",
                                    "profile_export.jsonl"))
        export = pe[0] if pe else None
    res = split(logdir, hosts or None, window_of_export(export), a.settle)
    res["run"] = os.path.basename(a.run.rstrip("/")) if a.run else None
    res["dir"] = logdir
    for r in res["rows"]:
        print("B%2d-%2d | n %6d nonuni %5.1f%% | period mean %6.3f p50 %6.3f p90 %6.3f p99 %6.3f | "
              "gapmax mean %6.4f | g_u p50 %6.3f" % (r["B"][0], r["B"][1], r["n"], 100 * r["nonuni_share"],
                                                     r["period_mean"], r["period_p50"], r["period_p90"],
                                                     r["period_p99"], r["gapmax_mean"], r["g_u_p50"]))
    print("KSTEPFZ_DIST " + json.dumps(res["dist"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
