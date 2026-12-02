# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fold-table attribution for the K3.1 C1 / C768 step gates (CPU only, no vLLM import).

R serves the dev branch's Rubin tuning switches as always-on table rows
(`vllm/models/kimi_k3/nvidia/specialized_decode/tuning.py` FOLDS; the ones without a
consumer yet are in DEFERRED). The step gate therefore compares R with AF (D plus
the fold env), and AF - A is the part of a delta the folded rows explain.

  rows       which fold rows apply at each batch size of a shape, and how each fold
             compares with the reference's served env (same value / different /
             not served: only those can make AF differ from A at that B)
  attribute  join two stepgate analyses (sg_an.py --json) per case:
               AF vs A   (sg_an.py c1 --a A1,A2 --r AF1,AF2 --json af_vs_a.json)
               R vs AF   (sg_an.py c1 --a AF1,AF2 --r R1,R2 --json r_vs_af.json)
             fold effect = AF - A, residual = R - AF, each against its own drift
             threshold; R - AF beyond the threshold at a B where a DEFERRED row
             applies is a known delta, not a failure. With --served (a
             k31_steptimer.split JSON of R's E2E) the served B1 period is checked
             against the reference anchor and any excess is split into the bench's
             AF - A and R - AF at B1.

  python tools/k31/fold_attribution.py rows [--ref tools/k31/c1_reference.json]
         [--q 8] [--bs 1-16] [--json OUT]
  python tools/k31/fold_attribution.py attribute --af-vs-a af_vs_a.json
         --r-vs-af r_vs_af.json [--served split_R.json] [--anchor-ms 4.322] [--json OUT]
"""

import argparse
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TUNING = os.path.join(ROOT, "vllm/models/kimi_k3/nvidia/specialized_decode/tuning.py")
REFERENCE = os.path.join(HERE, "c1_reference.json")


# ---------------------------------------------------------------- tuning ledger
def read_tuning(path=TUNING):
    """{'folds': {env: (served, table, gate)}, 'deferred': {env: (served, where)},
    'version': str} from R's tuning.py, by AST (no torch import)."""
    with open(path) as f:
        tree = ast.parse(f.read())
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.value is not None:
            name, value = node.target.id, node.value
        else:
            continue
        if name == "FOLDS":
            consts["FOLDS"] = value
            continue
        try:
            consts[name] = ast.literal_eval(value)
        except ValueError:
            pass
    folds = {}
    for call in consts["FOLDS"].elts:
        args = []
        for a in call.args:
            if isinstance(a, ast.Constant):
                args.append(a.value)
            elif isinstance(a, ast.Name):
                args.append(consts.get(a.id, a.id))
            else:
                args.append(ast.unparse(a))
        folds[args[0]] = tuple(args[1:4])
    return {"folds": folds, "deferred": dict(consts.get("DEFERRED", {})),
            "version": consts.get("VERSION")}


# ---------------------------------------------------------------- row specs
def parse_rows(spec):
    """A served value -> [(lo, hi, value)] row ranges, or None when it is not a row
    table (a scalar or a tile list: it applies wherever its kernel runs).

    '33-63:1', '24:1,40:1,48:1', '9-16:2,17-32:1,33-63:2', 'dcp_<P>=1-48:front,49-320:fork'."""
    spec = str(spec).strip()
    if ":" not in spec:
        return None
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if "=" in tok:
            tok = tok.split("=", 1)[1]
        if ":" not in tok:
            raise ValueError(f"row spec {spec!r}: item {tok!r} has no ':'")
        rng, val = tok.split(":", 1)
        lo, _, hi = rng.partition("-")
        out.append((int(lo), int(hi or lo), val))
    return out


def rows_value(ranges, rows):
    """The value at `rows` of a parsed row table, else None."""
    for lo, hi, val in ranges:
        if lo <= rows <= hi:
            return val
    return None


def parse_bs(text):
    out = []
    for part in str(text).split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def norm(v):
    return str(v).strip().replace(" ", "")


def fold_rows(tun, ref_env, q, bs):
    """Per B: the folds that apply (row tables matching B*q rows, scalars always),
    each with how the reference env served it."""
    folds = []
    for env, (served, table, gate) in sorted(tun["folds"].items()):
        rec = ref_env.get(env) if ref_env is not None else None
        status = ("same" if rec is not None and norm(rec) == norm(served)
                  else "different" if rec is not None else "not_served")
        folds.append((env, served, table, gate, parse_rows(served), status, rec))
    deferred = [(env, served, where, parse_rows(served))
                for env, (served, where) in sorted(tun["deferred"].items())]
    out = []
    for b in bs:
        rows = b * q
        act, scal, dfr = [], [], []
        for env, served, table, gate, rng, status, rec in folds:
            if rng is None:
                scal.append(dict(env=env, value=served, ref=status))
            else:
                v = rows_value(rng, rows)
                rv = None
                if rec is not None:
                    try:
                        rr = parse_rows(rec)
                        rv = rows_value(rr, rows) if rr is not None else rec
                    except ValueError:
                        rv = rec
                if v is not None or rv is not None:
                    act.append(dict(env=env, value=v, ref_value=rv, table=table,
                                    differs=norm(v) != norm(rv)))
        for env, served, where, rng in deferred:
            if rng is not None and rows_value(rng, rows) is not None:
                dfr.append(dict(env=env, value=rows_value(rng, rows), where=where))
        out.append(dict(B=b, rows=rows, row_folds=act, scalar_folds=scal, deferred=dfr,
                        af_minus_a_row_folds=[f["env"] for f in act if f["differs"]]))
    return out


# ---------------------------------------------------------------- attribution
def _by_case(an):
    return {r["case"]: r for r in an.get("rows", [])}


def _mean(v):
    v = [x for x in (v or []) if x is not None]
    return sum(v) / len(v) if v else None


def attribute(af_vs_a, r_vs_af, tun, q=8, served=None, anchor_ms=None):
    """Per case: A, AF, R means, fold effect (AF - A), residual (R - AF), verdicts."""
    fa, ra = _by_case(af_vs_a), _by_case(r_vs_af)
    deferred = [(env, parse_rows(s)) for env, (s, _w) in tun["deferred"].items()]
    rows, fails, known = [], [], []
    for case in sorted(set(fa) | set(ra), key=lambda c: ((fa.get(c) or ra.get(c)).get("B") or 0, c)):
        x, y = fa.get(case), ra.get(case)
        b = (x or y).get("B")
        a_m = _mean(x["A"]) if x else None
        af_m = _mean(x["R"]) if x else (_mean(y["A"]) if y else None)
        r_m = _mean(y["R"]) if y else None
        g1 = (x or {}).get("gate")
        g2 = (y or {}).get("gate")
        dfr = [env for env, rng in deferred
               if b is not None and rng is not None and rows_value(rng, b * q) is not None]
        row = dict(case=case, B=b, A=a_m, AF=af_m, R=r_m,
                   fold_effect=None if g1 is None else g1["delta"],
                   fold_thr=None if g1 is None else g1["thr"],
                   residual=None if g2 is None else g2["delta"],
                   residual_thr=None if g2 is None else g2["thr"], deferred=dfr,
                   unknown=sorted(set((x or {}).get("unknown", []) + (y or {}).get("unknown", []))))
        if g1 is None:
            row["fold"] = "not measured"
        else:
            row["fold"] = "AF == A" if g1["ok"] else ("folds faster" if g1["delta"] < 0 else "folds slower")
        if row["unknown"] or g2 is None:
            row["verdict"] = "UNKNOWN"
        elif g2["ok"]:
            row["verdict"] = "R == AF"
        elif dfr:
            row["verdict"] = "known delta (" + ", ".join(dfr) + ": deferred until G1)"
            known.append(case)
        else:
            row["verdict"] = "R != AF"
            fails.append(case)
        rows.append(row)
    # A failed harness control (AO vs A, sg_an.py --ctl) makes the whole run UNKNOWN,
    # never a pass or a fail (the per-case rows do not carry it).
    controls = {"af_vs_a": af_vs_a.get("control"), "r_vs_af": r_vs_af.get("control")}
    ctl_failed = [k for k, v in controls.items() if v is False]
    res = dict(rows=rows, fails=fails, known=known, control=controls,
               verdict="UNKNOWN" if ctl_failed or not rows
               or any(r["verdict"] == "UNKNOWN" for r in rows)
               else ("FAIL" if fails else "PASS"))
    if served is not None and anchor_ms is not None:
        res["served_b1"] = served_b1(served, anchor_ms, rows)
    return res


def served_b1(split, anchor_ms, rows):
    """R's served B1 period (k31_steptimer.split JSON) against the anchor."""
    b1 = [r for r in split.get("rows", []) if r["B"] == [1, 1]]
    if not b1:
        return dict(ok=None, why="no B1 bin in the served split")
    p50 = b1[0]["period_p50"]
    out = dict(period_p50=p50, anchor=anchor_ms, excess=round(p50 - anchor_ms, 4),
               nonuni_share=b1[0]["nonuni_share"], gapmax_mean=b1[0]["gapmax_mean"])
    out["ok"] = out["excess"] <= 0.0
    if not out["ok"]:
        # the bench case at the served context (B1 @ 377K) if present, else B1 @ 78K
        cand = [r for r in rows if r["B"] == 1]
        cand.sort(key=lambda r: "377" not in r["case"])
        if cand:
            r = cand[0]
            out["bench_case"] = r["case"]
            out["fold_effect"] = r["fold_effect"]
            out["residual"] = r["residual"]
            bench = sum(v for v in (r["fold_effect"], r["residual"]) if v is not None)
            out["unexplained"] = round(out["excess"] - max(bench, 0.0), 4)
    return out


# ---------------------------------------------------------------- CLI
def _load(path):
    with open(path) as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("--ref", default=REFERENCE)
    p.add_argument("--no-ref", action="store_true", help="ignore the reference env")
    p.add_argument("--q", type=int)
    p.add_argument("--bs", default="1-16")
    p.add_argument("--tuning", default=TUNING)
    p.add_argument("--json")
    p = sub.add_parser("attribute")
    p.add_argument("--af-vs-a", required=True)
    p.add_argument("--r-vs-af", required=True)
    p.add_argument("--served")
    p.add_argument("--ref", default=REFERENCE)
    p.add_argument("--anchor-ms", type=float)
    p.add_argument("--q", type=int)
    p.add_argument("--tuning", default=TUNING)
    p.add_argument("--json")
    a = ap.parse_args(argv)
    tun = read_tuning(a.tuning)
    ref = _load(a.ref) if a.ref and os.path.exists(a.ref) else {}
    q = a.q or ref.get("shape", {}).get("q", 8)
    if a.cmd == "rows":
        env = None if a.no_ref else ref.get("record_decode_env")
        res = dict(version=tun["version"], q=q, rows=fold_rows(tun, env, q, parse_bs(a.bs)))
        for r in res["rows"]:
            print("B%-3d rows %-4d AF-A rows: %s | deferred: %s" % (
                r["B"], r["rows"], ", ".join(r["af_minus_a_row_folds"]) or "-",
                ", ".join(f"{d['env']}={d['value']}" for d in r["deferred"]) or "-"))
        scal = res["rows"][0]["scalar_folds"] if res["rows"] else []
        print("scalar folds not in the reference env:",
              ", ".join(s["env"] for s in scal if s["ref"] != "same") or "-")
    else:
        anchor = a.anchor_ms if a.anchor_ms is not None else \
            ref.get("anchors", {}).get("b1_served_period_ms")
        res = attribute(_load(a.af_vs_a), _load(a.r_vs_af), tun, q,
                        _load(a.served) if a.served else None, anchor)
        for r in res["rows"]:
            fmt = lambda v: "-" if v is None else "%.3f" % v  # noqa: E731
            print("%-22s B%-3s A %s AF %s R %s | AF-A %s (%s) | R-AF %s | %s" % (
                r["case"], r["B"], fmt(r["A"]), fmt(r["AF"]), fmt(r["R"]),
                fmt(r["fold_effect"]), r["fold"], fmt(r["residual"]), r["verdict"]))
        if "served_b1" in res:
            print("served B1:", json.dumps(res["served_b1"]))
        print("attribution verdict:", res["verdict"], "fails", res["fails"], "known", res["known"])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
