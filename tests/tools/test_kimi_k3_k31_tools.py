# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3.1 measurement tools under tools/k31 (CPU only, no GPU, no vLLM engine).

* the out-of-tree step timer (tools/k31/steptimer): record layout identical to the
  dev branch's iterlog, engine / model-runner wrappers on stand-in classes, the
  post-import hook, the step split and the same-server comparison;
* the fold-table attribution (tools/k31/fold_attribution.py) against R's tuning
  ledger and the C1 reference definition (tools/k31/c1_reference.json).
"""

import importlib
import importlib.util
import json
import sys
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
K31 = ROOT / "tools/k31"


@pytest.fixture
def st(monkeypatch):
    monkeypatch.syspath_prepend(str(K31 / "steptimer"))
    for name in [n for n in sys.modules if n.startswith("k31_steptimer")]:
        monkeypatch.delitem(sys.modules, name)
    return importlib.import_module("k31_steptimer")


@pytest.fixture(scope="module")
def fa():
    spec = importlib.util.spec_from_file_location("_k31_fold_attr", K31 / "fold_attribution.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lines(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- settings / writer
def test_settings_off_without_dir(st):
    assert st.settings({}) is None
    assert st.settings({"K31_STEPTIMER_DIR": " "}) is None
    cfg = st.settings({"K31_STEPTIMER_DIR": "/x", "K31_STEPTIMER_GPU": "0"})
    assert cfg == {"out_dir": "/x", "ranks": "node0", "level": 0, "engine": True}


def test_writer_layout(st, tmp_path):
    from k31_steptimer.writer import Writer

    w = Writer(str(tmp_path), "engine", {"S": "a b"}, {"m": 1}, interval_s=0.01)
    w.put(("S", 1, 2))
    w.close()
    recs = lines(w.path)
    assert recs[0][0] == "H" and recs[0][1]["kind"] == "engine" and recs[0][1]["m"] == 1
    assert recs[1][0] == "A" and len(recs[1]) == 3
    assert ["S", 1, 2] in recs
    assert recs[-1][0] == "A"


# ---------------------------------------------------------------- engine
class _Req:
    def __init__(self, rid, prompt):
        self.request_id = rid
        self.session_id = "s"
        self.arrival_time = 1.0
        self.num_prompt_tokens = prompt
        self.max_tokens = 4
        self.num_computed_tokens = 0


class _Out:
    def __init__(self, rid, toks, fin=None):
        self.request_id = rid
        self.new_token_ids = toks
        self.finish_reason = fin
        self.prefill_stats = None


class _SO:
    def __init__(self, sched):
        self.num_scheduled_tokens = sched
        self.total_num_scheduled_tokens = sum(sched.values())
        self.preempted_req_ids = None


class _Sched:
    def __init__(self):
        self.requests = {}
        self.running, self.waiting = [], []
        self.kv_cache_manager = types.SimpleNamespace(usage=0.25)
        self.plan = []

    def add_request(self, r):
        self.requests[r.request_id] = r
        self.running.append(r)

    def schedule(self, throttle=False):
        sched = self.plan.pop(0)
        for rid, n in sched.items():
            self.requests[rid].num_computed_tokens += n
        return _SO(sched)

    def update_from_output(self, so, out):
        return {0: types.SimpleNamespace(outputs=out)}


class _Engine:
    def __init__(self):
        self.scheduler = _Sched()
        self.vllm_config = None
        self.step_fn = self.step

    def add_request(self, request, request_wave=0):
        self.scheduler.add_request(request)

    def abort_requests(self, request_ids):
        pass

    def step(self):
        so = self.scheduler.schedule()
        outs = [_Out(rid, [1] * (1 if self.scheduler.requests[rid].num_computed_tokens
                                 >= self.scheduler.requests[rid].num_prompt_tokens else 0))
                for rid in so.num_scheduled_tokens]
        last = self.scheduler.plan == []
        if last:
            outs = [_Out(o.request_id, o.new_token_ids, fin=1) for o in outs]
        return self.scheduler.update_from_output(so, outs), True


def test_engine_records(st, tmp_path):
    from k31_steptimer.engine import ENGINE_FIELDS, patch_engine_core

    cls = type("Eng", (_Engine,), {})
    assert patch_engine_core(cls, str(tmp_path))
    assert not patch_engine_core(cls, str(tmp_path))  # idempotent
    e = cls()
    e.add_request(_Req("a", 16))
    e.scheduler.plan = [{"a": 16}, {"a": 8}]
    e.step_fn()
    e.step_fn()
    e.abort_requests(["zz"])
    log = e.__dict__["_k31_steptimer"]
    log._w.close()
    recs = lines(log._w.path)
    assert recs[0][1]["fields"] == ENGINE_FIELDS
    by = {}
    for r in recs[1:]:
        by.setdefault(r[0], []).append(r)
    assert len(by["RA"]) == 1 and by["RA"][0][6] == 16
    s = by["S"]
    assert [x[1] for x in s] == [0, 1]
    assert all(len(x) == 1 + len(ENGINE_FIELDS["S"].split()) for x in s)
    # first batch: one prefill row of 16 tokens; second: one decode row
    assert s[0][10:13] == [0, 1, 16] and s[1][9:11] == [1, 8]
    assert s[0][14] == 0.25
    assert by["RT"][0][3] == 0  # first token in batch k=0
    assert by["RF"][0][5] == 2


def test_engine_drops_batches_never_updated(st, tmp_path):
    from k31_steptimer.engine import EngineStepLog

    log = EngineStepLog(str(tmp_path), {})
    sched = _Sched()
    sched.add_request(_Req("a", 4))
    empty, real = _SO({}), _SO({"a": 4})
    log.on_schedule(empty, 0.0, 0.1, 0.1, sched)
    log.on_schedule(real, 0.2, 0.3, 0.3, sched)
    log.on_update(real, 0.4, 0.5, {})
    assert not log._pending
    log._w.close()
    s = [r for r in lines(log._w.path) if r[0] == "S"]
    assert [r[1] for r in s] == [1]


# ---------------------------------------------------------------- worker
RUNNER_SRC = textwrap.dedent('''
    import types

    def dispatch_cg_and_sync_dp(num_tokens, mode):
        return types.SimpleNamespace(num_tokens=num_tokens, cg_mode=mode), None

    class GPUModelRunner:
        def __init__(self):
            self.calls = []

        def gather_batch_req_state(self, so, dummy_run):
            return types.SimpleNamespace(has_prefill=so.prefill), 8

        def execute_model(self, so, intermediate_tensors=None, dummy_run=False):
            if so.total_num_scheduled_tokens == 0 and not dummy_run:
                return "empty"
            state, _ = self.gather_batch_req_state(so, dummy_run)
            desc, _ = dispatch_cg_and_sync_dp(so.padded, so.mode)
            self.calls.append(("exec", dummy_run))
            return None

        def sample_tokens(self, grammar_output):
            self.calls.append("sample")
            return "out"
''')


class _Clock:
    t = 0.0


class _Ev:
    def __init__(self):
        self.t = None

    def record(self):
        _Clock.t += 1.0
        self.t = _Clock.t

    def query(self):
        return True

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return other.t - self.t


def _runner_module(tmp_path):
    src = tmp_path / "_fake_runner.py"
    src.write_text(RUNNER_SRC)
    spec = importlib.util.spec_from_file_location("_fake_runner", src)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _so(n, padded, mode, prefill=False):
    return types.SimpleNamespace(num_scheduled_tokens={f"r{i}": 8 for i in range(n)},
                                 total_num_scheduled_tokens=8 * n, padded=padded,
                                 mode=mode, prefill=prefill)


def test_worker_records(st, tmp_path):
    from k31_steptimer.worker import WORKER_FIELDS, patch_model_runner

    (tmp_path / "src").mkdir()

    mod = _runner_module(tmp_path / "src")
    full = types.SimpleNamespace(value=2)
    pw = types.SimpleNamespace(value=1)
    slot = patch_model_runner(mod, str(tmp_path), "node0", 1, event_factory=_Ev,
                              rank_fn=lambda: (4, 0))
    assert slot is not None
    assert patch_model_runner(mod, str(tmp_path)) is None  # idempotent
    r = mod.GPUModelRunner()
    _Clock.t = 0.0
    assert r.execute_model(_so(2, 16, full)) is None
    assert r.sample_tokens(None) == "out"
    r.execute_model(_so(1, 64, pw, prefill=True))
    r.sample_tokens(None)
    r.execute_model(_so(1, 8, full), None, True)  # dummy batch: not logged
    assert r.execute_model(_so(0, 0, full)) == "empty"
    t = slot.timer
    t.flush(wait=True)
    t._w.close()
    recs = lines(t._w.path)
    assert Path(t._w.path).name.startswith("worker-r4-")
    assert recs[0][1]["fields"] == WORKER_FIELDS and recs[0][1]["gpu_level"] == 1
    w = [x for x in recs if x[0] == "W"]
    assert len(w) == 2
    assert all(len(x) == 1 + len(WORKER_FIELDS["W"].split()) for x in w)
    # seq, n_reqs, n_tokens, padded, cg, has_prefill
    assert [w[0][1], *w[0][9:14]] == [0, 2, 16, 16, 2, 0]
    assert [w[1][1], *w[1][9:14]] == [1, 1, 8, 64, 1, 1]
    # level 1: (-1, g, -1, -1, -1, gap); events at t=1,2 (step 0) and 3,4 (step 1)
    assert w[0][14:] == [-1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    assert w[1][14:] == [-1.0, 1.0, -1.0, -1.0, -1.0, 1.0]
    assert w[0][6] > 0 and w[0][8] >= w[0][3] >= w[0][2]


def test_rank_selection(st):
    from k31_steptimer.worker import rank_selected

    assert rank_selected("node0", 4, 0) and not rank_selected("node0", 5, 1)
    assert rank_selected("all", 7, 3)
    assert rank_selected("0,8", 8, 0) and not rank_selected("0,8", 4, 0)


def test_not_selected_rank_writes_nothing(st, tmp_path):
    from k31_steptimer.worker import patch_model_runner

    (tmp_path / "src").mkdir()

    mod = _runner_module(tmp_path / "src")
    slot = patch_model_runner(mod, str(tmp_path), "node0", 1, event_factory=_Ev,
                              rank_fn=lambda: (5, 1))
    r = mod.GPUModelRunner()
    r.execute_model(_so(1, 8, types.SimpleNamespace(value=2)))
    r.sample_tokens(None)
    assert slot.timer is None and [p.name for p in tmp_path.iterdir()] == ["src"]


# ---------------------------------------------------------------- post-import hook
def test_on_import(st, tmp_path, monkeypatch):
    from k31_steptimer import hooks

    pkg = tmp_path / "k31hookpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = []
    hooks.on_import("k31hookpkg.mod", lambda m: seen.append(m.X))
    m = importlib.import_module("k31hookpkg.mod")
    assert seen == [1] and m.X == 1
    hooks.on_import("k31hookpkg.mod", lambda m: seen.append(2))  # already imported
    assert seen == [1, 2]
    monkeypatch.delitem(sys.modules, "k31hookpkg.mod")
    monkeypatch.delitem(sys.modules, "k31hookpkg")


# ---------------------------------------------------------------- split / compare
def _write_worker(path, steps):
    with open(path, "w") as f:
        f.write(json.dumps(["H", {"kind": "worker", "gpu_level": 1}]) + "\n")
        f.write(json.dumps(["A", 0.0, 1000.0]) + "\n")
        for i, (t, b, cg, hp, g, gap) in enumerate(steps):
            f.write(json.dumps(["W", i, t - 0.001, t, 0.0, 0.0, 0.0, 0.0, t + 0.002, b, 8 * b,
                                8 * b, cg, hp, -1.0, g, -1.0, -1.0, -1.0, gap]) + "\n")


def test_split_period_gapmax_nonuni(st, tmp_path):
    from k31_steptimer import split as sp

    n = 200
    a = [(1.0 + 0.01 * i, 1, 2, 0, 4.0, 0.02) for i in range(n)]
    # host b: same steps 1 ms later, larger gap; every 4th step carries prefill rows
    b = [(1.001 + 0.01 * i, 1, 2, int(i % 4 == 0), 4.0, 0.3) for i in range(n)]
    _write_worker(tmp_path / "worker-r0-hostA-11.jsonl", a)
    _write_worker(tmp_path / "worker-r4-hostB-12.jsonl", b)
    _write_worker(tmp_path / "worker-r1-hostA-13.jsonl", [(9.0, 9, 1, 1, 9.0, 9.0)])
    (tmp_path / "nixl-pair-dcp0-hostA-11.jsonl").write_text("[]\n")
    assert sp.parse_name("worker-r12-host-x-7.jsonl") == ("worker", "host-x", 12)
    assert sp.parse_name("engine-hostA-7.jsonl") == ("engine", "hostA", None)
    assert sp.parse_name("nixl-pair-dcp0-hostA-11.jsonl") is None
    res = sp.split(str(tmp_path), None, (None, None), 0.0)
    assert res["workers"] == {"hostA": 0, "hostB": 4}
    assert res["aligned"] == n
    (row,) = res["rows"]
    assert row["B"] == [1, 1] and row["n"] == n
    assert row["nonuni_share"] == 0.25
    assert row["period_p50"] == pytest.approx(4.02)
    assert row["gapmax_mean"] == pytest.approx(0.3)
    assert res["dist"]["period_p50_all"] == pytest.approx(4.02)
    assert res["dist"]["Bmax_p50"] == 1


def test_compare_same_server(st, tmp_path):
    from k31_steptimer import compare

    da, db = tmp_path / "a", tmp_path / "b"
    da.mkdir()
    db.mkdir()
    steps = [(1.0 + 0.01 * i, 1, 2, 0, 4.0, 0.02) for i in range(50)]
    _write_worker(da / "worker-r0-hostA-11.jsonl", steps)
    _write_worker(db / "worker-r0-hostA-11.jsonl",
                  [(t + 0.0001, b, cg, hp, g + 0.003, gap - 0.003) for t, b, cg, hp, g, gap in steps])
    res = compare.compare_dirs(str(da), str(db))
    (r,) = res["workers"].values()
    assert r["matched"] == 1.0 and r["same_meta"] == 1.0 and r["ok"] and res["ok"]
    _write_worker(db / "worker-r0-hostA-11.jsonl",
                  [(t, b, cg, hp, g + 0.05, gap) for t, b, cg, hp, g, gap in steps])
    assert not compare.compare_dirs(str(da), str(db))["ok"]


# ---------------------------------------------------------------- fold attribution
def test_parse_rows(fa):
    assert fa.parse_rows("33-63:1") == [(33, 63, "1")]
    assert fa.parse_rows("24:1,40:1,48:1") == [(24, 24, "1"), (40, 40, "1"), (48, 48, "1")]
    assert fa.parse_rows("dcp_<P>=1-48:front,49-320:fork") == [(1, 48, "front"), (49, 320, "fork")]
    assert fa.parse_rows("8,15,21") is None and fa.parse_rows("1") is None
    assert fa.rows_value(fa.parse_rows("9-16:2,17-32:1"), 17) == "1"
    assert fa.parse_bs("1-3,8") == [1, 2, 3, 8]


def test_tuning_ledger_and_c1_reference(fa):
    tun = fa.read_tuning()
    assert tun["version"]
    assert "K31PL_SCORE_EARLY" in tun["folds"] and "K31PL_DV_SPREAD" in tun["folds"]
    ref = json.loads((K31 / "c1_reference.json").read_text())
    assert ref["shape"]["tp"] == 16 and ref["shape"]["dcp"] == 16 and ref["shape"]["q"] == 8
    assert ref["gate"]["order"].count("AF1") == 1 and "R1" in ref["gate"]["order"]
    # C1 = the official 1P1D point: DCP16 decode, the hour's own served B1 anchor
    assert ref["shape"]["topology"].startswith("1P1D") and ref["record"]["tok_s_gpu"] == 1389
    assert ref["anchors"]["b1_served_period_ms"] == pytest.approx(4.322)
    # the official render served D's defaults: no fold switch in its decode env
    assert not set(ref["record_decode_env"]) & (set(tun["folds"]) | set(tun["deferred"]))
    rows = fa.fold_rows(tun, ref["record_decode_env"], 8, [1, 3, 9])
    b1 = set(rows[0]["af_minus_a_row_folds"])
    # folds off on A: every fold row that applies at B1 separates AF from A
    assert {"K31PL_SCORE_EARLY", "K31PL_DV_SPREAD", "K31PL_VERIFY_COLS",
            "K31CH_QUERY_OVERLAP"} <= b1
    assert all(s["ref"] == "not_served" for s in rows[0]["scalar_folds"])
    fold_rows_env = "K31PL_FOLD_ROWS"
    if fold_rows_env in tun["deferred"]:  # until G1 moves it into FOLDS
        assert [d["env"] for d in rows[1]["deferred"]] == [fold_rows_env]
        assert rows[2]["deferred"] == []
    else:  # in FOLDS: AF - A carries it at B3 (24 rows), not R - AF
        assert fold_rows_env in rows[1]["af_minus_a_row_folds"]
    # against a folds-off reference, AF - A equals the bare (no reference env) set
    bare = fa.fold_rows(tun, None, 8, [1])[0]
    assert set(bare["af_minus_a_row_folds"]) == b1


def _an(rows):
    return {"rows": rows}


def _case(case, b, a, r, delta, thr, ok, unknown=()):
    return dict(case=case, B=b, A=a, R=r, unknown=list(unknown),
                gate=dict(delta=delta, thr=thr, ok=ok))


def test_attribute(fa):
    tun = {"folds": {}, "deferred": {"K31PL_FOLD_ROWS": ("24-56:1", "G1")}, "version": "t"}
    af_vs_a = _an([_case("q8_B1_M8_bal78K", 1, [4.20, 4.20], [4.15, 4.15], -0.05, 0.003, False),
                   _case("q8_B4_M32_bal78K", 4, [6.4, 6.4], [6.4, 6.4], 0.0, 0.003, True),
                   _case("q8_B9_M72_bal78K", 9, [9.0, 9.0], [9.0, 9.0], 0.0, 0.003, True),
                   _case("q8_B1_M8_c377K", 1, [4.30, 4.30], [4.26, 4.26], -0.04, 0.003, False)])
    r_vs_af = _an([_case("q8_B1_M8_bal78K", 1, [4.15, 4.15], [4.151], 0.001, 0.003, True),
                   _case("q8_B4_M32_bal78K", 4, [6.4, 6.4], [6.45], 0.05, 0.003, False),
                   _case("q8_B9_M72_bal78K", 9, [9.0, 9.0], [9.02], 0.02, 0.003, False),
                   _case("q8_B1_M8_c377K", 1, [4.26, 4.26], [4.27], 0.01, 0.003, False)])
    res = fa.attribute(af_vs_a, r_vs_af, tun, 8)
    v = {r["case"]: r for r in res["rows"]}
    assert v["q8_B1_M8_bal78K"]["verdict"] == "R == AF"
    assert v["q8_B1_M8_bal78K"]["fold"] == "folds faster"
    assert v["q8_B4_M32_bal78K"]["verdict"].startswith("known delta")
    assert v["q8_B9_M72_bal78K"]["verdict"] == "R != AF"
    assert res["verdict"] == "FAIL" and "q8_B9_M72_bal78K" in res["fails"]
    # a failed harness control (AO vs A) voids the run: UNKNOWN, never PASS / FAIL
    bad_ctl = dict(af_vs_a, control=False)
    assert fa.attribute(bad_ctl, r_vs_af, tun, 8)["verdict"] == "UNKNOWN"
    split = {"rows": [{"B": [1, 1], "period_p50": 4.35, "nonuni_share": 0.0, "gapmax_mean": 0.001}]}
    sb = fa.served_b1(split, 4.322, res["rows"])
    assert not sb["ok"] and sb["bench_case"] == "q8_B1_M8_c377K"
    assert sb["excess"] == pytest.approx(0.028)
    assert fa.served_b1({"rows": [{"B": [1, 1], "period_p50": 4.30, "nonuni_share": 0.0,
                                   "gapmax_mean": 0.0}]}, 4.322, res["rows"])["ok"]
