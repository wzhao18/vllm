# K3.1 reproduction: reference definition and step instruments

Tools for checking the rebased Kimi K3.1 stack against the frozen dev branch (D,
`k31-rebase/freeze-D` 160e88d3a0). Nothing here is imported by vLLM.

| file | what |
|---|---|
| `c1_reference.json` | the C1 reference: one config for the step gate and the acceptance E2E |
| `fold_attribution.py` | which folded Rubin rows apply at each batch size, and the AF - A / R - AF attribution of a step gate |
| `steptimer/` | out-of-tree served-step timer (vLLM general plugin) that replaces D's `VLLM_ITERLOG`, its step split and its same-server check against D |

## C1 reference

C1 is the official 1P1D point: render `agx-wave-c1-dcp8-dcp16-k7-v455fz2`, a TP8 DCP8
prefill on 2 nodes feeding a TP16 DCP16 decode on 4 nodes (k7, MXFP4), official hour
`a1379290-agx-wave-c1-dcp8-dcp16-k7-v455fz2-1129190228` at 1,389 tok/s/GPU @ 925.9
(TTFT p90 0.28 s, E2EL p90 5.10 s, gsm8k 0.9826). It ran the frozen2 image (vLLM
c187ac16ee, an ancestor of D) with D's code defaults: its decode env sets no fold
switch. Its decode engine is the step gate's C1 shape, and its served step split gives
the 4.322 ms B1 anchor R's served B1 should not exceed. Details, render inputs and the
logged alternative (a D E2E with the fold env) are in `c1_reference.json`; the retired
aggregated `c1m1` record is kept there as the choice not taken.

Step gate arms: A = D with the official render's decode env (folds off), AF = A + R's
full fold env, R = the rebased branch (folds always on; no off switch). The verdict is
R vs AF; AF vs A attributes what the folded rows change, and against this folds-off
reference every fold row that applies at a batch size can separate AF from A (at
C1 B3-B7 that includes the TP16 KDA fold `K31PL_FOLD_ROWS` 24-56, now in FOLDS).

```
# rows each fold changes at C1 (B1..B16, 8 rows per request), against the reference decode env
python tools/k31/fold_attribution.py rows
# after the stepgate runs (sg_an.py from the stepgate harness)
sg_an.py c1 --a A1,A2 --r AF1,AF2 --ctl AO1,AO2 --json af_vs_a.json
sg_an.py c1 --a AF1,AF2 --r R1,R2 --json r_vs_af.json
python tools/k31/fold_attribution.py attribute --af-vs-a af_vs_a.json --r-vs-af r_vs_af.json \
    [--served split_c1_R.json]
```

## Step timer

`steptimer/` is a pip-installable vLLM general plugin. Installed, it does nothing until
`K31_STEPTIMER_DIR` is set; then it wraps `EngineCore` and the V2 `GPUModelRunner` from
outside and writes D's iterlog files (`engine-<host>-<pid>.jsonl`,
`worker-r<rank>-<host>-<pid>.jsonl`, same records and field positions, worker GPU
level 1). Settings: `K31_STEPTIMER_RANKS` (`node0` default, `all`, or a rank list),
`K31_STEPTIMER_GPU` (1 default, 0 host only), `K31_STEPTIMER_ENGINE` (1 default).

```
pip install --no-deps --no-build-isolation tools/k31/steptimer
# per-rank GPU step period, non-uniform share, gapmax per lockstep Bmax bin
python -m k31_steptimer.split --run <srt run dir> [--dir <K31_STEPTIMER_DIR>] [--hosts h1,h2,...] --json out.json
# same-server agreement with D's in-tree iterlog
python -m k31_steptimer.compare <VLLM_ITERLOG_DIR> <K31_STEPTIMER_DIR>
```

Validation on D before the R E2E (cluster):

1. Analysis port, no GPU: `split --run` on the existing iterlogs of
   `a1379290-agx-wave-c1-dcp8-dcp16-k7-v455fz2-1129190228` and
   `a1373821-maxT-x2c768v459w48sgr2-1129042550` must reproduce `split_c1.txt` /
   `split_c768.txt` (`KSTEPFZ_DIST` and every bin row) exactly.
2. Recorder, on D: one D server per shape (C1 1P1D: DCP8 P 2n + TP16 DCP16 D 4n; C768 decode DP4xDCP4
   EP16 4n) with both `VLLM_ITERLOG_DIR=<a> VLLM_ITERLOG_ALL_RANKS=1 VLLM_ITERLOG_GPU=1`
   and `K31_STEPTIMER_DIR=<b> K31_STEPTIMER_RANKS=all`, a short replay (15 min is enough:
   this is an instrument check, not a score); `compare <a> <b>` must PASS (matched >= 0.99,
   identical batch metadata >= 0.999, |delta period| p99 <= 0.01 ms per rank), and
   `split --dir <a>` vs `split --dir <b>` must agree per bin within 0.01 ms.
