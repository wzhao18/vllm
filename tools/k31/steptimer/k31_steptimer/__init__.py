# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-tree served-step timer for vLLM (replaces the dev branch's VLLM_ITERLOG).

A vLLM general plugin (entry point group `vllm.general_plugins`): installed in the
serving image and switched on by its output directory, it writes the dev branch's
iterlog JSONL files (engine `S`/`RA`/`RT`/`RF`/`RX`/`RC`, worker `W` at GPU level
1) without any code in the vLLM tree. `k31_steptimer.split` turns them into the
per-rank GPU step period, the non-uniform share and gapmax per lockstep Bmax bin
(the dev branch's `bmax_split.py` numbers); `k31_steptimer.compare` checks the
plugin against the dev branch's in-tree iterlog on the same server.

Plugin settings (read by the plugin only; vLLM itself reads none of them):
  K31_STEPTIMER_DIR    output directory; unset or empty = off (nothing is patched)
  K31_STEPTIMER_RANKS  "node0" (default: the lowest local rank of every node, which
                       is what the split reads), "all", or a comma list of ranks
  K31_STEPTIMER_GPU    1 (default: CUDA events, GPU step period) or 0 (host only)
  K31_STEPTIMER_ENGINE 1 (default) or 0: the engine-core records
"""

import os

ENV_DIR = "K31_STEPTIMER_DIR"
ENV_RANKS = "K31_STEPTIMER_RANKS"
ENV_GPU = "K31_STEPTIMER_GPU"
ENV_ENGINE = "K31_STEPTIMER_ENGINE"

ENGINE_MODULE = "vllm.v1.engine.core"
RUNNER_MODULE = "vllm.v1.worker.gpu.model_runner"

_registered = False


def settings(environ=None) -> dict | None:
    env = os.environ if environ is None else environ
    out = env.get(ENV_DIR, "").strip()
    if not out:
        return None
    return {
        "out_dir": out,
        "ranks": env.get(ENV_RANKS, "node0").strip() or "node0",
        "level": 0 if env.get(ENV_GPU, "1").strip() == "0" else 1,
        "engine": env.get(ENV_ENGINE, "1").strip() != "0",
    }


def register() -> None:
    """vLLM general-plugin entry point; may run several times per process."""
    global _registered
    if _registered:
        return
    cfg = settings()
    if cfg is None:
        return
    _registered = True
    from . import hooks
    from .engine import patch_engine_core
    from .worker import patch_model_runner

    if cfg["engine"]:
        hooks.on_import(
            ENGINE_MODULE, lambda mod: patch_engine_core(mod.EngineCore, cfg["out_dir"])
        )
    hooks.on_import(
        RUNNER_MODULE,
        lambda mod: patch_model_runner(mod, cfg["out_dir"], cfg["ranks"], cfg["level"]),
    )
