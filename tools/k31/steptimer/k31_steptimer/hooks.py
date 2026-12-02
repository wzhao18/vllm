# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply a patch to a module now if it is imported, else right after its import.

vLLM loads general plugins in every process (API server, engine core, workers),
before the engine core binds its step function and before a worker builds its
model runner. A process only pays for the modules it imports itself: the engine
patch lands when `vllm.v1.engine.core` is imported, the worker patch when
`vllm.v1.worker.gpu.model_runner` is.
"""

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Callable

Patch = Callable[[object], object]


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, patch: Patch):
        self._inner = inner
        self._patch = patch

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._patch(module)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.targets: dict[str, Patch] = {}

    def find_spec(self, name, path, target=None):
        patch = self.targets.get(name)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        del self.targets[name]
        spec.loader = _Loader(spec.loader, patch)
        return spec


_FINDER = _Finder()


def on_import(name: str, patch: Patch) -> None:
    """Call `patch(module)` once `name` is imported (now, if it already is)."""
    mod = sys.modules.get(name)
    if mod is not None:
        patch(mod)
        return
    _FINDER.targets[name] = patch
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
