"""Run a callback once a core module has finished importing, whatever the import order."""
from __future__ import annotations

import importlib.abc
import sys

_pending: dict[str, list] = {}


class _Loader(importlib.abc.Loader):

    def __init__(self, loader, name):
        self._loader = loader
        self._name = name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        for fn in _pending.pop(self._name, []):
            fn(module)

    def __getattr__(self, attr):  # get_source, is_package, ... (inspect and linecache use them)
        return getattr(self._loader, attr)


def _initialized(module) -> bool:
    return module is not None and not getattr(getattr(module, "__spec__", None), "_initializing", False)


def flush() -> None:
    """Run the callbacks of modules that were mid-import when registered and have finished since.

    Backend discovery imports this package from inside core's `import triton` (triton.runtime.jit
    imports triton.backends), so some targets are still executing then. Their callbacks run at the next
    import after they finish, or at the latest when the backend or the driver is first created."""
    for name in [n for n in _pending if _initialized(sys.modules.get(n))]:
        for fn in _pending.pop(name, []):
            fn(sys.modules[name])


class _Finder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):
        flush()
        if fullname not in _pending:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None and not isinstance(spec.loader, _Loader):
            spec.loader = _Loader(spec.loader, fullname)
        return spec


def after_import(name: str, fn) -> None:
    module = sys.modules.get(name)
    if _initialized(module):
        fn(module)
        return
    _pending.setdefault(name, []).append(fn)
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
