"""Run a callback once a core module has finished importing, whatever the import order."""
from __future__ import annotations

import importlib.abc
import sys
import warnings

_pending: dict[str, list] = {}


def _invoke(fn, module) -> None:
    """Callbacks run inside core module imports; warn instead of failing `import triton`."""
    try:
        fn(module)
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"triton_intel: {getattr(fn, '__name__', fn)} failed: {type(e).__name__}: {e}", RuntimeWarning,
                      stacklevel=2)


class _Loader(importlib.abc.Loader):

    def __init__(self, loader, name):
        self._loader = loader
        self._name = name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        for fn in _pending.pop(self._name, []):
            _invoke(fn, module)

    def __getattr__(self, attr):  # get_source, is_package, ... (inspect and linecache use them)
        return getattr(self._loader, attr)


def _initialized(module) -> bool:
    return module is not None and not getattr(getattr(module, "__spec__", None), "_initializing", False)


def flush() -> None:
    """Run callbacks for modules that were mid-import when registered and have finished since.

    Backend discovery imports this package from inside `import triton`, so some targets are still
    executing then; `_Finder.find_spec` calls this on subsequent imports once they finish."""
    for name in [n for n in _pending if _initialized(sys.modules.get(n))]:
        for fn in _pending.pop(name, []):
            _invoke(fn, sys.modules[name])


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
        _invoke(fn, module)
        return
    _pending.setdefault(name, []).append(fn)
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
