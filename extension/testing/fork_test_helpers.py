"""Give core's test modules the fork's test helpers, in every process of a test run.

The fork adds test helpers to core's `triton._internal_testing` (`is_xpu_<arch>`, `get_arch`, `run_in_process`,
...), and its test files import them from there. `install()` runs those definitions, taken from the repository's copy
of the module (every top-level definition the fork adds or changes, scripts/sources.py), inside the installed core's
module right after it is imported, or at once if it already is.
A few test files also import a fork-only name of another core module. For those, `install()` adds a stand-in that
does what the installed core does, never the fork's definition, which would hide the difference: `stand_ins()` lists
the ones in use, and pytest_plugin expects the tests of that fork behaviour to fail while they are.
Tests that run work in child processes (`run_in_process`, spawn start method) pickle functions by module name, so
the children need the same helpers: `sitecustomize.py` calls `install()` at every interpreter start of the run
(TRITON_INTEL_FORK_TEST_HELPERS=1).
A top-level module, so that importing it does not import the pytest_plugin package before pytest does.
"""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import os
import pathlib
import stat
import sys
import tempfile

_EXTENSION = pathlib.Path(__file__).resolve().parents[1]
_done: set[str] = set()
_helpers: dict[str, tuple[str, str]] | None = None


def _sources() -> dict[str, tuple[str, str]]:
    global _helpers
    if _helpers is None:
        spec = importlib.util.spec_from_file_location("_triton_intel_sources", _EXTENSION / "scripts" / "sources.py")
        sources = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sources)
        _helpers = sources.test_helpers()
    return _helpers


def _private_dir() -> pathlib.Path:
    """This user's directory for the helper files, which are executed: in a shared temporary directory it is
    created 0700 and refused if another user owns it or can write to it."""
    if not hasattr(os, "getuid"):  # Windows: the temporary directory is per user
        return pathlib.Path(tempfile.gettempdir()) / "triton-intel-test-helpers"
    d = pathlib.Path(tempfile.gettempdir()) / f"triton-intel-test-helpers-{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    st = d.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(f"{d} is not a private directory of this user (mode {stat.filemode(st.st_mode)}, "
                           f"owner {st.st_uid}); remove it")
    if st.st_mode & 0o077:
        os.chmod(d, 0o700)
        st = d.lstat()
        if st.st_mode & 0o022:
            raise RuntimeError(f"{d} is not a private directory of this user (mode {stat.filemode(st.st_mode)}, "
                               f"owner {st.st_uid}); remove it")
    return d


def _helper_file(name: str, src: str, text: str) -> pathlib.Path:
    """The helpers as a real file: Triton's @jit and @constexpr_function read their functions' source with inspect,
    which needs one. Keyed by content, so every process of a run (and of later runs) shares it."""
    text = f"# The fork's test helpers for {name}, from {src} (extension/testing/fork_test_helpers.py)\n" + text
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    path = _private_dir() / digest / (name.replace(".", "_") + ".py")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        try:
            os.replace(tmp, path)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            if not path.exists():
                raise
    return path


def _apply(name, module):
    if name in _done:
        return
    _done.add(name)
    for attr, stand_in in _STAND_INS.get(name, {}).items():
        if not hasattr(module, attr):  # retires once core has the name
            setattr(module, attr, stand_in)
            _stand_ins_used.add(f"{name}.{attr}")
    if name not in _HELPER_MODULES:
        return
    src, text = _sources()[name]
    path = _helper_file(name, src, text)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)


class _Loader(importlib.abc.Loader):

    def __init__(self, loader, name):
        self._loader, self._name = loader, name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _apply(self._name, module)

    def __getattr__(self, attr):
        return getattr(self._loader, attr)


def _warmup_pool_env_vars():
    """Stand-in for the fork's `triton._compile_warmup_pool._cache_invalidating_env_vars`: what this core's warm-up
    pool hands its workers with each task (`ProcessPoolWarmupDispatcher.dispatch`), core's cache-invalidating env vars
    that are set. The fork's pool adds each backend's (#9160)."""
    from triton._C.libtriton import get_cache_invalidating_env_vars

    return dict(get_cache_invalidating_env_vars())


_HELPER_MODULES = ("triton._internal_testing", )
# {core module: {fork-only name the repository's test files import: stand-in}}
_STAND_INS = {"triton._compile_warmup_pool": {"_cache_invalidating_env_vars": _warmup_pool_env_vars}}
_stand_ins_used: set[str] = set()
_MODULES = (*_HELPER_MODULES, *_STAND_INS)


def stand_ins() -> frozenset[str]:
    """The stand-ins in use in this process, as `module.name`."""
    return frozenset(_stand_ins_used)


class _Finder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _MODULES or fullname in _done:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _Loader(spec.loader, fullname)
                return spec
        return None


def install() -> None:
    for name in _MODULES:
        module = sys.modules.get(name)
        if module is not None and not getattr(getattr(module, "__spec__", None), "_initializing", False):
            _apply(name, module)
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
