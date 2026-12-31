"""Intel XPU backend for Triton, shipped next to an unmodified Triton core.

Core discovers the backend through the `triton.backends` entry point (`intel = triton_intel.backend`) and imports
`triton_intel.backend.compiler` and `triton_intel.backend.driver`: the repository's third_party/intel/backend,
unchanged. Importing this package first also:

* provides the fork's public Python names that live in core's tree in the fork (`_compat`),
* installs the temporary bridges for core openings not in core yet (`_bridges`),
* registers the XPU Proton profiler with core's profiler, if both are present.

Nothing here may raise during `import triton`: core imports every installed backend at that point,
so a failure would break Triton for every backend in the environment. Nothing here changes core unless
it is the core this package was built against:

* a `triton` with the backend inside (e.g. this repository's own wheel) also registers a backend named
  `intel`, and core keeps the one whose entry point it reads last: this package then serves that in-tree
  backend under its own name and does nothing else (`IN_TREE_BACKEND`);
* on another build of the supported core the backend disables itself, with the reason (`CORE_MISMATCH`,
  `NATIVE_ERROR`). A core of another Triton release can fail earlier: core's discovery imports the backend's
  compiler and driver modules, which use that release's Python API.
"""
import ctypes as _ctypes
import os as _os
import warnings as _warnings

from . import _native

_HERE = _os.path.dirname(_os.path.abspath(__file__))

IN_TREE_BACKEND = _native.in_tree_backend()
CORE_MISMATCH = None if IN_TREE_BACKEND else _native.core_mismatch()

if IN_TREE_BACKEND:
    _native.serve_in_tree_backend(IN_TREE_BACKEND)
elif CORE_MISMATCH is None:
    from . import _bridges, _compat
    _compat.install()
    _bridges.install()

# Why the C++ backend is disabled, or None; evaluated eagerly here (and checked before loading Proton).
NATIVE_ERROR = None if IN_TREE_BACKEND else _native.error()


def _load_proton_backend():
    """libproton_xpu registers the XPU profiler with core's libproton when loaded (runtime registration). The fork
    compiles the same profiler into core's libproton instead."""
    if IN_TREE_BACKEND or NATIVE_ERROR or _os.environ.get("TRITON_INTEL_DISABLE_PROTON") == "1":
        return None
    lib = _os.path.join(_HERE, "libproton_xpu" + (".dll" if _os.name == "nt" else ".so"))
    if not _os.path.exists(lib):
        return None
    try:
        handle = _ctypes.CDLL(lib, mode=getattr(_ctypes, "RTLD_GLOBAL", 0))
    except OSError as e:  # e.g. core built without proton
        _warnings.warn(f"triton_intel: XPU profiler not loaded: {e}", RuntimeWarning, stacklevel=2)
        return None
    if _os.name == "nt":  # no load-time constructor there
        handle.proton_xpu_register()
    return handle


_proton = _load_proton_backend()


def bridges():
    """Which temporary bridges are active (see triton_intel/_bridges)."""
    from . import _bridges
    if IN_TREE_BACKEND or CORE_MISMATCH:
        return {name: "not installed" for name in _bridges.NAMES}
    return _bridges.status()
