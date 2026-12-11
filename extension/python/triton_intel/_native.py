"""Whether the C++ part of this package can be used with the installed core.

`_C_intel` links libtriton's C++ symbols, which have no stable ABI, so it is only valid with the libtriton it was
built against (`core_mismatch`). The backend imports its C++ module as `triton_intel.backend._C_intel`, which loads
`triton_intel._C_intel` through `load()` only after that check, and otherwise fails with the reason as an
ImportError: the backend (its native.py) then disables itself instead of failing `import triton`, inside which
core imports every installed backend.

This module imports nothing from `triton` at import time: core imports `triton_intel.backend.compiler` while
`triton` (and possibly this package) is still initializing.
"""
import importlib
import importlib.util
import os
import sys
import warnings


def _libtriton():
    spec = importlib.util.find_spec("triton")  # does not import triton
    for d in (spec.submodule_search_locations or []) if spec else []:
        c = os.path.join(d, "_C")
        if os.path.isdir(c):
            for name in sorted(os.listdir(c)):
                if name.startswith("libtriton") and name.endswith((".so", ".pyd")):
                    return os.path.join(c, name)
    return None


def in_tree_backend():
    """The installed triton's own `intel` backend (its directory), when that triton is a build with the backend
    inside, e.g. this repository's in-tree wheel; None for a core without it."""
    spec = importlib.util.find_spec("triton")  # does not import triton
    for d in (spec.submodule_search_locations or []) if spec else []:
        backend = os.path.join(d, "backends", "intel")
        if os.path.isfile(os.path.join(backend, "compiler.py")) and os.path.isfile(os.path.join(backend, "driver.py")):
            return backend
    return None


def serve_in_tree_backend(path):
    """Make this package's backend modules the in-tree backend's: whichever of the two `intel` entry points core
    keeps, it gets the backend that belongs to the installed core."""
    warnings.warn(
        f"triton_intel: not used, the installed triton already contains the Intel XPU backend ({path}); "
        "that backend is used. Uninstall triton-intel to remove this warning.", RuntimeWarning, stacklevel=3)
    # the package too, so that this package's copy of the backend (its __init__ installs knobs.intel and
    # IntelGPUError) never runs next to the in-tree one
    sys.modules[f"{__package__}.backend"] = importlib.import_module("triton.backends.intel")
    for name in ("compiler", "driver"):
        sys.modules[f"{__package__}.backend.{name}"] = importlib.import_module(f"triton.backends.intel.{name}")


def core_mismatch():
    """None when libtriton is the one this package was built against. Compared by the library's build identity
    (`_fingerprint`); TRITON_INTEL_STRICT_CORE_CHECK=1 compares its sha256; TRITON_INTEL_SKIP_CORE_CHECK=1 skips."""
    if os.environ.get("TRITON_INTEL_SKIP_CORE_CHECK") == "1":
        return None
    try:
        from . import _core_pin
    except ImportError:  # running from a source tree
        return None
    lib = _libtriton()
    if lib is None:
        return "no libtriton found"
    expected = getattr(_core_pin, "CORE_LIBTRITON_IDENTITY", "")
    if expected and os.environ.get("TRITON_INTEL_STRICT_CORE_CHECK") != "1":
        from ._fingerprint import identity
        found = identity(lib)
        return None if found == expected else f"libtriton {found} != {expected}"
    import hashlib
    h = hashlib.sha256()
    with open(lib, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    digest, expected = h.hexdigest(), _core_pin.CORE_LIBTRITON_SHA256
    return None if digest == expected else f"libtriton sha256 {digest[:12]} != {expected[:12]}"


_UNSET = object()
_error = _UNSET


def error():
    """Why the C++ part cannot be used, or None; computed once, warned once."""
    global _error
    if _error is _UNSET:
        mismatch = core_mismatch()
        if mismatch:
            _error = f"built against a different Triton core ({mismatch})"
        else:
            try:
                from triton._C import libtriton  # noqa: F401  (first: _C_intel links against it)
                importlib.import_module(f"{__package__}._C_intel")
                _error = None
            except (ImportError, OSError) as e:
                _error = f"{type(e).__name__}: {e}"
        if _error:
            warnings.warn(f"triton_intel: the XPU backend is disabled: {_error}", RuntimeWarning, stacklevel=3)
    return _error


def load():
    """The C++ module, or ImportError with the reason it cannot be used."""
    if (reason := error()) is not None:
        raise ImportError(f"triton_intel: {reason}")
    return sys.modules[f"{__package__}._C_intel"]
