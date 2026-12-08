"""The backend's C++ module: `libtriton.intel` in tree, `_C_intel` next to this file when the backend is a package of
its own. If that one cannot be loaded, `intel` is None and `error` says why, so `import triton` keeps working."""
import functools
import hashlib
import os
import sys

from triton._C import libtriton

intel = getattr(libtriton, "intel", None)
in_libtriton = intel is not None
error = None
if intel is None:
    try:
        from . import _C_intel as intel
    except ImportError as e:
        error = f"{type(e).__name__}: {e}"


@functools.lru_cache(maxsize=None)
def code_key() -> str:
    """The backend's code, for its compile-cache key: core's own key (`triton_key`) covers triton's package and
    libtriton, so nothing in the in-tree build; a hash of the package that ships the backend otherwise."""
    if in_libtriton:
        return ""
    top_pkg = (__package__ or "").partition(".")[0]
    if top_pkg and top_pkg != "triton":
        pkg_file = getattr(sys.modules.get(top_pkg), "__file__", None) or __file__
        root = os.path.realpath(os.path.dirname(os.path.abspath(pkg_file)))
    else:
        root = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if name.endswith((".py", ".c", ".cpp", ".h", ".so", ".pyd", ".dll", ".bc")):
                path = os.path.join(dirpath, name)
                h.update(os.path.relpath(path, root).encode())
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
    return "-" + h.hexdigest()[:16]
