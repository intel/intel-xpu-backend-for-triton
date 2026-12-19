"""The fork's public Python surface, provided without changing core.

The fork defines these inside core's own package tree; PyTorch and the fork's users rely on them:

| name | used by |
| --- | --- |
| `triton.runtime.errors.IntelGPUError` | PyTorch Inductor (`triton_compat.py`, autotuner skips configs that raise it) |
| `triton.language.extra.intel` (`libdevice`, ...) | PyTorch's Triton kernel tests, user kernels |
| `triton.experimental.gluon.language.intel` (`IntelDPASLayout`) | Gluon kernels |
| `triton.knobs.intel` | the fork's tests and users |
| `triton.backends.intel` | the fork's tests and users importing the backend by its in-tree path |

Language and Gluon modules are loaded under the fork's module names (their code paths are looked up
by name, e.g. core's Gluon bindings import `triton.experimental.gluon.language.intel._layouts`),
from the files in this package. `triton.backends.intel` is an alias of the backend, `triton_intel.backend`.

Monkeypatches: injecting names into core modules is a monkeypatch; see #8313. The Gluon layout hook
(`GluonOpBuilder.get_gluon_layout_from_tensor`, or core's converter registry when it has one) replaces the DPAS
branch the fork adds to core's `layoutToGluon` (python/src/gluon_ir.cc). `triton.knobs.intel` is set by the
backend itself (third_party/intel/backend/__init__.py), in both builds. `IntelGPUError` is the backend's
(`errors.py`); its deprecated alias `triton.runtime.errors.IntelGPUError` is core's in tree (#8472) and set here
out of tree, until PyTorch imports it from the backend.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import os
import sys

from .._hooks import after_import

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FILE_ALIASES = {
    "triton.language.extra.intel": os.path.join(_HERE, "language", "intel"),
    "triton.experimental.gluon.language.intel": os.path.join(_HERE, "gluon"),
}
_MODULE_ALIASES = {"triton.backends.intel": "triton_intel.backend"}


class _AliasLoader(importlib.abc.Loader):

    def __init__(self, real_name):
        self.real_name = real_name

    def create_module(self, spec):
        module = importlib.import_module(self.real_name)
        self.real_spec = module.__spec__
        return module

    def get_code(self, fullname):
        # runpy (`python -m triton.backends.intel.<module>`) runs the real module's code
        return importlib.util.find_spec(self.real_name).loader.get_code(self.real_name)

    def exec_module(self, module):
        # The import system has just set the alias spec on the shared module object; with it,
        # every relative import inside the module warns that __package__ != __spec__.parent.
        module.__spec__ = self.real_spec


class _AliasFinder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):
        for alias, root in _FILE_ALIASES.items():
            if fullname == alias:
                return importlib.util.spec_from_file_location(fullname, os.path.join(root, "__init__.py"),
                                                              submodule_search_locations=[root])
        for alias, real in _MODULE_ALIASES.items():
            if fullname == alias or fullname.startswith(alias + "."):
                real_name = real + fullname[len(alias):]
                real_spec = importlib.util.find_spec(real_name)
                if real_spec is None:
                    return None
                # runpy runs a package's __main__ and takes __file__ and sys.argv[0] from the spec
                return importlib.util.spec_from_loader(fullname, _AliasLoader(real_name), origin=real_spec.origin,
                                                       is_package=real_spec.submodule_search_locations is not None)
        return None


def _attach(parent_name, child, module):
    parent = sys.modules.get(parent_name)
    if parent is not None:
        setattr(parent, child, module)


def _language_extra(extra):
    intel = importlib.import_module("triton.language.extra.intel")
    extra.intel = intel


def _gluon_language(ttgl):
    from .. import _bridges, _native
    if _native.error():  # the Gluon Intel modules use the C++ part
        return
    ttgl.intel = importlib.import_module("triton.experimental.gluon.language.intel")
    _bridges.install_gluon_dpas_layout()


def _backend_names(backend):
    _attach("triton.backends", "intel", backend)
    sys.modules.setdefault("triton.backends.intel", backend)


def _intel_gpu_error(backend_errors):
    # Importing the backend from a core-errors callback can re-enter backend discovery during import triton.
    errors = sys.modules["triton.runtime.errors"]
    if not hasattr(errors, "IntelGPUError"):
        errors.IntelGPUError = backend_errors.IntelGPUError


def install() -> None:
    # Core first: when this package is imported before triton, `import triton` imports the backend, which must not
    # start from inside this function.
    import triton  # noqa: F401

    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
    after_import("triton_intel.backend", _backend_names)
    after_import("triton_intel.backend.errors", _intel_gpu_error)
    after_import("triton.language.extra", _language_extra)
    after_import("triton.experimental.gluon.language", _gluon_language)
