import importlib
import sys
import warnings

import triton  # noqa: F401  (loads the backend and its aliases)


def test_alias_import_keeps_the_real_spec():
    # Importing a backend module by the fork's in-tree path returns the real module and must leave its spec
    # alone: with the alias spec, every relative import inside the module raised an ImportWarning.
    import triton_intel.backend.driver as real
    alias = importlib.import_module("triton.backends.intel.driver")
    assert alias is real
    assert real.__spec__.name == "triton_intel.backend.driver"
    assert sys.modules["triton.backends.intel.driver"] is real
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec("from . import native", dict(vars(real)))
    assert not caught, [str(w.message) for w in caught]


def test_fork_names():
    from triton.backends.intel.errors import IntelGPUError
    from triton.language.extra.intel import libdevice
    import triton.knobs as knobs
    from triton.backends.intel import compiler
    assert issubclass(IntelGPUError, Exception)
    assert hasattr(libdevice, "fast_dividef") or hasattr(libdevice, "pow")
    assert knobs.intel is not None
    assert compiler.__spec__.name == "triton_intel.backend.compiler"


def test_core_identity_check_is_cheap():
    # The import-time check compares the libtriton build identity recorded at build time, without hashing
    # the library (which cost about a second per import).
    import glob
    import os
    import time
    import triton_intel
    from triton_intel import _core_pin, _fingerprint
    lib = [
        p for p in glob.glob(os.path.join(os.path.dirname(triton.__file__), "_C", "libtriton*"))
        if p.endswith((".so", ".pyd"))
    ][0]
    t0 = time.perf_counter()
    found = _fingerprint.identity(lib)
    assert time.perf_counter() - t0 < 0.05
    assert found == _core_pin.CORE_LIBTRITON_IDENTITY
    assert triton_intel.CORE_MISMATCH is None


def test_all_bridges_report_active_or_core():
    import triton.compiler.compiler  # noqa: F401
    import triton.experimental.gluon.language  # noqa: F401
    import triton.language.semantic  # noqa: F401
    import triton_intel

    status = triton_intel.bridges()
    assert set(status) == {"bf16_dot", "binary_artifacts", "gluon_dpas_layout"}
    for name, state in status.items():
        assert state in ("bridge", "core", "bridge (override only)"), f"{name}: {state}"


def test_alias_spec_matches_the_real_one():
    # runpy (`python -m triton.backends.intel.<package>`) reads both from the spec found before the import
    import importlib.util
    from triton_intel._compat import _AliasFinder

    alias = _AliasFinder().find_spec("triton.backends.intel.tools")
    real = importlib.util.find_spec("triton_intel.backend.tools")
    assert alias is not None and real is not None
    assert alias.submodule_search_locations is not None
    assert alias.origin == real.origin
