"""Part of the fork-test plugin (pytest_plugin): at every interpreter start of a test run, give core's
test modules the fork's helpers when they are imported. Active only with TRITON_INTEL_FORK_TEST_HELPERS=1."""
import importlib.util
import os
import sys

# Chain any pre-existing sitecustomize later on sys.path (e.g. from the venv or system).
_here = os.path.dirname(os.path.abspath(__file__))
for _p in sys.path:
    if os.path.abspath(_p or ".") == _here:
        continue
    _cand = os.path.join(_p, "sitecustomize.py")
    if os.path.isfile(_cand):
        _spec = importlib.util.spec_from_file_location("_chained_sitecustomize", _cand)
        if _spec and _spec.loader:
            _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        break

if os.environ.get("TRITON_INTEL_FORK_TEST_HELPERS") == "1":
    from fork_test_helpers import install

    install()
