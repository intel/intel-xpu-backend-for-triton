"""pytest plugin for running the repository's test files on the official core + triton-intel.

The fork's test files import helpers the fork adds to core's `triton._internal_testing`. This plugin gives the
installed core's module those definitions, taken from the repository (see `fork_test_helpers.py`), so the test files
run unchanged.

Use: this directory's parent (extension/testing) on `PYTHONPATH`, `PYTEST_PLUGINS=pytest_plugin` and
`TRITON_INTEL_FORK_TEST_HELPERS=1` (the latter makes `sitecustomize.py` do the same in the processes tests start).
Test infrastructure only: the wheel does not ship it, and nothing outside a test run changes.
"""
from fork_test_helpers import install

install()
