"""pytest plugin for running the repository's test files on the official core + triton-intel.

The fork's test files import helpers the fork adds to core's `triton._internal_testing`. This plugin gives the
installed core's module those definitions, taken from the repository (see `fork_test_helpers.py`), so the test files
run unchanged. A fork-only name of another core module gets a stand-in that does what the installed core does; the
tests of that fork behaviour are then strict expected failures (`_EXPECTED_FAILURES`).

Use: this directory's parent (extension/testing) on `PYTHONPATH`, `PYTEST_PLUGINS=pytest_plugin` and
`TRITON_INTEL_FORK_TEST_HELPERS=1` (the latter makes `sitecustomize.py` do the same in the processes tests start).
Test infrastructure only: the wheel does not ship it, and nothing outside a test run changes.
"""
import pytest

from fork_test_helpers import install, stand_ins

install()

# {stand-in: (test file, test function, reason)}: tests of fork-only core behaviour, failing while the stand-in is used
_EXPECTED_FAILURES = {
    "triton._compile_warmup_pool._cache_invalidating_env_vars":
    ("test_knob_cache_key.py", "test_knob_env_var_is_cache_invalidating",
     "upstream's warm-up pool hands its workers core's cache-invalidating env vars only, not the backend's "
     "(fork-only since #9160, core-delta.json)"),
}


def pytest_collection_modifyitems(config, items):
    used = stand_ins()
    for stand_in, (file, function, reason) in _EXPECTED_FAILURES.items():
        if stand_in not in used:
            continue
        for item in items:
            if item.path.name == file and getattr(item, "originalname", None) == function:
                item.add_marker(pytest.mark.xfail(reason=reason, raises=AssertionError, strict=True))
