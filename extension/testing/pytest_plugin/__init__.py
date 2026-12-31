"""pytest plugin for running the repository's test files on the official core + triton-intel.

The fork's test files import helpers the fork adds to core's `triton._internal_testing`. This plugin gives the
installed core's module those definitions, taken from the repository (see `fork_test_helpers.py`), so the test files
run unchanged. A fork-only name of another core module gets a stand-in that does what the installed core does; the
tests of that fork behaviour are then strict expected failures (`_EXPECTED_FAILURES`). So are the tests of other core
changes that only the fork has (`_CORE_GAPS`).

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

_PITCH = "upstream's TritonSemantic always checks for 16-byte strides (fork-only since #9198, core-delta.json)"
_DEBUG_INFO = "upstream's LLVMDILocalVariable.cpp has no array variables (fork-only since #9093, core-delta.json)"
# (test file, test, expected exception, reason): tests of fork-only core changes. Any other failure of the test, such as
# a wrong kernel result, still fails. An entry has to go once core has the change: the test then passes, which a strict
# expected failure reports as a failure.
_DUPLICATES = pytest.RaisesExc(AssertionError, match="^duplicate variables: ")
_CORE_GAPS = [
    ("test_block_io.py", "test_block_io_pitch_alignment_frontend[2540-4]", ValueError, _PITCH),
    ("test_block_io.py", "test_block_io_pitch_alignment_frontend[2541-4]", AssertionError, _PITCH),
    ("test_debuginfo.py", "test_tensor_variable_debuginfo[1]", _DUPLICATES, _DEBUG_INFO),
    ("test_debuginfo.py", "test_tensor_variable_debuginfo[16]", _DUPLICATES, _DEBUG_INFO),
]


def pytest_collection_modifyitems(config, items):
    used = stand_ins()
    for stand_in, (file, function, reason) in _EXPECTED_FAILURES.items():
        if stand_in not in used:
            continue
        for item in items:
            if item.path.name == file and getattr(item, "originalname", None) == function:
                item.add_marker(pytest.mark.xfail(reason=reason, raises=AssertionError, strict=True))
    for file, name, raises, reason in _CORE_GAPS:
        for item in items:
            if item.path.name == file and item.name == name:
                item.add_marker(pytest.mark.xfail(reason=reason, raises=raises, strict=True))
