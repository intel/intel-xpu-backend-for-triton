"""Part of the fork-test plugin (pytest_plugin): at every interpreter start of a test run, give core's
test modules the fork's helpers when they are imported. Active only with TRITON_INTEL_FORK_TEST_HELPERS=1."""
import os

if os.environ.get("TRITON_INTEL_FORK_TEST_HELPERS") == "1":
    from fork_test_helpers import install

    install()
