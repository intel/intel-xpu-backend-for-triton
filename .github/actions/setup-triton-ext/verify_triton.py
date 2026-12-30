"""Fail unless the installed Triton is the out-of-tree extension. Prints what is installed as NAME=value lines."""
import importlib.metadata
import os

import triton
from triton.backends.intel import native
from triton_intel import _core_pin

assert not native.in_libtriton and native.intel is not None, (
    f"Expected out-of-tree Intel extension, got in_libtriton={native.in_libtriton}, intel={native.intel}")
print("TRITON_OUT_OF_TREE=1")
print(f"TRITON_UPSTREAM_COMMIT_ID={_core_pin.CORE_COMMIT}")
# The package version names the commit, triton.__version__ does not
print(f"TRITON_VERSION={importlib.metadata.version('triton')}")
print(f"TRITON_INTEL_VERSION={importlib.metadata.version('triton-intel')}")
print(f"TRITON_PATH={os.path.dirname(triton.__file__)}")
