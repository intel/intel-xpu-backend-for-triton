"""The backend's C++ module as its native.py imports it when the backend is not part of libtriton.

Installed next to the repository's backend files (third_party/intel/backend) by the extension's build: it loads
the package's `triton_intel._C_intel` only on the core that module was built against (`triton_intel._native`), and
otherwise raises ImportError with the reason, which disables the backend.
"""
import sys

from .. import _native

sys.modules[__name__] = _native.load()
