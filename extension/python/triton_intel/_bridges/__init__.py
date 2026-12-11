"""Temporary bridges for core openings that are not in core yet.

Every bridge here is a monkeypatch of core with a guard that turns it off once core has the change:
e17 and e20 are openings of epic intel/intel-xpu-backend-for-triton#8042. `status()` reports which ones are
active; `TRITON_INTEL_DISABLE_BRIDGES=e20,...` switches individual bridges off (used to measure that each one
is necessary).

What the backend can do itself is in the backend, in both builds: the compile metadata load_binary needs and the
build flags a GRF retry selected (the launcher records them), host tensor descriptors specialized by the launcher
when core passes no key (off in tree), the kernel handle as an integer (Proton's metric kernels), the DRAM
bandwidth through core's formula, the descriptor flags without a specialization key, the AOT tools.
"""
from __future__ import annotations

import os

from ._hooks import after_import

NAMES = ("e17", "e20")
_status: dict[str, str] = {}


def _disabled(name: str) -> bool:
    return name in {s.strip() for s in os.environ.get("TRITON_INTEL_DISABLE_BRIDGES", "").split(",") if s.strip()}


def _run(name, installer, module=None):
    if _disabled(name):
        _status[name] = "disabled"
        return
    try:
        _status[name] = installer(module) if module is not None else installer()
    except Exception as e:  # a bridge must never break `import triton`; report it instead
        _status[name] = f"failed: {type(e).__name__}: {e}"


def install() -> None:
    from . import e17_bf16_dot as e17
    from . import e20_binary_artifacts as e20
    after_import("triton.compiler.compiler", lambda m: _run("e20", e20.install))
    after_import("triton.language.semantic", lambda m: _run("e17", e17.install, m))


def status() -> dict[str, str]:
    """Bridge name -> 'bridge' (active), 'core' (core has the opening), 'disabled', 'pending' or 'failed: ...'."""
    out = {name: "pending" for name in NAMES}
    out.update(_status)
    return out
