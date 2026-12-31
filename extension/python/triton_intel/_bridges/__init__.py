"""Temporary bridges for core openings that are not in core yet.

Every bridge here is a monkeypatch of core with a guard that turns it off once core has the change:
bf16_dot (#8264), binary_artifacts (#8263) and gluon_dpas_layout (#8384) are openings of epic
intel/intel-xpu-backend-for-triton#8042. `status()` reports which ones are active.
"""
from __future__ import annotations

import warnings

from .._hooks import after_import

NAMES = ("bf16_dot", "binary_artifacts", "gluon_dpas_layout")
_status: dict[str, str] = {}


def _run(name, installer, *args):
    try:
        _status[name] = installer(*args)
    except Exception as e:  # noqa: BLE001  # never break `import triton`
        _status[name] = f"failed: {type(e).__name__}: {e}"
        warnings.warn(f"triton_intel: bridge {name} failed: {type(e).__name__}: {e}", RuntimeWarning, stacklevel=2)


def install_gluon_dpas_layout() -> None:
    from . import gluon_dpas_layout
    _run("gluon_dpas_layout", gluon_dpas_layout.install)


def install() -> None:
    from . import bf16_dot
    from . import binary_artifacts
    after_import("triton.compiler.compiler", lambda m: _run("binary_artifacts", binary_artifacts.install))
    after_import("triton.language.semantic", lambda m: _run("bf16_dot", bf16_dot.install, m))


def status() -> dict[str, str]:
    """Bridge name -> 'bridge' (active), 'core' (core has the opening), 'pending' or 'failed: ...'."""
    out = {name: "pending" for name in NAMES}
    out.update(_status)
    return out
