import importlib
import subprocess
import sys
import sysconfig
from pathlib import Path

import triton


def _backend_pkg() -> str:
    return triton.backends.backends["intel"].compiler.__module__.rsplit(".", 1)[0]


def test_intel_knobs_owned_by_backend_and_default_path():
    pkg = _backend_pkg()
    backend_knobs = importlib.import_module(f"{pkg}.knobs")

    assert isinstance(triton.knobs.intel, backend_knobs.intel_knobs)

    exe = sysconfig.get_config_var("EXE") or ""
    expected_default = (Path(backend_knobs.__file__).parent / "bin" / f"spirv-dis{exe}").resolve()
    actual_default = Path(triton.knobs.intel.knob_descriptors["spirv_dis"].default_path).resolve()
    assert actual_default == expected_default


def test_intel_knobs_scope_and_fresh_knobs(fresh_knobs, monkeypatch):
    pkg = _backend_pkg()
    backend_knobs = importlib.import_module(f"{pkg}.knobs")
    compiler_mod = importlib.import_module(f"{pkg}.compiler")

    # fresh_knobs replaces triton.knobs.intel with a fresh reset copy rather than mutating _intel in place.
    assert triton.knobs.intel is not backend_knobs._intel

    monkeypatch.setenv("TRITON_INTEL_DISABLE_IGC_OPT", "1")
    assert triton.knobs.intel.disable_igc_opt is True

    with triton.knobs.intel.scope():
        triton.knobs.intel.disable_igc_opt = False
        assert triton.knobs.intel.disable_igc_opt is False
        triton.knobs.intel.enable_code_sinking = True
        assert compiler_mod.XPUOptions().code_sinking is True
    assert triton.knobs.intel.disable_igc_opt is True
    assert compiler_mod.XPUOptions().code_sinking is False

    # Re-calling install() must not overwrite fresh_knobs's copy with the original singleton.
    current = triton.knobs.intel
    backend_knobs.install()
    assert triton.knobs.intel is current


def test_intel_knobs_fresh_process_import_order(tmp_path):
    pkg = _backend_pkg()
    # In tree Python always imports `triton` before `triton.backends.intel`; out of tree `<pkg>` lives
    # outside `triton.*`, so the last four cases exercise importing the backend before `triton`.
    for code in (
            "import triton; assert hasattr(triton.knobs, 'intel')",
            "from triton import knobs; assert hasattr(knobs, 'intel')",
            "import triton.knobs; assert hasattr(triton.knobs, 'intel')",
            "from triton.knobs import intel; assert intel is not None",
            f"import {pkg}; import triton; assert hasattr(triton.knobs, 'intel')",
            f"import {pkg}.knobs; import triton; assert hasattr(triton.knobs, 'intel')",
            f"import {pkg}.compiler; import triton; assert hasattr(triton.knobs, 'intel')",
    ):
        res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"failed for {code!r}: {res.stderr}"

    # The SPIR-V probe worker runs `python -m <pkg>._spirv_probe_worker`, importing the backend package before triton.
    # Passing a non-integer device id verifies module import succeeds and execution reaches main().
    res = subprocess.run(
        [sys.executable, "-m", f"{pkg}._spirv_probe_worker", "nonexistent_lib", "nonexistent_probe"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "ValueError" in res.stderr and "nonexistent_probe" in res.stderr, (
        f"probe worker failed before main(): {res.stderr}")
