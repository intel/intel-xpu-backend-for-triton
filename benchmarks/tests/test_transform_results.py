import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR))
import transform_results  # noqa: E402  # pylint: disable=wrong-import-position


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_report = _load_module("build_report", BENCHMARKS_DIR / "triton_kernels_benchmark" / "build_report.py")
e2e_flex_transform = _load_module("e2e_flex_transform",
                                  BENCHMARKS_DIR / "third_party" / "e2e-flex_attention" / "transform_results.py")

# Raw results in the format written by Mark.run for a two-provider (load vs descriptor) benchmark.
DESCRIPTOR_CSV = """
N,load-GB/s,load-GB/s-min,load-GB/s-max,descriptor-GB/s,descriptor-GB/s-min,descriptor-GB/s-max,load-CV,descriptor-CV,datetime,run_counter
1024,100.5,99.0,101.0,110.5,109.0,111.0,0.01,0.02,2026-10-02 10:00:00.000000,1
4096,200.5,199.0,201.0,210.5,209.0,211.0,0.01,0.02,2026-10-02 10:00:00.000000,1
"""
# Three providers and a TFlops metric.
ROW_LIMIT_CSV = """
G,N,small_groups,load_masked-TFlops,load_unmasked-TFlops,descriptor-TFlops,datetime,run_counter
8,512,0,1.5,2.5,3.5,2026-10-02 10:00:00.000000,1
"""


def _write(tmp_path, text, name="raw.csv"):
    path = tmp_path / name
    path.write_text(text.lstrip())
    return str(path)


def _host_env(monkeypatch):
    monkeypatch.setenv("GPU_DEVICE", "Intel(R) Graphics [0xe20b]")
    monkeypatch.setenv("AGAMA_VERSION", "1234")


def test_infer_param_cols_skips_metrics_and_bookkeeping(tmp_path):
    assert transform_results.infer_param_cols(_write(tmp_path, DESCRIPTOR_CSV)) == ["N"]
    assert transform_results.infer_param_cols(_write(tmp_path, ROW_LIMIT_CSV)) == ["G", "N", "small_groups"]


def test_descriptor_report_has_one_row_per_provider_and_shape(tmp_path, monkeypatch):
    _host_env(monkeypatch)
    path = _write(tmp_path, DESCRIPTOR_CSV)
    df = transform_results.parse_csv(path, "pr-7247", "descriptor", "copy-1d", transform_results.infer_param_cols(path))
    assert len(df) == 4
    assert set(df["compiler"]) == {"load", "descriptor"}
    assert set(df["value_name"]) == {"gbps"}
    assert set(df["benchmark_group"]) == {"descriptor"}
    assert set(df["benchmark"]) == {"copy-1d"}
    assert set(df["tag"]) == {"pr-7247"}
    assert set(df["agama_version"]) == {"1234"}
    descriptor = df[df["compiler"] == "descriptor"].sort_values("value")
    assert list(descriptor["value"]) == [110.5, 210.5]
    assert [json.loads(p) for p in descriptor["params"]] == [{"N": 1024}, {"N": 4096}]


def test_row_limit_report_keeps_three_providers(tmp_path, monkeypatch):
    _host_env(monkeypatch)
    path = _write(tmp_path, ROW_LIMIT_CSV)
    df = transform_results.parse_csv(path, "ci", "descriptor", "grouped-matmul-row-limit",
                                     transform_results.infer_param_cols(path))
    assert dict(zip(df["compiler"], df["value"])) == {"load_masked": 1.5, "load_unmasked": 2.5, "descriptor": 3.5}
    assert set(df["value_name"]) == {"tflops"}


def test_existing_compilers_still_match(tmp_path, monkeypatch):
    _host_env(monkeypatch)
    path = _write(
        tmp_path, """
input_type,triton-time_us,pytorch-time_us,datetime,run_counter
fp32,5.0,6.0,2026-10-02 10:00:00.000000,1
""")
    df = transform_results.parse_csv(path, "", "overhead", "launch-overhead", ["input_type"])
    assert dict(zip(df["compiler"], df["value"])) == {"triton": 5.0, "pytorch": 6.0}
    assert "comment" not in df.columns


def _mock_triton_mode(monkeypatch, *, in_libtriton: bool, intel_loaded: bool = True, core_commit: str = "",
                      core_version: str = ""):
    native_mod = types.ModuleType("triton.backends.intel.native")
    native_mod.in_libtriton = in_libtriton
    native_mod.intel = object() if intel_loaded else None
    intel_mod = types.ModuleType("triton.backends.intel")
    intel_mod.native = native_mod
    backends_mod = types.ModuleType("triton.backends")
    backends_mod.intel = intel_mod
    triton_mod = types.ModuleType("triton")
    triton_mod.backends = backends_mod
    monkeypatch.setitem(sys.modules, "triton", triton_mod)
    monkeypatch.setitem(sys.modules, "triton.backends", backends_mod)
    monkeypatch.setitem(sys.modules, "triton.backends.intel", intel_mod)
    monkeypatch.setitem(sys.modules, "triton.backends.intel.native", native_mod)

    core_pin_mod = types.ModuleType("triton_intel._core_pin")
    if core_commit:
        core_pin_mod.CORE_COMMIT = core_commit
    if core_version:
        core_pin_mod.CORE_VERSION = core_version
    triton_intel_mod = types.ModuleType("triton_intel")
    triton_intel_mod._core_pin = core_pin_mod  # pylint: disable=protected-access
    monkeypatch.setitem(sys.modules, "triton_intel", triton_intel_mod)
    monkeypatch.setitem(sys.modules, "triton_intel._core_pin", core_pin_mod)


@pytest.fixture(autouse=True)
def _default_in_tree_mode(monkeypatch):
    _mock_triton_mode(monkeypatch, in_libtriton=True)


def test_resolve_compiler_in_tree_and_out_of_tree(monkeypatch):
    _mock_triton_mode(monkeypatch, in_libtriton=True, core_version="3.9.0+gitdeadbeef")
    for name in ("triton", "triton-td", "descriptor", "load", "load_masked", "load_unmasked", "onednn", "sycl-tla"):
        assert transform_results.resolve_compiler(name) == name
    assert transform_results.extension_comment() == ""

    _mock_triton_mode(monkeypatch, in_libtriton=False, intel_loaded=False, core_commit="abcdef0123456789")
    assert not transform_results.is_intel_extension()
    assert transform_results.resolve_compiler("triton") == "triton"
    assert transform_results.extension_comment() == ""

    # Older in-tree Triton builds (before #9160) have no in_libtriton attribute on native.
    legacy_native = types.ModuleType("triton.backends.intel.native")
    legacy_native.intel = object()
    monkeypatch.setitem(sys.modules, "triton.backends.intel.native", legacy_native)
    sys.modules["triton.backends.intel"].native = legacy_native
    assert not transform_results.is_intel_extension()
    assert transform_results.resolve_compiler("triton") == "triton"

    _mock_triton_mode(monkeypatch, in_libtriton=False, core_commit="abcdef0123456789")
    assert transform_results.resolve_compiler("triton") == "triton-ext"
    assert transform_results.resolve_compiler("triton-ext") == "triton-ext"
    assert transform_results.resolve_compiler("triton-td") == "triton-ext-td"
    assert transform_results.resolve_compiler("triton-ext-td") == "triton-ext-td"
    assert transform_results.resolve_compiler("descriptor") == "descriptor-ext"
    assert transform_results.resolve_compiler("descriptor-ext") == "descriptor-ext"
    assert transform_results.resolve_compiler("load") == "load-ext"
    assert transform_results.resolve_compiler("load_masked") == "load_masked-ext"
    assert transform_results.resolve_compiler("load_unmasked") == "load_unmasked-ext"
    assert transform_results.resolve_compiler("onednn") == "onednn"
    assert transform_results.resolve_compiler("sycl-tla") == "sycl-tla"
    assert transform_results.resolve_compiler("pytorch") == "pytorch"
    assert transform_results.extension_comment() == "upstream=abcdef012345"


def test_out_of_tree_reports_set_compiler_and_upstream_comment(tmp_path, monkeypatch):
    _host_env(monkeypatch)
    _mock_triton_mode(monkeypatch, in_libtriton=False, core_version="3.9.0+gitaf075062")

    long_path = _write(
        tmp_path, """
input_type,triton-time_us,triton-td-time_us,pytorch-time_us,descriptor-GB/s,datetime,run_counter
fp32,5.0,4.0,6.0,120.0,2026-10-02 10:00:00.000000,1
""")
    long_df = transform_results.parse_csv(long_path, "ci", "sglang", "scaled-mm", ["input_type"])
    assert dict(zip(long_df["compiler"], long_df["value"])) == {
        "triton-ext": 5.0,
        "triton-ext-td": 4.0,
        "pytorch": 6.0,
        "descriptor-ext": 120.0,
    }
    assert set(long_df["comment"]) == {"upstream=3.9.0+gitaf075062"}

    wide_src = _write(
        tmp_path,
        "M,N,K,Triton-TFlops,Triton-GB/s,datetime,run_counter\n"
        "1024,1024,1024,42.5,300.0,2026-10-02 10:00:00.000000,1\n",
        name="wide.csv",
    )
    wide_out = tmp_path / "wide-report.csv"
    build_report.build_report(
        build_report.PassedArgs(
            source=wide_src,
            target=str(wide_out),
            param_cols="M,N,K",
            benchmark="gemm",
            compiler="triton",
            tflops_col="Triton-TFlops",
            hbm_col="Triton-GB/s",
            tag="ci",
        ))
    wide_df = pd.read_csv(wide_out)
    assert list(wide_df["compiler"]) == ["triton-ext"]
    assert list(wide_df["comment"]) == ["upstream=3.9.0+gitaf075062"]

    e2e_log = _write(
        tmp_path,
        "Prompt size: 1024\n"
        "inference-latency: 1.25 sec.\n"
        "first-token-latency: 0.25 sec.\n",
        name="e2e.log",
    )
    e2e_df = e2e_flex_transform.parse_llm_log(e2e_log, "ci", "llama", 32, 1)
    assert set(e2e_df["compiler"]) == {"triton-ext"}
    assert set(e2e_df["comment"]) == {"upstream=3.9.0+gitaf075062"}


@pytest.mark.parametrize("benchmarks_on_path", [False, True])
def test_build_report_runs_as_standalone_script(tmp_path, benchmarks_on_path):
    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / "transform_results.py").write_text("# older wheel without resolve_compiler\n", encoding="utf-8")
    script = BENCHMARKS_DIR / "triton_kernels_benchmark" / "build_report.py"
    path = [str(stale), str(BENCHMARKS_DIR)] if benchmarks_on_path else [str(stale)]
    proc = subprocess.run([sys.executable, str(script), "--help"], check=False, capture_output=True, text=True,
                          env={"PATH": "", "PYTHONPATH": os.pathsep.join(path)})
    assert proc.returncode == 0, proc.stderr
