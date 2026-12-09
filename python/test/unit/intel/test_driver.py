import collections
import gc
import importlib.abc
import importlib.metadata
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import triton
import triton.language as tl

import pathlib

from elftools.elf.elffile import ELFFile
from triton import knobs
from triton.runtime.driver import driver
from triton._internal_testing import xpu_properties
from triton.backends.intel import extension_utils
from triton.backends.intel.compiler import REBUILD_SPILL_BYTES_PER_THREAD
from triton.backends.compiler import GPUTarget
from triton.backends.intel import build as intel_build
from triton.backends.intel import compiler as intel_compiler
from triton.backends.intel.driver import _grf_mode_of, find_sycl_icpx, has_bf16_fpext, has_spirv_2d_block_io
from triton.backends.intel.errors import IntelGPUError
from triton.runtime.errors import OutOfResources


def test_auto_grf(device, monkeypatch, capfd, fresh_knobs):
    fresh_knobs.intel.gen_native_code = False
    monkeypatch.setenv("TRITON_DEBUG", "1")
    # A target that escalates to 512 GRFs needs a bigger tile to spill; the
    # 256-GRF ones already spill at 8K.
    BLOCK = 1024 * 32 if xpu_properties()["max_grf_mode"] == "512" else 1024 * 8
    z_tri = torch.empty(BLOCK, dtype=torch.int32, device=device)

    @triton.jit
    def _kernel(z, BLOCK: tl.constexpr):
        # make it hard to re-schedule.
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        result = tl.sum(a, axis=0, keep_dims=True)
        tl.store(z + off, a + result)

    _kernel[(1, )](z_tri, BLOCK=BLOCK, num_warps=2)
    _ = torch.arange(0, BLOCK, dtype=torch.int32, device=device)

    outs = [line for line in capfd.readouterr().out.splitlines() if line]

    # The output should contain the recompiling information for large GRF mode.
    assert "retrying with large GRF mode" in outs[0]
    # The spill size of returned kernel should be same kernel as the one compiled with large GRF mode.
    # Compare the byte counts because they identify the *binary*: both lines
    # describe the retried build, so equality pins that it is the one returned. The
    # gate's own comparison (bytes vs `kRebuildSpillBytesPerThread`) is covered by
    # test_n_spills_reported_per_lane.
    retried = re.search(r"kernel has (\d+) spill bytes per hardware thread", outs[1])
    selected = re.search(r"Detected (\d+) spill bytes per hardware thread", outs[2])
    assert retried is not None, f"unexpected retry log line: {outs[1]!r}"
    assert selected is not None, f"unexpected selection log line: {outs[2]!r}"
    assert retried.group(1) == selected.group(1)


def test_kernel_args_dump_reflects_auto_grf_retry(device, monkeypatch, capfd, tmp_path, fresh_knobs):
    """The kernel argument dump must record the GRF mode `load_binary` actually settled on.

    The dump is the TritonKernelRunner repro: if it kept the requested flags after a JIT
    auto-GRF retry (issue #5529), the repro would replay the pre-retry, un-escalated
    flags and could build a different binary than the one Triton actually ran.
    """
    fresh_knobs.intel.gen_native_code = False
    monkeypatch.setenv("TRITON_DEBUG", "1")
    monkeypatch.setenv("TRITON_XPU_ENABLE_DUMP_KERNEL_ARGS", "1")
    monkeypatch.setenv("TRITON_XPU_DUMP_KERNEL_ARGS_DIR", str(tmp_path))
    max_grf_mode = xpu_properties()["max_grf_mode"]
    BLOCK = 1024 * 32 if max_grf_mode == "512" else 1024 * 8
    z_tri = torch.empty(BLOCK, dtype=torch.int32, device=device)

    @triton.jit
    def _kernel(z, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        result = tl.sum(a, axis=0, keep_dims=True)
        tl.store(z + off, a + result)

    _kernel[(1, )](z_tri, BLOCK=BLOCK, num_warps=2)

    assert "retrying with large GRF mode" in capfd.readouterr().out
    large_grf_flag = f"-cl-intel-{max_grf_mode}-GRF-per-thread"
    [dump] = tmp_path.glob("*/args_data.json")
    assert large_grf_flag in json.loads(dump.read_text())["build_flags"]


@pytest.mark.parametrize("warp_size", [16, 32])
def test_n_spills_reported_per_lane(device, monkeypatch, capfd, warp_size, fresh_knobs):
    """`n_spills` is dword-equivalents per lane, as on CUDA/HIP (issue #7896).

    Level Zero reports `spillMemSize` in bytes per hardware thread, so the value
    handed to Python is `bytes // (4 * SIMD)`. Both operands come from the log
    line for the *selected* pass rather than from the request, because the compiled
    width can differ from the requested `warp_size` under the auto-GRF retry; that
    agreement is asserted separately so a divergence fails loudly instead of
    being absorbed into the arithmetic.

    Also checks the rebuild gate, which needs both logs: the selected-pass line
    reports the post-retry spill once a rebuild succeeds, so only the retry
    announcement testifies about the decision. The threshold equality holds on every
    driver line -- it is a constant either way -- but it licenses no claim that the
    two *gates* agree, since driver.c has no `is_lts` input and compiler.py rebuilds
    on any spill for LTS.
    """
    fresh_knobs.intel.gen_native_code = False
    monkeypatch.setenv("TRITON_DEBUG", "1")
    # Same fixture size as test_auto_grf: a target that escalates to 512 GRFs
    # needs a bigger tile to spill; the 256-GRF ones already spill at 8K.
    BLOCK = 1024 * 32 if xpu_properties()["max_grf_mode"] == "512" else 1024 * 8
    z_tri = torch.empty(BLOCK, dtype=torch.int32, device=device)

    # Known-spilling fixture, shared with test_auto_grf.
    @triton.jit
    def _kernel(z, BLOCK: tl.constexpr):
        # make it hard to re-schedule.
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        result = tl.sum(a, axis=0, keep_dims=True)
        tl.store(z + off, a + result)

    kernel = _kernel[(1, )](z_tri, BLOCK=BLOCK, num_warps=2, warp_size=warp_size)

    out = capfd.readouterr().out
    selected = re.compile(r"Detected (\d+) spill bytes per hardware thread; "
                          r"n_spills (\d+) dword-equivalents/lane \(SIMD(\d+)\), "
                          r"rebuild at (\d+) B/hardware-thread")
    # Only the spill path logs numbers: the build-failure path enters the same branch
    # with an unknown `Spills` and reaches neither the threshold nor this format.
    retried = re.compile(r"Detected spills for \"[^\"]*\", retrying with large GRF mode "
                         r"\(\w+, spill (\d+) B/hardware-thread = (\d+) dword-equivalents/lane "
                         r"at SIMD(\d+), rebuild at (\d+) B/hardware-thread\)")
    # Keep the last match: it describes the finally selected binary.
    matches = selected.findall(out)
    if not matches:
        pytest.skip(f"fixture no longer spills on this IGC version; log was:\n{out}")
    spill_bytes, logged_slots, logged_simd, logged_threshold = (int(group) for group in matches[-1])

    # Pin the divisor against the request, so a compiled-width divergence is a
    # failure rather than something the arithmetic below hides.
    assert logged_simd == warp_size, f"compiled SIMD {logged_simd} != requested warp_size {warp_size}"
    assert kernel.metadata.threads_per_warp == warp_size

    assert spill_bytes > 0
    assert logged_slots == spill_bytes // (4 * warp_size)
    assert kernel.n_spills == logged_slots
    # The unit really changed: raw bytes must not reach Python any more.
    assert kernel.n_spills < spill_bytes

    # driver.c is compiled at runtime and cannot import the Python constant, so the
    # threshold is duplicated; this is what catches the two copies drifting apart.
    assert logged_threshold == REBUILD_SPILL_BYTES_PER_THREAD

    # Which log testifies about the decision depends on whether a rebuild happened, so
    # the oracle has two sides and each is valid only where the other is not.
    rebuilds = retried.findall(out)
    if rebuilds:
        pre_bytes, pre_threshold = (int(rebuilds[-1][i]) for i in (0, 3))
        assert pre_bytes >= pre_threshold, f"rebuilt below the threshold: {rebuilds[-1]}"
        assert pre_threshold == REBUILD_SPILL_BYTES_PER_THREAD
    else:
        assert spill_bytes < logged_threshold, (f"accepted {spill_bytes} B/hardware-thread at or above the "
                                                f"{logged_threshold} B rebuild threshold")


def test_n_regs_reports_compiled_grf_count(device, fresh_knobs):
    """`n_regs` is the GRF count IGC compiled with, not one inferred from the
    build flags: under `grf_mode='auto'` IGC picks the size itself.

    A 256x256 bf16 dot at 32 warps is placed at large GRF by IGC's auto
    selection, so a flags-derived 128 would be wrong. The JIT build's `n_regs`
    must match the `grf_count` in the zebin `ocloc` produces with the same flags.
    """
    fresh_knobs.intel.gen_native_code = False
    BM, BN, BK = 256, 256, 32

    @triton.jit
    def _kernel(a, b, c, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        rk = tl.arange(0, BK)
        x = tl.load(a + rm[:, None] * BK + rk[None, :])
        y = tl.load(b + rk[:, None] * BN + rn[None, :])
        tl.store(c + rm[:, None] * BN + rn[None, :], tl.dot(x, y))

    a = torch.randn(BM, BK, dtype=torch.bfloat16, device=device)
    b = torch.randn(BK, BN, dtype=torch.bfloat16, device=device)
    c = torch.empty(BM, BN, dtype=torch.float32, device=device)

    jit = _kernel[(1, )](a, b, c, BM, BN, BK, num_warps=32, grf_mode="auto")
    native = _kernel[(1, )](a, b, c, BM, BN, BK, num_warps=32, grf_mode="auto", generate_native_code=True)

    zeinfo = ELFFile(io.BytesIO(native.asm["zebin"])).get_section_by_name(".ze_info").data().decode()
    grf_count = int(re.search(r"grf_count:\s*(\d+)", zeinfo).group(1))
    assert native.n_regs == grf_count
    assert jit.n_regs == grf_count


def test_n_spills_zero_without_spills(device):
    """A kernel that allocates no scratch reports 0, not the -1 error sentinel."""

    @triton.jit
    def _tiny(x_ptr, y_ptr):
        tl.store(y_ptr, tl.load(x_ptr))

    x = torch.ones(1, dtype=torch.float32, device=device)
    y = torch.empty(1, dtype=torch.float32, device=device)
    kernel = _tiny[(1, )](x, y)
    assert kernel.n_spills == 0


def test_build_impl_gets_upstream_arguments(monkeypatch, tmp_path: pathlib.Path):
    """`knobs.build.impl` is called with upstream's six arguments, so an impl written for upstream works."""
    calls = []
    monkeypatch.setattr(triton.knobs.build, "impl", lambda *args: calls.append(args) or "impl.so")
    args = ("mod", "mod.cpp", str(tmp_path), ["lib_dir"], ["include_dir"], ["lib"])
    assert intel_build._build(*args, ["-DFLAG"]) == "impl.so"
    assert calls == [args]


def test_build_cxx_naming_sycl_compiler(monkeypatch, tmp_path: pathlib.Path):
    """`CXX` naming the SYCL compiler still gets `-fsycl`, the caller's `ccflags` are left alone, and torch isn't
    imported."""
    monkeypatch.setitem(sys.modules, "torch", None)
    icpx = str(tmp_path / "icpx")
    monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kwargs: icpx if cmd in ("icpx", icpx) else None)
    monkeypatch.setenv("CXX", icpx)
    monkeypatch.delenv("TRITON_INTEL_SYCL_COMPILER", raising=False)
    cmds = []
    monkeypatch.setattr(intel_build.subprocess, "run", lambda cmd, **kwargs: cmds.append(cmd))
    ccflags = ["-DFLAG"]
    intel_build._build("mod", "mod.cpp", str(tmp_path), [], [], [], ccflags)
    assert cmds[0][0] == icpx and "-fsycl" in cmds[0], cmds
    assert ccflags == ["-DFLAG"]


def test_helper_loads_from_warm_cache_in_fresh_process(tmp_path: pathlib.Path):
    """A helper loads in a process that hasn't imported torch, from a cold and then a warm cache. On Windows, with
    `icpx` or `ONEAPI_ROOT`, only PyTorch makes the SYCL runtime DLL loadable, and a warm cache skips the build."""
    code = f"import triton; from {extension_utils.__name__} import _get_extension_checker; _get_extension_checker()"
    env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path)}
    for _ in ("cold", "warm"):
        subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.fixture
def no_icpx(monkeypatch):
    """Hide `icpx`, which `find_sycl_icpx` checks first and would return early on."""
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kwargs: None
                        if cmd == "icpx" else real_which(cmd, *args, **kwargs))


@pytest.mark.parametrize("layout, warns", [("no_compiler", False), ("header_only", True), ("lib_only", True)])
def test_find_sycl_skips_oneapi_root(monkeypatch, no_icpx, recwarn, tmp_path: pathlib.Path, layout, warns):
    """`ONEAPI_ROOT` is used only when a SYCL install is really under it.

    Every oneAPI component's `setvars.sh` sets `ONEAPI_ROOT`, so it does not mean a compiler is
    installed. Using it anyway hid a working `intel-sycl-rt` and broke the next build with
    `fatal error: sycl/sycl.hpp: No such file or directory`.
    See https://github.com/intel/intel-xpu-backend-for-triton/issues/7977.

    A root with no `compiler` directory is just a component install, so it is skipped quietly. Half
    an install is worth a warning: the header and the library directory are always used together,
    and with only the header the build reaches the link step and fails with `cannot find -lsycl`.
    """
    compiler_root = tmp_path / "compiler" / "latest"
    if layout == "no_compiler":
        (tmp_path / "dummy_component").mkdir()  # some other component, but no compiler
    elif layout == "header_only":
        (compiler_root / "include" / "sycl").mkdir(parents=True)
        (compiler_root / "include" / "sycl" / "sycl.hpp").touch()
    else:
        (compiler_root / "lib").mkdir(parents=True)
    monkeypatch.setenv("ONEAPI_ROOT", str(tmp_path))

    include_dir, sycl_dirs = find_sycl_icpx([])

    # Check the leak first: it is the real bug, and it gives the clearer failure message.
    assert not any(str(tmp_path) in d for d in include_dir + sycl_dirs), \
        f"rejected ONEAPI_ROOT leaked into the compiler flags: {include_dir + sycl_dirs}"
    warned = [str(w.message) for w in recwarn]
    if warns:
        assert any("does not provide SYCL" in m for m in warned), f"half an install was skipped silently: {warned}"
        # The warning points at the code that looked for SYCL, not into the driver.
        assert [w.filename for w in recwarn if "does not provide SYCL" in str(w.message)] == [__file__]
    else:
        assert not warned, f"unexpected warnings: {warned}"


def test_find_sycl_uses_oneapi_root(monkeypatch, no_icpx, recwarn, tmp_path: pathlib.Path):
    """A `ONEAPI_ROOT` with a full SYCL install is still used, ahead of the wheel."""
    compiler_root = tmp_path / "compiler" / "latest"
    (compiler_root / "include" / "sycl").mkdir(parents=True)
    (compiler_root / "include" / "sycl" / "sycl.hpp").touch()
    (compiler_root / "lib").mkdir()
    monkeypatch.setenv("ONEAPI_ROOT", str(tmp_path))

    include_dir, sycl_dirs = find_sycl_icpx([])

    assert sycl_dirs == [str(compiler_root / "lib")]
    assert str(compiler_root / "include") in include_dir
    assert str(compiler_root / "include" / "sycl") in include_dir
    assert not [str(w.message) for w in recwarn], f"unexpected warnings: {[str(w.message) for w in recwarn]}"


@pytest.mark.parametrize("version, expected", [
    ("1.15.38308+1", False),  # compute-runtime 26.18.38308.1 (IGC 2.34.4), the failing driver of #8858
    ("1.17.38646+4", False),  # 26.22.38646.4 (IGC 2.36.3)
    ("1.17.39121+99", False),
    ("1.17.39122+11", True),  # 26.27.39122.11 (IGC 2.38.2), first known-good release
    ("1.17.39395+13", True),
    ("1.6.35096+9", False),  # the LTS threshold release; its build number is below the cutoff
    ("garbage", True),  # unknown: assume SPIR-V, the default
    ("", True),
    (None, True),
])
def test_has_spirv_2d_block_io(version, expected):
    assert has_spirv_2d_block_io(version) is expected


@pytest.mark.parametrize("version, expected", [
    ("1.18.40196+8", False),  # compute-runtime 26.40.40196.8 (IGC 2.42.6), drops the abs of an fpext
    ("1.18.40627", True),  # IGC 2.43.9, first verified
    ("26.43.40627.1", True),  # an `ocloc` version
    ("1.6.35096+9", False),  # LTS
    ("garbage", False),  # unknown: keep the builtin
    ("", False),
    (None, False),
])
def test_has_bf16_fpext(version, expected):
    assert has_bf16_fpext(version) is expected


def _target_with_driver_version(version):
    target = driver.active.get_current_target()
    return GPUTarget(target.backend, {**target.arch, "driver_version": version}, target.warp_size)


@pytest.mark.parametrize("version, uses_genisa", [("1.17.38646+4", True),  # compute-runtime 26.22.38646.4 (IGC 2.36.3)
                                                  ("1.17.39122+11", False),  # 26.27.39122.11 (IGC 2.38.2)
                                                  ])
def test_2d_block_io_lowering_follows_driver_version(device, fresh_knobs, version, uses_genisa):
    """The 2D block I/O lowering follows the target's driver version."""
    fresh_knobs.intel.gen_native_code = False

    @triton.jit
    def _kernel(in_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        desc = tl.make_tensor_descriptor(in_ptr, shape=[N, N], strides=[N, 1], block_shape=[BLOCK, BLOCK])
        offs = tl.arange(0, BLOCK)
        tl.store(out_ptr + offs[:, None] * BLOCK + offs[None, :], desc.load([0, 0]))

    src = triton.compiler.ASTSource(
        _kernel, signature={"in_ptr": "*fp16", "out_ptr": "*fp16", "N": "constexpr", "BLOCK": "constexpr"},
        constexprs={"N": 256, "BLOCK": 32})
    llir = triton.compile(src, target=_target_with_driver_version(version)).asm["llir"]
    spirv_loads = llir.count("Subgroup2DBlockLoad")
    genisa_loads = llir.count("GenISA.LSC2DBlockRead")
    if uses_genisa:
        assert genisa_loads > 0 and spirv_loads == 0
    else:
        assert spirv_loads > 0 and genisa_loads == 0


@pytest.mark.parametrize("version, uses_fpext", [("1.18.40196+8", False),  # compute-runtime 26.40.40196.8 (IGC 2.42.6)
                                                 ("1.18.40627", True),  # IGC 2.43.9
                                                 ])
def test_bf16_upcast_lowering_follows_driver_version(device, fresh_knobs, version, uses_fpext):
    """bf16 -> f32 lowers to `fpext` only for a driver with IGC >= 2.43."""
    fresh_knobs.intel.gen_native_code = False

    @triton.jit
    def _kernel(in_ptr, out_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(out_ptr + offs, tl.load(in_ptr + offs).to(tl.float32))

    src = triton.compiler.ASTSource(_kernel, signature={"in_ptr": "*bf16", "out_ptr": "*fp32", "BLOCK": "constexpr"},
                                    constexprs={"BLOCK": 128})
    llir = triton.compile(src, target=_target_with_driver_version(version)).asm["llir"]
    fpexts = llir.count("fpext bfloat")
    builtins = llir.count("ConvertBF16ToFINTEL")
    if uses_fpext:
        assert fpexts > 0 and builtins == 0
    else:
        assert builtins > 0 and fpexts == 0


@pytest.mark.parametrize("option, native, ocloc_version, driver_version, expected", [
    ("has_spirv_2d_block_io", False, "26.18.38308.1", "1.17.39122+11", True),  # JIT: the driver's IGC compiles
    ("has_spirv_2d_block_io", False, "26.27.39122.11", "1.15.38308+1", False),
    ("has_spirv_2d_block_io", True, "26.18.38308.1", "1.17.39122+11", False),  # AOT: `ocloc`'s IGC does
    ("has_spirv_2d_block_io", True, "26.27.39122.11", "1.15.38308+1", True),
    ("has_spirv_2d_block_io", True, None, "1.15.38308+1", False),  # no usable `ocloc`: fall back to the driver
    ("has_spirv_2d_block_io", True, None, "1.17.39122+11", True),
    ("has_bf16_fpext", False, "26.43.40627.1", "1.18.40196+8", False),
    ("has_bf16_fpext", True, "26.43.40627.1", "1.18.40196+8", True),
    ("has_bf16_fpext", True, None, "1.18.40196+8", False),
    ("has_bf16_fpext", True, None, "1.18.40627", True),
])
def test_igc_option_source(device, monkeypatch, fresh_knobs, option, native, ocloc_version, driver_version, expected):
    fresh_knobs.intel.gen_native_code = False
    monkeypatch.setattr(intel_compiler, "get_ocloc_version", lambda: ocloc_version)
    backend = intel_compiler.XPUBackend(_target_with_driver_version(driver_version))
    options = backend.parse_options({"generate_native_code": native})
    assert getattr(options, option) is expected


def test_get_properties_error(device):
    device_count, = driver.active.utils.device_count

    with pytest.raises(RuntimeError, match="Device is not found"):
        # Expected an exception when querying an invalid device index
        driver.active.utils.get_device_properties(device_count)


@pytest.mark.parametrize("mem_clock_rate", [None, 0], ids=["reported_clock", "no_clock"])
def test_get_dram_gbps_known_bandwidth(device, monkeypatch, mem_clock_rate):
    utils = driver.active.utils
    device_id = driver.active.get_current_device()
    if (expected := utils.get_bandwidth(device_id)) is None:
        pytest.skip("no known DRAM bandwidth for this device")
    if mem_clock_rate is not None:
        props = utils._device_properties(device_id)
        monkeypatch.setattr(utils, "_device_properties", lambda _: {**props, "mem_clock_rate": mem_clock_rate})
        monkeypatch.setattr(utils, "_dram", {})
    assert triton.testing.get_dram_gbps(device_id) == pytest.approx(expected, rel=1e-4)


def test_load_binary_error_device_error(device, tmp_path: pathlib.Path):
    ir = """
    module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.support_bf16_conversion, ttig.support_dpas, ttig.support_sg_2d_block, ttig.target_arch = "spir64"} {
      tt.func public @empty_func() {
        tt.return
      }
    }
    """

    temp_file = tmp_path / "test_regression_load_binary_error.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    device_count, = driver.active.utils.device_count

    with pytest.raises(RuntimeError, match="Device is not found"):
        # Expected an exception when loading binary on an invalid device index
        _ = driver.active.utils.load_binary(kernel.name, kernel.kernel, kernel.metadata.shared,
                                            kernel.metadata.build_flags, not kernel.metadata.generate_native_code,
                                            device_count)


class _BlockModule(importlib.abc.MetaPathFinder):

    def __init__(self, name):
        self.name = name

    def find_spec(self, name, path=None, target=None):
        if name == self.name:
            raise ModuleNotFoundError(f"blocked: {name}")
        return None


@pytest.mark.parametrize("errors_importable", [False, True])
def test_load_binary_error_kernel_error(errors_importable, device, tmp_path: pathlib.Path, monkeypatch):
    ir = """
    module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.support_bf16_conversion, ttig.support_dpas, ttig.support_sg_2d_block, ttig.target_arch = "spir64"} {
      tt.func public @empty_func() {
        tt.return
      }
    }
    """

    temp_file = tmp_path / "test_regression_load_binary_error.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    device = driver.active.get_current_device()

    if not errors_importable:
        # `driver.c` raises the class `driver.py` hands it, so the backend's package name does not matter.
        monkeypatch.delitem(sys.modules, IntelGPUError.__module__)
        monkeypatch.setattr(sys, "meta_path", [_BlockModule(IntelGPUError.__module__), *sys.meta_path])

    with pytest.raises(IntelGPUError, match=r".*ZE_RESULT_ERROR_INVALID_KERNEL_NAME.*"):
        _ = driver.active.utils.load_binary("invalid name", kernel.kernel, kernel.metadata.shared,
                                            kernel.metadata.build_flags, not kernel.metadata.generate_native_code,
                                            device)


def test_load_binary_does_not_leak_module(device):

    @triton.jit
    def _kernel(x_ptr):
        tl.store(x_ptr, 1)

    x = torch.zeros(1, dtype=torch.int32, device=device)
    kernel = _kernel[(1, )](x)

    module = kernel.module

    # An object held by exactly one name, so the comparison does not depend on
    # whether `getrefcount` counts its own argument reference.
    throwaway = object()
    baseline = sys.getrefcount(throwaway)

    assert sys.getrefcount(module) == baseline + 1, \
        "kernel.module capsule has a reference beyond the attribute and this local -- it leaked"


@triton.jit
def _add_one(x_ptr):
    tl.store(x_ptr, tl.load(x_ptr) + 1)


def _loaded(fn, device):
    x = torch.zeros(1, dtype=torch.int32, device=device)
    kernel = fn.warmup(x, grid=(1, ))
    kernel._init_handles()
    stream = driver.active.get_current_stream(driver.active.get_current_device())
    return kernel, x, stream


def test_kernel_handle_is_int(device):
    kernel, _, _ = _loaded(_add_one, device)
    assert type(kernel.function) is int and kernel.function != 0


@pytest.mark.parametrize("handle, error, message", [(0, ValueError, "null kernel handle"), (None, TypeError, None)])
def test_launch_rejects_bad_kernel_handle(device, handle, error, message):
    kernel, x, stream = _loaded(_add_one, device)
    signature = kernel.run.kernel_signature
    refs = sys.getrefcount(signature)
    entered = []
    with pytest.raises(error, match=message):
        kernel.run(1, 1, 1, stream, handle, kernel.packed_metadata, None, entered.append, None, x)
    assert not entered, "the launch enter hook ran for a bad kernel handle"
    assert sys.getrefcount(signature) == refs, "the rejected launch kept a reference to the kernel signature"
    assert x.item() == 0


def test_kernel_handle_valid_while_module_alive(device):

    # Not `_add_one`: a failed test's traceback that holds its kernel would keep it alive.
    @triton.jit
    def _kernel(x_ptr):
        tl.store(x_ptr, tl.load(x_ptr) + 1)

    kernel, x, stream = _loaded(_kernel, device)
    run, function, metadata = kernel.run, kernel.function, kernel.packed_metadata
    module = kernel.module  # owns the kernel: `function` is valid only while it is alive
    kernel_ref = weakref.ref(kernel)
    _kernel.device_caches.clear()
    del kernel
    gc.collect()
    assert kernel_ref() is None, "the CompiledKernel is still alive"
    run(1, 1, 1, stream, function, metadata, None, None, None, x)
    assert x.item() == 1
    del module


def _backend_driver_module():
    # In tree triton.backends.intel.driver; out of tree the extension's own package.
    return sys.modules[type(driver.active.utils).__module__]


@pytest.mark.parametrize("grf_mode", ["default", "256"])
@pytest.mark.parametrize("generate_native_code", [False, True], ids=["spv", "zebin"])
def test_load_binary_completes_core_call(device, monkeypatch, generate_native_code, grf_mode, fresh_knobs):
    """Upstream's core creates the launcher and then calls `load_binary(name, kernel, shared, device)`. The backend
    completes that call from the metadata the launcher recorded: the loader gets what the fork's core passes."""
    fresh_knobs.intel.gen_native_code = False

    @triton.jit
    def _completed_kernel(x_ptr):
        tl.store(x_ptr, 1)

    x = torch.zeros(1, dtype=torch.int32, device=device)
    kernel = _completed_kernel.warmup(x, grid=(1, ), grf_mode=grf_mode, generate_native_code=generate_native_code)
    metadata = kernel.metadata
    device = driver.active.get_current_device()
    launcher = driver.active.launcher_cls(kernel.src, metadata)
    shared = getattr(launcher, "shared", metadata.shared)

    loader = driver.active.utils.load_binary.__self__.shared_library
    received = []
    c_load_binary = loader.load_binary

    def recording_load_binary(args):
        received.append(args)
        return c_load_binary(args)

    monkeypatch.setattr(loader, "load_binary", recording_load_binary)
    _, _, n_regs, n_spills, n_max_threads = driver.active.utils.load_binary(kernel.name, kernel.kernel, shared, device)

    build_flags = metadata.zebin_build_flags if generate_native_code else metadata.build_flags
    full = (kernel.name, kernel.kernel, shared, build_flags, not metadata.generate_native_code, device,
            metadata.max_grf_mode)
    assert received == [full]
    assert kernel.name not in _backend_driver_module()._launcher_metadata.pending
    assert driver.active.utils.load_binary(*full)[2:] == (n_regs, n_spills, n_max_threads)


def test_load_binary_core_call_needs_launcher(device):
    """Without a launcher created on this thread, core's four-argument call raises instead of guessing."""

    @triton.jit
    def _kernel_without_launcher(x_ptr):
        tl.store(x_ptr, 1)

    x = torch.zeros(1, dtype=torch.int32, device=device)
    kernel = _kernel_without_launcher.warmup(x, grid=(1, ))
    device = driver.active.get_current_device()

    with pytest.raises(RuntimeError, match="no compile metadata"):
        driver.active.utils.load_binary(kernel.name, kernel.kernel, kernel.metadata.shared, device)


def test_load_binary_core_call_uses_this_threads_launcher(device):
    """The launcher's record is per thread: core's call on another thread raises, and the creating thread's call
    still completes from it."""

    @triton.jit
    def _kernel_across_threads(x_ptr):
        tl.store(x_ptr, 1)

    x = torch.zeros(1, dtype=torch.int32, device=device)
    kernel = _kernel_across_threads.warmup(x, grid=(1, ))
    args = (kernel.name, kernel.kernel, kernel.metadata.shared, driver.active.get_current_device())
    driver.active.launcher_cls(kernel.src, kernel.metadata)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="no compile metadata"):
            pool.submit(driver.active.utils.load_binary, *args).result()
    driver.active.utils.load_binary(*args)


def test_concurrent_loads_record_their_own_build_flags(device, fresh_knobs):
    """Each loaded kernel keeps the flags its load settled on, also while other threads load: a spilling kernel gets
    the auto-GRF retry's flag, a non-spilling kernel keeps its compile flags."""
    fresh_knobs.intel.gen_native_code = False
    max_grf_mode = xpu_properties()["max_grf_mode"]
    BLOCK = 1024 * 32 if max_grf_mode == "512" else 1024 * 8
    large_grf_flag = f"-cl-intel-{max_grf_mode}-GRF-per-thread"

    @triton.jit
    def _spilling_kernel(z, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        tl.store(z + off, a + tl.sum(a, axis=0, keep_dims=True))

    z = torch.empty(BLOCK, dtype=torch.int32, device=device)
    spilling = _spilling_kernel.warmup(z, BLOCK=BLOCK, grid=(1, ), num_warps=2)
    plain = _add_one.warmup(z, grid=(1, ))
    assert large_grf_flag not in spilling.metadata.build_flags

    def load(kernel):
        driver.active.launcher_cls(kernel.src, kernel.metadata)
        module, function, *_ = driver.active.utils.load_binary(kernel.name, kernel.kernel, kernel.metadata.shared,
                                                               driver.active.get_current_device())
        # `function` is valid while `module` is alive.
        return driver.active.utils.get_build_flags(function)

    kernels = [spilling, plain] * 8
    with ThreadPoolExecutor(max_workers=len(kernels)) as pool:
        flags = list(pool.map(load, kernels))
    assert all(large_grf_flag in f for f in flags[::2]), flags
    assert flags[1::2] == [plain.metadata.build_flags] * 8


def _spilling_kernel(device):
    """A new kernel, so that its first launch loads it, whose default-GRF build spills enough to be rebuilt."""

    @triton.jit
    def _spilling_sum(z, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        tl.store(z + off, a + tl.sum(a, axis=0, keep_dims=True))

    max_grf_mode = xpu_properties()["max_grf_mode"]
    block = 1024 * 32 if max_grf_mode == "512" else 1024 * 8
    z = torch.zeros(block, dtype=torch.int32, device=device)
    return _spilling_sum, z, block, f"-cl-intel-{max_grf_mode}-GRF-per-thread"


@pytest.fixture
def launched_grf_modes():
    state = driver.active._benchmark_state
    state.launched_grf_modes = []
    yield state.launched_grf_modes
    state.launched_grf_modes = None


@pytest.mark.parametrize("disable_igc_opt", [False, True])
def test_build_flags_agree_across_binary_kinds(device, monkeypatch, tmp_path, launched_grf_modes, disable_igc_opt,
                                               fresh_knobs):
    """A spilling kernel is rebuilt with more GRFs by `make_zebin` (zebin) or by `load_binary` (SPIR-V). Either way
    `metadata.build_flags` keeps the requested flags, and the loaded kernel, the kernel-argument dump and the GRF mode
    the benchmarker flushes L2 in see the same rebuilt flags."""
    fresh_knobs.intel.gen_native_code = False
    # Through the environment, which the compile cache key covers.
    monkeypatch.setenv("TRITON_INTEL_DISABLE_IGC_OPT", "1" if disable_igc_opt else "0")
    monkeypatch.setenv("TRITON_XPU_ENABLE_DUMP_KERNEL_ARGS", "1")
    _spilling_sum, z, block, large_grf_flag = _spilling_kernel(device)
    kernels, settled = {}, set()
    for native in (False, True):
        monkeypatch.setenv("TRITON_XPU_DUMP_KERNEL_ARGS_DIR", str(tmp_path / str(native)))
        kernels[native] = _spilling_sum[(1, )](z, BLOCK=block, num_warps=2, generate_native_code=native)
        [dump] = (tmp_path / str(native)).glob("*/args_data.json")
        settled.add(json.loads(dump.read_text())["build_flags"])
        settled.add(driver.active.utils.get_build_flags(kernels[native].function))
    spv, zebin = kernels[False], kernels[True]
    assert settled == {zebin.metadata.zebin_build_flags}
    assert spv.metadata.build_flags == zebin.metadata.build_flags
    assert large_grf_flag not in spv.metadata.build_flags
    assert large_grf_flag in zebin.metadata.zebin_build_flags
    assert launched_grf_modes == [xpu_properties()["max_grf_mode"]] * 2


def test_load_hook_retry_keeps_settled_build_flags(device, launched_grf_modes, fresh_knobs):
    """When the load end hook fails, core retries it with a new launcher and without loading again: the launches still
    see the flags of the build that was loaded, and the record that launcher leaves does not reach the next load."""
    fresh_knobs.intel.gen_native_code = False
    _spilling_sum, z, block, large_grf_flag = _spilling_kernel(device)
    calls = []

    def fail_once(*args):
        calls.append(args[0])
        if len(calls) == 1:
            raise ValueError("load hook failed")

    hooks = triton.knobs.runtime.kernel_load_end_hook
    hooks.add(fail_once)
    try:
        with pytest.raises(ValueError, match="load hook failed"):
            _spilling_sum[(1, )](z, BLOCK=block, num_warps=2)
        kernel = _spilling_sum[(1, )](z, BLOCK=block, num_warps=2)
    finally:
        hooks.remove(fail_once)
    assert calls == [kernel.module] * 2
    assert large_grf_flag in driver.active.utils.get_build_flags(kernel.function)
    assert launched_grf_modes == [xpu_properties()["max_grf_mode"]]

    # A kernel with the same name replaces the record and loads with its own flags.
    small = _spilling_sum[(1, )](z, BLOCK=16, num_warps=2)
    assert small.name == kernel.name
    assert driver.active.utils.get_build_flags(small.function) == small.metadata.build_flags
    assert kernel.name not in _backend_driver_module()._launcher_metadata.pending


def test_wait_on_sycl_queue_error(device):
    # Pass an invalid (non-pointer) value to trigger conversion error
    with pytest.raises(RuntimeError, match=r"Failed to convert PyObject to void\* for queue.*"):
        driver.active.utils.wait_on_sycl_queue("invalid_queue_pointer")


def test_prepare_proton_session(device, monkeypatch, tmp_path: pathlib.Path):
    # What the out-of-tree XPU profiler (XpuptiRegistration.cpp) reads when a Proton session starts.
    pti = tmp_path / "pti" / "libpti_view.so"

    class File:
        name = pti.name

        def locate(self):
            return pti

    monkeypatch.setattr(importlib.metadata, "files", lambda dist: [File()])
    # setenv records the original state first, so teardown also undoes what prepare_proton_session() sets
    monkeypatch.setenv("TRITON_XPUPTI_LIB_PATH", "")
    monkeypatch.delenv("TRITON_XPUPTI_LIB_PATH")
    queue, path = driver.active.prepare_proton_session()
    assert isinstance(queue, int) and queue != 0
    assert pathlib.Path(path).is_file()
    assert os.environ["TRITON_XPUPTI_LIB_PATH"] == str(pti.parent.resolve())
    monkeypatch.setenv("TRITON_XPUPTI_LIB_PATH", str(tmp_path / "user"))
    driver.active.prepare_proton_session()
    assert os.environ["TRITON_XPUPTI_LIB_PATH"] == str(tmp_path / "user")


def test_has_opencl_extension_error(device):
    device_idx = torch.xpu.current_device()
    device_id = extension_utils.get_device_id(device_idx)

    # Test that we can query extensions using the new API
    extensions = extension_utils.query_device_extensions(device_id=device_id)

    # Verify we got a dictionary with expected extension keys
    assert isinstance(extensions, dict)
    assert "has_subgroup_matrix_multiply_accumulate" in extensions
    assert "has_subgroup_matrix_multiply_accumulate_tensor_float32" in extensions
    assert "has_2d_block_io" in extensions
    assert "has_bfloat16_conversion" in extensions
    if device_id == 3034:
        # PVC 1100
        assert extensions["has_subgroup_matrix_multiply_accumulate"] is True
        assert extensions["has_subgroup_matrix_multiply_accumulate_tensor_float32"] is False
        assert extensions["has_2d_block_io"] is True
        assert extensions["has_bfloat16_conversion"] is True

    # Test individual extension checking
    result = extension_utils.has_device_extension(device_id, "cl_intel_subgroup_2d_block_io")
    assert isinstance(result, bool)
    if device_id == 3034:
        # PVC 1100
        assert result is True  # This extension should be supported

    # Test checking for a non-existent/wrong extension name
    result_wrong = extension_utils.has_device_extension(device_id, "cl_intel_nonexistent_extension")
    assert isinstance(result_wrong, bool)
    assert result_wrong is False  # This extension should not be supported

    assert extension_utils.has_device_extension(9999, "cl_intel_subgroup_2d_block_io") is None


@pytest.mark.parametrize("grf_mode, expect_retry", [("default", True),  # Should auto-retry with large GRF and succeed
                                                    ("256", False),  # Explicit large GRF — compiles on first attempt
                                                    ("128", False),  # Explicit small GRF — should fail, no retry
                                                    ])
@pytest.mark.parametrize("generate_native_code", [False, True], ids=["load_binary", "make_zebin"])
def test_auto_grf_on_build_failure(device, monkeypatch, capfd, grf_mode, expect_retry, generate_native_code,
                                   fresh_knobs):
    """Test GRF mode behavior for register-heavy kernels on both compilation paths:
    - load_binary (generate_native_code=False): L0 runtime compilation via zeModuleCreate
    - make_zebin (generate_native_code=True): offline compilation via ocloc
    """
    fresh_knobs.intel.gen_native_code = False
    monkeypatch.setenv("TRITON_DEBUG", "1")

    @triton.jit
    def _register_heavy_kernel(
        output_ptr,
        input_ptr,
        q_ptr,
        size,
        BLOCK: tl.constexpr,
    ):
        off = tl.arange(0, BLOCK)
        mask = off < size
        x = tl.load(input_ptr + off, mask=mask, other=0.0)
        q = tl.load(q_ptr + off, mask=mask, other=float("-inf"))
        result = tl.argmax(x / q, axis=-1)
        tl.store(output_ptr, result)

    BLOCK = 131072  # Large enough to exceed PTSS with default/small GRF
    size = 128000

    x = torch.randn(size, dtype=torch.float32, device=device)
    q = torch.rand(size, dtype=torch.float32, device=device)
    out = torch.empty(1, dtype=torch.int32, device=device)

    try:
        _register_heavy_kernel[(1, )](out, x, q, size, BLOCK=BLOCK, grf_mode=grf_mode,
                                      generate_native_code=generate_native_code)
    except (IntelGPUError, OutOfResources):
        # OutOfResources is the new spill-related error class introduced by
        # the PTSS-overflow handling in this PR; both error types are
        # acceptable here since this test exercises a kernel intentionally
        # too large for the chosen GRF mode.
        pass

    outs = capfd.readouterr().out
    if expect_retry and not generate_native_code:
        # load_binary path prints a retry message to stdout.
        assert "retrying with large GRF mode" in outs
    elif expect_retry and generate_native_code:
        # make_zebin path retries silently via ocloc — no stdout message.
        # Success without exception is sufficient verification.
        pass
    else:
        assert "retrying with large GRF mode" not in outs
        assert "Build failed" not in outs


def test_sycl_global_range_overflow(device):
    # for details: https://github.com/intel/intel-xpu-backend-for-triton/issues/7201

    @triton.jit
    def add_kernel(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0).to(tl.int64)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    n = 1379584
    x = torch.randint(0, 100, (n, 2048), dtype=torch.int8, device=device)
    output = torch.empty_like(x)
    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )

    add_kernel[grid](x, x, output, n_elements, 16)

    torch.testing.assert_close(output.cpu(), (x + x).cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("grf_mode", ["default", "256"])
def test_clear_cache_grf_mode(device, grf_mode):
    drv = driver.active
    cache = drv.get_empty_cache_for_benchmark()
    cache.fill_(1)
    state = drv._benchmark_state
    state.flush_grf_mode = grf_mode
    state.launched_grf_modes = []
    try:
        drv.clear_cache(cache)
        launched = state.launched_grf_modes
    finally:
        state.flush_grf_mode = "default"
        state.launched_grf_modes = None
    # The default flush is not a Triton kernel; any other one has to be launched in the requested mode.
    assert launched == ([] if grf_mode == "default" else [grf_mode])
    assert int(torch.count_nonzero(cache)) == 0


def test_benchmarker_return_types(device):
    x = torch.zeros(1024, device=device)
    bench = driver.active.get_benchmarker()
    assert len(bench(lambda: x.add_(1), quantiles=(0.5, 0.2, 0.8))) == 3
    assert isinstance(bench(lambda: x.add_(1)), float)
    assert isinstance(bench(lambda: x.add_(1), return_mode="all"), list)


def _flush_grf_modes_used(monkeypatch, fn):
    drv = driver.active
    used = set()
    clear_cache = drv.clear_cache

    def recording_clear_cache(cache):
        used.add(drv._benchmark_state.flush_grf_mode)
        clear_cache(cache)

    monkeypatch.setattr(drv, "clear_cache", recording_clear_cache)
    drv.get_benchmarker()(fn)
    return used


@pytest.mark.parametrize("grf_mode", ["default", "256"])
def test_benchmarker_flushes_in_kernel_grf_mode(device, monkeypatch, grf_mode):
    # A flush in another GRF mode would charge every timed run a GRF-mode switch (#8465).

    @triton.jit
    def add_one(x_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs) + 1)

    x = torch.zeros(1024, device=device)
    assert _flush_grf_modes_used(monkeypatch, lambda: add_one[(1, )](x, BLOCK=1024, grf_mode=grf_mode)) == {grf_mode}


def test_benchmarker_flushes_in_auto_upgraded_grf_mode(device, monkeypatch):
    # The kernel of test_auto_grf spills on the default GRF mode and is rebuilt with more GRF.
    max_grf_mode = xpu_properties()["max_grf_mode"]
    BLOCK = 1024 * 32 if max_grf_mode == "512" else 1024 * 8
    z = torch.zeros(BLOCK, dtype=torch.int32, device=device)

    @triton.jit
    def _kernel(z, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        result = tl.sum(a, axis=0, keep_dims=True)
        tl.store(z + off, a + result)

    used = _flush_grf_modes_used(monkeypatch, lambda: _kernel[(1, )](z, BLOCK=BLOCK, num_warps=2))
    assert used == {max_grf_mode}


@pytest.mark.parametrize("grf_mode, warm", [("default", False), ("256", True)])
def test_benchmarker_warms_up_flush_before_estimate(device, monkeypatch, grf_mode, warm):
    # Compiling the flush kernel inside the run time estimate of `do_bench` would make it time the kernel once.

    @triton.jit
    def add_one(x_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs) + 1)

    drv = driver.active
    x = torch.zeros(1024, device=device)
    events = []
    clear_cache = drv.clear_cache

    def run():
        events.append("run")
        add_one[(1, )](x, BLOCK=1024, grf_mode=grf_mode)

    def recording_clear_cache(cache):
        events.append("flush")
        clear_cache(cache)

    monkeypatch.setattr(drv, "clear_cache", recording_clear_cache)
    drv.get_benchmarker()(run)
    assert events[:4] == ["run", "flush", "flush", "run"] if warm else events[:3] == ["run", "flush", "run"]


@pytest.mark.parametrize("grf_mode, build_flags, expected", [
    ("default", "", "default"),
    ("default", " -cl-intel-256-GRF-per-thread", "256"),
    ("default", " -cl-intel-512-GRF-per-thread", "512"),
    ("default", " -cl-intel-192-GRF-per-thread", "192"),
    ("default", " -cl-opt-disable -cl-intel-256-GRF-per-thread", "256"),
    ("auto", "", "default"),
    ("auto", " -cl-intel-enable-auto-large-GRF-mode", "default"),
    ("128", "", "128"),
    ("160", "", "160"),
    ("192", "", "192"),
    ("256", "", "256"),
    ("256", " -cl-intel-256-GRF-per-thread", "256"),
    ("512", "", "512"),
])
def test_grf_mode_of(grf_mode, build_flags, expected):
    assert _grf_mode_of(grf_mode, build_flags) == expected


def test_benchmarker_concurrent_threads(device, monkeypatch):
    # Two threads benchmark kernels in different GRF modes at the same time; each has to flush in its own mode.

    @triton.jit
    def add_one(x_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs) + 1)

    drv = driver.active
    xs = {grf_mode: torch.zeros(1024, device=device) for grf_mode in ("default", "256")}
    for grf_mode, x in xs.items():
        add_one[(1, )](x, BLOCK=1024, grf_mode=grf_mode)  # compile before the threads start

    used = collections.defaultdict(set)
    clear_cache = drv.clear_cache

    def recording_clear_cache(cache):
        used[threading.current_thread().name].add(drv._benchmark_state.flush_grf_mode)
        clear_cache(cache)

    monkeypatch.setattr(drv, "clear_cache", recording_clear_cache)
    barrier = threading.Barrier(2)
    errors = []

    def benchmark(grf_mode):
        first_run = True

        def run():
            nonlocal first_run
            if first_run:
                first_run = False
                barrier.wait(timeout=60)  # both threads are recording by now
            add_one[(1, )](xs[grf_mode], BLOCK=1024, grf_mode=grf_mode)

        try:
            drv.get_benchmarker()(run)
        except Exception as e:
            errors.append(e)
            barrier.abort()  # do not leave the other thread waiting for this one

    threads = [threading.Thread(target=benchmark, args=(grf_mode, ), name=grf_mode) for grf_mode in xs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    assert dict(used) == {"default": {"default"}, "256": {"256"}}


def test_benchmarker_nested(device, monkeypatch):
    # A benchmark started inside another one must neither change what the outer one flushes in nor leave state behind.

    @triton.jit
    def add_one(x_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs) + 1)

    drv = driver.active
    x = torch.zeros(1024, device=device)
    add_one[(1, )](x, BLOCK=1024)
    add_one[(1, )](x, BLOCK=1024, grf_mode="256")

    used = []
    clear_cache = drv.clear_cache

    def recording_clear_cache(cache):
        used.append(drv._benchmark_state.flush_grf_mode)
        clear_cache(cache)

    monkeypatch.setattr(drv, "clear_cache", recording_clear_cache)
    inner_done = False

    def run():
        nonlocal inner_done
        if not inner_done:
            inner_done = True
            drv.get_benchmarker()(lambda: add_one[(1, )](x, BLOCK=1024))
        add_one[(1, )](x, BLOCK=1024, grf_mode="256")

    drv.get_benchmarker()(run)
    assert used[0] == "default"  # the inner benchmark
    assert used[-1] == "256"  # the outer one
    assert drv._benchmark_state.flush_grf_mode == "default"
    assert drv._benchmark_state.launched_grf_modes is None


def test_clear_cache_flush_kernel_is_hidden_from_launch_hooks(device):
    # A launch hook (for example the profiler) would treat the flush kernel as a kernel of the user.
    drv = driver.active
    cache = drv.get_empty_cache_for_benchmark()
    cache.fill_(1)
    seen = []
    state = drv._benchmark_state
    knobs.runtime.launch_enter_hook.add(seen.append)
    knobs.runtime.launch_exit_hook.add(seen.append)
    state.flush_grf_mode = "256"
    try:
        drv.clear_cache(cache)
    finally:
        state.flush_grf_mode = "default"
        knobs.runtime.launch_enter_hook.remove(seen.append)
        knobs.runtime.launch_exit_hook.remove(seen.append)
    assert seen == []
    assert int(torch.count_nonzero(cache)) == 0


def test_benchmarker_restores_state_on_error(device):
    # Autotuning takes this path for every config that raises `OutOfResources`.
    drv = driver.active

    def run():
        raise RuntimeError("config failed")

    with pytest.raises(RuntimeError):
        drv.get_benchmarker()(run)
    assert drv._benchmark_state.flush_grf_mode == "default"
    assert drv._benchmark_state.launched_grf_modes is None


def test_kernel_cache_dir_with_remote_cache_manager(tmp_path, fresh_knobs):
    from triton.backends.intel.driver import kernel_cache_dir
    from triton.runtime.cache import CacheManager, RemoteCacheManager, get_cache_manager

    class DictRemoteCacheBackend:
        data = {}

        def __init__(self, key):
            self.key = key

        def get(self, filenames):
            return {name: self.data[name] for name in filenames if name in self.data}

        def put(self, filename, data):
            self.data[filename] = data

    @triton.jit
    def noop_kernel(x_ptr):
        tl.store(x_ptr, tl.load(x_ptr))

    fresh_knobs.cache.dir = str(tmp_path)
    fresh_knobs.cache.manager_class = RemoteCacheManager
    fresh_knobs.cache.remote_manager_class = DictRemoteCacheBackend
    DictRemoteCacheBackend.data = {}

    compiled = triton.compile(triton.compiler.ASTSource(fn=noop_kernel, signature={"x_ptr": "*fp32"}))
    assert not hasattr(compiled.metadata, "cache_dir")

    resolved = kernel_cache_dir(compiled.metadata.hash)
    assert resolved == get_cache_manager(compiled.metadata.hash)._file_cache_manager.cache_dir
    assert os.path.isdir(resolved)
    assert os.path.dirname(resolved) == str(tmp_path)

    class NoLocalDirCacheManager(CacheManager):

        def __init__(self, key):
            pass

        def get_file(self, filename):
            return None

        def put(self, data, filename, binary=True):
            return filename

        def get_group(self, filename):
            return None

        def put_group(self, filename, group):
            pass

    fresh_knobs.cache.manager_class = NoLocalDirCacheManager
    with pytest.raises(RuntimeError, match=compiled.metadata.hash):
        kernel_cache_dir(compiled.metadata.hash)
