import collections
import gc
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import types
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
from triton.backends.intel import driver as intel_driver
from triton.backends.intel import extension_utils
from triton.backends.intel import sycl_runtime
from triton.backends.intel.compiler import REBUILD_SPILL_BYTES_PER_THREAD
from triton.backends.compiler import GPUTarget
from triton.backends.intel import build as intel_build
from triton.backends.intel import compiler as intel_compiler
from triton.backends.intel.driver import (CompilationHelper, _grf_mode_of, find_sycl_icpx, has_bf16_fpext,
                                          has_dp4a_operand_order_fix, has_spirv_2d_block_io)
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

    kernel = _kernel[(1, )](z_tri, BLOCK=BLOCK, num_warps=2)
    _ = torch.arange(0, BLOCK, dtype=torch.int32, device=device)

    outs = [line for line in capfd.readouterr().out.splitlines() if line]

    if "already at large GRF mode" in outs[0]:
        # IGC picked the retry's GRF mode by itself, so there is no rebuild to check (issue #9377).
        # It does so on CRI (512) and can on Xe3 (256).
        assert kernel.n_regs == int(xpu_properties()["max_grf_mode"])
        assert "retrying with large GRF mode" not in "".join(outs)
        return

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

    assert re.search("(retrying with|already at) large GRF mode", capfd.readouterr().out)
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
    retried = re.compile(r"Detected spills for \"[^\"]*\", (?:retrying with|already at) large GRF mode "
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

    # Which log testifies about the decision depends on whether the gate asked to escalate, so
    # the oracle has two sides and each is valid only where the other is not.
    escalations = retried.findall(out)  # rebuilds, and skips at the GRF mode IGC already picked
    if escalations:
        pre_bytes, pre_threshold = (int(escalations[-1][i]) for i in (0, 3))
        assert pre_bytes >= pre_threshold, f"escalated below the threshold: {escalations[-1]}"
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


def _eventless_on_v2(monkeypatch):
    xpu = types.SimpleNamespace(
        current_device=lambda: 0, get_device_capability=lambda device:
        {"driver_version": "1.17.40196", "platform_name": "Intel(R) oneAPI Unified Runtime over Level-Zero V2"})
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(xpu=xpu, utils=torch.utils))
    return intel_driver.XPUUtils._use_eventless_submit(None)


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
        # The warning points at the code that looked for SYCL, not into `sycl_runtime`.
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


def _write_shared_library(path: pathlib.Path, soname: str | None, needed: tuple[str, ...] = ()):
    """Writes the smallest 64-bit ELF shared library with a soname and needed libraries: just a dynamic section."""
    base, dynamic_offset = 0x1000, 64 + 2 * 56  # the ELF header, then two program headers
    names = ([soname] if soname else []) + list(needed)
    strtab, offsets = b"\0", {}
    for name in names:
        offsets[name] = len(strtab)
        strtab += name.encode() + b"\0"
    entries = [(1, offsets[name]) for name in needed]  # DT_NEEDED
    if soname:
        entries.append((14, offsets[soname]))  # DT_SONAME
    strtab_offset = dynamic_offset + 16 * (len(entries) + 2)
    dynamic = struct.pack("<qQ", 5, base + strtab_offset)  # DT_STRTAB
    for tag, value in entries:
        dynamic += struct.pack("<qQ", tag, value)
    dynamic += struct.pack("<qQ", 0, 0)  # DT_NULL
    size = strtab_offset + len(strtab)
    header = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 64, 0, 0, 64, 56, 2, 64, 0,
                                                             0)
    load = struct.pack("<IIQQQQQQ", 1, 4, 0, base, base, size, size, 0x1000)  # PT_LOAD of the whole file
    dynamic_header = struct.pack("<IIQQQQQQ", 2, 4, dynamic_offset, base + dynamic_offset, base + dynamic_offset,
                                 len(dynamic), len(dynamic), 8)  # PT_DYNAMIC
    path.write_bytes(header + load + dynamic_header + dynamic + strtab)


def _write_pe_image(path: pathlib.Path, imports: tuple[str, ...]):
    """Writes the smallest PE32+ image importing `imports`: one section holding the import directory."""
    section_rva = section_offset = 0x200
    directory_size = 20 * (len(imports) + 1)
    names, name_rvas = b"", []
    for name in imports:
        name_rvas.append(section_rva + directory_size + len(names))
        names += name.encode() + b"\0"
    directory = b"".join(struct.pack("<IIIII", 1, 0, 0, rva, 1) for rva in name_rvas) + bytes(20)
    section = directory + names
    optional = struct.pack("<H", 0x20B) + bytes(110)  # PE32+ magic, then the fixed part up to the directories
    directories = bytes(8) + struct.pack("<II", section_rva, directory_size) + bytes(8 * 14)  # import is the 2nd
    optional += directories
    coff = struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, len(optional), 0x2022)
    section_header = b".idata\0\0" + struct.pack("<IIIIIIHHI", len(section), section_rva, len(section), section_offset,
                                                 0, 0, 0, 0, 0x40000040)
    pe_offset = 0x40
    headers = b"MZ" + bytes(0x3A) + struct.pack("<I", pe_offset) + b"PE\0\0" + coff + optional + section_header
    assert len(headers) <= section_offset
    path.write_bytes(headers.ljust(section_offset, b"\0") + section)


def _make_sycl_install(root: pathlib.Path, soname: str, headers: bool = True, wheel: bool = False,
                       header_version: int = 20250508) -> pathlib.Path:
    """Lays out a SYCL runtime as oneAPI or, with `wheel`, the `intel-sycl-rt` wheel does, and returns its library.

    `header_version` is the `__SYCL_COMPILER_VERSION` of its headers, the runtime's build date.
    """
    library = root / "lib" / soname
    library.parent.mkdir(parents=True)
    _write_shared_library(library, soname)
    if wheel:
        # A wheel cannot hold symlinks, so `libsycl.so` is a copy.
        shutil.copyfile(library, library.with_name("libsycl.so"))
    else:
        library.with_name("libsycl.so").symlink_to(soname)
    if headers:
        (root / "include" / "sycl").mkdir(parents=True)
        (root / "include" / "sycl" / "sycl.hpp").touch()
        (root / "include" / "sycl" / "version.hpp").write_text(f"#define __SYCL_COMPILER_VERSION {header_version}\n"
                                                               f"#define __LIBSYCL_MAJOR_VERSION {soname[-1]}\n")
    return library


def _fake_torch(monkeypatch, tmp_path: pathlib.Path, runtimes: tuple[str | None, ...] | None):
    """Makes PyTorch's XPU libraries look like they link the SYCL runtimes in `runtimes`, one per library.

    None in `runtimes` is a library linking no SYCL at all; `runtimes=None` is a PyTorch without XPU
    libraries, e.g. a CPU-only build.
    """
    libraries = []
    for i, runtime in enumerate(runtimes or ()):
        library = tmp_path / "torch" / "lib" / ["libtorch_xpu.so", "libc10_xpu.so"][i]
        library.parent.mkdir(parents=True, exist_ok=True)
        _write_shared_library(library, library.name, ("libc.so.6", ) + ((runtime, ) if runtime else ()))
        libraries.append(str(library))
    monkeypatch.setattr(sycl_runtime, "_torch_xpu_libraries", lambda: libraries)


def _fake_sycl_setup(monkeypatch, tmp_path: pathlib.Path, torch_runtime: str | None, torch_headers: bool = True,
                     icpx_soname: str = "libsycl.so.8", icpx_version: int = 20250508, wheel_version: int = 20260331):
    """An `icpx` on `PATH` next to the `intel-sycl-rt` wheel (SYCL 2026.0, `libsycl.so.9`) of PyTorch's wheels.

    By default `icpx` is from oneAPI 2025.3 (`libsycl.so.8`). PyTorch's libraries link `torch_runtime`
    (None: PyTorch is not installed or has no XPU support). Returns oneAPI's compiler root as `icpx`
    reports it, the wheel's root, and the file the fake `icpx` creates when it runs.
    """
    # As in oneAPI, `latest` is a symlink.
    oneapi = tmp_path / "oneapi" / "compiler" / "latest"
    _make_sycl_install(oneapi.with_name("2025.3"), icpx_soname, header_version=icpx_version)
    oneapi.symlink_to("2025.3")
    icpx_ran = tmp_path / "icpx_ran"
    icpx = oneapi / "bin" / "icpx"
    icpx.parent.mkdir()
    icpx.write_text(f"#!/bin/sh\ntouch '{icpx_ran}'\nexit 1\n")
    icpx.chmod(0o755)
    monkeypatch.setenv("PATH", f"{icpx.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("TRITON_INTEL_SYCL_COMPILER", raising=False)
    monkeypatch.delenv("ONEAPI_ROOT", raising=False)

    wheel_root = tmp_path / "venv"
    _make_sycl_install(wheel_root, "libsycl.so.9", headers=torch_headers, wheel=True, header_version=wheel_version)
    monkeypatch.setattr(
        sycl_runtime, "_find_sycl_from_wheel", lambda include_dir:
        (include_dir + ([str(wheel_root / "include")] if torch_headers else []), [str(wheel_root / "lib")]))

    _fake_torch(monkeypatch, tmp_path, None if torch_runtime is None else (torch_runtime, torch_runtime))
    # No copy of the runtime is loaded, whatever the real PyTorch this test runs with has loaded.
    _fake_loaded_runtime(monkeypatch, None)
    return oneapi, wheel_root, icpx_ran


def _fake_loaded_runtime(monkeypatch, loaded: pathlib.Path | None):
    """Makes the copy of PyTorch's runtime the process has loaded look like `loaded` (None: none is)."""
    monkeypatch.setattr(sycl_runtime, "_loaded_sycl_runtime", lambda runtime: None if loaded is None else str(loaded))


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("torch_runtime, torch_headers, builds_against", [
    pytest.param("libsycl.so.9", True, "wheel", id="issue_8200"),
    pytest.param("libsycl.so.8", True, "oneapi", id="pytorch_links_icpx_runtime"),
    pytest.param(None, True, "oneapi", id="no_pytorch_xpu"),
    pytest.param("libsycl.so.9", False, "oneapi", id="no_headers_to_build_against"),
    pytest.param("libsycl.so.7", True, "oneapi", id="pytorch_runtime_not_installed"),
])
def test_find_sycl_prefers_pytorch_runtime(monkeypatch, recwarn, tmp_path: pathlib.Path, torch_runtime, torch_headers,
                                           builds_against):
    """Triton's helpers are built against the SYCL runtime PyTorch links.

    PyTorch hands them its `sycl::queue`, so building them against another runtime puts two SYCL
    runtimes with different ABIs into one process. With PyTorch 2.13 wheels (SYCL 2026.0) and an
    `icpx` from oneAPI 2025.3 on `PATH`, the first call on the queue segfaulted in
    `sycl::context::get_devices()`. The runtime is the soname `libtorch_xpu.so` and `libc10_xpu.so`
    record, read from the files: PyTorch does not look SYCL up at run time.
    See https://github.com/intel/intel-xpu-backend-for-triton/issues/8200.
    """
    oneapi, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, torch_runtime, torch_headers)
    expected, other = (wheel_root, tmp_path / "oneapi") if builds_against == "wheel" else (oneapi, wheel_root)

    helper = CompilationHelper()

    assert helper.libsycl_dir == [str(expected / "lib")]
    assert str(expected / "include") in helper.include_dir
    assert not any(str(other) in d for d in helper.include_dir + helper.library_dir), \
        f"the other SYCL runtime leaked into the compiler flags: {helper.include_dir + helper.library_dir}"
    # `icpx` adds its own SYCL to the build, so it may build only against that one.
    assert helper.use_sycl_compiler == (builds_against == "oneapi")
    warned = [str(w.message) for w in recwarn]
    if torch_runtime is not None and builds_against != "wheel" and torch_runtime != "libsycl.so.8":
        # PyTorch's runtime is known, yet cannot be built against: a possible crash is reported.
        assert len(warned) == 1 and torch_runtime in warned[0] and "icpx" in warned[0], warned
    else:
        assert not warned, f"unexpected warnings: {warned}"


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_find_sycl_with_wheel_without_record(monkeypatch, recwarn, tmp_path: pathlib.Path):
    """An `intel-sycl-rt` install whose dist-info has no RECORD (`importlib.metadata.files()` is None) is skipped.

    `find_sycl` also looks at the wheel when `icpx` is found, so a missing RECORD must not fail the search.
    """
    find_sycl_from_wheel = sycl_runtime._find_sycl_from_wheel
    oneapi, _, _ = _fake_sycl_setup(monkeypatch, tmp_path, torch_runtime=None)
    # The real wheel finder, reading the metadata faked below.
    monkeypatch.setattr(sycl_runtime, "_find_sycl_from_wheel", find_sycl_from_wheel)

    def metadata(name):
        if name == "intel-sycl-rt":
            return {"version": "2026.0.0"}
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "metadata", metadata)
    monkeypatch.setattr(importlib.metadata, "files", lambda name: None)

    assert sycl_runtime._find_sycl_from_wheel(["include"]) == (["include"], [])
    include_dir, sycl_dirs, use_sycl_compiler = intel_driver.find_sycl([])
    assert sycl_dirs == [str(oneapi / "lib")]
    assert use_sycl_compiler
    assert not [str(w.message) for w in recwarn]


def _make_windows_sycl_install(root: pathlib.Path, dll: str, header_version: int = 20250508):
    """Lays out a SYCL runtime on Windows as oneAPI and the wheel do: the import library in `lib`, the DLL in `bin`."""
    for directory in ("lib", "bin", "include/sycl"):
        (root / directory).mkdir(parents=True)
    (root / "lib" / "sycl.lib").touch()
    (root / "bin" / dll).touch()
    (root / "include" / "sycl" / "sycl.hpp").touch()
    (root / "include" / "sycl" / "version.hpp").write_text(f"#define __SYCL_COMPILER_VERSION {header_version}\n")


def _fake_windows_sycl_setup(monkeypatch, tmp_path: pathlib.Path, torch_runtime: str, oneapi_dll: str = "sycl8.dll",
                             oneapi_version: int = 20250508, wheel_version: int = 20250508):
    """An `icpx.exe` from oneAPI (`oneapi_dll`) and the `intel-sycl-rt` wheel (`sycl9.dll`), on Windows.

    Runs the Windows code on any platform, with PE images for `torch_xpu.dll` and `c10_xpu.dll` that
    import `torch_runtime`, and no copy of the runtime loaded. Returns oneAPI's root, the wheel's
    root, the wheel's library directories, and the directories handed to `_add_wheel_dll_directory`.
    """
    monkeypatch.setattr(sycl_runtime, "_WINDOWS", True)
    oneapi, wheel_root = tmp_path / "oneapi" / "compiler" / "latest", tmp_path / "venv"
    _make_windows_sycl_install(oneapi, oneapi_dll, oneapi_version)
    _make_windows_sycl_install(wheel_root, "sycl9.dll", wheel_version)
    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda cmd, *args, **kwargs: str(oneapi / "bin" / "icpx.exe")
        if cmd == "icpx" else real_which(cmd, *args, **kwargs))
    monkeypatch.delenv("TRITON_INTEL_SYCL_COMPILER", raising=False)
    monkeypatch.delenv("ONEAPI_ROOT", raising=False)
    # The wheel's finder on Windows returns the DLL's `bin` and the import library's `lib`.
    wheel_dirs = [str(wheel_root / "bin"), str(wheel_root / "lib")]
    monkeypatch.setattr(sycl_runtime, "_find_sycl_from_wheel", lambda include_dir:
                        (include_dir + [str(wheel_root / "include")], wheel_dirs))
    added = []
    monkeypatch.setattr(sycl_runtime, "_add_wheel_dll_directory", added.append)
    libraries = []
    for name in ("torch_xpu.dll", "c10_xpu.dll"):
        library = tmp_path / "torch" / "lib" / name
        library.parent.mkdir(parents=True, exist_ok=True)
        _write_pe_image(library, ("KERNEL32.dll", torch_runtime, "MSVCP140.dll"))
        libraries.append(str(library))
    monkeypatch.setattr(sycl_runtime, "_torch_xpu_libraries", lambda: libraries)
    monkeypatch.setattr(sycl_runtime, "_windows_module_path", lambda name: None)
    return oneapi, wheel_root, wheel_dirs, added


@pytest.mark.parametrize("torch_runtime, builds_against", [
    pytest.param("sycl9.dll", "wheel", id="issue_8200"),
    pytest.param("SYCL8.dll", "oneapi", id="pytorch_links_icpx_runtime"),  # DLL names are case-insensitive
])
def test_find_sycl_prefers_pytorch_runtime_on_windows(monkeypatch, recwarn, tmp_path: pathlib.Path, torch_runtime,
                                                      builds_against):
    """On Windows the runtime is the `syclN.dll` PyTorch's DLLs import, matched to each installation's DLL."""
    oneapi, wheel_root, wheel_dirs, added = _fake_windows_sycl_setup(monkeypatch, tmp_path, torch_runtime)

    include_dir, sycl_dirs, use_sycl_compiler = intel_driver.find_sycl([])

    if builds_against == "wheel":
        assert (sycl_dirs, use_sycl_compiler, added) == (wheel_dirs, False, [wheel_dirs])
        assert str(wheel_root / "include") in include_dir
    else:
        assert (sycl_dirs, use_sycl_compiler, added) == ([os.path.join(str(oneapi), "lib")], True, [])
    assert not [str(w.message) for w in recwarn]


@pytest.mark.parametrize("loaded", ["oneapi", None])
def test_find_sycl_builds_against_loaded_runtime_on_windows(monkeypatch, recwarn, tmp_path: pathlib.Path, loaded):
    """On Windows the loaded copy is the process's `syclN.dll` module, which oneAPI keeps in `bin`."""
    oneapi, _, wheel_dirs, added = _fake_windows_sycl_setup(monkeypatch, tmp_path, "sycl9.dll", oneapi_dll="sycl9.dll",
                                                            oneapi_version=20260930, wheel_version=20260331)
    if loaded == "oneapi":
        monkeypatch.setattr(sycl_runtime, "_windows_module_path", lambda name: str(oneapi / "bin" / "sycl9.dll")
                            if name.lower() == "sycl9.dll" else None)

    _, sycl_dirs, use_sycl_compiler = intel_driver.find_sycl([])

    if loaded == "oneapi":
        assert (sycl_dirs, use_sycl_compiler, added) == ([os.path.join(str(oneapi), "lib")], True, [])
    else:  # the oldest headers of the runtime
        assert (sycl_dirs, use_sycl_compiler, added) == (wheel_dirs, False, [wheel_dirs])
    assert not [str(w.message) for w in recwarn]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("icpx_version, builds_against", [
    pytest.param(20260601, "wheel", id="icpx_newer_than_pytorch_runtime"),
    pytest.param(20260101, "oneapi", id="icpx_older_than_pytorch_runtime"),
    pytest.param(20260331, "oneapi", id="same_version"),
])
def test_find_sycl_prefers_oldest_headers_of_same_runtime(monkeypatch, recwarn, tmp_path: pathlib.Path, icpx_version,
                                                          builds_against):
    """Without a loaded copy to go by, the installation of PyTorch's runtime with the oldest headers is used.

    The DPC++ ABI lets code built against older headers run on a newer `libsycl.so` of the same
    soname, not the reverse. With `icpx` 2026.2 on `PATH` and PyTorch's `intel-sycl-rt` 2026.0 wheel
    (both `libsycl.so.9`), helpers built with `icpx`'s headers could run on the older runtime; the
    wheel's headers are safe with either. The order of discovery decides ties.
    """
    oneapi, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9", icpx_soname="libsycl.so.9",
                                             icpx_version=icpx_version, wheel_version=20260331)

    helper = CompilationHelper()

    expected = wheel_root if builds_against == "wheel" else oneapi
    assert helper.libsycl_dir == [str(expected / "lib")]
    assert helper.use_sycl_compiler == (builds_against == "oneapi")
    assert not [str(w.message) for w in recwarn]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("loaded, torch_headers, newer, builds_against", [
    pytest.param("oneapi", True, "oneapi", "oneapi", id="setvars_loads_oneapi"),
    pytest.param("wheel", True, "wheel", "wheel", id="pytorch_loads_wheel"),
    pytest.param(None, True, "oneapi", "wheel", id="nothing_loaded"),
    pytest.param("other", True, "oneapi", "wheel", id="loaded_from_elsewhere"),
    pytest.param("wheel", False, "oneapi", "oneapi", id="loaded_copy_has_no_headers"),
])
def test_find_sycl_builds_against_loaded_runtime(monkeypatch, recwarn, tmp_path: pathlib.Path, loaded, torch_headers,
                                                 newer, builds_against):
    """The helpers are built against the installation whose copy of PyTorch's runtime the process loaded.

    Only that copy's headers describe the runtime the helpers run on, older or newer than the
    others. With `icpx` 2026.2 on `PATH` and PyTorch's `intel-sycl-rt` 2026.0 wheel (both
    `libsycl.so.9`), oneAPI's `setvars.sh` puts its runtime on `LD_LIBRARY_PATH`, which the loader
    searches before PyTorch's RUNPATH, and the 2026.0 headers do not name CRI. It also sets
    `ONEAPI_ROOT`, so `icpx` and `ONEAPI_ROOT` hold the same copy, and `icpx` builds against it.
    When the loaded copy is in no installation with headers, the oldest headers of the soname are used.
    """
    versions = (20260930, 20260331) if newer == "oneapi" else (20260331, 20260930)
    oneapi, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9", torch_headers,
                                             icpx_soname="libsycl.so.9", icpx_version=versions[0],
                                             wheel_version=versions[1])
    monkeypatch.setenv("ONEAPI_ROOT", str(oneapi.parent.parent))
    copies = {
        "oneapi": oneapi.resolve() / "lib" / "libsycl.so.9",  # the file the process maps, not `latest`
        "wheel": wheel_root / "lib" / "libsycl.so.9",
        "other": _make_sycl_install(tmp_path / "other", "libsycl.so.9"),
        None: None,
    }
    _fake_loaded_runtime(monkeypatch, copies[loaded])

    helper = CompilationHelper()

    expected = oneapi if builds_against == "oneapi" else wheel_root
    assert helper.libsycl_dir == [str(expected / "lib")]
    assert str(expected / "include") in helper.include_dir
    assert helper.use_sycl_compiler == (builds_against == "oneapi")
    assert not [str(w.message) for w in recwarn]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_find_sycl_with_pytorch_libraries_disagreeing(monkeypatch, recwarn, tmp_path: pathlib.Path):
    """PyTorch libraries linking different runtimes cannot be followed; the search is unchanged and warns."""
    oneapi, _, _ = _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9")
    _fake_torch(monkeypatch, tmp_path, ("libsycl.so.9", "libsycl.so.8"))

    helper = CompilationHelper()

    assert helper.libsycl_dir == [str(oneapi / "lib")]
    assert helper.use_sycl_compiler
    warned = [str(w.message) for w in recwarn]
    assert len(warned) == 1 and "libtorch_xpu.so needs libsycl.so.9" in warned[0] and \
        "libc10_xpu.so needs libsycl.so.8" in warned[0], warned


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_find_sycl_with_pytorch_library_without_sycl(monkeypatch, recwarn, tmp_path: pathlib.Path):
    """A PyTorch library that links no SYCL (a CPU build's leftover) does not count against the one that does."""
    _, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9")
    _fake_torch(monkeypatch, tmp_path, ("libsycl.so.9", None))

    helper = CompilationHelper()

    assert helper.libsycl_dir == [str(wheel_root / "lib")]
    assert not [str(w.message) for w in recwarn]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_find_sycl_checks_which_runtime_links(monkeypatch, recwarn, tmp_path: pathlib.Path):
    """Holding PyTorch's runtime does not make a directory safe to build against.

    Here the wheel's directory also holds a newer runtime, which `libsycl.so` links, so a helper
    built against it would load that one next to the one PyTorch loads. A dangling `libsycl.so`
    symlink, left by an uninstall, links nothing at all.
    """
    oneapi, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9")
    lib = wheel_root / "lib"
    _write_shared_library(lib / "libsycl.so.10", "libsycl.so.10")
    shutil.copyfile(lib / "libsycl.so.10", lib / "libsycl.so")

    helper = CompilationHelper()

    assert helper.libsycl_dir == [str(oneapi / "lib")]
    warned = [str(w.message) for w in recwarn]
    assert len(warned) == 1 and f"{lib} links libsycl.so.10" in warned[0], warned

    (lib / "libsycl.so").unlink()
    (lib / "libsycl.so").symlink_to("libsycl.so.11")
    assert sycl_runtime._runtime_in([str(lib)]) is None
    assert not sycl_runtime._links_runtime([str(lib)], "libsycl.so.9")


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_helper_cache_key_follows_runtime_upgrade_in_place(monkeypatch, request, tmp_path: pathlib.Path):
    """A cached helper is not reused after the SYCL runtime in the same directory changes.

    `pip install -U` replaces the runtime without moving it, so the directory in the cache key stays
    the same while the helper built before still needs the old soname.
    """
    oneapi, _, _ = _fake_sycl_setup(monkeypatch, tmp_path, None)
    request.addfinalizer(intel_driver.get_hasher_common.cache_clear)

    def cache_key() -> tuple[list[str], str]:
        monkeypatch.setattr(intel_driver, "COMPILATION_HELPER", CompilationHelper())
        intel_driver.get_hasher_common.cache_clear()
        return intel_driver.COMPILATION_HELPER.libsycl_dir, intel_driver.get_hasher_common().hexdigest()

    dirs_before, key_before = cache_key()
    lib = oneapi.with_name("2025.3") / "lib"
    _write_shared_library(lib / "libsycl.so.9", "libsycl.so.9")
    (lib / "libsycl.so").unlink()
    (lib / "libsycl.so").symlink_to("libsycl.so.9")
    dirs_after, key_after = cache_key()

    assert dirs_before == dirs_after == [str(oneapi / "lib")]
    assert key_before != key_after


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_helper_cache_key_follows_sycl_headers(monkeypatch, request, tmp_path: pathlib.Path):
    """A cached helper is not reused after the SYCL headers it was built against change.

    Releases of one SYCL major share a soname (`libsycl.so.9` for 2026.0, 2026.1 and 2026.2), so
    replacing the `intel-sycl-rt` wheel by an older one changes neither the directory nor the soname
    in the cache key. The helper built against the newer headers would then run on the older runtime,
    which is the one direction the runtime's ABI does not allow.
    """
    oneapi, _, _ = _fake_sycl_setup(monkeypatch, tmp_path, None, icpx_soname="libsycl.so.9", icpx_version=20260930)
    request.addfinalizer(intel_driver.get_hasher_common.cache_clear)

    def cache_key() -> tuple[list[str], str]:
        monkeypatch.setattr(intel_driver, "COMPILATION_HELPER", CompilationHelper())
        intel_driver.get_hasher_common.cache_clear()
        return intel_driver.COMPILATION_HELPER.libsycl_dir, intel_driver.get_hasher_common().hexdigest()

    dirs_before, key_before = cache_key()
    assert cache_key() == (dirs_before, key_before)
    version_header = oneapi.with_name("2025.3") / "include" / "sycl" / "version.hpp"
    version_header.write_text(version_header.read_text().replace("20260930", "20260331"))
    dirs_after, key_after = cache_key()

    assert dirs_before == dirs_after == [str(oneapi / "lib")]
    assert key_before != key_after


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("in_package, recorded", [
    pytest.param(True, True, id="wheel"),
    pytest.param(True, False, id="editable"),
    pytest.param(True, None, id="source_tree"),
    pytest.param(False, True, id="only_in_metadata"),
])
def test_torch_xpu_libraries_found_in_package_first(monkeypatch, tmp_path: pathlib.Path, in_package, recorded):
    """PyTorch's XPU libraries are looked up in the package's `torch/lib`, and in its metadata only if not there.

    The metadata lists every file the wheel installed, about 15,000 for PyTorch, and reading it took
    most of the discovery's time; the package lookup checks two paths. It also covers
    what the metadata does not: an editable install (`pip install -e`, `setup.py develop`) records only
    the files that redirect to the source tree, and a tree on `PYTHONPATH` has no metadata at all.
    """
    package = tmp_path / "src" / "torch"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "libtorch_cpu.so").touch()
    installed = tmp_path / "site-packages"
    library_dir = package / "lib" if in_package else installed / "torch" / "lib"
    library_dir.mkdir(parents=True, exist_ok=True)
    for name in ("libtorch_xpu.so", "libc10_xpu.so"):
        _write_shared_library(library_dir / name, name, ("libc.so.6", "libsycl.so.9"))

    read_metadata = []

    def files(name):
        assert name == "torch"
        read_metadata.append(name)
        if recorded is None:
            raise importlib.metadata.PackageNotFoundError(name)
        listed = ["__editable__.torch-2.16.0.pth", "torch-2.16.0.dist-info/RECORD"]
        if recorded:
            listed += ["torch/lib/libtorch_xpu.so", "torch/lib/libc10_xpu.so"]
        paths = [importlib.metadata.PackagePath(path) for path in listed]
        for path in paths:
            path.dist = types.SimpleNamespace(locate_file=lambda path: installed / path)
        return paths

    spec = importlib.machinery.ModuleSpec("torch", None, is_package=True)
    spec.submodule_search_locations = [str(package)]
    monkeypatch.setattr(importlib.metadata, "files", files)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec if name == "torch" else None)

    assert sorted(sycl_runtime._torch_xpu_libraries()) == sorted(
        str(library_dir / name) for name in ("libtorch_xpu.so", "libc10_xpu.so"))
    assert read_metadata == ([] if in_package else ["torch"])
    assert sycl_runtime._torch_sycl_runtime() == "libsycl.so.9"


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_find_sycl_warns_when_pytorch_runtime_is_unreadable(monkeypatch, recwarn, tmp_path: pathlib.Path):
    """PyTorch has XPU libraries but none tells its SYCL runtime: the search is unchanged, and says so."""
    oneapi, _, _ = _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9")
    _fake_torch(monkeypatch, tmp_path, (None, None))

    helper = CompilationHelper()

    assert helper.libsycl_dir == [str(oneapi / "lib")]
    warned = [str(w.message) for w in recwarn]
    assert len(warned) == 1 and "libtorch_xpu.so" in warned[0] and "SYCL runtime" in warned[0], warned


def test_windows_runtime_next_to_import_library(tmp_path: pathlib.Path):
    """On Windows the runtime of a SYCL install is the `syclN.dll` beside its import library, or in `bin`.

    The wheel's finder returns both directories; oneAPI's return `lib` only, which holds the import
    library, while the DLL is in the sibling `bin`.
    """
    oneapi = tmp_path / "compiler" / "latest"
    (oneapi / "lib").mkdir(parents=True)
    (oneapi / "bin").mkdir()
    (oneapi / "lib" / "sycl8.lib").touch()
    assert sycl_runtime._windows_runtime_in(str(oneapi / "lib")) is None
    for name in ("sycl8.dll", "sycl8d.dll", "sycl-jit.dll", "icx.exe"):
        (oneapi / "bin" / name).touch()
    assert sycl_runtime._windows_runtime_in(str(oneapi / "lib")) == "sycl8.dll"
    assert sycl_runtime._windows_runtime_in(str(oneapi / "bin")) == "sycl8.dll"
    # Two runtimes in one place: which one `sycl.lib` links cannot be told from the names.
    (oneapi / "bin" / "sycl9.dll").touch()
    assert sycl_runtime._windows_runtime_in(str(oneapi / "lib")) is None
    # A DLL beside the import library wins over the sibling directory.
    (oneapi / "lib" / "sycl9.dll").touch()
    assert sycl_runtime._windows_runtime_in(str(oneapi / "lib")) == "sycl9.dll"
    assert sycl_runtime._windows_runtime_in(str(tmp_path / "missing" / "lib")) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the libraries mapped into this process")
def test_elf_dynamic_of_a_real_library():
    """The ELF reader reads real shared libraries, not only the fakes above: libc's soname is the same everywhere."""
    with open("/proc/self/maps") as maps:
        mapped = {
            fields[5]
            for fields in (line.split(maxsplit=5) for line in maps.read().splitlines())
            if len(fields) == 6
        }
    libc = next((path for path in mapped if re.fullmatch(r"libc(\.so\.6|-[\d.]+\.so)", os.path.basename(path))), None)
    if libc is None:
        pytest.skip(f"no glibc mapped into this process: {sorted(mapped)}")

    soname, needed = sycl_runtime._elf_dynamic(libc)
    assert soname == "libc.so.6"
    assert any(name.startswith("ld-linux") for name in needed), needed
    assert sycl_runtime._soname(libc) == "libc.so.6"
    assert sycl_runtime._pe_imports(libc) is None


def test_pe_imports(tmp_path: pathlib.Path):
    """The PE reader finds the DLLs a Windows PyTorch's `torch_xpu.dll` imports, among them its SYCL runtime."""
    image = tmp_path / "torch_xpu.dll"
    _write_pe_image(image, ("KERNEL32.dll", "sycl9.dll", "c10_xpu.dll"))

    assert sycl_runtime._pe_imports(str(image)) == ["KERNEL32.dll", "sycl9.dll", "c10_xpu.dll"]
    assert [name for name in sycl_runtime._pe_imports(str(image))
            if re.fullmatch(r"sycl\d*\.dll", name)] == ["sycl9.dll"]
    _write_pe_image(image, ())
    assert sycl_runtime._pe_imports(str(image)) == []
    (tmp_path / "not_pe.dll").write_bytes(b"\x7fELF" + bytes(64))
    assert sycl_runtime._pe_imports(str(tmp_path / "not_pe.dll")) is None


def test_torch_sycl_runtime_of_installed_pytorch():
    """The runtime PyTorch links is read from the installed PyTorch's own libraries, without importing it."""
    libraries = sycl_runtime._torch_xpu_libraries()
    if not libraries:
        pytest.skip("the installed PyTorch has no XPU libraries")

    runtime = sycl_runtime._torch_sycl_runtime()
    assert runtime is not None and re.fullmatch(r"libsycl\.so(\.\d+)*|sycl\d*\.dll", runtime, re.IGNORECASE), runtime


def _write_maps(path: pathlib.Path, files: list[str]):
    """Writes a `/proc/self/maps` that maps each of `files`, after an anonymous mapping."""
    lines = ["7f0000000000-7f0000001000 rw-p 00000000 00:00 0\n"]
    lines += [
        f"7f{i:010x}-7f{i + 1:010x} r-xp 00000000 08:01 {42 + i}                       {file}\n"
        for i, file in enumerate(files, start=1)
    ]
    # The kernel writes file names as the bytes they are, which `os.fsencode` gives back.
    path.write_bytes(os.fsencode("".join(lines)))


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_loaded_sycl_runtime_reads_process_maps(tmp_path: pathlib.Path):
    """The loaded runtime is the mapped file whose soname is PyTorch's, whatever the file is called."""
    loaded = tmp_path / "a" / "lib" / "libsycl.so.9.0.0"
    older = tmp_path / "b" / "lib" / "libsycl.so.8"
    libc = tmp_path / "c" / "libc.so.6"
    for library, soname in ((loaded, "libsycl.so.9"), (older, "libsycl.so.8"), (libc, "libc.so.6")):
        library.parent.mkdir(parents=True)
        _write_shared_library(library, soname)
    maps = tmp_path / "maps"
    # A library is mapped once per segment.
    _write_maps(maps, [str(libc), str(loaded), str(loaded), str(older), str(loaded)])

    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.9", str(maps)) == os.path.realpath(loaded)
    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.8", str(maps)) == os.path.realpath(older)
    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.7", str(maps)) is None


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_loaded_sycl_runtime_is_unknown_with_two_copies(tmp_path: pathlib.Path):
    """Two mapped files with PyTorch's soname do not tell which one PyTorch uses."""
    copies = [tmp_path / name / "libsycl.so.9" for name in ("a", "b")]
    for copy in copies:
        copy.parent.mkdir()
        _write_shared_library(copy, "libsycl.so.9")
    maps = tmp_path / "maps"
    _write_maps(maps, [str(copy) for copy in copies])

    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.9", str(maps)) is None


@pytest.mark.skipif(sys.platform.startswith("win"), reason="Windows has no /proc/self/maps")
def test_loaded_sycl_runtime_ignores_deleted_and_unreadable(tmp_path: pathlib.Path):
    """A runtime replaced on disk after it was loaded, or maps that cannot be read, tell nothing."""
    maps = tmp_path / "maps"
    _write_maps(maps, [str(tmp_path / "x" / "libsycl.so.9") + " (deleted)"])

    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.9", str(maps)) is None
    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.9", str(tmp_path / "missing")) is None


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_loaded_sycl_runtime_reads_file_names_in_any_encoding(tmp_path: pathlib.Path):
    """A mapped file whose name is not UTF-8, e.g. a Latin-1 one, does not stop the lookup.

    File names are bytes. The runtime is found, as a path that opens, even under such a directory.
    """
    latin1 = os.fsdecode(os.fsencode(tmp_path) + b"/caf\xe9")
    loaded = pathlib.Path(latin1) / "lib" / "libsycl.so.9"
    loaded.parent.mkdir(parents=True)
    _write_shared_library(loaded, "libsycl.so.9")
    maps = tmp_path / "maps"
    _write_maps(maps, [os.path.join(latin1, "data.bin"), str(loaded)])

    assert sycl_runtime._loaded_sycl_runtime("libsycl.so.9", str(maps)) == os.path.realpath(loaded)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
def test_holds_runtime_file(tmp_path: pathlib.Path):
    """An installation holds the loaded runtime if its library directory has that very file under the soname."""
    library = _make_sycl_install(tmp_path / "2025.3", "libsycl.so.9")
    (tmp_path / "latest").symlink_to("2025.3")  # as oneAPI's `latest`
    other = _make_sycl_install(tmp_path / "other", "libsycl.so.9")

    assert sycl_runtime._holds_runtime_file([str(tmp_path / "latest" / "lib")], "libsycl.so.9", str(library))
    assert not sycl_runtime._holds_runtime_file([str(other.parent)], "libsycl.so.9", str(library))
    assert not sycl_runtime._holds_runtime_file([str(tmp_path / "nope")], "libsycl.so.9", str(library))


def test_loaded_sycl_runtime_of_installed_pytorch():
    """Once PyTorch is imported, its runtime is found among the files the process has loaded."""
    if not sycl_runtime._torch_xpu_libraries() or not getattr(torch, "xpu", None) or not torch.xpu.is_available():
        pytest.skip("the installed PyTorch has no XPU support")

    runtime = sycl_runtime._torch_sycl_runtime()
    loaded = sycl_runtime._loaded_sycl_runtime(runtime)

    assert loaded and os.path.isfile(loaded), loaded
    if sys.platform.startswith("win"):
        assert os.path.basename(loaded).lower() == runtime.lower()
    else:
        assert sycl_runtime._soname(loaded) == runtime


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("torch_runtime, runs_icpx", [("libsycl.so.9", False), ("libsycl.so.8", True)])
def test_helpers_built_without_icpx_for_pytorch_runtime(monkeypatch, request, tmp_path: pathlib.Path, torch_runtime,
                                                        runs_icpx):
    """Helpers built against PyTorch's SYCL runtime are compiled by the host compiler, not `icpx`.

    `icpx` adds its own SYCL headers and runtime to the build, which need not be PyTorch's.
    """
    _, _, icpx_ran = _fake_sycl_setup(monkeypatch, tmp_path, torch_runtime)
    monkeypatch.setattr(intel_driver, "COMPILATION_HELPER", CompilationHelper())
    # `get_hasher_common` caches a hash of the fake helper above.
    request.addfinalizer(intel_driver.get_hasher_common.cache_clear)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CXX", raising=False)

    # The build fails with either compiler, so no fake runtime is ever loaded; what is checked is
    # which compiler ran.
    with pytest.raises(RuntimeError):
        intel_driver.compile_module_from_src("#error stop after choosing the compiler\n", "sycl_compiler_choice")

    assert icpx_ran.exists() == runs_icpx


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("torch_runtime, explains", [("libsycl.so.9", True), ("libsycl.so.8", False)])
def test_helpers_explain_why_icpx_is_not_used(monkeypatch, request, tmp_path: pathlib.Path, torch_runtime, explains):
    """With `icpx` the only C++ compiler, a build that may not use it says why it needs another one."""
    _, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, torch_runtime)
    monkeypatch.setattr(intel_driver, "COMPILATION_HELPER", CompilationHelper())
    request.addfinalizer(intel_driver.get_hasher_common.cache_clear)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CXX", raising=False)
    # Pick the SYCL to build against with `icpx` on `PATH`, then leave the build no compiler at all: only
    # a SYCL compiler that was passed over is worth explaining.
    assert intel_driver.COMPILATION_HELPER.use_sycl_compiler is not explains
    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda cmd, *args, **kwargs: None
        if cmd in ("clang++", "g++", "icpx") else real_which(cmd, *args, **kwargs))

    with pytest.raises(RuntimeError, match=r"^Failed to find C\+\+ compiler\.") as error:
        intel_driver.compile_module_from_src("#error stop after choosing the compiler\n", "sycl_compiler_hint")

    if explains:
        assert re.fullmatch(
            r".* A SYCL compiler such as icpx is not used .* built against the SYCL in " +
            re.escape(str(wheel_root / "lib")) + r",.* need a host C\+\+ compiler .*", str(error.value)), error.value
    else:
        assert "is not used" not in str(error.value)


class _HelperBuilt(Exception):
    pass


def _helper_build(monkeypatch, name: str, inject_pytorch: bool):
    """The cache key of a `compile_module_from_src` build and what `_build` gets."""
    monkeypatch.setenv("INJECT_PYTORCH", str(inject_pytorch))
    seen = {}

    def no_cache(key):
        seen["key"] = key
        return types.SimpleNamespace(get_file=lambda filename: None)

    def build(name, src, srcdir, library_dirs, include_dirs, libraries, ccflags, **kwargs):
        seen.update(library_dirs=library_dirs, include_dirs=include_dirs, libraries=libraries, ccflags=ccflags)
        raise _HelperBuilt

    monkeypatch.setattr(intel_driver, "get_cache_manager", no_cache)
    monkeypatch.setattr(intel_driver, "_build", build)
    with pytest.raises(_HelperBuilt):
        intel_driver.compile_module_from_src("int helper;\n", name)
    return seen


@pytest.fixture
def compilation_helper(monkeypatch):
    """A `COMPILATION_HELPER` that has not computed its options yet, and finds no SYCL."""
    monkeypatch.setattr(intel_driver, "find_sycl", lambda include_dir: (include_dir, [], False))
    monkeypatch.setattr(intel_driver, "COMPILATION_HELPER", CompilationHelper())
    intel_driver.get_hasher_common.cache_clear()
    yield intel_driver.COMPILATION_HELPER
    intel_driver.get_hasher_common.cache_clear()


@pytest.mark.parametrize("name", ["spirv_probes_impl", "arch_utils", "extension_utils_impl", "proton_utils"])
def test_only_spirv_utils_links_libtorch(monkeypatch, compilation_helper, name):
    """With `INJECT_PYTORCH=True` only `spirv_utils` links libtorch, and the key holds what a helper links.

    The SPIR-V probe worker could not load a probe library linked against libtorch, so every JIT probe failed
    (#9372). A build that linked other libraries, such as one cached before, must not be reused.
    """
    with_torch = _helper_build(monkeypatch, "spirv_utils", True)
    helper = _helper_build(monkeypatch, name, True)
    libtorch = ["torch", "torch_cpu", "c10"] if os.name == "nt" else ["torch"]
    assert with_torch["libraries"] == helper["libraries"] + libtorch
    assert "torch" not in helper["libraries"]
    assert _helper_build(monkeypatch, name, False) == helper
    compilation_helper.libraries = compilation_helper.libraries + ["extra"]
    assert _helper_build(monkeypatch, name, False)["key"] != helper["key"]


def test_inject_pytorch_set_after_another_helper_was_built(monkeypatch, compilation_helper):
    """`spirv_utils` gets torch's headers and libtorch if `INJECT_PYTORCH` is set after the first helper is loaded.

    `triton_kernels_benchmark` sets it when imported, which can come after the target was queried. The build must be
    the one of a process that had it set from the start, and not the one without the profiler scope.
    """
    _helper_build(monkeypatch, "arch_utils", False)
    plain = _helper_build(monkeypatch, "spirv_utils", False)
    late = _helper_build(monkeypatch, "spirv_utils", True)
    assert any(os.path.isfile(os.path.join(path, "ATen", "record_function.h")) for path in late["include_dirs"])
    assert any("INJECT_PYTORCH" in flag for flag in late["ccflags"])
    assert "torch" in late["libraries"] and len(late["library_dirs"]) == len(plain["library_dirs"]) + 1
    assert late["key"] != plain["key"]
    assert _helper_build(monkeypatch, "spirv_utils", False) == plain

    monkeypatch.setattr(intel_driver, "COMPILATION_HELPER", CompilationHelper())
    assert _helper_build(monkeypatch, "spirv_utils", True) == late


def _windows_launcher_command(monkeypatch, cxx: str, sycl_compiler: bool) -> list[str]:
    """The command that builds `spirv_utils` with `INJECT_PYTORCH=True` on Windows."""
    found = {"icpx": "icpx"} if sycl_compiler else {}
    found.update({cxx: cxx, os.path.basename(cxx): cxx})
    monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kwargs: found.get(cmd))
    monkeypatch.setenv("CXX", cxx)
    monkeypatch.setenv("INJECT_PYTORCH", "True")
    monkeypatch.delenv("TRITON_SUPPRESS_SYCL_DISABLE_FSYCL_SYCLHPP_WARNING", raising=False)
    monkeypatch.delenv("TRITON_SUPPRESS_GCC_HOST_CODE_DEPRECATION_WARNINGS", raising=False)
    windows = types.SimpleNamespace(**{**vars(os), "name": "nt"})
    monkeypatch.setattr(intel_driver, "os", windows)
    monkeypatch.setattr(intel_build, "os", windows)
    monkeypatch.setattr(intel_driver, "find_sycl", lambda include_dir: (include_dir, ["sycl_lib"], sycl_compiler))
    monkeypatch.setattr(intel_driver, "get_cache_manager",
                        lambda key: types.SimpleNamespace(get_file=lambda filename: None))
    cmds = []

    def run(cmd, **kwargs):
        cmds.append(cmd)
        raise _HelperBuilt

    # Only the build's own `subprocess`: `platform.architecture` also runs a command.
    monkeypatch.setattr(intel_build, "subprocess", types.SimpleNamespace(**{**vars(subprocess), "run": run}))
    with pytest.raises(_HelperBuilt):
        intel_driver.compile_module_from_src("int launcher;\n", "spirv_utils", _eventless_on_v2(monkeypatch))
    return cmds[0]


@pytest.mark.parametrize("compiler, sycl", [("cl", False), ("cl", True), ("clang-cl", True), ("icx-cl", True)])
def test_msvc_launcher_command(monkeypatch, compilation_helper, tmp_path: pathlib.Path, compiler, sycl):
    """`cl` hands everything after `/link` to the linker, so compiler flags go before it and linker flags after."""
    cmd = _windows_launcher_command(monkeypatch, str(tmp_path / compiler), sycl)
    assert "-DENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT" not in cmd, cmd
    link = cmd.index("/link")
    compiler_args, linker_args = cmd[:link], cmd[link:]
    assert {"-DTRITON_INTEL_INJECT_PYTORCH=1", "-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING"} <= set(compiler_args), cmd
    assert {"/LIBPATH:sycl_lib", "torch.lib", "torch_cpu.lib", "c10.lib"} <= set(linker_args), cmd
    assert "/LIBPATH:sycl_lib" not in compiler_args, cmd
    assert not {"-Wno-deprecated-declarations", "-std=c++20"} & set(cmd), cmd  # `cl` has its own flags for these


def test_icpx_launcher_command_on_windows(monkeypatch, compilation_helper, tmp_path: pathlib.Path):
    """`icpx` stops on MSVC's `/std:c++20`."""
    cmd = _windows_launcher_command(monkeypatch, str(tmp_path / "icpx"), True)
    assert "-DENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT" in cmd, cmd
    assert {"-DTRITON_INTEL_INJECT_PYTORCH=1", "-std=c++20", "-fsycl", "-ltorch_cpu", "-lc10"} <= set(cmd), cmd
    assert not [arg for arg in cmd if arg.startswith(("/D", "/std:", "/LIBPATH:"))], cmd


def test_probed_options_unchanged_by_inject_pytorch(device, tmp_path):
    """In a cold cache, `INJECT_PYTORCH=True` (set by the benchmark suite) gives the same probed options and target.

    `INJECT_PYTORCH=True` used to link libtorch into the SPIR-V probe library too, which the `python -I` probe
    worker could not load, so every JIT probe came back False (#9372).
    """
    script = ("import torch\n"
              "from triton.runtime.driver import driver\n"
              "from triton.compiler.compiler import make_backend\n"
              "target = driver.active.get_current_target()\n"
              "options = make_backend(target).parse_options({})\n"
              "print(sorted(vars(options).items()), sorted(target.arch.items()))\n")
    seen = {}
    for inject_pytorch in ("False", "True"):
        env = dict(os.environ, INJECT_PYTORCH=inject_pytorch, TRITON_CACHE_DIR=str(tmp_path / inject_pytorch))
        # The JIT probes; an AOT compile asks `ocloc` instead.
        env.pop("TRITON_XPU_GEN_NATIVE_CODE", None)
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr
        seen[inject_pytorch] = proc.stdout
    assert seen["True"] == seen["False"]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="host compilers are looked up as on Linux")
@pytest.mark.parametrize("sycl_compiler", [None, "icpx"])
@pytest.mark.parametrize("use_sycl_compiler", [True, False])
def test_build_uses_host_compiler_when_asked(monkeypatch, tmp_path: pathlib.Path, sycl_compiler, use_sycl_compiler):
    """`use_sycl_compiler=False` makes `_build` use the host C++ compiler, even with a SYCL compiler at hand.

    Also when `TRITON_INTEL_SYCL_COMPILER` names one: the caller has decided, and warned if it ignored it.
    """
    compilers = {}
    for name in ("icpx", "g++"):
        compiler = tmp_path / "bin" / name
        compiler.parent.mkdir(exist_ok=True)
        compiler.write_text(f"#!/bin/sh\ntouch '{tmp_path / name}.ran'\nexit 1\n")
        compiler.chmod(0o755)
        compilers[name] = str(compiler)
    monkeypatch.setattr(intel_build.shutil, "which", lambda name, *a, **k: compilers.get(name))
    monkeypatch.delenv("CXX", raising=False)
    if sycl_compiler:
        monkeypatch.setenv("TRITON_INTEL_SYCL_COMPILER", sycl_compiler)
    else:
        monkeypatch.delenv("TRITON_INTEL_SYCL_COMPILER", raising=False)
    source = tmp_path / "helper.c"
    source.write_text("")

    with pytest.raises(RuntimeError):  # both fake compilers fail
        intel_build._build("helper", str(source), str(tmp_path), [], [], [], [], use_sycl_compiler=use_sycl_compiler)

    ran = {name for name in ("icpx", "g++") if (tmp_path / f"{name}.ran").exists()}
    assert ran == ({"icpx"} if use_sycl_compiler else {"g++"})


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("torch_runtime, icpx_installed, warns", [
    pytest.param("libsycl.so.9", True, True, id="icpx_passed_over"),
    pytest.param("libsycl.so.8", True, False, id="icpx_used"),
    pytest.param("libsycl.so.9", False, False, id="icpx_not_installed"),
])
def test_find_sycl_warns_when_sycl_compiler_knob_is_not_used(monkeypatch, recwarn, tmp_path: pathlib.Path,
                                                             torch_runtime, icpx_installed, warns):
    """`TRITON_INTEL_SYCL_COMPILER` is not ignored silently when PyTorch's runtime rules its compiler out.

    The search warns once, when it chooses, and `_build` then only does as told. A compiler that is
    not installed was not passed over, so there is nothing to warn about.
    """
    _fake_sycl_setup(monkeypatch, tmp_path, torch_runtime)
    monkeypatch.setenv("TRITON_INTEL_SYCL_COMPILER", "icpx")
    if not icpx_installed:
        real_which = shutil.which
        monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kwargs: None
                            if cmd == "icpx" else real_which(cmd, *args, **kwargs))

    helper = CompilationHelper()

    assert helper.use_sycl_compiler == (torch_runtime == "libsycl.so.8")
    warned = [str(w.message) for w in recwarn]
    if warns:
        assert len(warned) == 1 and "TRITON_INTEL_SYCL_COMPILER=icpx is not used" in warned[0] and \
            "intel-sycl-rt" in warned[0], warned
    else:
        assert not warned, f"unexpected warnings: {warned}"


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("icpx_installed", [True, False])
def test_find_sycl_warns_about_oneapi_root_only_without_icpx(monkeypatch, recwarn, tmp_path: pathlib.Path,
                                                             icpx_installed):
    """Looking at every installation does not warn about a `ONEAPI_ROOT` that `icpx` made irrelevant.

    Without `icpx` half an install there is where SYCL would have come from, as before PyTorch's
    runtime was taken into account, so that still warns.
    """
    _fake_sycl_setup(monkeypatch, tmp_path, "libsycl.so.9")
    half_install = tmp_path / "half_oneapi"
    (half_install / "compiler" / "latest" / "lib").mkdir(parents=True)
    monkeypatch.setenv("ONEAPI_ROOT", str(half_install))
    if not icpx_installed:
        real_which = shutil.which
        monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kwargs: None
                            if cmd == "icpx" else real_which(cmd, *args, **kwargs))

    intel_driver.find_sycl([])

    warned = [w for w in recwarn if "does not provide SYCL" in str(w.message)]
    if icpx_installed:
        assert not warned, [str(w.message) for w in warned]
    else:
        assert [w.filename for w in warned] == [__file__], [str(w.message) for w in recwarn]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fixtures are ELF shared libraries")
@pytest.mark.parametrize("torch_runtime, wheel_chosen", [("libsycl.so.9", True), ("libsycl.so.8", False)])
def test_find_sycl_adds_wheel_dll_directory_only_when_chosen(monkeypatch, tmp_path: pathlib.Path, torch_runtime,
                                                             wheel_chosen):
    """The wheel's `bin` becomes a DLL directory of the process only when the helpers use the wheel."""
    _, wheel_root, _ = _fake_sycl_setup(monkeypatch, tmp_path, torch_runtime)
    added = []
    monkeypatch.setattr(sycl_runtime, "_add_wheel_dll_directory", added.append)

    _, sycl_dirs, _ = intel_driver.find_sycl([])

    assert added == ([[str(wheel_root / "lib")]] if wheel_chosen else [])
    assert (sycl_dirs == [str(wheel_root / "lib")]) == wheel_chosen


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


@pytest.mark.parametrize("version, expected", [
    ("1.17.39758+10", False),  # compute-runtime 26.35.39758.10 (IGC 2.41.5), mis-pairs dp4a operands (#7854)
    ("1.17.40195+99", False),
    ("1.17.40196+8", True),  # 26.40.40196.8 (IGC 2.42.6), the first release with the IGC fix
    ("1.17.40500+1", True),
    ("26.35.39758.10", False),  # an `ocloc` version
    ("26.40.40196.8", True),
    ("1.6.35096+9", False),  # the LTS threshold release
    ("garbage", False),  # unknown: keep the explicit dp4a lowering, correct with every IGC
    ("", False),
    (None, False),
])
def test_has_dp4a_operand_order_fix(version, expected):
    assert has_dp4a_operand_order_fix(version) is expected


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


@pytest.mark.parametrize("version, uses_dp4a", [("1.17.39758+10", True),  # compute-runtime 26.35.39758.10 (IGC 2.41.5)
                                                ("1.17.40196+8", False),  # 26.40.40196.8 (IGC 2.42.6)
                                                ])
def test_int8_fma_dot_lowering_follows_driver_version(device, fresh_knobs, version, uses_dp4a):
    """An INT8 dot on the FMA path is lowered to dp4a where IGC predates 2.42 (#7854)."""
    fresh_knobs.intel.gen_native_code = False

    @triton.jit
    def _kernel(a_ptr, b_ptr, c_ptr, x_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        idx = offs[:, None] * BLOCK + offs[None, :]
        a = tl.load(a_ptr + idx)
        b = tl.load(b_ptr + idx)
        tl.store(c_ptr + idx, tl.dot(a, b, acc=tl.load(c_ptr + idx), out_dtype=tl.int32))
        # An IEEE f32 dot cannot use DPAS, so every dot of the function takes the FMA path.
        x = tl.load(x_ptr + idx)
        tl.store(x_ptr + idx, tl.dot(x, x, input_precision="ieee"))

    src = triton.compiler.ASTSource(
        _kernel, signature={"a_ptr": "*i8", "b_ptr": "*i8", "c_ptr": "*i32", "x_ptr": "*fp32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 32})
    compiled = triton.compile(src, target=_target_with_driver_version(version))
    assert "#ttig.dpas" not in compiled.asm["ttgir"]
    dp4a = compiled.asm["llir"].count("GenISA.dp4a")
    if uses_dp4a:
        assert dp4a > 0
    else:
        assert dp4a == 0


@pytest.mark.parametrize("option, native, ocloc_version, driver_version, expected", [
    ("has_spirv_2d_block_io", False, "26.18.38308.1", "1.17.39122+11", True),  # JIT: the driver's IGC compiles
    ("has_spirv_2d_block_io", False, "26.27.39122.11", "1.15.38308+1", False),
    ("has_spirv_2d_block_io", True, "26.18.38308.1", "1.17.39122+11", False),  # AOT: `ocloc`'s IGC does
    ("has_spirv_2d_block_io", True, "26.27.39122.11", "1.15.38308+1", True),
    ("has_spirv_2d_block_io", True, None, "1.15.38308+1", False),  # no usable `ocloc`: fall back to the driver
    ("has_spirv_2d_block_io", True, None, "1.17.39122+11", True),
    ("has_dp4a_operand_order_fix", True, "26.35.39758.10", "1.17.40196+8", False),  # AOT: `ocloc`'s IGC 2.41.5
    ("has_dp4a_operand_order_fix", True, "26.40.40196.8", "1.17.39758+10", True),  # AOT: `ocloc`'s IGC 2.42.6
    ("has_dp4a_operand_order_fix", False, "26.35.39758.10", "1.17.40196+8", True),  # JIT: the driver's IGC 2.42.6
    ("has_dp4a_operand_order_fix", True, None, "1.17.40196+8", False),  # no usable `ocloc`: keep dp4a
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


def test_rebuild_skipped_at_the_grf_mode_igc_picked(device, monkeypatch, capfd, fresh_knobs):
    """`load_binary` does not rebuild a spilling kernel at the GRF mode its first build already has (issue #9377), and
    reports the flags the rebuild would have settled on. IGC picks 512 for this kernel on CRI, 128 or 256 on Xe3 and 128
    elsewhere, so two escalation modes are passed explicitly: one is IGC's pick and skips, the other rebuilds."""
    fresh_knobs.intel.gen_native_code = False
    monkeypatch.setenv("TRITON_DEBUG", "1")
    _spilling_sum, z, block, _ = _spilling_kernel(device)
    kernel = _spilling_sum.warmup(z, BLOCK=block, grid=(1, ), num_warps=2)
    skipped = []
    for max_grf_mode in ("256", "512") if xpu_properties()["max_grf_mode"] == "512" else ("128", "256"):
        capfd.readouterr()
        module, function, n_regs, *_ = driver.active.utils.load_binary(kernel.name, kernel.kernel,
                                                                       kernel.metadata.shared,
                                                                       kernel.metadata.build_flags, True,
                                                                       driver.active.get_current_device(), max_grf_mode)

        out = capfd.readouterr().out
        skip = "already at large GRF mode" in out
        assert ("retrying with large GRF mode" in out) is not skip, out
        assert n_regs == int(max_grf_mode)
        # `function` is valid while `module` is alive.
        assert f"-cl-intel-{max_grf_mode}-GRF-per-thread" in driver.active.utils.get_build_flags(function)
        del module
        if skip:
            skipped.append(max_grf_mode)
    assert len(skipped) == 1, skipped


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
        # load_binary path prints a retry message to stdout, unless IGC picked the retry's GRF mode by itself.
        assert re.search("(retrying with|already at) large GRF mode", outs)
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
