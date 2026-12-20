"""
Ground-truth probes for whether a SPIR-V extension is safe to emit, asking
whichever side actually consumes the compiled module: the installed driver's
own JIT (via Level Zero) for a regular compile, or `ocloc` for an AOT
(`generate_native_code`) one. `probe_target_capabilities` (target properties)
and `accepts_long_vector`/`accepts_maximum_registers`/
`accepts_subgroup_bitcast_shuffle`/`accepts_ra_block_local_scan` (compile
options) below are the only entry points callers need; everything else is how
each probe is actually run.
"""

from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import threading
import warnings

# How long one probe subprocess may run before it's assumed hung: a JIT helper run (all of its modules) or one
# `ocloc` build. About 10x the slowest helper run measured (8 processes probing at once on a B580).
_PROBE_TIMEOUT_SECONDS = 10

# Markers the worker prints to stdout so the parent can distinguish setup
# failures (before `PROBE_READY_MARKER`) from per-probe results even if an
# unrelated library also writes to stdout.
PROBE_READY_MARKER = 'SPIRV_PROBE_READY'
PROBE_RESULT_MARKER = 'SPIRV_PROBE_RESULT:'

# Standalone script (not `-m`): the worker must not import the `triton` package, see its docstring.
_WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.realpath(__file__)), '_spirv_probe_worker.py')

_probe_library_lock = threading.Lock()
_JIT_MEMO: dict[tuple[int | None, str | None, bytes, str], bool] = {}


@functools.lru_cache(maxsize=None)
def _build_probe_library() -> str:
    from .driver import compile_module_from_src  # deferred: heavy, and not needed to import this
    with open(os.path.join(os.path.dirname(_WORKER_SCRIPT), 'spirv_probes.c'), encoding='utf-8') as f:
        return compile_module_from_src(src=f.read(), name='spirv_probes_impl')


def _probe_library_path() -> str:
    """Path of the built `spirv_probes.c` library, which the worker loads directly.

    `lru_cache` doesn't lock the call it wraps, and probes may run concurrently, so serialize the (first) build to
    avoid several threads compiling the same library at once.
    """
    with _probe_library_lock:
        return _build_probe_library()


def _worker_dll_dirs() -> list[str]:
    """The SYCL runtime's DLL directories, which the worker must register itself on Windows (there is no rpath)."""
    if os.name != 'nt':
        return []
    from .driver import COMPILATION_HELPER  # deferred, like the library build
    return list(COMPILATION_HELPER.libsycl_dir or [])


def _parse_worker_output(stdout: bytes | None) -> tuple[bool, dict[int, tuple[bool | None, bool]]]:
    """Parse worker stdout into `(saw_ready, {index: (result, definitive)})`."""
    lines = (stdout or b'').decode(errors='replace').splitlines()
    if PROBE_READY_MARKER not in lines:
        return False, {}
    parsed = {}
    for line in lines[lines.index(PROBE_READY_MARKER) + 1:]:
        idx, sep, value = line.removeprefix(PROBE_RESULT_MARKER).partition(':')
        if line.startswith(PROBE_RESULT_MARKER) and sep and idx.isdecimal():
            result = {'True': True, 'False': False}.get(value)
            parsed[int(idx)] = (result, result is not None)
    return True, parsed


def _run_probe_worker_batch(device_id: int, probes_spv: tuple[bytes, ...],
                            build_flags: tuple[str, ...] | None = None) -> list[tuple[bool | None, bool]]:
    """Run JIT probes one by one in a helper subprocess, isolating crashes.

    Each module builds with the matching `build_flags` entry (none if `build_flags` is None). Returns a list of
    `(result, definitive)` matching `probes_spv`. A verdict is definitive. A probe that ends the
    helper (an abort, or an exit as IGC does for a disabled SPIR-V extension) runs once more in a fresh helper; ending
    that one too is a definitive "unsupported", and a new helper resumes at the next probe. A probe on which a fresh
    helper times out before reporting anything counts as unsupported, not definitively. A helper that times out after
    reporting results was slow rather than stuck, so a new one retries the probe it was on. A setup failure before
    `PROBE_READY_MARKER` leaves the rest inconclusive. Callers persist only definitive results.
    """
    n = len(probes_spv)
    flags = tuple(build_flags) if build_flags is not None else ('', ) * n
    assert len(flags) == n
    results: list[tuple[bool | None, bool]] = [(None, False)] * n
    try:
        library_path = _probe_library_path()
        dll_dirs = _worker_dll_dirs()
    except Exception:
        return results  # Like a worker setup failure: inconclusive, and the caller falls back.
    start, rerun = 0, -1  # `rerun`: the probe that ended the last helper, running once more in a fresh one
    while start < n:
        payload = b''.join(
            struct.pack('<I', len(spv)) + spv + struct.pack('<I', len(f.encode())) + f.encode()
            for spv, f in zip(probes_spv[start:], flags[start:]))
        try:
            proc = subprocess.run([sys.executable, '-I', _WORKER_SCRIPT, library_path,
                                   str(device_id), *dll_dirs], input=payload, capture_output=True,
                                  timeout=_PROBE_TIMEOUT_SECONDS)
            stdout, returncode = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, returncode = exc.stdout, None
        except OSError:
            break  # The helper could not start: inconclusive.
        saw_ready, parsed = _parse_worker_output(stdout)
        if not saw_ready:
            break  # Failed or hung during setup, before any probe ran: inconclusive, and a new helper would too.
        rel = 0
        while rel in parsed and start + rel < n:
            results[start + rel] = parsed[rel]
            rel += 1
        crashed = start + rel
        if crashed >= n or returncode == 0:
            break  # All reported, or a clean exit that left the rest unreported (inconclusive).
        if returncode is None and rel:
            start = crashed  # Timed out while still reporting: retry from here with a fresh budget.
            continue
        if returncode is not None and crashed != rerun:
            start = rerun = crashed  # Ended the helper: once more in a fresh one, to tell a verdict from a one-off.
            continue
        results[crashed] = (False, returncode is not None)
        start = crashed + 1
    return results


def _run_probe_worker(device_id: int, probe_spirv: bytes, build_flags: str = '') -> tuple[bool | None, bool]:
    """Runs one JIT probe in the helper subprocess."""
    return _run_probe_worker_batch(device_id, (probe_spirv, ), (build_flags, ))[0]


def _spirv_words(*words):
    return b''.join(struct.pack('<I', w) for w in words)


def _spirv_op(opcode, *operands):
    return _spirv_words(((1 + len(operands)) << 16) | opcode, *operands)


# Minimal, valid SPIR-V kernel declaring `SPV_EXT_long_vector`.
_LONG_VECTOR_PROBE_SPV = (
    _spirv_words(0x07230203, 0x00010400, 0, 5, 0)  # magic, v1.4, generator, bound, schema
    + _spirv_op(17, 6)  # OpCapability Kernel
    + _spirv_op(17, 4)  # OpCapability Addresses
    + _spirv_op(10, *struct.unpack('<5I', b'SPV_EXT_long_vector\0'.ljust(20, b'\0')))  # OpExtension
    + _spirv_op(14, 2, 2)  # OpMemoryModel Physical64 OpenCL
    + _spirv_op(15, 6, 3, *struct.unpack('<2I', b'main\0\0\0\0'))  # OpEntryPoint Kernel %3 "main"
    + _spirv_op(19, 1)  # %1 = OpTypeVoid
    + _spirv_op(33, 2, 1)  # %2 = OpTypeFunction %1
    + _spirv_op(54, 1, 3, 0, 2)  # %3 = OpFunction %1 None %2
    + _spirv_op(248, 4)  # %4 = OpLabel
    + _spirv_op(253)  # OpReturn
    + _spirv_op(56)  # OpFunctionEnd
)

# Same shape, requesting a `MaximumRegistersINTEL` execution mode (register
# count 128, picked arbitrarily) instead. Opcode/enum values cross-checked
# against this project's vendored `SPIRVWriter.cpp` and `spirv.h`, not guessed.
_MAX_REGISTERS_PROBE_SPV = (
    _spirv_words(0x07230203, 0x00010400, 0, 5, 0)  # magic, v1.4, generator, bound, schema
    + _spirv_op(17, 6)  # OpCapability Kernel
    + _spirv_op(17, 4)  # OpCapability Addresses
    + _spirv_op(17, 6460)  # OpCapability RegisterLimitsINTEL (required by MaximumRegistersINTEL)
    + _spirv_op(10, *struct.unpack('<7I', b'SPV_INTEL_maximum_registers\0'))  # OpExtension
    + _spirv_op(14, 2, 2)  # OpMemoryModel Physical64 OpenCL
    + _spirv_op(15, 6, 3, *struct.unpack('<2I', b'main\0\0\0\0'))  # OpEntryPoint Kernel %3 "main"
    + _spirv_op(16, 3, 6461, 128)  # OpExecutionMode %3 MaximumRegistersINTEL 128
    + _spirv_op(19, 1)  # %1 = OpTypeVoid
    + _spirv_op(33, 2, 1)  # %2 = OpTypeFunction %1
    + _spirv_op(54, 1, 3, 0, 2)  # %3 = OpFunction %1 None %2
    + _spirv_op(248, 4)  # %4 = OpLabel
    + _spirv_op(253)  # OpReturn
    + _spirv_op(56)  # OpFunctionEnd
)

# Same shape, declaring `SPV_INTEL_subgroup_bitcast_shuffle`. IGC only enables it
# on Xe-HPC and later (IGC c018ea16af). Elsewhere (e.g. DG2) its translator knows
# the extension but leaves it out of the allowed list, so the declaration fails
# with "which were disabled by --spirv-ext option"; IGC builds without the
# extension fail with "unknown extension" on every device.
_SUBGROUP_BITCAST_SHUFFLE_PROBE_SPV = (
    _spirv_words(0x07230203, 0x00010400, 0, 5, 0)  # magic, v1.4, generator, bound, schema
    + _spirv_op(17, 6)  # OpCapability Kernel
    + _spirv_op(17, 4)  # OpCapability Addresses
    + _spirv_op(17, 6207)  # OpCapability SubgroupBitcastShuffleINTEL
    + _spirv_op(10, *struct.unpack('<9I', b'SPV_INTEL_subgroup_bitcast_shuffle\0'.ljust(36, b'\0')))  # OpExtension
    + _spirv_op(14, 2, 2)  # OpMemoryModel Physical64 OpenCL
    + _spirv_op(15, 6, 3, *struct.unpack('<2I', b'main\0\0\0\0'))  # OpEntryPoint Kernel %3 "main"
    + _spirv_op(19, 1)  # %1 = OpTypeVoid
    + _spirv_op(33, 2, 1)  # %2 = OpTypeFunction %1
    + _spirv_op(54, 1, 3, 0, 2)  # %3 = OpFunction %1 None %2
    + _spirv_op(248, 4)  # %4 = OpLabel
    + _spirv_op(253)  # OpReturn
    + _spirv_op(56)  # OpFunctionEnd
)

# Same shape with no extension, for probes of a build flag: every kernel goes through IGC's vISA finalizer, which
# rejects an option it does not know.
_EMPTY_KERNEL_PROBE_SPV = (
    _spirv_words(0x07230203, 0x00010400, 0, 5, 0)  # magic, v1.4, generator, bound, schema
    + _spirv_op(17, 6)  # OpCapability Kernel
    + _spirv_op(17, 4)  # OpCapability Addresses
    + _spirv_op(14, 2, 2)  # OpMemoryModel Physical64 OpenCL
    + _spirv_op(15, 6, 3, *struct.unpack('<2I', b'main\0\0\0\0'))  # OpEntryPoint Kernel %3 "main"
    + _spirv_op(19, 1)  # %1 = OpTypeVoid
    + _spirv_op(33, 2, 1)  # %2 = OpTypeFunction %1
    + _spirv_op(54, 1, 3, 0, 2)  # %3 = OpFunction %1 None %2
    + _spirv_op(248, 4)  # %4 = OpLabel
    + _spirv_op(253)  # OpReturn
    + _spirv_op(56)  # OpFunctionEnd
)

# vISA option that makes IGC's register allocator place the values used near a send (such as a 2D block load) on
# registers that do not hold a result still in flight, so code after the send does not stall to overwrite it
# (#8803). Only recent IGC has it (2.43 and later do, 2.41 does not), and an IGC without it crashes on any build that
# passes it (IGC 2.30: "-raBlockLocalScan: unrecognized option", then SIGSEGV), so it is probed in the helper.
RA_BLOCK_LOCAL_SCAN_FLAG = '-Xfinalizer -raBlockLocalScan'


def _capability_probe(capability: int, extension: str) -> bytes:
    """Minimal, valid SPIR-V kernel declaring one `capability` and the `extension` providing it."""
    name = extension.encode() + b'\0'
    name = name.ljust((len(name) + 3) // 4 * 4, b'\0')
    return (_spirv_words(0x07230203, 0x00010400, 0, 5, 0)  # magic, v1.4, generator, bound, schema
            + _spirv_op(17, 6)  # OpCapability Kernel
            + _spirv_op(17, 4)  # OpCapability Addresses
            + _spirv_op(17, capability)  # OpCapability <capability>
            + _spirv_op(10, *struct.unpack(f'<{len(name) // 4}I', name))  # OpExtension
            + _spirv_op(14, 2, 2)  # OpMemoryModel Physical64 OpenCL
            + _spirv_op(15, 6, 3, *struct.unpack('<2I', b'main\0\0\0\0'))  # OpEntryPoint Kernel %3 "main"
            + _spirv_op(19, 1)  # %1 = OpTypeVoid
            + _spirv_op(33, 2, 1)  # %2 = OpTypeFunction %1
            + _spirv_op(54, 1, 3, 0, 2)  # %3 = OpFunction %1 None %2
            + _spirv_op(248, 4)  # %4 = OpLabel
            + _spirv_op(253)  # OpReturn
            + _spirv_op(56)  # OpFunctionEnd
            )


# Capability ids: this project's vendored `spirv_internal.hpp` / `spirv.hpp`.
_16BIT_ATOMICS_PROBE_SPV = _capability_probe(6260, 'SPV_INTEL_16bit_atomics')  # AtomicInt16CompareExchangeINTEL
_SCALED_DPAS_PROBE_SPV = _capability_probe(
    6263, 'SPV_INTEL_subgroup_scaled_matrix_multiply_accumulate')  # SubgroupScaledMatrixMultiplyAccumulateINTEL

# Instruction-level probes. Some capabilities have no SPIR-V capability of their own (BF8 DPAS is an operand mask on
# an existing instruction), so these probe modules contain the real call, as emitted by the lowering, and are
# accepted only if the compiler (IGC) builds them.
_LLVM_HEADER = ('target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-'
                'v1024:1024-n8:16:32:64"\ntarget triple = "spir64-unknown-unknown"\n')


def _dpas_probe_ir(k_dim: int, operands: int) -> str:
    fn = '_Z45__spirv_SubgroupMatrixMultiplyAccumulateINTELiDv8_sDv8_iDv8_fi'
    return _LLVM_HEADER + f"""
declare spir_func <8 x float> @{fn}(i32, <8 x i16>, <8 x i32>, <8 x float>, i32) convergent nounwind willreturn memory(none)
define spir_kernel void @probe(ptr addrspace(1) %o, <8 x i16> %a, <8 x i32> %b, <8 x float> %c) {{
  %r = call spir_func <8 x float> @{fn}(i32 {k_dim}, <8 x i16> %a, <8 x i32> %b, <8 x float> %c, i32 {operands})
  store <8 x float> %r, ptr addrspace(1) %o
  ret void
}}
"""


def _builtin_calls_probe_ir(*calls: tuple[str, str, str, str]) -> str:
    """A kernel making each `(builtin, result type, argument type, kernel argument type)` call once.

    Each call gets its own kernel argument (bitcast to the argument type if that differs) and its own output, so no
    call is dead and the module builds only if every builtin does.
    """
    decls, params, body = [], [], []
    for i, (fn, ret_ty, arg_ty, kernel_arg_ty) in enumerate(calls):
        decls.append(f'declare spir_func {ret_ty} @{fn}({arg_ty}) nounwind willreturn memory(none)')
        params += [f'ptr addrspace(1) %o{i}', f'{kernel_arg_ty} %w{i}']
        arg = f'%w{i}'
        if kernel_arg_ty != arg_ty:
            body.append(f'  %v{i} = bitcast {kernel_arg_ty} %w{i} to {arg_ty}')
            arg = f'%v{i}'
        body += [
            f'  %r{i} = call spir_func {ret_ty} @{fn}({arg_ty} {arg})',
            f'  store {ret_ty} %r{i}, ptr addrspace(1) %o{i}'
        ]
    return (_LLVM_HEADER + '\n'.join(decls) + f'\ndefine spir_kernel void @probe({", ".join(params)}) {{\n' +
            '\n'.join(body) + '\n  ret void\n}\n')


_translate_lock = threading.Lock()


@functools.lru_cache(maxsize=None)
def _llvm_ir_to_spirv(llvm_ir: str) -> bytes:
    from .native import intel  # deferred: only needed by instruction-level probes
    # Probes run on concurrent threads and the translator keeps global (LLVM `cl::opt`/writer) state, so serialize it.
    # It runs in-process, but only on these fixed, known-good IR strings. Its output keys the probe's caches, so a
    # different translator (or `TRITON_USE_SPIRV_BACKEND`) probes again.
    with _translate_lock:
        spirv, _ = intel.translate_to_spirv(llvm_ir, False, {})
    return bytes(spirv)


# BF8 DPAS: k=32, E5M2 A/B operands (0x10000 | 0x20000).
_BF8_DPAS_IR = _dpas_probe_ir(32, 0x10000 | 0x20000)
# FP8 conversions: every builtin the lowering calls when `has_f8_conversions` is set (ElementwiseOpToLLVM.cpp).
_F8_CONVERSIONS_IR = _builtin_calls_probe_ir(
    ('_Z43__builtin_spirv_ClampConvertFP16ToE4M3INTELDv16_Dh', '<16 x i8>', '<16 x half>', '<16 x half>'),
    ('_Z43__builtin_spirv_ClampConvertFP16ToE5M2INTELDv16_Dh', '<16 x i8>', '<16 x half>', '<16 x half>'),
    ('_Z43__builtin_spirv_ClampConvertBF16ToE4M3INTELDv16_DF16b', '<16 x i8>', '<16 x bfloat>', '<16 x i16>'),
    ('_Z43__builtin_spirv_ClampConvertBF16ToE5M2INTELDv16_DF16b', '<16 x i8>', '<16 x bfloat>', '<16 x i16>'),
    ('_Z36__builtin_spirv_ConvertE4M3ToFP16EXTDv2_c', '<2 x half>', '<2 x i8>', 'i16'),
    ('_Z36__builtin_spirv_ConvertE5M2ToFP16EXTDv4_c', '<4 x half>', '<4 x i8>', 'i32'),
)
# FP4 conversions: the builtins the lowering calls when `has_f4_conversions` is set (Fp4ToFpOpToLLVM.cpp).
_F4_CONVERSIONS_IR = _builtin_calls_probe_ir(
    ('_Z36__builtin_spirv_ConvertE2M1ToFP16EXTDv8_i', '<8 x half>', '<8 x i4>', 'i32'),
    ('_Z36__builtin_spirv_ConvertE2M1ToBF16EXTDv16_i', '<16 x bfloat>', '<16 x i4>', 'i64'),
)
# 256B prefetch: one block of 8 rows of 128 x 16 bits, a shape the lowering emits (`getBlockIOPrefetchTileSize`).
_PREFETCH_256B_IR = _LLVM_HEADER + """
declare spir_func void @_Z36__spirv_Subgroup2DBlockPrefetchINTELiiiiPU3AS1viiiDv2_i(i32, i32, i32, i32, ptr addrspace(1), i32, i32, i32, <2 x i32>) nounwind
define spir_kernel void @probe(ptr addrspace(1) %p, i32 %bw, i32 %bh, i32 %pitch, <2 x i32> %xy) {
  call spir_func void @_Z36__spirv_Subgroup2DBlockPrefetchINTELiiiiPU3AS1viiiDv2_i(i32 2, i32 128, i32 8, i32 1, ptr addrspace(1) %p, i32 %bw, i32 %bh, i32 %pitch, <2 x i32> %xy)
  ret void
}
"""


def _ocloc_builds(device_arch: str, spirv: bytes, build_flags: str = '') -> bool:
    """Whether the `ocloc` on PATH builds `spirv` with `build_flags` for `device_arch`. Fails closed if `ocloc`
    cannot run."""
    with tempfile.TemporaryDirectory() as temp_dir:
        spv = os.path.join(temp_dir, 'probe.spv')
        with open(spv, 'wb') as f:
            f.write(spirv)
        options = ['-options', build_flags] if build_flags else []
        try:
            proc = subprocess.run([
                'ocloc', 'compile', '-file', spv, '-o',
                os.path.join(temp_dir, 'probe.o'), '-spirv_input', '-device', device_arch, *options
            ], capture_output=True, text=True, timeout=_PROBE_TIMEOUT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            return False  # Opt-in feature probes fail closed when `ocloc` is unavailable or times out.
    return proc.returncode == 0


_ocloc_builds_cached = functools.lru_cache(maxsize=None)(_ocloc_builds)


def _disk_cache_path(driver_version: str | None, device_id: int | None, probe: bytes,
                     build_flags: str = '') -> str | None:
    if not driver_version or device_id is None:
        return None
    from triton import knobs  # deferred: keeps this module importable standalone
    parts = [str(driver_version).encode(), str(device_id).encode(), probe]
    if build_flags:  # Only when given, so the keys of the probes without flags stay as they were.
        parts.append(build_flags.encode())
    key = hashlib.sha256(b'\0'.join(parts)).hexdigest()
    return os.path.join(knobs.cache.dir, 'spirv_probes', key)


def _disk_cache_read(driver_version: str | None, device_id: int | None, probe: bytes,
                     build_flags: str = '') -> bool | None:
    path = _disk_cache_path(driver_version, device_id, probe, build_flags)
    if path is None:
        return None
    try:
        with open(path) as f:
            value = f.read()
        if value in ('True', 'False'):
            return value == 'True'
    except (OSError, ValueError):  # unreadable, or not text: a miss
        pass
    return None


def _disk_cache_write(driver_version: str | None, device_id: int | None, probe: bytes, result: bool,
                      build_flags: str = '') -> None:
    path = _disk_cache_path(driver_version, device_id, probe, build_flags)
    if path is None:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp, 'w') as f:
            f.write(str(result))
        os.replace(tmp, path)  # atomic: concurrent processes never see a partial file
    except OSError:
        pass


def _disk_cached(driver_version: str | None, device_id: int | None, probe: bytes, compute,
                 build_flags: str = '') -> bool:
    """Memoize a JIT probe result on disk, so a warm process doesn't re-spawn the probe subprocesses.

    The result depends only on the driver build, the device, the probe module and its build flags, which form the
    key. Without a
    `driver_version` the result can't be keyed safely, so nothing is cached. `compute` returns
    `(result, definitive)`; only definitive results (a verdict, or a probe that ended two helpers in a row) are
    persisted, so a one-off failure can't permanently disable a feature.
    """
    cached = _disk_cache_read(driver_version, device_id, probe, build_flags)
    if cached is not None:
        return cached
    result, definitive = compute()
    if definitive:
        _disk_cache_write(driver_version, device_id, probe, result, build_flags)
    return result


def _jit_accepts(device_id: int | None, driver_version: str | None, probe_spv: bytes, build_flags: str = '') -> bool:
    if device_id is None:
        return False
    key = (device_id, driver_version, probe_spv, build_flags)
    if key not in _JIT_MEMO:
        _JIT_MEMO[key] = bool(
            _disk_cached(driver_version, device_id, probe_spv,
                         lambda: _run_probe_worker(device_id, probe_spv, build_flags), build_flags))
    return _JIT_MEMO[key]


# Mapping from `probe_target_capabilities` keys to their JIT probe (SPIR-V bytes, or LLVM IR that is translated first).
_TARGET_JIT_PROBES: dict[str, bytes | str] = {
    'has_16bit_atomics': _16BIT_ATOMICS_PROBE_SPV,
    'has_subgroup_scaled_matrix_multiply_accumulate': _SCALED_DPAS_PROBE_SPV,
    'has_subgroup_matrix_multiply_accumulate_bfloat8': _BF8_DPAS_IR,
    'has_f8_conversions': _F8_CONVERSIONS_IR,
    'has_f4_conversions': _F4_CONVERSIONS_IR,
    'has_256b_prefetch': _PREFETCH_256B_IR,
}
# Baseline `parse_options` JIT probes warmed alongside target probes so a cold process spawns one worker total.
_OPTION_JIT_PROBES: tuple[tuple[bytes, str], ...] = (
    (_LONG_VECTOR_PROBE_SPV, ''),
    (_MAX_REGISTERS_PROBE_SPV, ''),
    (_SUBGROUP_BITCAST_SHUFFLE_PROBE_SPV, ''),
    (_EMPTY_KERNEL_PROBE_SPV, RA_BLOCK_LOCAL_SCAN_FLAG),
)


def warm_jit_probes(device_id: int | None, driver_version: str | None, target_names: list[str]) -> None:
    """Resolve all uncached JIT probes (target probes plus the baseline option probes) in a single worker."""
    if device_id is None:
        return
    target_probes = [_TARGET_JIT_PROBES[n] for n in target_names if n in _TARGET_JIT_PROBES]
    probes = [(_llvm_ir_to_spirv(p) if isinstance(p, str) else p, '') for p in target_probes] + list(_OPTION_JIT_PROBES)
    uncached = []
    for spv, flags in dict.fromkeys(probes):
        key = (device_id, driver_version, spv, flags)
        if key not in _JIT_MEMO:
            cached = _disk_cache_read(driver_version, device_id, spv, flags)
            if cached is None:
                uncached.append((spv, flags))
            else:
                _JIT_MEMO[key] = cached
    if uncached:
        spvs, flags = zip(*uncached)
        for (spv, f), (result, definitive) in zip(uncached, _run_probe_worker_batch(device_id, spvs, flags)):
            if definitive:
                _disk_cache_write(driver_version, device_id, spv, result, f)
            _JIT_MEMO[(device_id, driver_version, spv, f)] = bool(result)


def _builds(native: bool, device_arch: str, device_id: int | None, probe: bytes | str,
            driver_version: str | None = None) -> bool:
    """Whether the compiler (`ocloc` if `native`, else the driver's JIT) builds `probe` (SPIR-V, or LLVM IR)."""
    spv = _llvm_ir_to_spirv(probe) if isinstance(probe, str) else probe
    if native:
        return _ocloc_builds_cached(device_arch, spv)
    return _jit_accepts(device_id, driver_version, spv)


def _ocloc_accepts_extension(device_arch: str, extension: str, probe_spv: bytes) -> bool:
    """Whether the `ocloc` on PATH accepts SPIR-V that declares `extension`.

    `ocloc`'s IGC is independent of the installed driver: it may predate
    `extension` entirely ("unknown extension"), or know it but have it off by
    default ("which were disabled by --spirv-ext option", seen for
    `SPV_INTEL_maximum_registers` on IGC 2026.21.6.0.17_160000). Either way
    the rejection names the extension while reading the module, so a module
    that only declares it is a sufficient probe; every other failure is
    ignored.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        spv = os.path.join(temp_dir, 'probe.spv')
        with open(spv, 'wb') as f:
            f.write(probe_spv)
        try:
            proc = subprocess.run([
                'ocloc', 'compile', '-file', spv, '-o',
                os.path.join(temp_dir, 'probe.o'), '-spirv_input', '-device', device_arch
            ], capture_output=True, text=True, timeout=_PROBE_TIMEOUT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            return True  # No usable `ocloc`: `make_zebin` reports it.
    output = proc.stdout + proc.stderr
    rejected = extension in output and ('unknown extension' in output or 'disabled by --spirv-ext option' in output)
    return not rejected


@functools.lru_cache(maxsize=None)
def ocloc_accepts_long_vector(device_arch: str) -> bool:
    """Whether the `ocloc` on PATH accepts SPIR-V that uses `SPV_EXT_long_vector`."""
    return _ocloc_accepts_extension(device_arch, 'SPV_EXT_long_vector', _LONG_VECTOR_PROBE_SPV)


@functools.lru_cache(maxsize=None)
def ocloc_accepts_maximum_registers(device_arch: str) -> bool:
    """Whether the `ocloc` on PATH accepts SPIR-V that uses `SPV_INTEL_maximum_registers`."""
    return _ocloc_accepts_extension(device_arch, 'SPV_INTEL_maximum_registers', _MAX_REGISTERS_PROBE_SPV)


@functools.lru_cache(maxsize=None)
def ocloc_accepts_subgroup_bitcast_shuffle(device_arch: str) -> bool:
    """Whether the `ocloc` on PATH accepts SPIR-V that uses `SPV_INTEL_subgroup_bitcast_shuffle`."""
    return _ocloc_accepts_extension(device_arch, 'SPV_INTEL_subgroup_bitcast_shuffle',
                                    _SUBGROUP_BITCAST_SHUFFLE_PROBE_SPV)


def accepts_long_vector(native: bool, device_arch: str, device_id: int | None,
                        driver_version: str | None = None) -> bool:
    """Whether `SPV_EXT_long_vector` is safe to emit for this compile."""
    if native:
        return ocloc_accepts_long_vector(device_arch)
    return _jit_accepts(device_id, driver_version, _LONG_VECTOR_PROBE_SPV)


def accepts_maximum_registers(native: bool, device_arch: str, device_id: int | None,
                              driver_version: str | None = None) -> bool:
    """Whether `SPV_INTEL_maximum_registers` is safe to emit for this compile."""
    if native:
        return ocloc_accepts_maximum_registers(device_arch)
    return _jit_accepts(device_id, driver_version, _MAX_REGISTERS_PROBE_SPV)


def accepts_subgroup_bitcast_shuffle(native: bool, device_arch: str, device_id: int | None,
                                     driver_version: str | None = None) -> bool:
    """Whether `SPV_INTEL_subgroup_bitcast_shuffle` is safe to emit for this compile."""
    if native:
        return ocloc_accepts_subgroup_bitcast_shuffle(device_arch)
    return _jit_accepts(device_id, driver_version, _SUBGROUP_BITCAST_SHUFFLE_PROBE_SPV)


def accepts_ra_block_local_scan(native: bool, device_arch: str, device_id: int | None,
                                driver_version: str | None = None) -> bool:
    """Whether IGC builds a kernel with `RA_BLOCK_LOCAL_SCAN_FLAG`: `ocloc` if `native`, else the driver's JIT.

    Fails closed, unlike the `ocloc` extension probes above: an IGC that does not know the option crashes on every
    build that passes it.
    """
    if native:
        return _ocloc_builds_cached(device_arch, _EMPTY_KERNEL_PROBE_SPV, RA_BLOCK_LOCAL_SCAN_FLAG)
    return _jit_accepts(device_id, driver_version, _EMPTY_KERNEL_PROBE_SPV, RA_BLOCK_LOCAL_SCAN_FLAG)


def accepts_16bit_atomics(native: bool, device_arch: str, device_id: int | None,
                          driver_version: str | None = None) -> bool:
    """Whether `SPV_INTEL_16bit_atomics` is safe to emit for this compile."""
    return _builds(native, device_arch, device_id, _16BIT_ATOMICS_PROBE_SPV, driver_version)


def accepts_scaled_dpas(native: bool, device_arch: str, device_id: int | None,
                        driver_version: str | None = None) -> bool:
    """Whether `SPV_INTEL_subgroup_scaled_matrix_multiply_accumulate` is safe to emit for this compile."""
    return _builds(native, device_arch, device_id, _SCALED_DPAS_PROBE_SPV, driver_version)


def accepts_bf8_dpas(native: bool, device_arch: str, device_id: int | None, driver_version: str | None = None) -> bool:
    """Whether DPAS with BF8 (E5M2) operands builds for this compile."""
    return _builds(native, device_arch, device_id, _BF8_DPAS_IR, driver_version)


def accepts_f8_conversions(native: bool, device_arch: str, device_id: int | None,
                           driver_version: str | None = None) -> bool:
    """Whether the FP8 <-> FP16/BF16 conversion builtins build for this compile."""
    return _builds(native, device_arch, device_id, _F8_CONVERSIONS_IR, driver_version)


def accepts_f4_conversions(native: bool, device_arch: str, device_id: int | None,
                           driver_version: str | None = None) -> bool:
    """Whether the FP4 (E2M1) -> FP16/BF16 conversion builtins build for this compile."""
    return _builds(native, device_arch, device_id, _F4_CONVERSIONS_IR, driver_version)


def accepts_256b_prefetch(native: bool, device_arch: str, device_id: int | None,
                          driver_version: str | None = None) -> bool:
    """Whether a 2D block prefetch with 256-byte rows builds for this compile.

    Before 2.38, IGC does not check the shape against the platform and builds it for any part with 2D block I/O.
    """
    return _builds(native, device_arch, device_id, _PREFETCH_256B_IR, driver_version)


# Per-process memo of probed target capabilities, so repeat `XPUBackend(target)` constructions don't probe again.
_TARGET_PROBE_CACHE: dict[tuple[bool, str, int | None, str | None], dict[str, bool]] = {}
_TARGET_PROBE_CACHE_LOCK = threading.Lock()


def probe_target_capabilities(tgt_prop: dict, device_arch: str, native: bool, is_lts: bool) -> dict[str, bool]:
    """Values for the capabilities in `_TARGET_JIT_PROBES` that `tgt_prop` does not report.

    Each is probed against `ocloc` if `native`, else the driver's JIT. One that isn't probed is False, and so is one
    whose probe raises or is inconclusive. A probe that raises warns and isn't memoized, so the next call probes it
    again. An inconclusive one, such as a hung helper, reads False for the rest of the process but is kept off disk.
    """
    from .driver import has_spirv_2d_block_io  # deferred, like the library build
    driver_version = tgt_prop.get('driver_version')
    device_id = tgt_prop.get('device_id')

    # These five are never probed on LTS, so there they stay off unless the target reports them, as before. All
    # need extensions the SPIR-V translator only enables on non-LTS drivers.
    probes = {
        'has_16bit_atomics': accepts_16bit_atomics,
        'has_subgroup_scaled_matrix_multiply_accumulate': accepts_scaled_dpas,
        'has_subgroup_matrix_multiply_accumulate_bfloat8': accepts_bf8_dpas,
        'has_f8_conversions': accepts_f8_conversions,
        'has_f4_conversions': accepts_f4_conversions,
    }
    # IGC builds a 256B prefetch even for parts without it unless it checks the block shape against the platform,
    # which its SPIR-V 2D block builtin resolver does. Kernels use that resolver on the same drivers
    # (`has_spirv_2d_block_io`), so only those are probed, and only for the JIT; with the AOT knobs on, the target's
    # value is kept.
    if not native and has_spirv_2d_block_io(driver_version):
        probes['has_256b_prefetch'] = accepts_256b_prefetch
    memo_key = (native, device_arch, device_id, driver_version)
    probed_values = _TARGET_PROBE_CACHE.get(memo_key, {})
    missing = [] if is_lts else [name for name in probes if name not in tgt_prop and name not in probed_values]
    if missing:

        def probe(name):
            try:
                return bool(probes[name](native, device_arch, device_id, driver_version))
            except Exception as e:  # A failed probe must not break backend construction: treat as unsupported.
                warnings.warn(f"Probing {name} failed ({e!r}); assuming it is unsupported.")
                return None  # Not memoized.

        if native:  # One `ocloc` process per probe, so run them concurrently.
            with ThreadPoolExecutor(max_workers=len(missing)) as pool:
                results = dict(zip(missing, pool.map(probe, missing)))
        else:
            try:  # Every uncached JIT probe, the option probes included, in one helper process.
                warm_jit_probes(device_id, driver_version, missing)
            except Exception:
                pass  # Each probe below then reports its own failure.
            results = {name: probe(name) for name in missing}
        with _TARGET_PROBE_CACHE_LOCK:
            entry = _TARGET_PROBE_CACHE.setdefault(memo_key, {})
            entry.update({name: value for name, value in results.items() if value is not None})
            probed_values = {**entry, **{name: False for name, value in results.items() if value is None}}
    return {
        name: False if is_lts or name not in probes else probed_values[name]
        for name in _TARGET_JIT_PROBES
        if name not in tgt_prop
    }
