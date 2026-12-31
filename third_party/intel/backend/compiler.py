from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm
from . import native
from .native import intel
from .driver import (compile_module_from_src, get_ocloc_version, has_bf16_fpext, has_dp4a_operand_order_fix,
                     has_spirv_2d_block_io, is_lts, kernel_cache_dir)
from .track import track
from .errors import IntelGPUError, WorkGroupSizeOutOfResources
from .extension_utils import query_device_facts
from .spirv_probes import (PROBED_CAPABILITIES, accepts_long_vector, accepts_maximum_registers,
                           accepts_subgroup_bitcast_shuffle, probe_target_capabilities)
from triton import knobs
from triton._instrumentation import instrument as _instrument, is_enabled
from triton.runtime.errors import OutOfResources

from dataclasses import dataclass, field
import functools
from typing import Any, Dict, Tuple, Union
from types import ModuleType
import hashlib
import tempfile
import signal
import re
import os
import subprocess
import warnings
from pathlib import Path
from elftools.elf.elffile import ELFFile

try:  # XPUBackend allows metaclasses injection
    from .meta import XPUBackendMeta
except ImportError:
    XPUBackendMeta = type(BaseBackend)

instrument = functools.partial(_instrument, backend="intel")


@dataclass
class XPUOptions:
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 2
    cluster_dims: tuple = (1, 1, 1)
    warp_size: int = 32
    optimize_epilogue: bool = False
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    reduce_variable_liveness: bool = True
    in_loop_sink: bool = True
    fold_trans: bool = True
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4nv", "fp8e4b15")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    allow_fp8e4nv: bool = False
    allow_fp8e4b15: bool = True
    grf_mode: str = 'default'
    loop_distribute: bool = field(default_factory=lambda: knobs.intel.enable_loop_distribution)
    optimize_load_masks: bool = field(default_factory=lambda: not knobs.intel.disable_optimize_load_masks)
    code_sinking: bool = field(default_factory=lambda: knobs.intel.enable_code_sinking)
    sub_32_dpas: bool = field(default_factory=lambda: knobs.intel.enable_sub_32_dpas)
    dynamic_shared_memory: bool = field(default_factory=lambda: knobs.intel.dynamic_shared_memory)
    use_barrier: bool = False
    # Default TRITON_INTEL_PIPELINE_TILE_BARRIER (on); a kernel option, so it is part of the cache key.
    tile_barrier: bool = True
    # Opt-in (TRITON_INTEL_ENABLE_PREFETCH_COST_MODEL when unset); a kernel option, so a triton.Config can autotune it.
    prefetch_cost_model: bool = False
    # Opt-in (TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY when unset); a kernel option, so a triton.Config can autotune it.
    optimize_reduction_locality: bool = False
    # Opt-in (TRITON_INTEL_PITCH_VARIANT when unset); a kernel option, so a triton.Config can set it. The launcher
    # reads it from the kernel's metadata (`_PitchVariant` in driver.py).
    pitch_variant: bool = False
    # Opt-in (TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP when unset); a kernel option, so a triton.Config can autotune it.
    # Loads a DPAS B operand one DPAS K step of rows per 2D block load (16 rows for 16-bit types instead of 32).
    dot_b_load_one_k_step: bool = False
    max_num_imprecise_acc_default: int = 0  # `max_num_imprecise_acc` only applies to fp8 -> fp32 dot on sm_90 for cuda
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'intel'
    sanitize_overflow: bool = True
    generate_native_code: bool = False
    arch: str = ""
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    core_clock_rate: int = 0  # kHz, scales the in-kernel cycle counter
    # Bytes of shared local memory, from `properties['local_mem_size']`; None skips the shared-memory limit check.
    local_mem_size: int | None = None
    is_lts: bool = True
    # Whether the SPIR-V 2D block I/O builtins can be used (#8858); see `has_spirv_2d_block_io`.
    has_spirv_2d_block_io: bool = True
    # Whether bf16 -> f32 can be a plain `fpext`; see `has_bf16_fpext`.
    has_bf16_fpext: bool = False
    # Whether IGC folds integer mul/add chains into dp4a correctly (#7854); see `has_dp4a_operand_order_fix`.
    has_dp4a_operand_order_fix: bool = False
    # Whether these SPIR-V extensions are allowed; overwritten with the
    # ground-truth probe result in `parse_options`.
    allow_long_vector: bool = True
    allow_maximum_registers: bool = True
    allow_subgroup_bitcast_shuffle: bool = False
    # The `PROBED_CAPABILITIES` for this kernel, set in `parse_options`.
    has_16bit_atomics: bool = False
    has_subgroup_scaled_matrix_multiply_accumulate: bool = False
    has_subgroup_matrix_multiply_accumulate_bfloat8: bool = False
    has_f8_conversions: bool = False
    has_f4_conversions: bool = False
    has_256b_prefetch: bool = False
    # Largest GRF mode the backend's automatic escalation will ever select
    # for this target, from `properties['max_grf_mode']` (see `GRF_MODES`).
    max_grf_mode: str = "256"
    # Width in bytes of one GRF register on this target (32 or 64), from
    # `properties['grf_register_size']` (see `grf_register_size_for`).
    grf_register_size: int = 64
    # GRF count a 'default' or 'auto' kernel's register-pressure budget assumes, from
    # `properties['default_grf_count']` (see `default_grf_count_for`).
    default_grf_count: int = 128

    def __post_init__(self):
        default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            extern_libs['libdevice'] = knobs.intel.libdevice_path or str(
                default_libdir / 'libsycl-spir64-unknown-unknown.bc')

        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        if self.num_warps <= 0 or (self.num_warps & (self.num_warps - 1)) != 0:
            raise AssertionError("num_warps must be a power of 2")
        self.generate_native_code = (knobs.intel.gen_native_code
                                     or knobs.intel.dump_shader_info) or self.generate_native_code

    def hash(self):
        key = '_'.join([f'{name}-{val}' for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def sinks_in_loop_loads(self) -> bool:
        """Whether ReduceVariableLiveness runs and sinks in-loop dot operand loads."""
        return self.reduce_variable_liveness and self.in_loop_sink


# Spill, in bytes per hardware thread, at which the default-GRF build is rebuilt at
# large GRF; a rebuild costs one more compile. Spilling kernels ran faster at 256 GRF
# down to a 256 B spill (issue #7821). Keep it at most 1024 B: 16 slots per lane at
# SIMD16, inductor's `spill_threshold`. A byte count, not a per-lane slot count, so the
# gate does not move with the sub-group size (issue #8077).
#
# Kept in sync with driver.c, except on the LTS driver line -- see
# `accepts_default_grf`.
REBUILD_SPILL_BYTES_PER_THREAD = 256

# IGC build flag for each explicit `grf_mode` that has one. Only LTS passes these; elsewhere the mode is
# requested through the kernel's SPV_INTEL_maximum_registers execution mode (see `make_llir`). '160' and '192'
# have no such flag, so they require the execution mode.
GRF_MODE_BUILD_FLAGS = {
    '128': '-cl-intel-128-GRF-per-thread',
    '256': '-cl-intel-256-GRF-per-thread',
    '512': '-cl-intel-512-GRF-per-thread',
    'auto': '-cl-intel-enable-auto-large-GRF-mode',
}

SPILL_SIZE_RE = re.compile(r'spill_size\s*[:=]\s*(\d+)')
GRF_COUNT_RE = re.compile(r'grf_count\s*[:=]\s*(\d+)')
PTSS_OVERFLOW_RE = re.compile(
    r'total scratch space.*?(\d+)\s*bytes.*?max permitted PTSS\s*(\d+)\s*bytes'
    r'|scratch space exceeds.*?limit'
    r'|per.thread scratch space.*?exceed',
    re.IGNORECASE | re.DOTALL,
)


def extract_spill_size_from_zebin(file):
    with open(file, 'rb') as f:
        elf = ELFFile(f)
        zeinfo = elf.get_section_by_name(".ze_info")
        if zeinfo is None:
            has_text = any(s.name.startswith('.text.') for s in elf.iter_sections())
            has_symtab = elf.get_section_by_name('.symtab') is not None
            if not has_text or not has_symtab:
                # IGC can exit 0 on PTSS overflow yet emit a degenerate zebin.
                # Observed on LTS2 line; rolling libigc instead
                # exits non-zero. Raise so the existing 256-GRF retry path
                # in make_zebin catches it, matching the rolling code path.
                raise IntelGPUError('Degenerate zebin: missing .text/.symtab. '
                                    'IGC likely failed (e.g. PTSS overflow) without '
                                    'reporting a non-zero exit code.')
            warnings.warn(
                'Section .ze_info not found in zebin; cannot extract spill_size. '
                'Auto-GRF mode selection will be skipped for this kernel.',
                stacklevel=2,
            )
            return 0
        text = zeinfo.data().decode('utf-8')
        match = SPILL_SIZE_RE.search(text)
        if match is not None:
            return int(match.group(1))
    return 0


def extract_grf_count_from_zebin(file) -> int:
    """GRF count IGC compiled the kernel with, or 0 if the zebin does not say."""
    with open(file, 'rb') as f:
        zeinfo = ELFFile(f).get_section_by_name(".ze_info")
        match = GRF_COUNT_RE.search(zeinfo.data().decode('utf-8')) if zeinfo is not None else None
    return int(match.group(1)) if match is not None else 0


# The explicit `grf_mode` register counts each `device_arch` accepts besides 'default' and 'auto'; the largest is
# the mode the automatic escalation selects. Keyed on the arch name because no device query reports the GRF sizes
# yet. The single source of the GRF policy: `parse_target` turns it into `properties['grf_modes']` and
# `properties['max_grf_mode']` for every entry point.
GRF_MODES = {"cri": ("128", "160", "192", "256", "512")}
DEFAULT_GRF_MODES = ("128", "256")
# The modes a large-GRF retry can select: `-cl-intel-<n>-GRF-per-thread` exists only for these, and `driver.c`
# reads no other `max_grf_mode`.
RETRY_GRF_MODES = tuple(mode for mode in GRF_MODE_BUILD_FLAGS if mode != 'auto')


def grf_modes_for(device_arch: str | None) -> tuple[str, ...]:
    return GRF_MODES.get(device_arch, DEFAULT_GRF_MODES)


# IGC's (GRF count, hardware threads per EU) pairs for each `device_arch`, from the public IGC sources: the VRT mode
# tables in visa/include/VRTModeTable.h (Xe3, NVL, Xe3P) and the vISA GRF configs in visa/G4_Kernel.cpp for the
# older platforms. Restated here because neither Level Zero nor IGC reports which thread count goes with which GRF
# count.
_XE_GRF_THREADS = ((128, 8), (256, 4))
_XE3_GRF_THREADS = ((32, 10), (64, 10), (96, 10), (128, 8), (160, 6), (192, 5), (256, 4))
_NVL_GRF_THREADS = _XE3_GRF_THREADS + ((320, 3), (448, 2), (512, 2))
GRF_THREADS_PER_EU = {
    "ptl_h": _XE3_GRF_THREADS,
    "ptl_u": _XE3_GRF_THREADS,
    "nvl_s": _NVL_GRF_THREADS,
    "nvl_u": _NVL_GRF_THREADS,
    "nvl_p": _NVL_GRF_THREADS,
    "cri": ((32, 8), (64, 8), (96, 8), (128, 8), (160, 8), (192, 8), (256, 4), (512, 4)),
}


def default_grf_count_for(device_arch: str | None) -> int:
    """
    GRF count the register-pressure passes budget a 'default' or 'auto' kernel for: the largest one with as many
    hardware threads per EU as 128 GRF, since a larger count costs no threads (IGC's `getNumGRFPerThread` grows its
    own default up to it the same way). 192 on CRI, 128 on every other target.
    """
    table = dict(GRF_THREADS_PER_EU.get(device_arch, _XE_GRF_THREADS))
    return max(count for count, threads in table.items() if threads == table[128])


def get_max_grf_mode(arch: dict) -> str:
    """
    Deprecated: read `properties['max_grf_mode']` of the target's backend, which holds for every entry point.

    Keyed on the driver-only 'arch' key, so a target without it (Inductor, a user `GPUTarget`) gets the default
    policy here even on CRI.
    """
    return max(grf_modes_for(arch.get("arch")), key=int)


def get_grf_modes(arch: dict) -> tuple[str, ...]:
    """
    Deprecated: read `properties['grf_modes']` of the target's backend, which holds for every entry point.

    Keyed on the driver-only 'arch' key, like `get_max_grf_mode`.
    """
    return grf_modes_for(arch.get("arch"))


# A GRF register holds one 32-bit value per lane of the native SIMD width, the smallest sub-group size: 32 B on DG2,
# MTL and ARL, 64 B on PVC, Xe2 and later. Keyed on `sub_group_sizes`, a device fact, not on the arch name, which
# `arch_parser.c` leaves empty for SKUs it does not list. `parse_target` turns it into `properties['grf_register_size']`.
def grf_register_size_for(sub_group_sizes) -> int:
    return 4 * min(sub_group_sizes)


def accepts_default_grf(spill_size, is_lts):
    """Whether the default-GRF build is good enough to skip the large-GRF rebuild.

    Rolling rebuilds once the spill reaches `REBUILD_SPILL_BYTES_PER_THREAD`. LTS
    rebuilds on any spill: declining costs +21% end to end on `pyhpc_isoneutral_mixing`
    there (issue #8106). `spill_size` is in bytes per hardware thread, the unit both
    spill probes report.
    """
    if is_lts:
        return spill_size <= 0
    return spill_size < REBUILD_SPILL_BYTES_PER_THREAD


def min_dot_size(device_props: Union[Dict, GPUTarget]):
    if isinstance(device_props, GPUTarget):
        backend = XPUBackend(device_props)
        device_props = backend.properties
    else:
        from triton.runtime import driver
        backend = XPUBackend(driver.active.get_current_target())
    return backend.min_dot_size(device_props)


class XPUBackend(BaseBackend, metaclass=XPUBackendMeta):
    arch_to_impl = {}  # (architecture id, TRITON_INTEL_DEVICE_ARCH) to backend implementation class mapping
    binary_ext = "spv"
    target_arch = "spir64"

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'xpu'

    def __new__(cls, target: GPUTarget):
        if not isinstance(target.arch, dict):
            raise TypeError("target.arch is not a dict")
        if cls is not XPUBackend:
            return super().__new__(cls)
        # The knob is part of the key so that setting it later in the process takes effect.
        arch = (target.arch.get("architecture", 0), knobs.intel.device_arch)
        if (impl := cls.arch_to_impl.get(arch, None)) is None:
            # Try to find an arch-specific implementation in the .arch.<name> submodule.
            if not (dev_arch := arch[1]):
                dirname = os.path.dirname(os.path.realpath(__file__))
                parser = compile_module_from_src(
                    src=Path(os.path.join(dirname, "arch_parser.c")).read_text(encoding="utf-8"), name="arch_utils")
                dev_arch = parser.parse_device_arch(target.arch.get('architecture', 0))
            mod_name = f"{__package__}.arch.{dev_arch}"
            try:
                impl = __import__(mod_name, fromlist=["XPUBackendImpl"]).XPUBackendImpl
            except ImportError:
                impl = type(f"{mod_name}.XPUBackendImpl", (cls, ), {})
            impl.device_arch = dev_arch
            cls.arch_to_impl[arch] = impl
        return super().__new__(impl)

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.properties = self.parse_target(target.arch)

    def get_target_name(self, options) -> str:
        return f"xpu:{self.device_arch}"

    @staticmethod
    def is_lts(ver) -> bool:
        return is_lts(ver)

    @staticmethod
    def core_clock_rate(tgt_prop) -> int:
        return tgt_prop.get('core_clock_rate') or 0

    def parse_target(self, tgt_prop) -> dict:
        if '__intel_already_queried_extensions__' not in tgt_prop:
            # Targets the driver did not build (Inductor's, user `GPUTarget`s, AOT) lack the device-only keys; the
            # driver runs the same query. Queried facts win over the caller's keys, as on the driver path.
            tgt_prop = {**tgt_prop, **query_device_facts(tgt_prop.get('device_id'))}
        dev_prop = {}

        # Capabilities the target doesn't report are probed against whichever side consumes the SPIR-V: `ocloc` when
        # AOT compilation is requested via knobs, otherwise the driver's JIT. For a kernel whose own
        # `generate_native_code` option is on, `parse_options` takes `ocloc`'s verdicts from the same per-process memo.
        native = bool(knobs.intel.gen_native_code or knobs.intel.dump_shader_info)
        is_lts = self.is_lts(tgt_prop.get('driver_version'))
        probed = tgt_prop | probe_target_capabilities(tgt_prop, self.device_arch, native, is_lts)

        dev_prop['name'] = tgt_prop.get('name', 'xpu')
        dev_prop['device_arch'] = self.device_arch
        dev_prop['device_id'] = tgt_prop.get('device_id')
        dev_prop['platform_name'] = tgt_prop.get('platform_name', None)
        dev_prop['vendor'] = tgt_prop.get('vendor', None)
        dev_prop['version'] = tgt_prop.get('version', None)
        dev_prop['gpu_eu_count'] = tgt_prop.get('gpu_eu_count', None)
        dev_prop['gpu_subslice_count'] = tgt_prop.get('gpu_subslice_count', None)
        dev_prop['max_work_group_size'] = tgt_prop.get('max_work_group_size', None)
        dev_prop['max_num_sub_groups'] = tgt_prop.get('max_num_sub_groups', None)
        dev_prop['sub_group_sizes'] = tgt_prop.get('sub_group_sizes', None)
        dev_prop['has_fp64'] = tgt_prop.get('has_fp64', None)
        dev_prop['local_mem_size'] = tgt_prop.get('local_mem_size', None)
        dev_prop['has_subgroup_matrix_multiply_accumulate_bfloat8'] = probed[
            'has_subgroup_matrix_multiply_accumulate_bfloat8']
        dev_prop['has_subgroup_matrix_multiply_accumulate_tensor_float32'] = tgt_prop.get(
            'has_subgroup_matrix_multiply_accumulate_tensor_float32', False)
        dev_prop['has_16bit_atomics'] = probed['has_16bit_atomics']
        dev_prop['has_2d_block_io'] = tgt_prop.get('has_2d_block_io', False)
        dev_prop['has_bfloat16_arithmetic'] = tgt_prop.get('has_bfloat16_arithmetic', not is_lts)
        dev_prop['has_bfloat16_conversion'] = tgt_prop.get('has_bfloat16_conversion', False)
        dev_prop['has_predicated_io'] = tgt_prop.get('has_predicated_io', not is_lts)
        dev_prop['has_subgroup_matrix_multiply_accumulate'] = tgt_prop.get('has_subgroup_matrix_multiply_accumulate',
                                                                           False)
        dev_prop['has_subgroup_scaled_matrix_multiply_accumulate'] = probed[
            'has_subgroup_scaled_matrix_multiply_accumulate']
        # CRI's block scaled DPAS takes FP4 operands, but nothing reports that to the backend yet: a stopgap default
        # until the driver does (#9299). Keyed on `device_arch`, like `l1_store_write_bypass` below.
        dev_prop['has_subgroup_scaled_matrix_multiply_accumulate_fp4'] = tgt_prop.get(
            'has_subgroup_scaled_matrix_multiply_accumulate_fp4', self.device_arch == "cri")
        dev_prop['has_f4_conversions'] = probed['has_f4_conversions']
        dev_prop['has_f8_conversions'] = probed['has_f8_conversions']
        dev_prop['has_256b_prefetch'] = probed['has_256b_prefetch']
        # Not probed: follows a target-reported 256B prefetch only (Xe3P+ gate), pending a separate driver prop.
        dev_prop['has_256b_load_store'] = tgt_prop.get('has_256b_prefetch', False)
        dev_prop['has_rounded_divide_sqrt'] = tgt_prop.get('has_rounded_divide_sqrt', not is_lts)
        dev_prop['has_sigmoid'] = tgt_prop.get('has_sigmoid', False)
        # HW base-address alignment requirement (in bytes) for 2D block IO.
        # CRI accepts a 4-byte base; other targets retain the 64-byte default.
        dev_prop['block_io_base_alignment'] = tgt_prop.get('block_io_base_alignment',
                                                           4 if self.device_arch == "cri" else 64)
        # The driver's default L1 store policy is write-bypass on BMG (no driver property reports it), so narrow 2D
        # block-store rows reach L2 as partial writes; such rows are written back through L1 instead. Only measured
        # parts are listed: LNL and PVC bypass L1 too. Keyed on `device_arch`: Inductor's targets lack the "arch" key.
        dev_prop['l1_store_write_bypass'] = tgt_prop.get('l1_store_write_bypass', self.device_arch == "bmg")
        dev_prop['block_io_pitch_alignment'] = tgt_prop.get('block_io_pitch_alignment',
                                                            4 if self.device_arch == "cri" else 16)
        if dev_prop['block_io_pitch_alignment'] not in (4, 16):
            raise ValueError("block_io_pitch_alignment must be 4 or 16 bytes")
        dev_prop['core_clock_rate'] = self.core_clock_rate(tgt_prop)
        # MHz from torch.xpu.get_device_capability(). A missing key (0) leaves the prefetch cost model inert,
        # so loops keep every prefetch; kXe2Discrete is calibrated against the reported value (19000 on the B580).
        dev_prop['memory_clock_rate'] = tgt_prop.get('memory_clock_rate') or 0
        dev_prop['is_lts'] = is_lts
        # Whether the driver's JIT accepts the SPIR-V 2D block I/O builtins; an AOT compile asks `ocloc` instead.
        dev_prop['jit_has_spirv_2d_block_io'] = has_spirv_2d_block_io(tgt_prop.get('driver_version'))
        # Whether the driver's JIT lowers bf16 -> f32 as a plain `fpext`; an AOT compile asks `ocloc` instead.
        dev_prop['jit_has_bf16_fpext'] = has_bf16_fpext(tgt_prop.get('driver_version'))
        dev_prop['grf_modes'] = grf_modes_for(self.device_arch)
        # Largest GRF mode the backend's automatic escalation will ever select
        # for this target; see `GRF_MODES`. A driver- or out-of-tree
        # arch-module-supplied override wins, same as every other capability
        # above. Unlike its siblings, an invalid value here is not merely
        # cosmetic: `make_zebin` interpolates it directly into an `ocloc`
        # flag (hard failure on a typo), `driver.c`'s JIT retry silently
        # falls back to 256 for anything that isn't exactly "512"/"128", and
        # `AccelerateMatmul` falls back to 256 for anything non-numeric.
        # Validate here, once, so every downstream consumer agrees, against
        # the `grf_modes` a retry can select, so an override cannot name a
        # mode an explicit `grf_mode` request would reject as unknown, nor one
        # with no retry flag (CRI's '160' and '192').
        retry_modes = tuple(mode for mode in dev_prop['grf_modes'] if mode in RETRY_GRF_MODES)
        dev_prop['max_grf_mode'] = tgt_prop.get('max_grf_mode', max(retry_modes, key=int))
        if dev_prop['max_grf_mode'] not in retry_modes:
            raise AssertionError(f"invalid max_grf_mode override {dev_prop['max_grf_mode']!r}: must be one of "
                                 f"{retry_modes} on {self.device_arch}")
        # Width in bytes of one GRF register on this target; see
        # `grf_register_size_for`. A driver- or out-of-tree arch-module-supplied
        # override wins, as for `max_grf_mode`, and is validated here for the
        # same reason: `RegisterPressureAnalysis` and `supportsSubGroupBlockIO`
        # silently fall back to 32 for anything other than 32 or 64.
        if (grf_register_size := tgt_prop.get('grf_register_size')) is None:
            grf_register_size = grf_register_size_for(dev_prop['sub_group_sizes'])
        dev_prop['grf_register_size'] = grf_register_size
        if grf_register_size not in (32, 64):
            raise AssertionError(f"invalid grf_register_size {grf_register_size!r}: must be one of (32, 64) on "
                                 f"{self.device_arch}")
        # See `default_grf_count_for`; an override wins and must be a GRF mode the target accepts.
        dev_prop['default_grf_count'] = tgt_prop.get('default_grf_count', default_grf_count_for(self.device_arch))
        grf_counts = tuple(int(mode) for mode in dev_prop['grf_modes'])
        if dev_prop['default_grf_count'] not in grf_counts:
            raise AssertionError(f"invalid default_grf_count {dev_prop['default_grf_count']!r}: must be one of "
                                 f"{grf_counts} on {self.device_arch}")
        return dev_prop

    def parse_options(self, opts) -> Any:
        args = {k: v for k, v in opts.items() if k in XPUOptions.__dataclass_fields__}
        args["allow_fp8e4nv"] = True
        args["core_clock_rate"] = self.properties['core_clock_rate']
        args["is_lts"] = self.properties['is_lts']
        args["max_grf_mode"] = self.properties['max_grf_mode']
        args["local_mem_size"] = self.properties['local_mem_size']
        args["grf_register_size"] = self.properties['grf_register_size']
        args["default_grf_count"] = self.properties['default_grf_count']
        grf_mode = args.get("grf_mode", XPUOptions.grf_mode)
        if grf_mode not in ("default", "auto") and grf_mode not in (grf_modes := self.properties['grf_modes']):
            raise RuntimeError(f"Unknown grf_mode: {grf_mode}; expected 'default', 'auto' or one of {grf_modes} "
                               f"on {self.device_arch}")
        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))
        if "in_loop_sink" not in args:
            args["in_loop_sink"] = knobs.intel.in_loop_sink
        if "prefetch_cost_model" not in args:
            args["prefetch_cost_model"] = knobs.intel.enable_prefetch_cost_model
        if "optimize_reduction_locality" not in args:
            args["optimize_reduction_locality"] = knobs.intel.opt_reduction_locality
        if "pitch_variant" not in args:
            args["pitch_variant"] = knobs.intel.pitch_variant
        if "dot_b_load_one_k_step" not in args:
            args["dot_b_load_one_k_step"] = knobs.intel.dot_b_load_one_k_step
        if "tile_barrier" not in args:
            args["tile_barrier"] = knobs.intel.pipeline_tile_barrier
        options = XPUOptions(**args)

        # Ground-truth probe of whichever side actually consumes this
        # SPIR-V -- `ocloc` for an AOT (`generate_native_code`) compile,
        # otherwise the installed driver's own JIT via Level Zero.
        native = options.generate_native_code
        device_id = self.properties["device_id"]
        driver_version = self.target.arch.get("driver_version")
        options.allow_long_vector = accepts_long_vector(native, self.device_arch, device_id, driver_version)
        # `accepts_maximum_registers` returns True for LTS (but should return False)
        options.allow_maximum_registers = (not options.is_lts and accepts_maximum_registers(
            native, self.device_arch, device_id, driver_version))
        options.allow_subgroup_bitcast_shuffle = (not options.is_lts and accepts_subgroup_bitcast_shuffle(
            native, self.device_arch, device_id, driver_version))
        # Like the probes above: `ocloc` consumes the SPIR-V of an AOT compile, the driver that of a JIT one.
        ocloc_version = get_ocloc_version() if native else None
        options.has_spirv_2d_block_io = (has_spirv_2d_block_io(ocloc_version)
                                         if ocloc_version else self.properties['jit_has_spirv_2d_block_io'])
        options.has_bf16_fpext = (has_bf16_fpext(ocloc_version)
                                  if ocloc_version else self.properties['jit_has_bf16_fpext'])
        # No fallback to the driver's version here: an unknown `ocloc` version keeps the dp4a lowering.
        options.has_dp4a_operand_order_fix = has_dp4a_operand_order_fix(ocloc_version if native else driver_version)
        # `parse_target` probed these against the side the knobs name. `ocloc` builds a native-code kernel even with
        # the knobs off, so ask it for the ones the target doesn't report, by the same rules. Completed verdicts are
        # memoized per process; a probe that raised runs again for the next kernel.
        capabilities = {name: self.properties[name] for name in PROBED_CAPABILITIES}
        if native and not (knobs.intel.gen_native_code or knobs.intel.dump_shader_info):
            capabilities |= probe_target_capabilities(self.target.arch, self.device_arch, True, options.is_lts)
        for name, value in capabilities.items():
            setattr(options, name, value)
        return options

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "N" in desc:
            ret += [["tt.padding", 1]]
        if "T" in desc:
            ret += [["tt.round_f32_to_tf32", 1]]
        # Shape divisibility: S<dim>D<divisor> (e.g., S0D128)
        import re
        for match in re.finditer(r'S(\d+)D(\d+)', desc):
            dim = int(match.group(1))
            divisor = int(match.group(2))
            ret += [[f"tt.shape.{dim}.divisibility", divisor]]
        return ret

    @staticmethod
    def _get_max_divisibility(value, cap=4):
        """Get the highest power-of-2 divisor of value, capped at `cap`."""
        if value == 0:
            return 1
        div = 1
        while div < cap and value % (div * 2) == 0:
            div *= 2
        return div

    @staticmethod
    def get_tensordesc_specialization(arg, **kwargs):
        # Format: "N" (padding) + "T" (tf32 rounding) + "S<dim>D<divisor>" (shape divisibility)
        key = ""
        if getattr(arg, "padding", None) == "nan":
            key += "N"
        if getattr(arg, "round_f32_to_tf32", False):
            key += "T"
        # A cap of 4 is enough for the 2D block I/O alignment check, but collapsing a
        # unit dim of a rank-3 descriptor needs shape[i] % block_shape[i] == 0, so for
        # that shape cap at the block extent instead (issues/7679).
        block_shape = getattr(arg, "block_shape", None)
        collapsible = block_shape is not None and len(block_shape) == 3 and 1 in block_shape[:2]
        for i, shape_val in enumerate(arg.shape):
            cap = max(4, block_shape[i]) if collapsible else 4
            key += f"S{i}D{XPUBackend._get_max_divisibility(shape_val, cap)}"
        return key

    def pack_metadata(self, metadata):
        return metadata

    @staticmethod
    def min_dot_size(device_props: dict):

        def get_min_dot_size(lhs_type, rhs_type):
            # Fallback to use FMA if size configurations not supported/performant for DPAS.
            return (1, 1, 1)

        return get_min_dot_size

    def get_codegen_implementation(self, options):
        from triton.language.extra.intel import convert_custom_float8
        codegen_fns = {}
        codegen_fns["convert_custom_types"] = convert_custom_float8
        codegen_fns["min_dot_size"] = self.min_dot_size(self.properties)
        codegen_fns["tensor_descriptor_pitch_alignment"] = lambda: self.properties["block_io_pitch_alignment"]
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.intel import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        intel.load_dialects(ctx)
        instrument(ctx, point="load-dialects")

    @staticmethod
    def validate_options(opt, properties):
        # Check warp_size and num_threads are within limits.
        if opt.warp_size not in properties['sub_group_sizes']:
            raise ValueError(
                f"warp_size={opt.warp_size} is unsupported for the target (supported values are {properties['sub_group_sizes']})"
            )
        if opt.num_warps > properties['max_num_sub_groups']:
            raise ValueError(
                f"num_warps={opt.num_warps} is unsupported for the target (limit is {properties['max_num_sub_groups']})"
            )
        # `max_num_sub_groups` assumes the smallest sub-group size, so 32-lane kernels can pass it
        # and still exceed `max_work_group_size`; raise `OutOfResources` so the autotuner skips them.
        max_work_group_size = properties.get('max_work_group_size')
        if max_work_group_size and opt.num_warps * opt.warp_size > max_work_group_size:
            fitting = [s for s in properties['sub_group_sizes'] if opt.num_warps * s <= max_work_group_size]
            smaller_warp_size = max(fitting) if fitting else None
            raise WorkGroupSizeOutOfResources(opt.num_warps, opt.warp_size, max_work_group_size, smaller_warp_size,
                                              opt.sub_32_dpas)
        # The backend has no CTA cluster support: getClusterCTAId is hardwired to
        # 0, clusterBarrier rejects cluster synchronization, and loadDShared /
        # storeDShared ignore the ctaId they are given. Accepting num_ctas > 1
        # would silently miscompile any cross-CTA communication.
        if opt.num_ctas != 1:
            raise ValueError(f"num_ctas={opt.num_ctas} is unsupported for the target (only num_ctas=1 is supported)")

    @classmethod
    def annotate_module(cls, module_opts, properties, opt):
        # Annotate module with information required by subsequent transformations.
        module_opts.min_sg_size = min(properties["sub_group_sizes"])
        module_opts.support_16bit_atomics = opt.has_16bit_atomics
        module_opts.support_sigmoid = properties["has_sigmoid"]
        module_opts.support_2d_block_io = properties["has_2d_block_io"]
        module_opts.support_bfloat16_arithmetic = properties["has_bfloat16_arithmetic"]
        module_opts.support_bfloat16_conversion = properties["has_bfloat16_conversion"]
        module_opts.support_predicated_io = properties["has_predicated_io"]
        module_opts.support_subgroup_bitcast_shuffle = opt.allow_subgroup_bitcast_shuffle
        module_opts.support_subgroup_matrix_multiply_accumulate = properties["has_subgroup_matrix_multiply_accumulate"]
        module_opts.support_subgroup_scaled_matrix_multiply_accumulate = (
            opt.has_subgroup_scaled_matrix_multiply_accumulate)
        module_opts.support_subgroup_scaled_matrix_multiply_accumulate_fp4 = properties[
            "has_subgroup_scaled_matrix_multiply_accumulate_fp4"]
        module_opts.support_f4_conversion = opt.has_f4_conversions
        module_opts.support_f8_conversion = opt.has_f8_conversions
        module_opts.support_256b_prefetch = opt.has_256b_prefetch
        module_opts.support_256b_load_store = properties["has_256b_load_store"]
        module_opts.support_subgroup_matrix_multiply_accumulate_bf8 = (
            opt.has_subgroup_matrix_multiply_accumulate_bfloat8)
        module_opts.support_rounded_divide_sqrt = properties["has_rounded_divide_sqrt"]
        module_opts.threads_per_warp = opt.warp_size
        module_opts.sub_32_dpas = opt.sub_32_dpas
        module_opts.target_arch = cls.target_arch
        module_opts.store_l1_write_back = (properties["l1_store_write_bypass"]
                                           and not knobs.intel.disable_store_l1_write_back)
        module_opts.block_io_base_alignment = properties["block_io_base_alignment"]
        module_opts.block_io_pitch_alignment = properties["block_io_pitch_alignment"]
        module_opts.max_grf_mode = opt.max_grf_mode
        module_opts.grf_register_size = opt.grf_register_size
        module_opts.default_grf_count = opt.default_grf_count

    @classmethod
    @track
    def make_ttir(cls, mod, metadata, opt, properties):
        # FuseReshape checks surface pitches before the TTGIR annotation pass.
        mod.set_attr("ttig.2d_block_io_pitch_alignment",
                     ir.builder(mod.context).get_int32_attr(properties["block_io_pitch_alignment"]))
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        intel.passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm, opt.num_warps)
        passes.common.add_cse(pm)
        intel.passes.ttir.add_reassociate_dot_scale(pm, knobs.intel.fast_math)
        intel.passes.ttir.add_triton_licm(pm)
        intel.passes.ttir.add_remove_masks(pm)
        intel.passes.ttir.add_stride_versioning(pm)
        intel.passes.ttir.add_descriptor_versioning(pm)
        intel.passes.ttir.add_fuse_reshape(pm)
        intel.passes.ttir.add_fold_true_cmpi(pm)
        intel.passes.ttir.add_prepare_if_combining(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        intel.passes.ttir.add_simplify_signed_arithmetic(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        if opt.optimize_load_masks:
            # Runs after CSE, which unifies the `tt.addptr` chains the pass
            # matches redundant loads on. The pass only makes the two arms of a
            # select equal; CSE unifies the values it duplicated and the
            # canonicalizer folds `select %c, %v, %v` and drops what dies.
            intel.passes.ttir.add_optimize_load_masks(pm)
            passes.common.add_cse(pm)
            passes.common.add_canonicalizer(pm)
        passes.common.add_symbol_dce(pm)
        if opt.loop_distribute:
            intel.passes.ttgpuir.add_loop_distribute(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')

        if opt.is_lts and intel.has_precise_divide_sqrt(mod):
            metadata["build_flags"] = "-cl-fp32-correctly-rounded-divide-sqrt"

        return mod

    @classmethod
    @track
    def make_ttgir(cls, mod, metadata, opt, properties):
        intel.set_dot_b_load_one_k_step(mod, opt.dot_b_load_one_k_step)
        # Annotate module with information required by subsequent transformations.
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        module_opts = intel.passes.ttgpuir.AnnotateModuleOptions()
        cls.annotate_module(module_opts, properties, opt)
        module_opts.is_lts = opt.is_lts
        module_opts.use_cl_rounded_divide_sqrt = (module_opts.is_lts and intel.has_precise_divide_sqrt(mod))
        module_opts.is_fast_math = knobs.intel.fast_math
        intel.passes.ttgpuir.add_triton_annotate_module(pm, module_opts)
        pm.run(mod, 'annotate_module')

        # Overwrite the warp_size option with the module annotation.
        opt.warp_size = intel.get_threads_per_warp(mod)
        cls.validate_options(opt, properties)

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.ttir.add_convert_to_ttgpuir(pm, "xpu", opt.num_warps, opt.warp_size, opt.num_ctas)
        # optimize TTGIR
        passes.ttgpuir.add_coalesce(pm)
        intel.passes.ttgpuir.add_share_descriptor_vector_width(pm)
        intel.passes.ttgpuir.add_rewrite_tensor_descriptor_gather_scatter(pm)
        if properties["has_256b_load_store"]:
            intel.passes.ttgpuir.add_widen_load_store_encoding(pm)
        intel.passes.ttgpuir.add_remove_layout_conversions(pm)
        # CanonicalizePointers must run BEFORE accelerate_matmul: once DPAS
        # (dot_op) encodings are applied to the pointer tensors, the pass's
        # rewrites produce IR that crashes LowerTo2DBlockLoad's AxisInfoAnalysis.
        # The trailing canonicalizer folds the zero offsets / identity arithmetic
        # and removes the unrealized_conversion_casts the pass leaves behind.
        if not knobs.intel.disable_canonicalize_pointers:
            intel.passes.ttgpuir.add_canonicalize_pointers(pm, True)
            passes.common.add_canonicalizer(pm)

        intel.passes.ttgpuir.add_accelerate_matmul(pm, opt.grf_mode, opt.fold_trans)
        intel.passes.ttgpuir.add_stage_large_fma_dots_via_slm(pm, properties["local_mem_size"] or 0, True)
        intel.passes.ttgpuir.add_tail_unaligned_width_loads(pm)
        intel.passes.ttgpuir.add_materialize_block_pointer(pm, knobs.intel.descriptor_block_io_relayout)
        intel.passes.ttgpuir.add_remove_layout_conversions(pm)
        intel.passes.ttgpuir.add_fold_fp_to_fp(pm)
        intel.passes.ttgpuir.add_hoist_layout_conversions(pm, opt.grf_mode, opt.sinks_in_loop_loads())
        if os.environ.get("TRITON_INTEL_ANNOTATE_LATENCIES", "0") == "1":
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            passes.ttgpuir.add_schedule_loops(pm)
        # Without device facts the pipeliner's prefetch cost model is inert and every prefetch is kept.
        facts = ((cls.device_arch, properties['core_clock_rate'],
                  properties['memory_clock_rate']) if opt.prefetch_cost_model else ("", 0, 0))
        intel.passes.ttgpuir.add_pipeline(pm, opt.num_stages, opt.use_barrier, opt.tile_barrier, *facts)

        if (opt.reduce_variable_liveness):
            intel.passes.ttgpuir.add_reduce_variable_liveness(pm, opt.grf_mode, not opt.in_loop_sink)

        # Off by default: code sinking is perf-neutral on measured kernels (it
        # reliably reduces register spills, but the relieved traffic is not on
        # the critical path on current HW). Opt in via the env var for A/B work.
        if opt.code_sinking:
            intel.passes.ttgpuir.add_code_sinking(pm)

        passes.ttir.add_loop_aware_cse(pm)
        passes.ttgpuir.add_fuse_nested_loops(pm)

        passes.common.add_canonicalizer(pm)
        intel.passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        passes.ttgpuir.add_optimize_thread_locality(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, True)
        passes.common.add_cse(pm)
        passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, True)
        intel.passes.ttgpuir.add_remove_layout_conversions(pm)
        if not knobs.intel.disable_annotate_cache_control:
            intel.passes.ttgpuir.add_annotate_cache_control(pm)
        intel.passes.ttgpuir.add_reduce_data_duplication(pm)
        passes.ttgpuir.add_reorder_instructions(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_sccp(pm)
        passes.common.add_canonicalizer(pm)
        if opt.optimize_reduction_locality:
            intel.passes.ttgpuir.add_optimize_reduction_locality(pm)
        intel.passes.arith.add_arith_emulate_unsupported_floats(pm, ["bf16"], "f32")
        if is_enabled(opt, "fpsan"):
            passes.ttgpuir.add_fp_sanitizer(pm, opt.fpsan_homomorphic_casts)
            intel.passes.ttgpuir.add_remove_layout_conversions(pm)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)
        pm.run(mod, 'make_ttgir')
        # Integer arguments used as a runtime block IO pitch, for the launcher's valid pitch variant.
        metadata["runtime_pitch_args"] = intel.get_runtime_pitch_args(mod)
        return mod

    def gluon_to_ttgir(self, src, metadata, options):
        mod = src
        intel.set_grf_register_size(mod, options.grf_register_size)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        if is_enabled(options, "fpsan"):
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)
            intel.passes.ttgpuir.add_remove_layout_conversions(pm)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @classmethod
    def optimize_llvm_mod(cls, llvm_mod, options):
        intel.set_spv_target_triple(llvm_mod)
        with track("optimize_module") as tr:
            intel.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, tr.callback("passes"))

    @classmethod
    @track
    def make_llir(cls, src, metadata, options):
        mod = src

        # Ensure ttig.is_lts is set on the module when the driver is LTS.
        # This is needed for hand-written TTGIR that bypasses annotate_module.
        if options.is_lts:
            intel.set_is_lts(mod)
        # Set for every input, including Gluon and `.ttgir`, which bypass `make_ttgir`.
        intel.set_grf_register_size(mod, options.grf_register_size)
        intel.set_use_genisa_2d_block_io(mod, not options.has_spirv_2d_block_io)
        intel.set_fast_math_attr(mod, knobs.intel.fast_math)
        intel.set_use_bf16_fpext(mod, options.has_bf16_fpext)
        intel.set_use_dp4a_integer_fma(mod, not options.has_dp4a_operand_order_fix)
        intel.set_dot_b_load_one_k_step(mod, options.dot_b_load_one_k_step)

        # `getGlobalTimer` counts core clock cycles and needs the rate to report
        # nanoseconds.
        intel.set_core_clock_rate(mod, options.core_clock_rate)

        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        intel.passes.ttgpuir.add_lower_to_2d_block_load(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)
        intel.passes.ttgpuir.add_allocate_shared_memory(pm)
        # Instrumentation point here so we can override IRs above (e.g., ttir and ttgir).
        instrument(pm, point="ttgpuir-to-llvmir", context=mod.context)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        pm.run(mod, 'make_llir.allocate_memory')

        metadata["shared"] = src.get_int_attr("ttg.shared")
        # Shared memory is now allocated statically (see `initSharedMemory` in
        # TritonGPUToLLVM.cpp), so an oversized request fails the SPIR-V module
        # build later (an opaque `ZE_RESULT_ERROR_MODULE_BUILD_FAILURE`) instead
        # of failing at kernel launch. Raise `OutOfResources` here instead, so
        # `triton.runtime.autotuner.Autotuner` (and callers that bypass
        # `CompiledKernel._init_handles`, e.g. torch Inductor's static XPU
        # launcher) can skip the offending config instead of crashing. The check
        # is done as soon as `ttg.shared` is final, because lowering an oversized
        # allocation to LLVM is slow enough to dominate the compile time of a
        # config that cannot run anyway. The `ttgpuir-to-llvmir` instrumentation
        # passes have to run first: Proton's `allocate_proton_shared_memory`
        # grows `ttg.shared` to make room for its profiling buffer.
        max_shared_mem = options.local_mem_size
        if max_shared_mem is not None and metadata["shared"] > max_shared_mem:
            raise OutOfResources(metadata["shared"], max_shared_mem, "shared memory")

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        intel.passes.ttgpuir.add_mark_fast_math_reassoc_barriers(pm)
        intel.passes.ttgpuir.add_to_llvmir(pm, options.dynamic_shared_memory)
        intel.passes.ttgpuir.add_gen_to_llvm(pm)
        # Two tensors of different layouts that share one LLVM struct and reach the same block argument, such as a
        # loop value carried in two layouts, leave a tensor -> tensor `unrealized_conversion_cast` chain that the
        # conversion does not fold, and `llvm.to_module` rejects it.
        passes.convert.add_reconcile_unrealized_casts(pm)

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # Attach variable debug info while each thread's slice of a tensor is still a single struct; the
            # canonicalizer below folds those structs into scalars. The DI passes must run in separate pass
            # managers, otherwise they crash without an error message (possibly an MLIR or pybind11 bug).
            # `rewrite_stack_ptr` may append the shared memory argument, so it runs first: the subprogram's type is
            # built from the argument list.
            intel.passes.ttgpuir.add_rewrite_stack_ptr(pm)
            pm.run(mod, 'make_llir.to_llvm')
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, 'make_llir.disable_line_info')
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()

        passes.common.add_canonicalizer(pm)
        if not knobs.compilation.dump_ir_extract_di_local_variables:
            intel.passes.ttgpuir.add_rewrite_stack_ptr(pm)
        passes.common.add_cse(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        instrument(pm, point="llvmir-to-llvm", context=mod.context)
        pm.run(mod, 'make_llir')

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        intel.set_fast_math(llvm_mod, metadata['enable_fp_fusion'], knobs.intel.fast_math)
        if options.extern_libs:
            paths = [path for (name, path) in options.extern_libs]
            llvm.link_extern_libs(llvm_mod, paths)

        cls.optimize_llvm_mod(llvm_mod, options)
        intel.post_process_llir(llvm_mod)
        # An explicit GRF mode is requested on the kernel itself (SPV_INTEL_maximum_registers)
        # whenever the consumer is known to understand it; otherwise `make_spv` keeps passing
        # it as a build flag instead (see `options.allow_maximum_registers`).
        if options.grf_mode != 'default' and options.allow_maximum_registers:
            intel.set_maximum_registers(llvm_mod, options.grf_mode)

        # Get some metadata
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            metadata["num_warps"] = total_num_warps
        metadata["threads_per_warp"] = intel.get_threads_per_warp(src)
        metadata["warp_size"] = metadata["threads_per_warp"]
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size") or 0
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment") or 1
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        # Add Triton and LLVM versions to the dumped IR.
        if knobs.compilation.dump_ir:
            llvm.add_version_info(llvm_mod)
        ret = str(llvm_mod)
        del llvm_mod
        del context
        return ret

    @classmethod
    @track
    def make_spv(cls, src, metadata, options):
        is_lts = options.is_lts
        probed_extensions = {
            'SPV_EXT_long_vector': options.allow_long_vector,
            'SPV_INTEL_maximum_registers': options.allow_maximum_registers,
            'SPV_INTEL_subgroup_bitcast_shuffle': options.allow_subgroup_bitcast_shuffle,
        }
        spirv, name = intel.translate_to_spirv(src, is_lts, probed_extensions)
        metadata["name"] = name
        metadata.setdefault("build_flags", "")
        # `metadata["max_grf_mode"]` is already populated from `options.__dict__`
        # at compile-metadata init time (see `XPUOptions.max_grf_mode`, sourced
        # from `parse_target`'s `GRF_MODES` lookup), covering both the
        # Triton and the Gluon stage lists uniformly. Carried downstream to
        # `make_zebin`'s retry below and to `driver.c`'s JIT retry via the
        # `load_binary` metadata argument.
        # 256 and 512 GRF halve the threads per EU, so num_warps > 32 cannot launch; 160 and 192 are
        # rejected as well, not yet shown to launch on CRI.
        if options.grf_mode in ('160', '192', '256', '512') and options.num_warps > 32:
            raise RuntimeError(f"grf_mode = {options.grf_mode} cannot be used with num_warps > 32")
        # When the consumer doesn't understand SPV_INTEL_maximum_registers, a non-default mode
        # must instead be carried as a build flag (see `options.allow_maximum_registers`); '160'
        # and '192' have no such flag, so they require the execution mode set in `make_llir`.
        if options.grf_mode != 'default' and not options.allow_maximum_registers:
            if options.grf_mode not in GRF_MODE_BUILD_FLAGS:
                raise RuntimeError(f"grf_mode = {options.grf_mode} requires the SPV_INTEL_maximum_registers "
                                   "extension, which this driver does not support")
            metadata["build_flags"] += f" {GRF_MODE_BUILD_FLAGS[options.grf_mode]}"

        if knobs.intel.disable_igc_opt:
            metadata["build_flags"] += " -cl-opt-disable"
        return spirv

    @classmethod
    @track
    def make_zebin(cls, src, metadata, options):
        metadata["binary_ext"] = "zebin"

        shader_dump_opt = ""
        if knobs.intel.dump_shader_info:
            # The IGC (Intel Graphic Compiler) only parses the options at first time in JIT-ing the binary per process.
            # Have to use the `ocloc` to generate the binary in sub-process to work around the limitation.
            shader_dump_opt = f" -igc_opts ',DumpToCustomDir={kernel_cache_dir(metadata['hash'])},ShaderDumpEnable=1'"

        metadata["generate_native_code"] = options.generate_native_code

        with track("generate_native_code"), tempfile.TemporaryDirectory() as temp_dir:
            with tempfile.NamedTemporaryFile(mode='wb', suffix='.spv', dir=temp_dir, delete=False) as fsrc:
                fsrc.write(src)
            fbin = fsrc.name + '.o'

            ocloc_cmd = [
                'ocloc', 'compile', '-file', fsrc.name, '-o', fbin, '-spirv_input', '-device', cls.device_arch,
                '-options', metadata['build_flags'] + shader_dump_opt
            ]

            # A larger GRF mode doubles the registers per hardware thread and thereby
            # halves the maximum work-group size, so `num_warps > 32` becomes
            # unlaunchable. The explicit `grf_mode='256'`/`'512'` paths already refuse
            # that combination in `make_spv`; skip the *automatic* upgrade for the same
            # reason and keep the working (if slower, spilling) default-GRF binary
            # rather than producing a kernel that fails at launch.
            if options.grf_mode == 'default' and options.num_warps <= 32:
                # Try rebuilding with larger GRF modes (default first, then larger).
                retry_grf_mode_list = [""]  # default GRF mode by omitting the flag
                retry_grf_mode_list.append(f"-cl-intel-{metadata['max_grf_mode']}-GRF-per-thread")
            else:
                # Non-default GRF mode (including "auto") is already encoded in the SPIR-V, or in
                # metadata["build_flags"] on LTS.
                retry_grf_mode_list = [""]

            # `build_flags` keeps the requested flags, as on SPIR-V, whose GRF retry happens in `load_binary`; the
            # retry's flags are joined as `load_binary` joins them, so both kinds report the same string.
            build_flags = metadata["build_flags"]
            for grf_flag in retry_grf_mode_list:
                metadata["zebin_build_flags"] = " ".join(flags for flags in (build_flags, grf_flag) if flags)
                ocloc_cmd[-1] = metadata["zebin_build_flags"] + shader_dump_opt
                try:
                    subprocess.check_output(ocloc_cmd, stderr=subprocess.STDOUT, text=True)
                    if options.grf_mode == "default":
                        spill_size = extract_spill_size_from_zebin(fbin)
                        if accepts_default_grf(spill_size, options.is_lts):
                            break
                        # IGC can pick the retry's GRF mode by itself (512 on CRI, issue #9377). The rebuild would
                        # use the same GRF mode, so skip it and report the flags it would have settled on.
                        if extract_grf_count_from_zebin(fbin) == int(metadata['max_grf_mode']):
                            metadata["zebin_build_flags"] = " ".join(flags for flags in (build_flags,
                                                                                         retry_grf_mode_list[-1])
                                                                     if flags)
                            break
                except (subprocess.CalledProcessError, IntelGPUError) as e:
                    # If GRF mode was not last yet, retry with different GRF mode
                    # before giving up. This handles cases where the default GRF mode
                    # doesn't provide enough registers (e.g., scratch space exceeds
                    # HW PTSS limit). Also covers degenerate zebin (no .text/.symtab)
                    # detected by extract_spill_size_from_zebin (LTS2 IGC silent
                    # PTSS overflow).
                    if grf_flag == retry_grf_mode_list[-1]:
                        # Only reclassify as OutOfResources when ocloc's stderr explicitly
                        # reports a PTSS overflow. Other IntelGPUErrors (e.g. degenerate
                        # zebin from extract_spill_size_from_zebin, ocloc SIGSEGV) keep
                        # their original error class so the user sees the real cause.
                        output = getattr(e, 'output', '') or ''
                        if ptss_match := PTSS_OVERFLOW_RE.search(output):
                            required = int(ptss_match.group(1)) if ptss_match.group(1) else 0
                            limit = int(ptss_match.group(2)) if ptss_match.group(2) else 0
                            raise OutOfResources(required, limit, "per-thread scratch space (PTSS)") from e
                        if isinstance(e, IntelGPUError):
                            raise
                        if e.returncode == 255:
                            error = 'Internal Triton ZEBIN codegen error'
                        elif e.returncode == 128 + signal.SIGSEGV:
                            error = '`ocloc` raised SIGSEGV'
                        else:
                            error = f'`ocloc` failed with error code {e.returncode}'

                        if 'undefined reference to `__internal_intel_' in output:
                            error += (' (ocloc cannot resolve an Intel builtin emitted by Triton; the installed '
                                      'GPU compute runtime / ocloc is likely too old - please upgrade '
                                      'intel-opencl-icd, libze and intel-ocloc to a recent release)')
                        raise IntelGPUError(f'{error}\n'
                                            f'`ocloc` stderr:\n{e.output}\n'
                                            f'Repro command: {ocloc_cmd}\n') from e

            with open(fbin, 'rb') as f:
                zebin = f.read()
        return zebin

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, self.properties)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, self.properties)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["spv"] = lambda src, metadata: self.make_spv(src, metadata, options)
        if options.generate_native_code:
            stages["zebin"] = lambda src, metadata: self.make_zebin(src, metadata, options)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    @staticmethod
    def get_cache_invalidating_env_vars():
        if intel is None:
            return {}
        env_vars = intel.get_cache_invalidating_env_vars()
        # knobs.intel.fast_math reads os.environ, which on Windows keeps a "" value the CRT drops.
        if (fast_math := os.environ.get("TRITON_INTEL_FAST_MATH")) is not None:
            env_vars["TRITON_INTEL_FAST_MATH"] = fast_math
        return env_vars

    def hash(self):
        # The backend's environment variables (intel/include/Utils/GetEnv.h) are not in core's
        # CACHE_INVALIDATING_ENV_VARS: their values enter the compile and autotuning cache keys here.
        env_vars = sorted(self.get_cache_invalidating_env_vars().items())
        return f'SPIR-V 1.5-{self.properties}-{env_vars}{native.code_key()}'
