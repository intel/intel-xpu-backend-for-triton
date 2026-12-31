"""The Intel backend's configuration knobs.

`install()` attaches them as `triton.knobs.intel` (the single source of truth, including under `fresh_knobs`) when
the backend is imported.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sysconfig
from dataclasses import dataclass
from typing import Optional

from triton.knobs import base_knobs, env_base, env_bool, env_opt_str, getenv


@dataclass
class IntelTool:
    path: str
    version: str

    @staticmethod
    def from_path(path: str) -> Optional[IntelTool]:
        try:
            result = subprocess.check_output([path, "--version"], stderr=subprocess.STDOUT)
            if result is None:
                return None
            version = re.search(r".*SPIRV-Tools v(\d+\.\d+).*", result.decode("utf-8"), flags=re.MULTILINE)
            if version is None:
                return None
            return IntelTool(path, version.group(1))
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None


class env_intel_tool(env_base[str, IntelTool]):

    def __init__(self, binary: str) -> None:
        binary += sysconfig.get_config_var("EXE")
        self.binary = binary
        self.default_path = os.path.join(os.path.dirname(__file__), "bin", binary)
        super().__init__(f"TRITON_{binary.upper()}_PATH")

    def get(self) -> IntelTool:
        return self.transform(getenv(self.key))

    def transform(self, path: str) -> IntelTool:
        # We still add default as fallback in case the pointed binary isn't
        # accessible.
        if path is not None:
            paths = [path, self.default_path]
        else:
            paths = [self.default_path]
        if shutil_path := shutil.which(self.binary):
            paths += [shutil_path]
        for path in paths:
            if tool := IntelTool.from_path(path):
                return tool

        raise RuntimeError(f"Cannot find {self.binary}")


class _env_fast_math(env_base[bool, bool]):
    """Resolves fast-math from TRITON_INTEL_FAST_MATH and TORCHINDUCTOR_USE_FAST_MATH.

    Priority:
    - TRITON_INTEL_FAST_MATH explicitly set → use that value (0 overrides inductor)
    - Otherwise, fall back to TORCHINDUCTOR_USE_FAST_MATH
    - Default: False

    FIXME: Have Inductor pass fast-math as an explicit compiler option instead of
    relying on env vars.
    """

    def __init__(self):
        super().__init__("TRITON_INTEL_FAST_MATH")

    def get(self) -> bool:
        triton_val = os.environ.get("TRITON_INTEL_FAST_MATH")
        if triton_val is not None:
            return triton_val.lower() in ("1", "true", "on")
        inductor_val = os.environ.get("TORCHINDUCTOR_USE_FAST_MATH")
        if inductor_val is not None:
            return inductor_val.lower() in ("1", "true", "on")
        return False


class intel_knobs(base_knobs):
    spirv_dis: env_intel_tool = env_intel_tool("spirv-dis")

    dump_shader_info: env_bool = env_bool("TRITON_INTEL_ENABLE_IGC_SHADER_DUMP", False)
    gen_native_code: env_bool = env_bool("TRITON_XPU_GEN_NATIVE_CODE", False)
    # Default for the `optimize_reduction_locality` option: split a row reduction of a DPAS tensor into an
    # in-register step, a sub-group transpose and a cross-warp step (issue #9305). Off by default, since it wins
    # for some attention kernels and loses for others.
    opt_reduction_locality: env_bool = env_bool("TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY", False)
    # Default for the `dot_b_load_one_k_step` option: load a DPAS B operand one DPAS K step of rows per 2D block load
    # (issue #8803). Off by default: it trades more load messages for smaller load destinations, which only pays off
    # in some register-bound kernels.
    dot_b_load_one_k_step: env_bool = env_bool("TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP", False)
    descriptor_block_io_relayout: env_bool = env_bool("TRITON_INTEL_DESCRIPTOR_BLOCK_IO_RELAYOUT", True)
    disable_igc_opt: env_bool = env_bool("TRITON_INTEL_DISABLE_IGC_OPT", False)
    # Disabled on Windows after the regressions tracked in issue #7495. The harmful
    # `cg`-to-`!nontemporal` lowering (an L3 bypass) was removed in issue #7901, so
    # the pass is enabled on every OS again. See issue #7945.
    disable_annotate_cache_control: env_bool = env_bool("TRITON_INTEL_DISABLE_ANNOTATE_CACHE_CONTROL", False)
    # Keeps the driver's default cache policy on narrow-row 2D block stores (see
    # l1_store_write_bypass in the Intel backend's compiler.py).
    disable_store_l1_write_back: env_bool = env_bool("TRITON_INTEL_DISABLE_STORE_L1_WRITE_BACK", False)
    enable_code_sinking: env_bool = env_bool("TRITON_INTEL_ENABLE_CODE_SINKING", False)
    in_loop_sink: env_bool = env_bool("TRITON_INTEL_IN_LOOP_SINK", True)
    disable_optimize_load_masks: env_bool = env_bool("TRITON_INTEL_DISABLE_OPTIMIZE_LOAD_MASKS", False)
    disable_canonicalize_pointers: env_bool = env_bool("TRITON_INTEL_DISABLE_CANONICALIZE_POINTERS", True)
    enable_loop_distribution: env_bool = env_bool("TRITON_INTEL_ENABLE_LOOP_DISTRIBUTION", False)
    enable_sub_32_dpas: env_bool = env_bool("TRITON_INTEL_ENABLE_DPAS_FOR_WARP_SIZE_32", False)
    # Default for the `pitch_variant` option: for a kernel whose integer arguments are the row pitch of 2D block
    # loads, compile and launch a variant with no pitch check and no fallback copy when a launch's arguments give
    # a valid pitch (issue #9324). Off by default, since the first such launch compiles a second kernel.
    pitch_variant: env_bool = env_bool("TRITON_INTEL_PITCH_VARIANT", False)
    # Default for the `prefetch_cost_model` option: let the pipeliner drop a gapped dot operand's prefetch
    # (issue #8652). Off by default, since whether that wins depends on the launch and the operand pitches.
    enable_prefetch_cost_model: env_bool = env_bool("TRITON_INTEL_ENABLE_PREFETCH_COST_MODEL", False)
    # Default for the `tile_barrier` option: re-align a persistent kernel's warps at every tile (issue #8719).
    pipeline_tile_barrier: env_bool = env_bool("TRITON_INTEL_PIPELINE_TILE_BARRIER", True)
    fast_math: _env_fast_math = _env_fast_math()

    enable_dump_kernel_args: env_bool = env_bool("TRITON_XPU_ENABLE_DUMP_KERNEL_ARGS", False)
    dump_kernel_args_dir: env_opt_str = env_opt_str("TRITON_XPU_DUMP_KERNEL_ARGS_DIR")
    print_dump_kernel_args_info: env_bool = env_bool("TRITON_XPU_PRINT_DUMP_KERNEL_ARGS_INFO", False)

    libdevice_path: env_opt_str = env_opt_str("TRITON_LIBDEVICE_PATH")

    # Space separated list of device extensions, similar to the output of
    # `ocloc query CL_DEVICE_EXTENSIONS`. If not set, a compiler calls `ocloc` in runtime to get
    # the actual device extensions.
    device_extensions: env_opt_str = env_opt_str("TRITON_INTEL_DEVICE_EXTENSIONS")
    # The driver caches its target with the arch it read first: after changing this, clear
    # `driver.active._construct_target`'s cache, or the target's 'arch' and `properties['device_arch']` disagree.
    device_arch: env_opt_str = env_opt_str("TRITON_INTEL_DEVICE_ARCH")
    # Path to a JSON file written by `scripts/dump_xpu_target.py` on a machine with the GPU. When set, the
    # driver reports that device without touching any hardware, so kernels can be compiled (e.g. to pre-warm
    # the compile cache) on a runner that has no GPU. Launching kernels is not supported in this mode.
    # Set TRITON_XPU_GEN_NATIVE_CODE=1 as well: otherwise `parse_options` runs the SPIR-V JIT probes through
    # Level Zero, which fail without a GPU, so the `allow_*` options (part of the cache key) differ from the GPU's.
    target_json: env_opt_str = env_opt_str("TRITON_INTEL_TARGET_JSON")
    # SYCL compiler Triton needs to be compatible with when generating kernel launchers
    sycl_compiler: env_opt_str = env_opt_str("TRITON_INTEL_SYCL_COMPILER")
    # Allocate shared (work-group) memory dynamically, as an extra kernel argument bound
    # with a `sycl::local_accessor`, instead of statically in the module. Legacy behavior,
    # kept as an escape hatch for driver issues with module scope work-group memory.
    dynamic_shared_memory: env_bool = env_bool("TRITON_INTEL_DYNAMIC_SHARED_MEMORY", False)


_intel = intel_knobs()


def install() -> None:
    import triton.knobs as core_knobs  # not `from triton import knobs`: triton may still be importing
    if not hasattr(core_knobs, "intel"):
        setattr(core_knobs, "intel", _intel)


install()
