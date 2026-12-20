"""Every `knobs.intel.*` knob must be accounted for in the compile cache key.

https://github.com/intel/intel-xpu-backend-for-triton/issues/6790

A knob that changes the compiled kernel but is absent from the cache key makes
the env var look inert: compile once, set the var, re-run, and the previously
compiled binary is served from the on-disk cache. That is worst for the
`disable_*` debugging switches, which exist precisely to A/B a suspected bug.

There are three ways a knob can legitimately reach the key, and
`test_every_intel_knob_is_cache_classified` requires every knob to use at
least one:

1. Its env var is in the backend's `CACHE_INVALIDATING_ENV_VARS`
   (`intel/include/Utils/GetEnv.h`), whose values `XPUBackend.hash()` folds in.
   `intel.get_cache_invalidating_env_vars()` reads that set out of the *process
   environment*, so this works for a knob read only from Python just as well as
   for one read from C++ -- and `knobs.base_knobs.__set__` mirrors programmatic
   assignment into `os.environ`, so it covers that too. This is the only option
   for a knob consumed somewhere other than `XPUOptions` (a build flag, an
   `ocloc` argument, a raw `os.environ` read in the pass pipeline).
2. It is reflected into an `XPUOptions` field, which `XPUOptions.hash()`
   digests along with the rest of `__dict__`. Such a knob also needs its env
   var in the set of item 1: the autotune disk cache and the warm-up pool's IR
   path see env vars, never resolved options.
3. It is reflected into `XPUBackend.properties`, which `XPUBackend.hash()`
   digests.

A knob that does not change the compiled kernel at all (a disassembler path, a
runtime-only dump switch) belongs in `CACHE_NEUTRAL_KNOBS` with a reason, the
Python-side counterpart of `CACHE_NEUTRAL_ENV_VARS`.
"""

import json
import os

import pytest

import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import get_cache_invalidating_env_vars
from triton._compile_warmup_pool import _cache_invalidating_env_vars
from triton._internal_testing import is_xpu
from triton.backends.intel.compiler import XPUBackend, XPUOptions
from triton.backends.intel.native import intel
from triton.compiler.compiler import ASTSource, make_backend
from triton.runtime import driver
from triton.runtime.cache import get_cache_key

# Knobs hashed by being present in the environment. Each changes the compiled
# kernel from somewhere `XPUOptions` does not reach: a pass that runs or does
# not run, an IGC build flag, the `ocloc -device` target.
INVALIDATING_KNOBS = {
    "descriptor_block_io_relayout",
    "device_arch",
    "disable_annotate_cache_control",
    "disable_canonicalize_pointers",
    "disable_igc_opt",
    "disable_store_l1_write_back",
    "dump_shader_info",
    "fast_math",
}

# Same, for cache-affecting env vars the backend reads directly rather than
# through a `knobs.intel` descriptor.
INVALIDATING_RAW_ENV_VARS = (
    # Gates `add_assign_latencies` / `add_schedule_loops` in `make_ttgir`, and
    # `annotationsAreUsable` in MatmulLoopPipeline.cpp.
    "TRITON_INTEL_ANNOTATE_LATENCIES",
    # Leaves descriptor loads that cannot use 2D block IO to
    # DescriptorLoadOpConversion instead of lowering them to tt.load in
    # LowerTo2DBlockLoad.
    "TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD",
    # Turns off sub-group block reads in DescriptorLoadOpConversion and
    # LoadOpConversion.
    "TRITON_INTEL_DISABLE_DESCRIPTOR_SG_BLOCK_READ",
    # Turns off the store boundary clamp in `matchStoreBoundaryClamp` (BlockIOUtils.cpp).
    "TRITON_INTEL_DISABLE_STORE_BOUNDARY_CLAMP",
    # Keeps 16-bit 2D block stores at 16 columns in `allowStoreColumnBlockFold`.
    "TRITON_INTEL_DISABLE_WIDE_BLOCK_STORE",
    # Picks `runSpirvBackend` over `writeSpirv` in SPIRVTranslation.cpp.
    "TRITON_USE_SPIRV_BACKEND",
)

# Knobs reflected into the `XPUOptions` field named here. Their env vars are in
# the set as well, for the caches that do not hash resolved options: the
# autotune disk cache keys on `XPUBackend.hash()` and `str(config)`, and the
# warm-up pool's IR path hands its workers the raw options and only the set's
# env vars.
KNOBS_REFLECTED_IN_OPTIONS = {
    "disable_optimize_load_masks": "optimize_load_masks",
    "dynamic_shared_memory": "dynamic_shared_memory",
    "enable_code_sinking": "code_sinking",
    "enable_loop_distribution": "loop_distribute",
    "enable_prefetch_cost_model": "prefetch_cost_model",
    "enable_sub_32_dpas": "sub_32_dpas",
    "gen_native_code": "generate_native_code",
    "in_loop_sink": "in_loop_sink",
    "libdevice_path": "extern_libs",
    "opt_reduction_locality": "optimize_reduction_locality",
    "pipeline_tile_barrier": "tile_barrier",
}

# Knobs reflected into `XPUBackend.properties` (`parse_target` folds the
# queried -- or env-supplied -- device extensions into it). `target_json` replaces
# the queried device with the one recorded in the file, so it reaches the key
# through the same target.
KNOBS_REFLECTED_IN_TARGET = {"device_extensions", "target_json"}

# Knobs that cannot change the compiled kernel, and why.
CACHE_NEUTRAL_KNOBS = {
    "spirv_dis": "disassembler used by triton.tools.disasm, never during compilation",
    "enable_dump_kernel_args": "XPULauncher runtime behaviour only",
    "dump_kernel_args_dir": "XPULauncher runtime behaviour only",
    "print_dump_kernel_args_info": "XPULauncher runtime behaviour only",
    "sycl_compiler": "builds the host launcher .so, which has its own cache key",
}


# Any kernel will do: the knob `test_knob_changes_the_compile_cache_key` sets
# adds `-cl-opt-disable` to the IGC build flags of every kernel.
@triton.jit
def _kernel(x_ptr, y_ptr):
    offs = tl.arange(0, 64)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs))


def _cache_key():
    backend = make_backend(driver.active.get_current_target())
    src = ASTSource(fn=_kernel, signature={"x_ptr": "*fp32", "y_ptr": "*fp32"})
    return get_cache_key(src, backend, backend.parse_options({}), get_cache_invalidating_env_vars())


def test_every_intel_knob_is_cache_classified():
    """A knob added without a cache classification fails here.

    The Python-side analogue of `tools::assertIsRecognized`, which only guards
    env vars read from C++.
    """
    classified = (INVALIDATING_KNOBS | set(KNOBS_REFLECTED_IN_OPTIONS) | KNOBS_REFLECTED_IN_TARGET
                  | set(CACHE_NEUTRAL_KNOBS))
    assert set(knobs.intel.knob_descriptors) == classified


@pytest.mark.parametrize("knob", sorted(INVALIDATING_KNOBS | set(KNOBS_REFLECTED_IN_OPTIONS)))
def test_knob_env_var_is_cache_invalidating(knob, monkeypatch):
    env_var = knobs.intel.knob_descriptors[knob].key
    monkeypatch.setenv(env_var, "1")
    assert env_var in intel.get_cache_invalidating_env_vars()
    # What the warm-up pool hands its workers with each task.
    assert _cache_invalidating_env_vars().get(env_var) == "1"


@pytest.mark.parametrize("env_var", INVALIDATING_RAW_ENV_VARS)
def test_raw_env_var_is_cache_invalidating(env_var, monkeypatch):
    monkeypatch.setenv(env_var, "1")
    assert env_var in intel.get_cache_invalidating_env_vars()


@pytest.mark.parametrize("knob, field", sorted(KNOBS_REFLECTED_IN_OPTIONS.items()))
def test_reflected_knob_has_a_hashed_options_field(knob, field):
    # `XPUOptions.hash()` digests all of `__dict__`, so being a field is enough.
    assert field in XPUOptions.__dataclass_fields__


@pytest.mark.skipif(not is_xpu(), reason="needs an XPU target to build a cache key")
def test_target_properties_are_hashed():
    """Backs `KNOBS_REFLECTED_IN_TARGET`: anything in `properties` is hashed."""
    backend = make_backend(driver.active.get_current_target())
    assert str(backend.properties) in backend.hash()


@pytest.mark.skipif(not is_xpu(), reason="needs an XPU target to dump")
def test_offline_target_matches_the_online_one(tmp_path, monkeypatch):
    """`TRITON_INTEL_TARGET_JSON` reports the recorded device: same target and backend hash as the real one.

    The compile cache warmed on a runner without a GPU is only hit if both agree.
    """
    from triton.backends.intel import driver as intel_driver
    online = driver.active.get_current_target()
    online_hash = make_backend(online).hash()
    path = tmp_path / "target.json"
    properties = driver.active.utils.get_device_properties(driver.active.get_current_device())
    path.write_text(json.dumps({"warp_size": online.warp_size, "arch": online.arch, "device_properties": properties}))

    monkeypatch.setenv("TRITON_INTEL_TARGET_JSON", str(path))
    intel_driver._load_offline_target.cache_clear()
    try:
        offline_driver = intel_driver.XPUDriver()
        offline = offline_driver.get_current_target()
        assert offline == online
        assert make_backend(offline).hash() == online_hash

        # The device comes from the file, not from the hardware that is still visible here.
        path.write_text(
            json.dumps({
                "warp_size": online.warp_size, "arch": {**online.arch, "name": "recorded device"}, "device_properties":
                properties
            }))
        intel_driver._load_offline_target.cache_clear()
        assert intel_driver.XPUDriver().get_current_target().arch["name"] == "recorded device"
    finally:
        intel_driver._load_offline_target.cache_clear()


@pytest.mark.skipif(not is_xpu(), reason="needs an XPU target to build a backend")
def test_backend_hash_follows_env(monkeypatch):
    # JITFunction.device_caches keeps one backend per device, so hash() must not be cached.
    backend = make_backend(driver.active.get_current_target())
    before = backend.hash()
    monkeypatch.setenv("TRITON_INTEL_DISABLE_IGC_OPT", "1")
    assert backend.hash() != before


@pytest.mark.skipif(not is_xpu(), reason="needs an XPU target to build a cache key")
def test_knob_changes_the_compile_cache_key(monkeypatch):
    """End-to-end check that a knob in `INVALIDATING_KNOBS` moves the key.

    `TRITON_INTEL_DISABLE_IGC_OPT` stands in for the group: it adds
    `-cl-opt-disable` to `_kernel`'s IGC build flags, yet before #6790 the key
    was byte-identical with the knob on and off, so the second run was served
    the first run's kernel, built without the flag.
    """
    before = _cache_key()
    monkeypatch.setenv("TRITON_INTEL_DISABLE_IGC_OPT", "1")
    assert _cache_key() != before


@pytest.mark.skipif(not is_xpu(), reason="needs an XPU target for the backend hash")
@pytest.mark.parametrize("knob", sorted(KNOBS_REFLECTED_IN_OPTIONS))
def test_flipping_an_option_knob_env_var_retunes(knob, monkeypatch, tmp_path):
    """A config that leaves the knob's option unset takes it from the env var, and
    the autotune disk cache does not hash resolved options: without the env var in
    the backend hash, timings measured with one setting would pick the config
    under the other.
    """
    env_var = knobs.intel.knob_descriptors[knob].key
    # The setting that flips the option: these two default to on.
    flipped = "0" if knob in ("in_loop_sink", "pipeline_tile_barrier") else "1"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv(env_var, raising=False)
    configs = [triton.Config({}, num_warps=4), triton.Config({}, num_warps=8)]

    def served_from_disk():
        # A new Autotuner has an empty in-memory cache, as in a fresh process.
        tuner = triton.autotune(configs=configs, key=[])(_kernel)

        def bench():
            tuner.configs_timings = {config: [1.0] for config in configs}

        return tuner.check_disk_cache(("tuning key", ), configs, bench)

    assert not served_from_disk()
    assert served_from_disk()
    monkeypatch.setenv(env_var, flipped)
    assert not served_from_disk()


def test_backend_env_vars_preserve_raw_value_and_empty(monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_ANNOTATE_LATENCIES", "1")
    assert intel.get_cache_invalidating_env_vars()["TRITON_INTEL_ANNOTATE_LATENCIES"] == "1"

    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "")
    assert XPUBackend.get_cache_invalidating_env_vars()["TRITON_INTEL_FAST_MATH"] == ""
    if os.name != "nt":
        # On Windows CRT _wputenv_s deletes the variable when set to "", so getenv cannot see it.
        assert intel.get_cache_invalidating_env_vars()["TRITON_INTEL_FAST_MATH"] == ""

    monkeypatch.delenv("TRITON_INTEL_FAST_MATH", raising=False)
    assert "TRITON_INTEL_FAST_MATH" not in XPUBackend.get_cache_invalidating_env_vars()


def test_backend_env_vars_empty_when_native_missing(monkeypatch):
    from triton.backends.intel import compiler as intel_compiler
    monkeypatch.setattr(intel_compiler, "intel", None)
    assert intel_compiler.XPUBackend.get_cache_invalidating_env_vars() == {}
