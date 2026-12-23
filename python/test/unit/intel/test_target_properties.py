"""Every entry point that builds an xpu target gets the same backend properties (#8904).

The driver adds keys torch's capability dict lacks (the queried extensions, `core_clock_rate`, 'arch'); Inductor,
user `GPUTarget`s, AOT strings and cache reloads do not. `parse_target` runs the same device-facts query as the
driver and keys every per-arch policy on `device_arch`, so the properties, and with them the cache key and the
GRF policy, must not depend on which entry point built the target.
"""
import json
import os
import re
import subprocess
import sys
import warnings
from dataclasses import asdict

import pytest
import torch

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton._internal_testing import is_xpu, xpu_properties

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU backend properties")

# Keys of the capability dict that describe the device but decide nothing.
DESCRIPTIVE = ("name", "platform_name", "vendor", "version", "gpu_eu_count", "gpu_subslice_count")
# Keys every entry point is expected to pass (the minimal target contract).
CONTRACT = ("architecture", "device_id", "driver_version", "sub_group_sizes", "max_num_sub_groups",
            "max_work_group_size", "local_mem_size", "memory_clock_rate", "has_fp64")
ALL_GRF_MODES = ("128", "160", "192", "256", "512")
# The per-arch GRF table, restated: a change to it must show up here.
EXPECTED_GRF_MODES = {"cri": ALL_GRF_MODES, "bmg": ("128", "256"), "pvc": ("128", "256"), "lnl": ("128", "256")}
EXPECTED_DEFAULT_GRF_COUNT = {"cri": 192, "bmg": 128, "pvc": 128, "lnl": 128}


def _driver():
    return triton.runtime.driver.active


def _torch_cap():
    return dict(torch.xpu.get_device_capability(_driver().get_current_device()))


def _inductor_target():
    try:
        from torch._inductor.runtime.hints import DeviceProperties
    except ImportError:
        return None
    props = DeviceProperties.create(torch.device("xpu", _driver().get_current_device()))
    return GPUTarget("xpu", dict(props.cc), 32)


def _round_trip(target):
    # As CompiledKernel reloads `metadata['target']` from the cache's JSON.
    t = json.loads(json.dumps(asdict(target)))
    return GPUTarget(t["backend"], t["arch"], t["warp_size"])


def _targets():
    """Target dicts by entry point, all for the current device."""
    from triton.backends.intel.tools.compile import parse_target as parse_aot_target
    driver_target = _driver().get_current_target()
    torch_target = GPUTarget("xpu", _torch_cap(), 32)
    targets = {
        "driver": driver_target,
        "torch_cap": torch_target,
        "driver_json": _round_trip(driver_target),
        "torch_cap_json": _round_trip(torch_target),
        "aot_string": parse_aot_target(f"xpu:{torch_target.arch!r}:32"),
        "warmup_pool": GPUTarget(**driver_target.__dict__),
    }
    if (inductor := _inductor_target()) is not None:
        targets["inductor"] = inductor
    return targets


def _backend(target):
    return triton.compiler.make_backend(target)


@pytest.fixture
def fresh_driver_target():
    # The driver caches its target; one built under a forced knob must not leak into later tests.
    _driver()._construct_target.cache_clear()
    yield
    _driver()._construct_target.cache_clear()


def test_properties_and_hash_match_across_entry_points():
    backends = {name: _backend(t) for name, t in _targets().items()}
    ref = backends["driver"]
    for name, backend in backends.items():
        assert backend.properties == ref.properties, name
        assert backend.hash() == ref.hash(), name


def test_driver_core_clock_matches_level_zero():
    # Before the device-facts query the driver took its clock from Level Zero (`sm_clock_rate`); it must not change.
    sm_clock_rate = _driver().utils.get_device_properties(_driver().get_current_device())["sm_clock_rate"]
    assert sm_clock_rate > 0
    assert _backend(_driver().get_current_target()).properties["core_clock_rate"] == sm_clock_rate


_LEVEL_ZERO_ONLY_CHECK = """
import os
import triton
from triton.backends.intel.extension_utils import _get_extension_checker, query_device_extensions
driver = triton.runtime.driver.active
# Build driver.c and extension_utils.c first: the host compiler may share a directory with ocloc.
driver.utils
_get_extension_checker()
# The extension check reads PATH on each call.
ocloc = "ocloc.exe" if os.name == "nt" else "ocloc"
os.environ["PATH"] = os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep)
                                     if d and not os.path.exists(os.path.join(d, ocloc)))
target = driver.get_current_target()
# No OpenCL and no ocloc: every queried extension is False, which shows the OpenCL platform is hidden.
assert not any(query_device_extensions(target.arch["device_id"]).values())
sm_clock_rate = driver.utils.get_device_properties(driver.get_current_device())["sm_clock_rate"]
assert sm_clock_rate > 0
assert triton.compiler.make_backend(target).properties["core_clock_rate"] == sm_clock_rate
"""


def test_driver_core_clock_without_opencl_and_ocloc():
    # The clock must not depend on what the extension check needs (OpenCL, or ocloc in PATH).
    env = dict(os.environ, ONEAPI_DEVICE_SELECTOR="level_zero:gpu")
    env.pop("TRITON_INTEL_DEVICE_EXTENSIONS", None)
    result = subprocess.run([sys.executable, "-c", _LEVEL_ZERO_ONLY_CHECK], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_contract_keys_are_enough():
    cap = _torch_cap()
    contract_only = GPUTarget("xpu", {k: cap[k] for k in CONTRACT if k in cap}, 32)
    ref = _backend(_driver().get_current_target()).properties
    props = _backend(contract_only).properties
    assert {k: v for k, v in props.items() if k not in DESCRIPTIVE} == \
        {k: v for k, v in ref.items() if k not in DESCRIPTIVE}


def _accepted_grf_modes(backend):
    accepted = []
    for mode in ALL_GRF_MODES:
        try:
            backend.parse_options({"grf_mode": mode})
        except RuntimeError:
            continue
        accepted.append(mode)
    return tuple(accepted)


def test_options_match_across_entry_points():
    fields = ("max_grf_mode", "is_lts", "core_clock_rate", "local_mem_size", "has_spirv_2d_block_io",
              "grf_register_size", "default_grf_count")
    backends = {name: _backend(t) for name, t in _targets().items()}
    ref = backends["driver"]
    ref_opts = ref.parse_options({})
    for name, backend in backends.items():
        opts = backend.parse_options({})
        assert {f: getattr(opts, f) for f in fields} == {f: getattr(ref_opts, f) for f in fields}, name
        assert _accepted_grf_modes(backend) == ref.properties["grf_modes"], name


@pytest.mark.parametrize("device_arch", sorted(EXPECTED_GRF_MODES))
def test_per_arch_policy_for_every_entry_point(device_arch, monkeypatch, fresh_driver_target):
    from triton.backends.intel.compiler import get_grf_modes, get_max_grf_mode
    # No `arch_to_impl` reset: the knob is part of its key.
    monkeypatch.setenv("TRITON_INTEL_DEVICE_ARCH", device_arch)
    _driver()._construct_target.cache_clear()
    targets = _targets()
    expected = EXPECTED_GRF_MODES[device_arch]
    for name, target in targets.items():
        props = _backend(target).properties
        assert props["device_arch"] == device_arch, name
        assert props["grf_modes"] == expected, name
        assert props["max_grf_mode"] == max(expected, key=int), name
        assert props["max_grf_mode"] in props["grf_modes"], name
        assert props["l1_store_write_bypass"] == (device_arch == "bmg"), name
        assert props["default_grf_count"] == EXPECTED_DEFAULT_GRF_COUNT[device_arch], name
        assert _backend(target).parse_options({}).default_grf_count == EXPECTED_DEFAULT_GRF_COUNT[device_arch], name
    # The deprecated lookups keep their answers for the driver target, the one that carries 'arch'.
    driver_arch = targets["driver"].arch
    assert get_grf_modes(driver_arch) == expected
    assert get_max_grf_mode(driver_arch) == max(expected, key=int)


def test_explicit_max_grf_mode_wins_and_is_validated():
    cap = _torch_cap()
    assert _backend(GPUTarget("xpu", {**cap, "max_grf_mode": "128"}, 32)).properties["max_grf_mode"] == "128"
    with pytest.raises(AssertionError, match="invalid max_grf_mode override"):
        _backend(GPUTarget("xpu", {**cap, "max_grf_mode": "64"}, 32))


def test_explicit_grf_register_size_wins_and_is_validated():
    cap = _torch_cap()
    # The size the device does not derive, so the override is what the properties show.
    other = 32 if _backend(_driver().get_current_target()).properties["grf_register_size"] == 64 else 64
    assert _backend(GPUTarget("xpu", {**cap, "grf_register_size": other}, 32)).properties["grf_register_size"] == other
    with pytest.raises(AssertionError, match="invalid grf_register_size"):
        _backend(GPUTarget("xpu", {**cap, "grf_register_size": 48}, 32))


def test_explicit_default_grf_count_wins_and_is_validated():
    cap = _torch_cap()
    assert _backend(GPUTarget("xpu", {**cap, "default_grf_count": 256}, 32)).properties["default_grf_count"] == 256
    with pytest.raises(AssertionError, match="invalid default_grf_count"):
        _backend(GPUTarget("xpu", {**cap, "default_grf_count": 100}, 32))
    # A count must be an int, as `grf_register_size` must; the string of a valid mode is rejected.
    with pytest.raises(AssertionError, match="invalid default_grf_count"):
        _backend(GPUTarget("xpu", {**cap, "default_grf_count": "256"}, 32))


def test_max_grf_mode_override_needs_a_retry_flag(monkeypatch, fresh_driver_target):
    # CRI accepts grf_mode '160' and '192', but no large-GRF retry can select them.
    monkeypatch.setenv("TRITON_INTEL_DEVICE_ARCH", "cri")
    cap = _torch_cap()
    for mode in ("160", "192"):
        with pytest.raises(AssertionError, match="invalid max_grf_mode override"):
            _backend(GPUTarget("xpu", {**cap, "max_grf_mode": mode}, 32))
    assert _backend(GPUTarget("xpu", {**cap, "max_grf_mode": "512"}, 32)).properties["max_grf_mode"] == "512"


def test_parse_target_wrapper_keeps_its_keys(monkeypatch):
    # An out-of-tree metaclass may wrap `parse_target` and post-process its result.
    from triton.backends.intel.compiler import XPUBackend
    original = XPUBackend.parse_target

    def wrapped(self, tgt_prop):
        dev_prop = original(self, tgt_prop)
        dev_prop["wrapper_key"] = self.device_arch
        return dev_prop

    monkeypatch.setattr(XPUBackend, "parse_target", wrapped)
    for name, target in _targets().items():
        props = _backend(target).properties
        assert props["wrapper_key"] == props["device_arch"], name


# The compiler picks its native paths by these kernel module attributes, so each must follow its property.
MODULE_ATTRS = {
    "has_16bit_atomics": "support_16bit_atomics",
    "has_256b_prefetch": "support_prefetch_256b",
    "has_2d_block_io": "support_2d_block_io",
    "has_f4_conversions": "support_f4_conversion",
    "has_f8_conversions": "support_f8_conversion",
    "has_subgroup_matrix_multiply_accumulate": "support_subgroup_matrix_multiply_accumulate",
    "has_subgroup_matrix_multiply_accumulate_bfloat8": "support_subgroup_matrix_multiply_accumulate_bf8",
    "has_subgroup_scaled_matrix_multiply_accumulate": "support_subgroup_scaled_matrix_multiply_accumulate",
    "has_subgroup_scaled_matrix_multiply_accumulate_fp4": "support_subgroup_scaled_matrix_multiply_accumulate_fp4",
}


@triton.jit
def _copy_kernel(X, Y):
    tl.store(Y, tl.load(X))


def test_module_attributes_follow_properties(device):
    props = xpu_properties()
    x = torch.zeros(1, device=device)
    ttgir = _copy_kernel.warmup(x, torch.empty_like(x), grid=(1, )).asm["ttgir"]
    for key, attr in MODULE_ATTRS.items():
        assert bool(re.search(rf"ttig\.{attr}\b", ttgir)) == props[key], key
    assert int(re.search(r'ttig\.min_sg_size"? = (\d+)', ttgir).group(1)) == min(props["sub_group_sizes"])
    alignment = re.search(r'ttig\.2d_block_io_base_alignment"? = (\d+)', ttgir)
    assert int(alignment.group(1)) == props["block_io_base_alignment"]
    assert f"ttig.default_grf_count = {props['default_grf_count']} : i32" in ttgir


def _ttgir(target):
    backend = _backend(target)
    options = backend.parse_options({})
    src = triton.compiler.ASTSource(fn=_copy_kernel, signature={"X": "*fp32", "Y": "*fp32"}, constexprs={})
    context = triton._C.libtriton.ir.context()
    triton._C.libtriton.ir.load_dialects(context)
    backend.load_dialects(context)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    stages = {}
    backend.add_stages(stages, options, src.language)
    metadata = {}
    return str(stages["ttgir"](stages["ttir"](mod, metadata), metadata))


@pytest.mark.parametrize("alignment", [4, 16])
def test_module_pitch_alignment_follows_target(alignment):
    cap = {**_driver().get_current_target().arch, "block_io_pitch_alignment": alignment}
    ttgir = _ttgir(GPUTarget("xpu", cap, 32))
    assert f"ttig.2d_block_io_pitch_alignment = {alignment} : i32" in ttgir


@pytest.mark.parametrize("key", sorted(MODULE_ATTRS))
def test_module_attribute_follows_flipped_property(key, monkeypatch):
    # The current device leaves some properties False; flip each one so every attribute is seen present and absent.
    # No `device_id` and no extensions knob: either would override the flipped extension keys.
    monkeypatch.delenv("TRITON_INTEL_DEVICE_EXTENSIONS", raising=False)
    cap = {k: v for k, v in _driver().get_current_target().arch.items() if k != "device_id"}
    cap[key] = not _backend(GPUTarget("xpu", cap, 32)).properties[key]
    target = GPUTarget("xpu", cap, 32)
    props = _backend(target).properties
    assert props[key] == cap[key]
    ttgir = _ttgir(target)
    for k, attr in MODULE_ATTRS.items():
        assert bool(re.search(rf"ttig\.{attr}\b", ttgir)) == props[k], k


def test_absent_device_keeps_passed_facts():
    from triton.backends.intel import extension_utils
    absent = 0x7FFFFFFF
    extension_utils.query_device_facts.cache_clear()
    try:
        with pytest.warns(UserWarning, match="cannot query the core clock"):
            props = _backend(GPUTarget("xpu", {**_torch_cap(), "device_id": absent, "core_clock_rate": 1234},
                                       32)).properties
        assert props["core_clock_rate"] == 1234
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            extension_utils.query_device_facts(absent)  # one warning per device_id
    finally:
        extension_utils.query_device_facts.cache_clear()


def test_find_sycl_dpclang_without_dpclang(monkeypatch):
    # With pkg-config but no dpclang++ the finder must report no SYCL, so `find_sycl` raises its AssertionError.
    from triton.backends.intel import sycl_runtime

    monkeypatch.setattr(sycl_runtime.shutil, "which", lambda name: "/usr/bin/pkg-config"
                        if name == "pkg-config" else None)
    assert sycl_runtime.find_sycl_dpclang(["inc"]) == (["inc"], [])


# What a checker that cannot be built (`find_sycl`) or loaded (`ctypes.PyDLL`) raises.
@pytest.mark.parametrize("error", [AssertionError("sycl headers not found"), OSError("cannot open shared object")])
def test_unbuildable_checker_keeps_passed_clock(error, monkeypatch):
    # An offline compile answers the extensions from the knob; a checker that cannot be built must not fail the target.
    from triton.backends.intel import extension_utils

    def unbuildable():
        raise error

    monkeypatch.setenv("TRITON_INTEL_DEVICE_EXTENSIONS", "cl_intel_subgroup_2d_block_io")
    monkeypatch.setattr(extension_utils, "_get_extension_checker", unbuildable)
    extension_utils.get_device_extensions_from_env.cache_clear()
    extension_utils.query_device_facts.cache_clear()
    try:
        with pytest.warns(UserWarning, match="cannot query the core clock"):
            props = _backend(GPUTarget("xpu", {**_torch_cap(), "core_clock_rate": 1234}, 32)).properties
        assert props["core_clock_rate"] == 1234
        assert props["has_2d_block_io"]
    finally:
        extension_utils.get_device_extensions_from_env.cache_clear()
        extension_utils.query_device_facts.cache_clear()
