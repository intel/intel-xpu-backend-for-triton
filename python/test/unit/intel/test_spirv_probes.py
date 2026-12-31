"""Device-free tests for SPIR-V capability probing, caching and `parse_target` integration.

All targets are synthetic and subprocess / `ocloc` calls are monkeypatched, except where the real worker meets a
missing library and where the LLVM IR probes are translated to SPIR-V.
"""

import functools
import hashlib
import os
import re
import runpy
import signal
import struct
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import triton.backends.intel.compiler as compiler
import triton.backends.intel.driver as intel_driver
import triton.backends.intel.spirv_probes as spirv_probes
from triton.backends.compiler import GPUTarget
from triton.backends.intel.driver import is_lts

LTS, ROLLING = "1.3.30049+10", "1.6.35096+9"
SHAPE_CHECKED = "1.13.39122"  # IGC 2.38: checks 2D block shapes against the platform
READY = "SPIRV_PROBE_READY"
TARGET_PROBES = {
    "has_16bit_atomics": "accepts_16bit_atomics",
    "has_subgroup_scaled_matrix_multiply_accumulate": "accepts_scaled_dpas",
    "has_subgroup_matrix_multiply_accumulate_bfloat8": "accepts_bf8_dpas",
    "has_f8_conversions": "accepts_f8_conversions",
    "has_f4_conversions": "accepts_f4_conversions",
}
ALL_TARGET_PROBES = {**TARGET_PROBES, "has_256b_prefetch": "accepts_256b_prefetch"}
PROBED_KEYS = tuple(ALL_TARGET_PROBES)
OPTION_PROBES = ("accepts_long_vector", "accepts_maximum_registers", "accepts_subgroup_bitcast_shuffle")
# The module attributes `annotate_module` sets from `PROBED_KEYS`, in that order.
PROBED_ATTRS = ("support_16bit_atomics", "support_subgroup_scaled_matrix_multiply_accumulate",
                "support_subgroup_matrix_multiply_accumulate_bf8", "support_f8_conversion", "support_f4_conversion",
                "support_256b_prefetch")


def _clear_all_probe_caches():
    spirv_probes._TARGET_PROBE_CACHE.clear()
    spirv_probes._JIT_MEMO.clear()
    for fn in (spirv_probes._ocloc_builds_cached, spirv_probes.ocloc_accepts_long_vector,
               spirv_probes.ocloc_accepts_maximum_registers, spirv_probes.ocloc_accepts_subgroup_bitcast_shuffle,
               spirv_probes._build_probe_library):
        fn.cache_clear()


@pytest.fixture(autouse=True)
def isolated_probe_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_INTEL_DEVICE_ARCH", "no_such_chip")
    monkeypatch.delenv("TRITON_XPU_GEN_NATIVE_CODE", raising=False)
    monkeypatch.delenv("TRITON_INTEL_ENABLE_IGC_SHADER_DUMP", raising=False)
    _clear_all_probe_caches()
    yield
    _clear_all_probe_caches()


def _make_target(driver_version, **tgt_prop):
    props = {
        "driver_version": driver_version, "sub_group_sizes": [16, 32], "__intel_already_queried_extensions__": True
    }
    props.update(tgt_prop)
    return GPUTarget("xpu", props, warp_size=32)


def _probe_target(tgt_prop, native=False, device_arch="no_such_chip"):
    """`probe_target_capabilities` on a plain target dict, with `is_lts` as `parse_target` derives it."""
    return spirv_probes.probe_target_capabilities(tgt_prop, device_arch, native, is_lts(tgt_prop.get("driver_version")))


def _stub_probes(monkeypatch):
    """Replace every probe, where its caller looks it up, with one that records its name and returns True."""
    calls = []
    for module, names in [(spirv_probes, ALL_TARGET_PROBES.values()), (compiler, OPTION_PROBES)]:
        for name in names:
            monkeypatch.setattr(module, name, lambda *args, name=name: calls.append(name) or True)
    monkeypatch.setattr(spirv_probes, "warm_jit_probes", lambda *args: None)
    return calls


def _option_flags(opts):
    return opts.allow_long_vector, opts.allow_maximum_registers, opts.allow_subgroup_bitcast_shuffle


def _helper_run(returncode, *lines):
    """A fake `subprocess.run` for a helper that prints `lines` and exits with `returncode`."""
    stdout = "".join(f"{line}\n" for line in lines).encode()
    return lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=b"")


def _unpack_batch(payload: bytes) -> list[bytes]:
    modules = []
    pos = 0
    while pos < len(payload):
        (length, ) = struct.unpack_from("<I", payload, pos)
        pos += 4
        modules.append(payload[pos:pos + length])
        pos += length
    assert pos == len(payload)
    return modules


def _answer_all_true(cmd, input):
    """What a helper prints when every module in `input` builds."""
    n = len(_unpack_batch(input))
    return _helper_run(0, READY, *(f"SPIRV_PROBE_RESULT:{i}:True" for i in range(n)))(cmd)


def _no_call(*args, **kwargs):
    raise AssertionError("must not be called")


@pytest.mark.parametrize("key", sorted(TARGET_PROBES))
@pytest.mark.parametrize("driver_version, reported, expected_val, expected_called", [
    (ROLLING, None, True, True),
    (LTS, None, False, False),
    (ROLLING, False, None, False),
    (ROLLING, True, None, False),
], ids=["rolling", "lts", "reported_false", "reported_true"])
def test_target_probe_rules(monkeypatch, key, driver_version, reported, expected_val, expected_called):
    # Rolling probes missing keys; LTS never probes; a key the target reports is neither probed nor returned, so the
    # target's value wins.
    calls = _stub_probes(monkeypatch)
    extra = {} if reported is None else {key: reported}
    assert _probe_target({"driver_version": driver_version, **extra}).get(key) is expected_val
    assert (TARGET_PROBES[key] in calls) is expected_called


@pytest.mark.parametrize("reported", [False, True])
def test_unprobed_keys_follow_only_the_target(monkeypatch, reported):
    # Not probed: even with every probe passing, these stay off unless the target reports them (FP4 has a CRI default,
    # see the next test). The 256-bit loads and stores follow a reported 256B prefetch, never a probed one.
    _stub_probes(monkeypatch)
    keys = ("has_sigmoid", "has_subgroup_scaled_matrix_multiply_accumulate_fp4")
    extra = dict.fromkeys((*keys, "has_256b_prefetch"), True) if reported else {}
    props = compiler.XPUBackend(_make_target(SHAPE_CHECKED, **extra)).properties
    assert props["has_256b_prefetch"] is True
    assert all(props[key] is reported for key in (*keys, "has_256b_load_store"))


@pytest.mark.parametrize("device_arch, reported, expected", [("cri", None, True), ("cri", False, False),
                                                             ("bmg", None, False)])
def test_fp4_scaled_dpas_is_on_by_default_only_on_cri(monkeypatch, device_arch, reported, expected):
    _stub_probes(monkeypatch)
    monkeypatch.setenv("TRITON_INTEL_DEVICE_ARCH", device_arch)
    key = "has_subgroup_scaled_matrix_multiply_accumulate_fp4"
    extra = {} if reported is None else {key: reported}
    assert compiler.XPUBackend(_make_target(SHAPE_CHECKED, **extra)).properties[key] is expected


def test_lts_probes_only_long_vector(monkeypatch):
    # The translator takes long vectors from the probe on any driver; the other two stay off on LTS.
    calls = _stub_probes(monkeypatch)
    opts = compiler.XPUBackend(_make_target(LTS, device_id=1)).parse_options({})
    assert calls == ["accepts_long_vector"]
    assert _option_flags(opts) == (True, False, False)


def test_target_probes_follow_an_overridden_is_lts(monkeypatch):
    # A backend subclass may override `is_lts`; `parse_target` passes its answer to the probes.
    calls = _stub_probes(monkeypatch)
    monkeypatch.setattr(compiler.XPUBackend, "is_lts", staticmethod(lambda ver: True))
    assert compiler.XPUBackend(_make_target(ROLLING)).properties["is_lts"] is True
    assert calls == []


@pytest.mark.parametrize("key", PROBED_KEYS)
def test_parse_target_reads_each_probed_key(monkeypatch, key):
    # Every probe passes, so the one key the target reports as False is the only one off.
    _stub_probes(monkeypatch)
    props = compiler.XPUBackend(_make_target(SHAPE_CHECKED, **{key: False})).properties
    assert [name for name in PROBED_KEYS if not props[name]] == [key]


def test_parse_target_passes_the_knobs_and_its_arch_to_the_probes(monkeypatch):
    seen, warmed = [], []
    for name in ALL_TARGET_PROBES.values():
        monkeypatch.setattr(spirv_probes, name, lambda native, arch, *args: seen.append((native, arch)) or True)
    monkeypatch.setattr(spirv_probes, "warm_jit_probes", lambda *args: warmed.append(args))
    compiler.XPUBackend(_make_target(ROLLING))
    monkeypatch.setenv("TRITON_XPU_GEN_NATIVE_CODE", "1")
    compiler.XPUBackend(_make_target(ROLLING))
    # On this driver only AOT asks for the 256B prefetch, too.
    assert seen == [(False, "no_such_chip")] * len(TARGET_PROBES) + [(True, "no_such_chip")] * len(ALL_TARGET_PROBES)
    assert len(warmed) == 1  # the JIT batch helper is not started for an AOT target


@pytest.mark.parametrize(
    "driver_version, native, reported, probed", [
        (LTS, False, None, False),
        (None, False, None, False),
        (ROLLING, False, None, False),
        (SHAPE_CHECKED, False, None, True),
        (SHAPE_CHECKED, False, False, False),
        (ROLLING, True, None, True),
        (SHAPE_CHECKED, True, True, False),
    ], ids=["lts", "unknown_version", "igc_before_2_38", "igc_2_38", "reported_false", "aot", "aot_reported_true"])
def test_256b_prefetch_probed_only_where_igc_checks_the_shape(monkeypatch, driver_version, native, reported, probed):
    # Before 2.38, IGC builds a 256B prefetch even for parts without it. For AOT the version of `ocloc` counts, not the
    # driver's; see the next test.
    calls = _stub_probes(monkeypatch)
    extra = {} if reported is None else {"has_256b_prefetch": reported}
    values = _probe_target({"driver_version": driver_version, **extra}, native)
    assert ("accepts_256b_prefetch" in calls) is probed
    assert values.get("has_256b_prefetch") is (probed if reported is None else None)


@pytest.mark.parametrize("ocloc_version, expected", [(None, False), ("26.18.38308.1", False), ("26.27.39122.1", True)])
def test_ocloc_256b_prefetch_needs_an_ocloc_that_checks_the_shape(monkeypatch, ocloc_version, expected):
    monkeypatch.setattr(intel_driver, "get_ocloc_version", lambda: ocloc_version)
    monkeypatch.setattr(spirv_probes, "_builds", lambda *args: True)
    assert spirv_probes.accepts_256b_prefetch(True, "no_such_chip", None) is expected


def test_target_probe_memo_probes_only_what_is_missing(monkeypatch):
    calls = _stub_probes(monkeypatch)
    target = {"driver_version": ROLLING, "device_id": 42}
    _probe_target({**target, "has_f8_conversions": False})
    assert sorted(calls) == sorted(set(TARGET_PROBES.values()) - {"accepts_f8_conversions"})

    calls.clear()
    values = _probe_target(target)
    assert calls == ["accepts_f8_conversions"]
    assert all(values[key] is True for key in TARGET_PROBES)

    calls.clear()
    assert _probe_target(target) == values
    # A key the target reports is left out even when memoized, so the target's value wins.
    assert "has_f8_conversions" not in _probe_target({**target, "has_f8_conversions": False})
    assert calls == []


def test_target_probe_memo_key_separates_native_arch_device_driver(monkeypatch):
    calls = _stub_probes(monkeypatch)
    for native, device_arch, device_id, driver_version in [(False, "no_such_chip", 1, ROLLING),
                                                           (False, "no_such_chip", 2, ROLLING),
                                                           (False, "no_such_chip", 1, "1.6.35096+10"),
                                                           (False, "other_chip", 1, ROLLING),
                                                           (True, "no_such_chip", 1, ROLLING)]:
        calls.clear()
        _probe_target({"driver_version": driver_version, "device_id": device_id}, native, device_arch)
        # On this driver only AOT asks for the 256B prefetch, too.
        assert len(calls) == len(TARGET_PROBES) + native, (native, device_arch, device_id, driver_version)


BF8_DPAS = "has_subgroup_matrix_multiply_accumulate_bfloat8"


def _stub_disagreeing_probes(monkeypatch):
    """Only `ocloc` accepts BF8 DPAS, and only the JIT the other target probes; each call records (probe, native)."""
    calls = []

    def probe(native, arch, *args, name):
        assert arch == "no_such_chip"
        calls.append((name, native))
        return native if name == TARGET_PROBES[BF8_DPAS] else not native

    for name in ALL_TARGET_PROBES.values():
        monkeypatch.setattr(spirv_probes, name, functools.partial(probe, name=name))
    for name in OPTION_PROBES:
        monkeypatch.setattr(compiler, name, lambda *args: True)
    monkeypatch.setattr(spirv_probes, "warm_jit_probes", lambda *args: None)
    monkeypatch.setattr(compiler, "get_ocloc_version", lambda: None)
    return calls


def _annotated(backend, options):
    """The `PROBED_KEYS` whose module attribute `annotate_module` turns on."""
    module_opts = SimpleNamespace()
    compiler.XPUBackend.annotate_module(module_opts, backend.properties, options)
    return [key for key, attr in zip(PROBED_KEYS, PROBED_ATTRS) if getattr(module_opts, attr)]


@pytest.mark.parametrize("reported", [("has_f8_conversions", ), ("has_f4_conversions", "has_256b_prefetch")])
def test_native_code_kernel_takes_the_ocloc_verdicts(monkeypatch, reported):
    # With the AOT knobs off, `parse_target` asks the JIT, but `ocloc` builds a `generate_native_code` kernel (#9168).
    calls = _stub_disagreeing_probes(monkeypatch)
    backend = compiler.XPUBackend(_make_target(SHAPE_CHECKED, device_id=1, **dict.fromkeys(reported, True)))
    calls.clear()
    assert _annotated(backend, backend.parse_options({})) == [key for key in PROBED_KEYS if key != BF8_DPAS]
    assert calls == []
    # The target's values win. Memoized: the second kernel probes nothing.
    for _ in range(2):
        native = _annotated(backend, backend.parse_options({"generate_native_code": True}))
        assert native == [key for key in PROBED_KEYS if key in (BF8_DPAS, *reported)]
    assert sorted(calls) == sorted((name, True) for key, name in ALL_TARGET_PROBES.items() if key not in reported)


def test_native_code_kernel_probes_nothing_on_lts(monkeypatch):
    calls = _stub_disagreeing_probes(monkeypatch)
    backend = compiler.XPUBackend(_make_target(LTS, device_id=1))
    assert _annotated(backend, backend.parse_options({"generate_native_code": True})) == []
    assert calls == []


@pytest.mark.parametrize("knob", ["TRITON_XPU_GEN_NATIVE_CODE", "TRITON_INTEL_ENABLE_IGC_SHADER_DUMP"])
def test_knob_kernel_keeps_the_backend_properties(monkeypatch, knob):
    monkeypatch.setenv(knob, "1")
    calls = _stub_disagreeing_probes(monkeypatch)
    backend = compiler.XPUBackend(_make_target(SHAPE_CHECKED, device_id=1))
    backend.properties["has_f8_conversions"] = True  # as a backend subclass's `parse_target` may set it
    calls.clear()
    assert _annotated(backend, backend.parse_options({})) == [BF8_DPAS, "has_f8_conversions"]
    assert calls == []


def test_builds_memo_skips_disk_reads_on_repeat(monkeypatch):
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: b"fake_spv")
    monkeypatch.setattr(spirv_probes, "_run_probe_worker", lambda dev, spv: (True, True))
    assert spirv_probes.accepts_bf8_dpas(False, "no_such_chip", 7, ROLLING) is True
    # A repeat call must hit the in-process memo without calling `_disk_cached`.
    monkeypatch.setattr(spirv_probes, "_disk_cached", _no_call)
    assert spirv_probes.accepts_bf8_dpas(False, "no_such_chip", 7, ROLLING) is True


def test_ir_probe_cache_follows_the_translated_module(monkeypatch):
    probed = []
    monkeypatch.setattr(spirv_probes, "_run_probe_worker", lambda dev, spv: probed.append(spv) or (True, True))
    for module in (b"translator A", b"translator B"):
        _clear_all_probe_caches()
        monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir, module=module: module)
        assert spirv_probes.accepts_bf8_dpas(False, "no_such_chip", 7, ROLLING) is True
    assert probed == [b"translator A", b"translator B"]  # a new module is probed, not read back from disk


def test_unreadable_disk_cache_entry_is_a_miss():
    path = spirv_probes._disk_cache_path(ROLLING, 3, b"spv")
    os.makedirs(os.path.dirname(path))
    with open(path, "wb") as f:
        f.write(b"\xff\xfe")
    assert spirv_probes._disk_cache_read(ROLLING, 3, b"spv") is None


def test_disk_cache_key_covers_driver_device_and_module():
    # A driver update, another device or another module must probe again.
    keys = [(ROLLING, 1, b"spv"), ("1.6.35096+10", 1, b"spv"), (ROLLING, 2, b"spv"), (ROLLING, 1, b"other")]
    assert len({spirv_probes._disk_cache_path(*key) for key in keys}) == len(keys)


def test_disk_cache_key_covers_igc(monkeypatch):
    # IGC can change while the driver version stays (#9371): a verdict cached with one IGC is not read with another.
    monkeypatch.setattr(spirv_probes, "_igc_identity_found", b"/usr/lib/libigc.so.2.45.0+36667.22281 106930080 1")
    spirv_probes._disk_cache_write(ROLLING, 1, b"spv", True)
    assert spirv_probes._disk_cache_read(ROLLING, 1, b"spv") is True
    monkeypatch.setattr(spirv_probes, "_igc_identity_found", b"/usr/lib/libigc.so.2.30.0+32188.20624 98631104 1")
    assert spirv_probes._disk_cache_read(ROLLING, 1, b"spv") is None
    # With no IGC mapped, the key is the one it was without IGC.
    monkeypatch.setattr(spirv_probes, "_igc_identity_found", b"")
    monkeypatch.setattr(spirv_probes, "_igc_files_identity", lambda: b"")
    key = hashlib.sha256(b"\0".join([ROLLING.encode(), b"1", b"spv"])).hexdigest()
    assert os.path.basename(spirv_probes._disk_cache_path(ROLLING, 1, b"spv")) == key


@pytest.mark.skipif(os.name == "nt", reason="reads Linux paths and /proc/self/maps")
def test_igc_files_identity_names_each_mapped_igc_file(tmp_path):
    igc, fcl, sycl = (tmp_path / name for name in ("libigc.so.2.45.0+1", "libigdfcl.so.2.45.0+1", "libsycl.so.9"))
    for library in (igc, fcl, sycl):
        library.write_bytes(b"elf")
    maps = tmp_path / "maps"

    def identity(*paths):
        # address perms offset dev inode path, and an anonymous mapping without a path
        maps.write_text("".join(f"7f00-7f01 r-xp 00000000 08:01 1    {path}\n" for path in paths) +
                        "7f02-7f03 rw-p 00000000 00:00 0\n")
        return spirv_probes._igc_files_identity(str(maps)).decode()

    def line(path):
        return f"{os.path.realpath(path)} {path.stat().st_size} {path.stat().st_mtime_ns}"

    assert identity(sycl, igc, fcl, igc, "[heap]") == f"{line(igc)}\n{line(fcl)}"
    igc.write_bytes(b"other elf")  # e.g. a local IGC build installed over the packaged one
    assert identity(igc) == line(igc)
    gone = f"{os.path.realpath(tmp_path)}/libigc.so.2.30.0+2 (deleted)"
    assert identity(gone) == gone
    assert identity(sycl) == ""
    # A path need not be valid UTF-8.
    maps.write_bytes(b"7f00-7f01 r-xp 00000000 08:01 1    /no_such_dir/\xff/libigc.so.2\n")
    assert spirv_probes._igc_files_identity(str(maps)) == b"/no_such_dir/\xff/libigc.so.2"
    assert spirv_probes._igc_files_identity(str(tmp_path / "no_maps")) == b""


@pytest.mark.skipif(os.name == "nt", reason="the graphics driver package carries IGC on Windows")
def test_igc_identity_names_the_igc_the_driver_loaded(monkeypatch, device):
    import torch

    torch.zeros(1, device=device)  # the driver is initialized, as before any probe
    monkeypatch.setattr(spirv_probes, "_igc_identity_found", b"")  # what the key gets, not an earlier answer
    paths = [line.split(" ")[0] for line in os.fsdecode(spirv_probes._igc_identity()).splitlines()]
    assert any(os.path.basename(path).startswith("libigc.so.") for path in paths), paths
    assert all(os.path.isfile(path) for path in paths), paths


def test_disk_cache_keeps_only_definitive_results(monkeypatch, tmp_path):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    # A verdict is cached, and a warm process reads it back without starting a helper.
    monkeypatch.setattr(spirv_probes.subprocess, "run", _helper_run(0, READY, "SPIRV_PROBE_RESULT:0:True"))
    assert spirv_probes.accepts_16bit_atomics(False, "no_such_chip", 10, ROLLING) is True
    _clear_all_probe_caches()
    monkeypatch.setattr(spirv_probes.subprocess, "run", _no_call)
    assert spirv_probes.accepts_16bit_atomics(False, "no_such_chip", 10, ROLLING) is True

    # Not verdicts, so not cached (the crash and setup tests cover the other cases): a clean exit that leaves the
    # probe unreported, a `None` result, and an abort before the helper is ready.
    for device_id, fake_run in [(11, _helper_run(0, READY, "no marker here")),
                                (12, _helper_run(0, READY, "SPIRV_PROBE_RESULT:0:None")),
                                (13, _helper_run(-signal.SIGABRT))]:
        monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
        assert spirv_probes.accepts_16bit_atomics(False, "no_such_chip", device_id, ROLLING) is False
    assert len(list((tmp_path / "cache" / "spirv_probes").iterdir())) == 1


@pytest.mark.parametrize("driver_version, n_probes", [(ROLLING, 8), (SHAPE_CHECKED, 9)])
def test_batched_worker_runs_every_probe_in_one_subprocess_and_warms_disk(monkeypatch, tmp_path, driver_version,
                                                                          n_probes):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: f"SPV:{hash(ir)}".encode())
    spawns = []

    def fake_run(cmd, input, **kwargs):
        spawns.append(len(_unpack_batch(input)))
        return _answer_all_true(cmd, input)

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    for _ in range(2):  # A cold process, then a warm one: in-process caches cleared, disk cache kept.
        backend = compiler.XPUBackend(_make_target(driver_version, device_id=77))
        assert _option_flags(backend.parse_options({})) == (True, True, True)
        assert all(backend.properties[key] is True for key in TARGET_PROBES)
        assert backend.properties["has_256b_prefetch"] is (n_probes == 9)
        _clear_all_probe_caches()
        monkeypatch.setattr(spirv_probes, "_probe_library_path", _no_call)
    assert spawns == [n_probes]  # the target probes and the three option probes, in one helper
    assert len(list((tmp_path / "cache" / "spirv_probes").iterdir())) == n_probes


# A crash on probe 2 runs it once more in a fresh helper: "once" then gets a verdict, "twice" ends that helper too,
# which is a definitive "unsupported" (IGC exits with code 10 on a disabled extension). "slow" times out while still
# reporting, so a fresh helper retries probe 2; in "hang" the fresh helper gets nowhere on probe 2 either, so it is
# skipped and not cached.
@pytest.mark.parametrize("crash, expected_spawns, third_probe, n_cached", [("abort_once", [8, 6], True, 8),
                                                                           ("exit_once", [8, 6], True, 8),
                                                                           ("abort_twice", [8, 6, 5], False, 8),
                                                                           ("exit_twice", [8, 6, 5], False, 8),
                                                                           ("slow", [8, 6], True, 8),
                                                                           ("hang", [8, 6, 5], False, 7)])
def test_batched_worker_crash_resumes_at_next_probe(monkeypatch, tmp_path, crash, expected_spawns, third_probe,
                                                    n_cached):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: f"SPV:{hash(ir)}".encode())
    spawns = []
    kind, _, times = crash.partition("_")
    returncode = {"abort": -signal.SIGABRT, "exit": 10}.get(kind)

    def fake_run(cmd, input, **kwargs):
        spawns.append(len(_unpack_batch(input)))
        assert len(spawns) <= len(expected_spawns), "a helper that makes no progress must not respawn forever"
        if len(spawns) == 2 and crash == "hang":
            raise subprocess.TimeoutExpired(cmd, 60, output=f"{READY}\n".encode())
        if len(spawns) == 2 and times == "twice":
            return _helper_run(returncode, READY)(cmd)  # probe 2 ends the fresh helper too
        if len(spawns) > 1:
            return _answer_all_true(cmd, input)
        # The first helper reports probes 0 and 1, then probe 2 takes it down.
        lines = (READY, "SPIRV_PROBE_RESULT:0:True", "SPIRV_PROBE_RESULT:1:False")
        if crash in ("slow", "hang"):
            raise subprocess.TimeoutExpired(cmd, 60, output="".join(f"{line}\n" for line in lines).encode())
        return _helper_run(returncode, *lines)(cmd)

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    backend = compiler.XPUBackend(_make_target(ROLLING, device_id=88))
    assert _option_flags(backend.parse_options({})) == (True, True, True)
    assert spawns == expected_spawns
    assert [backend.properties[key] for key in TARGET_PROBES] == [True, False, third_probe, True, True]
    assert len(list((tmp_path / "cache" / "spirv_probes").iterdir())) == n_cached


def test_worker_gets_the_dll_directories(monkeypatch):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes, "_worker_dll_dirs", lambda: ["C:/sycl/bin", "C:/sycl/lib"])
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        return _helper_run(0, READY, "SPIRV_PROBE_RESULT:0:True")(cmd)

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    assert spirv_probes._run_probe_worker_batch(5, (b"spv", )) == [(True, True)]
    assert commands[0][-3:] == ["5", "C:/sycl/bin", "C:/sycl/lib"]


def test_probe_library_is_handed_over_as_a_path(monkeypatch):
    # The parent passes the built library's path to the helper and never loads it: here it isn't even a library.
    monkeypatch.setattr("triton.backends.intel.driver.get_hasher_common", MagicMock())
    monkeypatch.setattr("triton.backends.intel.driver.get_cache_manager",
                        lambda key: MagicMock(get_file=lambda name: "/fake/lib.so"))
    assert spirv_probes._build_probe_library() == "/fake/lib.so"


def test_worker_that_cannot_start_is_inconclusive(monkeypatch):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes.subprocess, "run", MagicMock(side_effect=OSError("cannot fork")))
    assert spirv_probes._run_probe_worker_batch(5, (b"spv", )) == [(None, False)]


def test_worker_markers_match_the_parser():
    # The helper can't import `spirv_probes`, so it keeps its own copy of the markers.
    worker = runpy.run_path(spirv_probes._WORKER_SCRIPT)
    markers = ("PROBE_READY_MARKER", "PROBE_RESULT_MARKER")
    assert [worker[name] for name in markers] == [getattr(spirv_probes, name) for name in markers]


@pytest.mark.parametrize("library_path", ["missing", "build_fails"])
def test_probe_setup_failure_is_not_persisted(monkeypatch, tmp_path, library_path):
    # "missing" runs the real worker script, which fails to load the library before READY.
    if library_path == "missing":
        monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: str(tmp_path / "does_not_exist.so"))
    else:
        monkeypatch.setattr(spirv_probes, "_probe_library_path", MagicMock(side_effect=OSError("no compiler")))
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: f"SPV:{hash(ir)}".encode())
    backend = compiler.XPUBackend(_make_target(ROLLING, device_id=90))
    assert _option_flags(backend.parse_options({})) == (False, False, False)
    assert all(backend.properties[key] is False for key in TARGET_PROBES)
    assert not list((tmp_path / "cache" / "spirv_probes").glob("*"))


@pytest.mark.parametrize("ocloc, new_probes", [("missing", False), ("timeout", False), ("fails", False),
                                               ("builds", True)])
def test_aot_new_probes_fail_closed_and_main_probes_fail_open(monkeypatch, ocloc, new_probes):
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: b"fake_spv")

    def fake_run(cmd, **kwargs):
        if ocloc == "missing":
            raise FileNotFoundError("ocloc")
        if ocloc == "timeout":
            raise subprocess.TimeoutExpired(cmd, 60)
        return subprocess.CompletedProcess(cmd, 0 if ocloc == "builds" else 1, stdout="", stderr="")

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    monkeypatch.setattr(intel_driver, "get_ocloc_version", lambda: "26.27.39122.11")
    for name in ALL_TARGET_PROBES.values():
        assert getattr(spirv_probes, name)(True, "no_such_chip", 1, ROLLING) is new_probes, name
    for name in OPTION_PROBES:  # As on main, so that `make_zebin` reports a missing or broken `ocloc`.
        assert getattr(spirv_probes, name)(True, "no_such_chip", 1, ROLLING) is True, name


def test_helper_and_ocloc_share_one_timeout(monkeypatch):
    timeouts = []

    def fake_run(cmd, timeout, **kwargs):
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(spirv_probes, "_PROBE_TIMEOUT_SECONDS", 7)
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    spirv_probes._run_probe_worker_batch(5, (b"spv", ))
    spirv_probes._ocloc_builds("no_such_chip", b"spv")  # the new probes
    spirv_probes.ocloc_accepts_long_vector("no_such_chip")  # main's three
    assert timeouts == [7, 7, 7]


def test_probe_exception_warns_and_returns_false(monkeypatch):
    _stub_probes(monkeypatch)
    monkeypatch.setattr(spirv_probes, "accepts_f8_conversions", MagicMock(side_effect=RuntimeError("boom")))
    target = {"driver_version": ROLLING, "device_id": 99}
    with pytest.warns(UserWarning, match="Probing has_f8_conversions failed"):
        values = _probe_target(target)
    assert values["has_f8_conversions"] is False
    assert values["has_16bit_atomics"] is True
    # The failure isn't memoized, unlike the results: once the probe works, only it runs again.
    calls = _stub_probes(monkeypatch)
    assert _probe_target(target)["has_f8_conversions"] is True
    assert calls == ["accepts_f8_conversions"]


@pytest.mark.parametrize("probe_ir, extension", [
    ("_BF8_DPAS_IR", b"SPV_INTEL_subgroup_matrix_multiply_accumulate_float8"),
    ("_F8_CONVERSIONS_IR", b"SPV_EXT_float8"),
    ("_F4_CONVERSIONS_IR", b"SPV_EXT_ocp_microscaling_types"),
    ("_PREFETCH_256B_IR", b"SPV_INTEL_2d_block_io"),
])
def test_ir_probe_needs_the_extension(probe_ir, extension):
    # The probe module makes the calls the lowering makes, so it needs the same extension.
    assert extension in spirv_probes._llvm_ir_to_spirv(getattr(spirv_probes, probe_ir))


def test_prefetch_probe_has_256_byte_rows():
    # Rows of at most 64 bytes build on every part with 2D block I/O, so such a probe would pass anywhere.
    call = re.search(r"PrefetchINTEL\w*\(i32 (\d+), i32 (\d+), i32 \d+, i32 (\d+),", spirv_probes._PREFETCH_256B_IR)
    elem_bytes, width, blocks = map(int, call.groups())
    assert elem_bytes * width * blocks == 256
