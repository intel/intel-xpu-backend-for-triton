"""Device-free tests for SPIR-V capability probing, caching and `parse_target` integration.

All targets are synthetic and subprocess / `ocloc` calls are monkeypatched, except where the real worker meets a
missing library and where the LLVM IR probes are translated to SPIR-V.
"""

import io
import os
import re
import runpy
import signal
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import triton.backends.intel.compiler as compiler
import triton.backends.intel.spirv_probes as spirv_probes
from triton.backends.compiler import GPUTarget
from triton.backends.intel.driver import is_lts
from triton.runtime import driver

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
PROBED_KEYS = (*TARGET_PROBES, "has_256b_prefetch")
OPTION_PROBES = ("accepts_long_vector", "accepts_maximum_registers", "accepts_subgroup_bitcast_shuffle")
# Option probes of a build flag rather than an extension. Unlike `OPTION_PROBES` they fail closed under `ocloc`.
FLAG_PROBES = ("accepts_ra_block_local_scan", )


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
    monkeypatch.delenv("TRITON_INTEL_RA_BLOCK_LOCAL_SCAN", raising=False)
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
    for module, names in [(spirv_probes, (*TARGET_PROBES.values(), "accepts_256b_prefetch")),
                          (compiler, OPTION_PROBES + FLAG_PROBES)]:
        for name in names:
            monkeypatch.setattr(module, name, lambda *args, name=name: calls.append(name) or True)
    monkeypatch.setattr(spirv_probes, "warm_jit_probes", lambda *args: None)
    return calls


def _option_flags(opts):
    return (opts.allow_long_vector, opts.allow_maximum_registers, opts.allow_subgroup_bitcast_shuffle,
            opts.ra_block_local_scan)


def _helper_run(returncode, *lines):
    """A fake `subprocess.run` for a helper that prints `lines` and exits with `returncode`."""
    stdout = "".join(f"{line}\n" for line in lines).encode()
    return lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=b"")


def _unpack_batch(payload: bytes) -> list[tuple[bytes, bytes]]:
    """The `(module, build flags)` records of a helper's stdin, read by the helper's own parser."""
    return list(runpy.run_path(spirv_probes._WORKER_SCRIPT)["read_probes"](payload))


def _check_build_flags(payload: bytes) -> None:
    """Each record of a helper's stdin carries its probe's build flags: the flag probe's, and none for the others."""
    flag = spirv_probes.RA_BLOCK_LOCAL_SCAN_FLAG.encode()
    for module, flags in _unpack_batch(payload):
        assert flags == (flag if module == spirv_probes._EMPTY_KERNEL_PROBE_SPV else b""), module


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
    assert _option_flags(opts) == (True, False, False, False)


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
    for name in TARGET_PROBES.values():
        monkeypatch.setattr(spirv_probes, name, lambda native, arch, *args: seen.append((native, arch)) or True)
    monkeypatch.setattr(spirv_probes, "warm_jit_probes", lambda *args: warmed.append(args))
    compiler.XPUBackend(_make_target(ROLLING))
    monkeypatch.setenv("TRITON_XPU_GEN_NATIVE_CODE", "1")
    compiler.XPUBackend(_make_target(ROLLING))
    assert seen == [(native, "no_such_chip") for native in (False, True) for _ in TARGET_PROBES]
    assert len(warmed) == 1  # the JIT batch helper is not started for an AOT target


@pytest.mark.parametrize(
    "driver_version, native, reported, probed", [
        (LTS, False, None, False),
        (None, False, None, False),
        (ROLLING, False, None, False),
        (SHAPE_CHECKED, False, None, True),
        (SHAPE_CHECKED, False, False, False),
        (SHAPE_CHECKED, True, None, False),
        (SHAPE_CHECKED, True, True, False),
    ], ids=["lts", "unknown_version", "igc_before_2_38", "igc_2_38", "reported_false", "aot", "aot_reported_true"])
def test_256b_prefetch_probed_only_where_igc_checks_the_shape(monkeypatch, driver_version, native, reported, probed):
    # Before 2.38, IGC builds a 256B prefetch even for parts without it. With the AOT knobs on, the target's value is
    # kept.
    calls = _stub_probes(monkeypatch)
    extra = {} if reported is None else {"has_256b_prefetch": reported}
    values = _probe_target({"driver_version": driver_version, **extra}, native)
    assert ("accepts_256b_prefetch" in calls) is probed
    assert values.get("has_256b_prefetch") is (probed if reported is None else None)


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
        assert len(calls) == len(TARGET_PROBES), (native, device_arch, device_id, driver_version)


def test_builds_memo_skips_disk_reads_on_repeat(monkeypatch):
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: b"fake_spv")
    monkeypatch.setattr(spirv_probes, "_run_probe_worker", lambda dev, spv, flags: (True, True))
    assert spirv_probes.accepts_bf8_dpas(False, "no_such_chip", 7, ROLLING) is True
    # A repeat call must hit the in-process memo without calling `_disk_cached`.
    monkeypatch.setattr(spirv_probes, "_disk_cached", _no_call)
    assert spirv_probes.accepts_bf8_dpas(False, "no_such_chip", 7, ROLLING) is True


def test_ir_probe_cache_follows_the_translated_module(monkeypatch):
    probed = []
    monkeypatch.setattr(spirv_probes, "_run_probe_worker", lambda dev, spv, flags: probed.append(spv) or (True, True))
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


def test_disk_cache_key_covers_driver_device_module_and_flags():
    # A driver update, another device, another module or other build flags must probe again.
    keys = [(ROLLING, 1, b"spv"), ("1.6.35096+10", 1, b"spv"), (ROLLING, 2, b"spv"), (ROLLING, 1, b"other"),
            (ROLLING, 1, b"spv", "-flag")]
    assert len({spirv_probes._disk_cache_path(*key) for key in keys}) == len(keys)
    # No flags keep the key a probe without flags had before flags were part of it.
    assert spirv_probes._disk_cache_path(ROLLING, 1, b"spv", "") == spirv_probes._disk_cache_path(ROLLING, 1, b"spv")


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


@pytest.mark.parametrize("driver_version, n_probes", [(ROLLING, 9), (SHAPE_CHECKED, 10)])
def test_batched_worker_runs_every_probe_in_one_subprocess_and_warms_disk(monkeypatch, tmp_path, driver_version,
                                                                          n_probes):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: f"SPV:{hash(ir)}".encode())
    spawns = []

    def fake_run(cmd, input, **kwargs):
        spawns.append(len(_unpack_batch(input)))
        _check_build_flags(input)
        return _answer_all_true(cmd, input)

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    for _ in range(2):  # A cold process, then a warm one: in-process caches cleared, disk cache kept.
        backend = compiler.XPUBackend(_make_target(driver_version, device_id=77))
        assert _option_flags(backend.parse_options({})) == (True, True, True, True)
        assert all(backend.properties[key] is True for key in TARGET_PROBES)
        assert backend.properties["has_256b_prefetch"] is (n_probes == 10)
        _clear_all_probe_caches()
        monkeypatch.setattr(spirv_probes, "_probe_library_path", _no_call)
    assert spawns == [n_probes]  # the target probes and the four option probes, in one helper
    assert len(list((tmp_path / "cache" / "spirv_probes").iterdir())) == n_probes


# A crash on probe 2 runs it once more in a fresh helper: "once" then gets a verdict, "twice" ends that helper too,
# which is a definitive "unsupported" (IGC exits with code 10 on a disabled extension). "slow" times out while still
# reporting, so a fresh helper retries probe 2; in "hang" the fresh helper gets nowhere on probe 2 either, so it is
# skipped and not cached.
@pytest.mark.parametrize("crash, expected_spawns, third_probe, n_cached", [("abort_once", [9, 7], True, 9),
                                                                           ("exit_once", [9, 7], True, 9),
                                                                           ("abort_twice", [9, 7, 6], False, 9),
                                                                           ("exit_twice", [9, 7, 6], False, 9),
                                                                           ("slow", [9, 7], True, 9),
                                                                           ("hang", [9, 7, 6], False, 8)])
def test_batched_worker_crash_resumes_at_next_probe(monkeypatch, tmp_path, crash, expected_spawns, third_probe,
                                                    n_cached):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes, "_llvm_ir_to_spirv", lambda ir: f"SPV:{hash(ir)}".encode())
    spawns = []
    kind, _, times = crash.partition("_")
    returncode = {"abort": -signal.SIGABRT, "exit": 10}.get(kind)

    def fake_run(cmd, input, **kwargs):
        spawns.append(len(_unpack_batch(input)))
        _check_build_flags(input)  # in a resumed helper too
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
    assert _option_flags(backend.parse_options({})) == (True, True, True, True)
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
    assert spirv_probes._run_probe_worker_batch(5, (b"spv", ), ("", )) == [(True, True)]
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
    assert spirv_probes._run_probe_worker_batch(5, (b"spv", ), ("", )) == [(None, False)]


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
    assert _option_flags(backend.parse_options({})) == (False, False, False, False)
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
    for name in TARGET_PROBES.values():
        assert getattr(spirv_probes, name)(True, "no_such_chip", 1, ROLLING) is new_probes, name
    for name in OPTION_PROBES:  # As on main, so that `make_zebin` reports a missing or broken `ocloc`.
        assert getattr(spirv_probes, name)(True, "no_such_chip", 1, ROLLING) is True, name
    for name in FLAG_PROBES:  # An IGC that does not know the flag fails every build that passes it.
        assert getattr(spirv_probes, name)(True, "no_such_chip", 1, ROLLING) is new_probes, name


def test_helper_and_ocloc_share_one_timeout(monkeypatch):
    timeouts = []

    def fake_run(cmd, timeout, **kwargs):
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(spirv_probes, "_PROBE_TIMEOUT_SECONDS", 7)
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    spirv_probes._run_probe_worker_batch(5, (b"spv", ), ("", ))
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


def test_worker_records_carry_each_probe_s_build_flags(monkeypatch):
    monkeypatch.setattr(spirv_probes, "_probe_library_path", lambda: "/fake/lib.so")
    inputs = []

    def fake_run(cmd, input, **kwargs):
        inputs.append(input)
        return _answer_all_true(cmd, input)

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    assert spirv_probes._run_probe_worker_batch(5, (b"a", b"b"), ("", "-x y")) == [(True, True)] * 2
    assert spirv_probes._run_probe_worker_batch(5, (b"c", ), ("", )) == [(True, True)]
    assert [_unpack_batch(i) for i in inputs] == [[(b"a", b""), (b"b", b"-x y")], [(b"c", b"")]]


def _worker_main(monkeypatch, stdin, probe_spirv_module):
    """Run the helper's `main` on `stdin`, with `probe_spirv_module` standing in for the probe library's."""
    main = runpy.run_path(spirv_probes._WORKER_SCRIPT)["main"]
    lib = SimpleNamespace(probe_spirv_module=probe_spirv_module, init_probe_devices=lambda: None)
    fake_ctypes = SimpleNamespace(PyDLL=lambda path: lib, py_object=object, c_int=int, c_char_p=bytes, c_size_t=int)
    monkeypatch.setitem(main.__globals__, "ctypes", fake_ctypes)
    monkeypatch.setattr(sys, "argv", ["worker", "/fake/lib.so", "3"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(stdin)))
    main()


def test_worker_builds_each_module_with_its_flags(monkeypatch, capsys):
    built = []

    def probe_spirv_module(device_id, spv, size, flags):
        built.append((device_id, spv, size, flags))
        return flags == b""

    record = struct.pack("<I", 3) + b"spv" + struct.pack("<I", 2) + b"-x" + struct.pack("<I", 2) + b"s2" + b"\0" * 4
    _worker_main(monkeypatch, record, probe_spirv_module)
    assert built == [(3, b"spv", 3, b"-x"), (3, b"s2", 2, b"")]
    assert capsys.readouterr().out.split() == [READY, "SPIRV_PROBE_RESULT:0:False", "SPIRV_PROBE_RESULT:1:True"]


def test_worker_exits_on_a_truncated_record(monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        _worker_main(monkeypatch, struct.pack("<I", 3) + b"spv" + struct.pack("<I", 2) + b"-", lambda *args: True)
    assert exit_info.value.code == 2


def test_worker_rejects_a_truncated_record():
    read_probes = runpy.run_path(spirv_probes._WORKER_SCRIPT)["read_probes"]
    record = struct.pack("<I", 3) + b"spv" + struct.pack("<I", 2) + b"-x"
    assert list(read_probes(record)) == [(b"spv", b"-x")]
    for truncated in (record[:-1], record[:7]):
        with pytest.raises(ValueError):
            list(read_probes(truncated))


def test_jit_probe_keeps_one_result_per_build_flags(monkeypatch):
    # One module probed with and without flags gets two verdicts, in memory and on disk.
    batches = []

    def fake_batch(device_id, probes_spv, build_flags):
        batches.append(build_flags)
        return [(flags == "", True) for flags in build_flags]

    monkeypatch.setattr(spirv_probes, "_run_probe_worker_batch", fake_batch)
    assert spirv_probes._jit_accepts(7, ROLLING, b"spv") is True
    assert spirv_probes._jit_accepts(7, ROLLING, b"spv", "-x") is False
    assert batches == [("", ), ("-x", )]
    _clear_all_probe_caches()
    monkeypatch.setattr(spirv_probes, "_run_probe_worker_batch", _no_call)
    assert spirv_probes._jit_accepts(7, ROLLING, b"spv", "-x") is False
    assert spirv_probes._jit_accepts(7, ROLLING, b"spv") is True


def test_warmed_flag_probe_is_answered_from_memory(monkeypatch):
    # Without a driver version nothing reaches the disk, so only the warmed memo can answer.
    monkeypatch.setattr(spirv_probes, "_run_probe_worker_batch",
                        lambda device_id, probes_spv, build_flags: [(True, False)] * len(probes_spv))
    spirv_probes.warm_jit_probes(7, None, ())
    monkeypatch.setattr(spirv_probes, "_run_probe_worker_batch", _no_call)
    assert spirv_probes.accepts_ra_block_local_scan(False, "no_such_chip", 7, None) is True


@pytest.mark.parametrize("ocloc_returncode, expected", [(0, True), (1, False)])
def test_ra_block_local_scan_ocloc_probe_passes_the_flag(monkeypatch, ocloc_returncode, expected):
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, ocloc_returncode, stdout="", stderr="")

    monkeypatch.setattr(spirv_probes.subprocess, "run", fake_run)
    assert spirv_probes.accepts_ra_block_local_scan(True, "no_such_chip", 1, ROLLING) is expected
    assert commands[0][-2:] == ["-options", spirv_probes.RA_BLOCK_LOCAL_SCAN_FLAG]


def test_ra_block_local_scan_jit_probe_passes_the_flag(monkeypatch):
    probed = []
    monkeypatch.setattr(spirv_probes, "_run_probe_worker", lambda dev, spv, flags: probed.append(
        (spv, flags)) or (False, True))
    assert spirv_probes.accepts_ra_block_local_scan(False, "no_such_chip", 7, ROLLING) is False
    assert probed == [(spirv_probes._EMPTY_KERNEL_PROBE_SPV, spirv_probes.RA_BLOCK_LOCAL_SCAN_FLAG)]


def test_jit_build_gets_the_probe_s_build_flags(device):
    # The driver itself: the empty kernel builds, unless IGC gets a flag it does not know.
    device_id = driver.active.get_current_target().arch["device_id"]
    spv = spirv_probes._EMPTY_KERNEL_PROBE_SPV
    assert spirv_probes._run_probe_worker(device_id, spv, "") == (True, True)
    assert spirv_probes._run_probe_worker(device_id, spv, "-Xfinalizer -raBlockLocalScanBogus") == (False, True)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("driver_version, env, option, accepted, expected", [
    (ROLLING, None, None, True, True),
    (ROLLING, None, None, False, False),
    (ROLLING, "0", None, True, False),
    (ROLLING, "0", True, True, True),
    (ROLLING, "1", False, True, False),
    (ROLLING, None, True, False, False),
    (LTS, None, None, True, False),
    (LTS, None, True, True, False),
])
def test_ra_block_local_scan_option(monkeypatch, native, driver_version, env, option, accepted, expected):
    # On by default (TRITON_INTEL_RA_BLOCK_LOCAL_SCAN); the option wins over the env var, and both need IGC to take
    # the flag. LTS is never probed.
    calls = _stub_probes(monkeypatch)
    monkeypatch.setattr(compiler, "accepts_ra_block_local_scan", lambda native, *args: calls.append(
        ("ra", native)) or accepted)
    if env is None:
        monkeypatch.delenv("TRITON_INTEL_RA_BLOCK_LOCAL_SCAN", raising=False)
    else:
        monkeypatch.setenv("TRITON_INTEL_RA_BLOCK_LOCAL_SCAN", env)
    backend = compiler.XPUBackend(_make_target(driver_version, device_id=91))
    opts = backend.parse_options({"generate_native_code": native}
                                 | ({} if option is None else {"ra_block_local_scan": option}))
    assert opts.ra_block_local_scan is expected
    # Probed only when asked for, with the compiler that builds the kernel, and not on LTS.
    requested = option if option is not None else env != "0"
    ra_probes = [call for call in calls if call[0] == "ra"]
    assert ra_probes == ([("ra", native)] if requested and driver_version != LTS else [])

    fake_intel = MagicMock(translate_to_spirv=lambda *args: (b"spv", "kernel"))
    monkeypatch.setattr(compiler, "intel", fake_intel)
    metadata = {}
    backend.make_spv("llvm ir", metadata, opts)
    assert (spirv_probes.RA_BLOCK_LOCAL_SCAN_FLAG in metadata["build_flags"]) is expected


@pytest.mark.parametrize("native", [False, True])
def test_spirv_stub_leaves_ra_block_local_scan_off(monkeypatch, tmp_path, native):
    # A SPIR-V stub is built by the driver of the machine that runs it, whose IGC may not know the flag that the one
    # here takes. A native stub is built here.
    from triton.backends.intel.tools import compile as aot

    class Compiled(Exception):
        pass

    def fake_compile(src, target, options):
        raise Compiled(options["ra_block_local_scan"])

    _stub_probes(monkeypatch)
    monkeypatch.setattr(aot.triton, "compile", fake_compile)
    monkeypatch.setattr(aot, "parse_target", lambda target: _make_target(ROLLING, device_id=91))
    monkeypatch.setattr(sys, "path", list(sys.path))
    kernel = tmp_path / "kernel.py"
    kernel.write_text("import triton\n\n\n@triton.jit\ndef kernel(x):\n    pass\n")
    args = aot.CompileArgs(path=str(kernel), kernel_name="kernel", signature="*fp32", grid="1,1,1", target="xpu",
                           grf_mode="256", generate_native_code=native)
    with pytest.raises(Compiled) as compiled:
        aot.compile_kernel(args)
    assert compiled.value.args == (native, )
