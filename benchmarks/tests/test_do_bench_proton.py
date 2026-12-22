import contextlib
from pathlib import Path
import types

import pytest

from triton_kernels_benchmark import benchmark_testing


def test_failing_kernel_does_not_leave_the_proton_session_open(monkeypatch):
    events = _install_fake_proton(monkeypatch)
    calls = []

    def kernel():
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("kernel failed")

    with pytest.raises(RuntimeError, match="kernel failed"):
        benchmark_testing.do_bench_proton(kernel, n_warmup=0, n_repeat=3, device="cpu")

    assert [event[0] for event in events] == ["start", "finalize"]


_PROFILE = ('[{"children": [{"frame": {"name": "__profile_kernel_of_func0"},'
            ' "children": [{"metrics": {"time (ns)": 2000000}}]}]}]')


def _install_fake_proton(monkeypatch, finalize_error=None, writes_profile=False):
    events = []
    session_names = {}

    def start(name):
        session_id = len(session_names) + 1
        session_names[session_id] = name
        events.append(("start", name))
        return session_id

    def finalize(session=None):
        events.append(("finalize", session))
        if writes_profile:
            Path(f"{session_names[session]}.hatchet").write_text(_PROFILE, encoding="utf-8")
        if finalize_error is not None:
            raise finalize_error

    fake_proton = types.SimpleNamespace(
        start=start,
        finalize=finalize,
        scope=lambda _name: contextlib.nullcontext(),
    )
    monkeypatch.setattr(benchmark_testing, "proton", fake_proton)
    monkeypatch.setattr(benchmark_testing, "synchronize", lambda: None)
    return events


def _failing_kernel():
    calls = []

    def kernel():
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("kernel failed")

    return kernel


def test_kernel_error_is_not_replaced_by_a_failing_finalize(monkeypatch, capsys):
    _install_fake_proton(monkeypatch, finalize_error=OSError("flush failed"))

    with pytest.raises(RuntimeError, match="kernel failed"):
        benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")

    assert "flush failed" in capsys.readouterr().err


def test_each_call_uses_its_own_proton_session_name(monkeypatch):
    events = _install_fake_proton(monkeypatch, finalize_error=OSError("flush failed"))

    for _ in range(2):
        with pytest.raises(RuntimeError, match="kernel failed"):
            benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")

    names = [name for kind, name in events if kind == "start"]
    assert len(set(names)) == 2


@pytest.mark.parametrize("finalize_error", [None, OSError("dump failed")])
def test_failing_kernel_leaves_no_profile_file_behind(monkeypatch, tmp_path, finalize_error):
    monkeypatch.chdir(tmp_path)
    _install_fake_proton(monkeypatch, finalize_error=finalize_error, writes_profile=True)

    with pytest.raises(RuntimeError, match="kernel failed"):
        benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")

    assert not list(tmp_path.glob("*.hatchet"))


def test_profile_cleanup_error_does_not_replace_the_kernel_error(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fake_proton(monkeypatch, writes_profile=True)

    def failing_remove(_path):
        raise PermissionError("locked")

    monkeypatch.setattr(benchmark_testing.os, "remove", failing_remove)

    with pytest.raises(RuntimeError, match="kernel failed"):
        benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")


def test_finalize_targets_only_the_session_of_this_call(monkeypatch):
    events = _install_fake_proton(monkeypatch, finalize_error=OSError("flush failed"))

    for _ in range(2):
        with pytest.raises(RuntimeError, match="kernel failed"):
            benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")

    assert [session for kind, session in events if kind == "finalize"] == [1, 2]


def test_passing_kernel_finalizes_its_own_session_and_removes_the_profile(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    events = _install_fake_proton(monkeypatch, writes_profile=True)

    result = benchmark_testing.do_bench_proton(lambda: None, n_warmup=0, n_repeat=1, device="cpu")

    assert result == pytest.approx(2.0)
    assert events[-1] == ("finalize", 1)
    assert not list(tmp_path.glob("*.hatchet"))
