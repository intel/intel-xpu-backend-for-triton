import contextlib
import types

import pytest

from triton_kernels_benchmark import benchmark_testing


def test_failing_kernel_does_not_leave_the_proton_session_open(monkeypatch):
    events = []
    fake_proton = types.SimpleNamespace(
        start=lambda name: events.append(("start", name)),
        finalize=lambda: events.append(("finalize", None)),
        scope=lambda _name: contextlib.nullcontext(),
    )
    monkeypatch.setattr(benchmark_testing, "proton", fake_proton)
    monkeypatch.setattr(benchmark_testing, "synchronize", lambda: None)
    calls = []

    def kernel():
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("kernel failed")

    with pytest.raises(RuntimeError, match="kernel failed"):
        benchmark_testing.do_bench_proton(kernel, n_warmup=0, n_repeat=3, device="cpu")

    assert [event[0] for event in events] == ["start", "finalize"]


def _install_fake_proton(monkeypatch, finalize_error=None):
    events = []

    def finalize():
        events.append(("finalize", None))
        if finalize_error is not None:
            raise finalize_error

    fake_proton = types.SimpleNamespace(
        start=lambda name: events.append(("start", name)),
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


def test_kernel_error_is_not_replaced_by_a_failing_finalize(monkeypatch):
    _install_fake_proton(monkeypatch, finalize_error=OSError("flush failed"))

    with pytest.raises(RuntimeError, match="kernel failed"):
        benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")


def test_each_call_uses_its_own_proton_session_name(monkeypatch):
    events = _install_fake_proton(monkeypatch, finalize_error=OSError("flush failed"))

    for _ in range(2):
        with pytest.raises(RuntimeError, match="kernel failed"):
            benchmark_testing.do_bench_proton(_failing_kernel(), n_warmup=0, n_repeat=3, device="cpu")

    names = [name for kind, name in events if kind == "start"]
    assert len(set(names)) == 2
