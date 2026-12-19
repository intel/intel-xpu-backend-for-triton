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
