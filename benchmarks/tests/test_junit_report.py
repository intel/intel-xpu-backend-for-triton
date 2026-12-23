from __future__ import annotations

import gc
import os
import weakref
import xml.etree.ElementTree as ET
from typing import List

import pandas as pd
import pytest

from triton_kernels_benchmark.benchmark_utils import BenchmarkConfigs

FAILURE_MESSAGE = 'kernel <failed> & "aborted"'


class FakeConfig:
    """Stands in for BenchmarkConfigRunResult: `BenchmarkConfigs.run` only needs this surface."""

    describe_metadata_only = False
    long_report_group = None
    run_time = 0.5

    def __init__(self, key: str, fail: bool = False, message: str = FAILURE_MESSAGE, broken: str = ""):
        self.key = key
        self.fail = fail
        self.message = message
        self.broken = broken
        self.run_summary_df_list = [pd.DataFrame({"value": [1.0]})]
        self.run_summary_detailed_df_list = self.run_summary_df_list
        self.reports_built = False

    def __str__(self) -> str:
        if self.broken == "str":
            raise ImportError(f"optional dependency of {self.key} is missing")
        return f"Config: {self.key}"

    def run(self, _args) -> FakeConfig:
        if self.fail:
            raise RuntimeError(f"{self.message} in {self.key}")
        return self

    def build_report(self, *_args, **_kwargs) -> None:
        if self.broken == "build_report":
            raise KeyError(f"no hardware details for {self.key}")
        self.reports_built = True


def _run(configs: List[FakeConfig], reports_dir) -> None:
    BenchmarkConfigs(configs=configs, reports=str(reports_dir), junit_report=True).run()


def _read_junit(reports_dir):
    suite = ET.parse(os.path.join(reports_dir, "triton-benchmarks.xml")).getroot().find("testsuite")
    return suite, {case.get("name"): case for case in suite.findall("testcase")}


def test_junit_report_all_passing(tmp_path):
    _run([FakeConfig("softmax"), FakeConfig("gemm")], tmp_path)

    suite, cases = _read_junit(tmp_path)
    assert (suite.get("tests"), suite.get("failures")) == ("2", "0")
    assert all(case.find("failure") is None for case in cases.values())


def test_junit_report_records_one_failing_config(tmp_path):
    passing, failing = FakeConfig("softmax"), FakeConfig("gemm", fail=True)

    with pytest.raises(RuntimeError, match="Benchmark configs failed: gemm$"):
        _run([failing, passing], tmp_path)

    suite, cases = _read_junit(tmp_path)
    assert (suite.get("tests"), suite.get("failures")) == ("2", "1")
    assert cases["softmax"].find("failure") is None
    assert cases["gemm"].find("failure").get("message") == f"RuntimeError: {FAILURE_MESSAGE} in gemm"
    assert passing.reports_built
    assert not failing.reports_built


def test_junit_report_records_all_failing_configs(tmp_path):
    with pytest.raises(RuntimeError, match="Benchmark configs failed: softmax, gemm$"):
        _run([FakeConfig("softmax", fail=True), FakeConfig("gemm", fail=True)], tmp_path)

    suite, cases = _read_junit(tmp_path)
    assert (suite.get("tests"), suite.get("failures")) == ("2", "2")
    assert all(case.find("failure") is not None for case in cases.values())


def test_junit_report_stays_well_formed_with_control_characters(tmp_path):
    with pytest.raises(RuntimeError):
        _run([FakeConfig("gemm", fail=True, message="\x1b[31mred\x00 text")], tmp_path)

    _, cases = _read_junit(tmp_path)
    assert cases["gemm"].find("failure").get("message") == "RuntimeError: ?[31mred? text in gemm"


def test_failing_config_raises_without_junit_report():
    with pytest.raises(RuntimeError, match="Benchmark configs failed: gemm$"):
        BenchmarkConfigs(configs=[FakeConfig("gemm", fail=True), FakeConfig("softmax")], junit_report=False).run()


def test_junit_report_escapes_config_keys(tmp_path):
    with pytest.raises(RuntimeError):
        _run([FakeConfig("matmul&bias"), FakeConfig('gemm<"x">', fail=True)], tmp_path)

    _, cases = _read_junit(tmp_path)
    assert set(cases) == {"matmul&bias", 'gemm<"x">'}


def test_junit_report_records_a_report_building_error(tmp_path):
    configs = [FakeConfig("report", broken="build_report"), FakeConfig("ok")]

    with pytest.raises(RuntimeError, match="Benchmark configs failed: report$"):
        _run(configs, tmp_path)

    suite, cases = _read_junit(tmp_path)
    assert (suite.get("tests"), suite.get("failures")) == ("2", "1")
    assert cases["report"].find("failure").get("message") == "KeyError: 'no hardware details for report'"
    assert cases["ok"].find("failure") is None


def test_unresolvable_config_still_aborts_the_run(tmp_path):
    with pytest.raises(ImportError, match="describe"):
        _run([FakeConfig("describe", broken="str"), FakeConfig("ok")], tmp_path)

    assert not (tmp_path / "triton-benchmarks.xml").exists()


def test_junit_report_creates_missing_reports_dir(tmp_path):
    reports_dir = tmp_path / "not" / "created" / "yet"

    with pytest.raises(RuntimeError, match="Benchmark configs failed: gemm$"):
        _run([FakeConfig("gemm", fail=True)], reports_dir)

    assert _read_junit(reports_dir)[0].get("failures") == "1"


def test_failed_config_does_not_keep_its_locals_alive(tmp_path):
    held = []

    class Holder:
        pass

    class FailingConfig(FakeConfig):

        def run(self, _args):
            local_tensor = Holder()
            held.append(weakref.ref(local_tensor))
            raise RuntimeError("out of memory")

    class NextConfig(FakeConfig):
        local_was_alive = None

        def run(self, _args):
            NextConfig.local_was_alive = held[0]() is not None
            return self

    with pytest.raises(RuntimeError):
        _run([FailingConfig("first"), NextConfig("second")], tmp_path)

    assert NextConfig.local_was_alive is False


def test_every_failure_is_printed_with_its_traceback(tmp_path, capsys):
    configs = [FakeConfig("first", fail=True, message="boom one"), FakeConfig("second", fail=True, message="boom two")]

    with pytest.raises(RuntimeError):
        BenchmarkConfigs(configs=configs, reports=str(tmp_path), junit_report=True, json_output=True).run()

    err = capsys.readouterr().err
    assert "boom one in first" in err
    assert "boom two in second" in err
    assert "Traceback" in err


def test_junit_message_includes_the_exception_chain(tmp_path):

    class NestedFailureConfig(FakeConfig):

        def run(self, _args):
            try:
                raise ValueError("unsupported operation in the inner kernel")
            except ValueError as inner:
                raise RuntimeError("compilation failed at the call site") from inner

    with pytest.raises(RuntimeError):
        _run([NestedFailureConfig("gemm")], tmp_path)

    message = _read_junit(tmp_path)[1]["gemm"].find("failure").get("message")
    assert message.startswith("RuntimeError: compilation failed at the call site")
    assert "ValueError: unsupported operation in the inner kernel" in message


@pytest.mark.parametrize("link", ["cause_and_context", "context_only", "cause_only"])
def test_chained_exception_frames_are_released_without_garbage_collection(tmp_path, link):

    class Holder:
        pass

    held = []

    def inner_kernel():
        local_tensor = Holder()
        held.append(weakref.ref(local_tensor))
        try:
            raise ValueError("inner")
        except ValueError as error:
            # keeps a reference cycle: frame -> error -> traceback -> frame
            local_error = error
            raise ValueError("inner again") from local_error

    class ChainedFailureConfig(FakeConfig):

        def run(self, _args):
            saved = None
            try:
                inner_kernel()
            except ValueError as inner:
                saved = inner
                if link == "cause_and_context":
                    raise RuntimeError("outer") from inner
                if link == "context_only":
                    raise RuntimeError("outer")  # pylint: disable=raise-missing-from
            # reached only for "cause_only": the error is chained without being handled
            raise RuntimeError("outer") from saved

    class NextConfig(FakeConfig):
        local_was_alive = None

        def run(self, _args):
            NextConfig.local_was_alive = held[0]() is not None
            return self

    gc.disable()
    try:
        with pytest.raises(RuntimeError):
            _run([ChainedFailureConfig("first"), NextConfig("second")], tmp_path)
    finally:
        gc.enable()

    assert NextConfig.local_was_alive is False


def test_junit_message_follows_the_implicit_context_unless_suppressed(tmp_path):

    class ImplicitContextConfig(FakeConfig):

        def run(self, _args):
            try:
                raise ValueError("first error")
            except ValueError:
                raise RuntimeError("raised while handling")  # pylint: disable=raise-missing-from

    class SuppressedContextConfig(FakeConfig):

        def run(self, _args):
            try:
                raise ValueError("hidden error")
            except ValueError:
                raise RuntimeError("context suppressed") from None

    with pytest.raises(RuntimeError):
        _run([ImplicitContextConfig("implicit"), SuppressedContextConfig("suppressed")], tmp_path)

    testcases = _read_junit(tmp_path)[1]
    assert "ValueError: first error" in testcases["implicit"].find("failure").get("message")
    assert "hidden error" not in testcases["suppressed"].find("failure").get("message")
