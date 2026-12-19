from __future__ import annotations

import os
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

    def __init__(self, key: str, fail: bool = False, message: str = FAILURE_MESSAGE):
        self.key = key
        self.fail = fail
        self.message = message
        self.run_time = 0.5
        self.run_summary_df_list = [pd.DataFrame({"value": [1.0]})]
        self.run_summary_detailed_df_list = self.run_summary_df_list
        self.reports_built = False

    def __str__(self) -> str:
        return f"Config: {self.key}"

    def run(self, _args) -> FakeConfig:
        if self.fail:
            raise RuntimeError(f"{self.message} in {self.key}")
        return self

    def build_report(self, *_args, **_kwargs) -> None:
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

    with pytest.raises(RuntimeError, match="gemm"):
        _run([failing, passing], tmp_path)

    suite, cases = _read_junit(tmp_path)
    assert (suite.get("tests"), suite.get("failures")) == ("2", "1")
    assert cases["softmax"].find("failure") is None
    assert cases["gemm"].find("failure").get("message") == f"{FAILURE_MESSAGE} in gemm"
    assert passing.reports_built
    assert not failing.reports_built


def test_junit_report_records_all_failing_configs(tmp_path):
    with pytest.raises(RuntimeError):
        _run([FakeConfig("softmax", fail=True), FakeConfig("gemm", fail=True)], tmp_path)

    suite, cases = _read_junit(tmp_path)
    assert (suite.get("tests"), suite.get("failures")) == ("2", "2")
    assert all(case.find("failure") is not None for case in cases.values())


def test_junit_report_stays_well_formed_with_control_characters(tmp_path):
    with pytest.raises(RuntimeError):
        _run([FakeConfig("gemm", fail=True, message="\x1b[31mred\x00 text")], tmp_path)

    _, cases = _read_junit(tmp_path)
    assert cases["gemm"].find("failure").get("message") == "?[31mred? text in gemm"


def test_failing_config_raises_without_junit_report():
    with pytest.raises(RuntimeError, match="gemm"):
        BenchmarkConfigs(configs=[FakeConfig("gemm", fail=True), FakeConfig("softmax")], junit_report=False).run()
