import json
import re
from pathlib import Path

import pytest

from triton_utils import benchmark_skiplist as bs

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = REPO_ROOT / ".github/workflows/triton-benchmarks.yml"
SKIP_GATE = r"!contains\(fromJson\(steps\.skiplist\.outputs\.skip_benchmarks\), '([^']+)'\)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", set()), ('["gemm"]', {"gemm"}), ("['gemm', 'x']", {"gemm", "x"}), ('["gemm", "don\'t"]', {"gemm", "don't"})]
)
def test_parse_skip_input(text, expected):
    assert bs.parse_skip_input(text) == expected


# A comma-less list must fail: Python would join "['gemm' 'softmax']" into one unknown key and run both.
@pytest.mark.parametrize("text", ["gemm", "['gemm' 'softmax']", '"gemm"', "[1]", "null", "['gemm\"]"])
def test_invalid_skip_input(text):
    with pytest.raises((json.JSONDecodeError, TypeError)):
        bs.parse_skip_input(text)


@pytest.mark.parametrize(("label", "runner_skips"), [("B580", ["gemm"]), ("b580-variant", []), ("../b580", [])])
def test_resolve(tmp_path, label, runner_skips):
    skiplist_dir = tmp_path / "lists"
    skiplist_dir.mkdir()
    (skiplist_dir / "all.txt").write_text("# header\n\nsoftmax # tracked\n", encoding="utf-8")
    (skiplist_dir / "b580.txt").write_text("gemm\n", encoding="utf-8")
    (tmp_path / "b580.txt").write_text("flash_attention\n", encoding="utf-8")
    assert bs.resolve(skiplist_dir, label, "['prefix-sums']") == [*runner_skips, "prefix-sums", "softmax"]


def test_missing_global_skiplist(tmp_path):
    with pytest.raises(FileNotFoundError):
        bs.resolve(tmp_path, "b580", "[]")


def test_shipped_keys_match_workflow_gates():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    gates = set(re.findall(SKIP_GATE, workflow))
    # A benchmark step gated only on the benchmarks input would ignore the skiplist files.
    assert len(re.findall(SKIP_GATE, workflow)) == workflow.count("fromJson(inputs.benchmarks")
    for path in (REPO_ROOT / "scripts/skiplist/benchmarks").glob("*.txt"):
        assert path.stem == path.stem.lower(), f"{path.name}: the runner label is matched in lower case"
        assert bs.read_skiplist(path) <= gates, path.name
