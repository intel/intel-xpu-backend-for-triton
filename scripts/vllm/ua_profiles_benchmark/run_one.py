# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the CI microbenchmark with profile tracing during correctness checks only."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import sys

import triton_kernels_benchmark as suite
from triton_kernels_benchmark.benchmark_utils import main
from vllm.v1.attention.ops import triton_attention_helpers as helpers
from vllm.v1.attention.ops import triton_unified_attention as attention

variant, coverage_path = sys.argv[1:3]
sys.argv = ["triton-benchmarks", *sys.argv[3:]]
expected = json.loads((Path(__file__).parent / "provenance.json").read_text())
source_hash = hashlib.sha256(Path(attention.__file__).read_bytes()).hexdigest()
assert source_hash == expected["source_hashes"]["upstream" if variant == "upstream" else "pr1"]
assert hashlib.sha256(Path(helpers.__file__).read_bytes()).hexdigest() == expected["shared_helper_sha256"]
assert os.environ["TD_PATCHED"] == "1"
assert os.environ["VERIFY"] == "1"
observed = []

if variant != "upstream":
    from vllm.v1.attention.ops import triton_unified_attention_config as runtime

    assert hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest() == expected["config_helper_sha256"]
    original_check = suite.assert_close
    original_resolve = runtime.resolve_config

    def checked(*args, **kwargs):

        def trace(key, device, *, eligible=True):
            config = original_resolve(key, device, eligible=eligible)
            observed.append({
                "static": asdict(key[0]),
                "dynamic": asdict(key[1]),
                "eligible": eligible,
                "config": asdict(config) if config else None,
            })
            return config

        runtime.resolve_config = trace
        try:
            return original_check(*args, **kwargs)
        finally:
            runtime.resolve_config = original_resolve

    suite.assert_close = checked

try:
    main()
    if variant == "tuned":
        assert any(row["config"] is not None for row in observed), "No saved configs selected"
    elif variant == "heuristic":
        assert observed and all(row["config"] is None for row in observed)
finally:
    destination = Path(coverage_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "variant": variant,
                "attention_sha256": source_hash,
                "tracing_during_timing": False,
                "lookups": observed,
                "selected": sum(row["config"] is not None for row in observed),
                "fallback": sum(row["config"] is None for row in observed),
            }, indent=2) + "\n")
