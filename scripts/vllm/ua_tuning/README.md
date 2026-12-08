# Unified-attention CI tuning

This adapter supplies Intel benchmark workloads to the model-based offline
tuner. It patches a temporary copy of the tuner to inject the CI allocator
and timing function. Candidate generation, selection, and JSON export stay
in the shared tuner.

After installing the pinned vLLM and applying `unified_attention.patch`, run
from the repository root:

```bash
export PYTHONPATH="$PWD/benchmarks:$PWD/vllm${PYTHONPATH:+:$PYTHONPATH}"
python scripts/vllm/ua_tuning/shard.py --part 1 --output reports/manifests
python scripts/vllm/ua_tuning/tune_ci.py --tune --clear-cache \
  --manifest reports/manifests/bfloat16.json --save-dir reports/configs \
  --num-rounds 1 --warmup-ms 0 --rep-ms 10
```

Omit `--tune` to benchmark saved configs. Omit `--clear-cache` for the shared
tuner's graph timing. With `--clear-cache`, each attention replay is preceded
by a 256 MB cache eviction, excluded from the reported attention latency.

Both timing modes accept `--num-rounds`, `--warmup-ms`, and `--rep-ms`, with
defaults of 3, 10, and 50. `--rounds` remains an alias for `--num-rounds`.
Zero warmup skips additional warmup replays; calibration/probe runs remain.
Timing durations are targets, not limits on compilation or total search time.

The manual workflow exposes the same timing controls and runs four tuning
parts sequentially. Workloads sharing a profile file stay in the same part.
The adapter preserves CI's fixed seed, tensor layouts, FP8 scales, and 3D
scratch buffers.

Check patch compatibility without importing PyTorch or vLLM:

```bash
python scripts/vllm/ua_tuning/tune_ci.py --check-patch
```
