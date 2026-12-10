#!/bin/bash
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
source "$root/scripts/capture-hw-details.sh"
cd "$root/vllm"
runtime_patch="$root/benchmarks/triton_kernels_benchmark/vllm/unified_attention/unified_attention.patch"
base_patch="$root/scripts/vllm/ua_profiles_benchmark/upstream-attention.patch"
reports="${REPORTS:?REPORTS must be set}"
mkdir -p "$reports/empty-configs"
export PYTHONPATH="$root/vllm:$root/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export TD_PATCHED=1 VLLM_TRITON_USE_TD=1 VERIFY=1
export BENCHMARKING_METHOD=UPSTREAM_PYTORCH_PROFILER
patched=0
synced=0
cleanup() {
    if [[ "$patched" == 1 ]]; then git apply -R "$runtime_patch"; fi
    if [[ "$synced" == 1 ]]; then git apply -R "$base_patch"; fi
}
trap cleanup EXIT
git apply --check "$base_patch"
git apply "$base_patch"
synced=1
cp "$root/scripts/vllm/ua_profiles_benchmark/provenance.json" "$reports/provenance.json"
cp -a "$root/benchmarks/triton_kernels_benchmark/vllm/unified_attention/configs" "$reports/configs"
cp "$root/scripts/vllm/ua_profiles_benchmark/README.md" "$reports/comparison-method.md"
python - <<'PACKAGES' > "$reports/packages.txt"
from importlib.metadata import distributions
print("\n".join(sorted(f"{p.metadata['Name']}=={p.version}" for p in distributions())))
PACKAGES
git -C "$root" rev-parse HEAD > "$reports/checkout.txt"
orders=("upstream heuristic tuned" "heuristic tuned upstream" "tuned upstream heuristic")
for round in 1 2 3; do
    for variant in ${orders[$((round - 1))]}; do
        if [[ "$variant" == upstream && "$patched" == 1 ]]; then
            git apply -R "$runtime_patch"
            patched=0
        elif [[ "$variant" != upstream && "$patched" == 0 ]]; then
            git apply --check "$runtime_patch"
            git apply "$runtime_patch"
            patched=1
        fi
        export VLLM_TUNED_CONFIG_FOLDER="$reports/empty-configs"
        if [[ "$variant" == tuned ]]; then
            export VLLM_TUNED_CONFIG_FOLDER="$root/benchmarks/triton_kernels_benchmark/vllm/unified_attention/configs"
        fi
        for dtype in bf16 fp8; do
            key=vllm-unified-attention
            if [[ "$dtype" == fp8 ]]; then key+="-fp8"; fi
            destination="$reports/round-$round/$variant/$dtype"
            mkdir -p "$destination"
            echo "Benchmarking round=$round variant=$variant dtype=$dtype"
            python "$root/scripts/vllm/ua_profiles_benchmark/run_one.py" "$variant" "$destination/config-coverage.json" \
                run "$key" --provider triton-td --reports "$destination" \
                --tag "${TAG:-ua-pr1}-$variant-r$round"
        done
    done
done
