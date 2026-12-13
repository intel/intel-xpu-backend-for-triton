#!/usr/bin/env bash

# This script applies required patches on top of PyTorch cloned repository.
# Needs to be executed in the PyTorch cloned repository.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! $REPO_ROOT ]]; then
    echo "Failed to identify root of the repository."
    exit 1
fi

# Fetches a file to SCRIPTS_DIR with retries to avoid GitHub secondary rate limit.
# https://github.com/intel/intel-xpu-backend-for-triton/issues/4074.
fetch_patch() {(
    cd "$SCRIPTS_DIR"
    curl --retry 10 -sSLO "$1"
)}

# Apply a remote patch from URL or local patch from SCRIPTS_DIR.
# Skip a patch the PyTorch tree already contains (merged upstream, newer than the pin).
apply_patch() {
    echo "Applying patch $1"
    cd "$REPO_ROOT"
    local patch="$SCRIPTS_DIR/$1"
    if [[ ! -f $patch ]]; then
        fetch_patch "$1"
        patch="$SCRIPTS_DIR/$(basename "$1")"
    fi
    if git apply --reverse --check "$patch" 2>/dev/null; then
        echo "Patch $1 is already applied, skipping"
        return
    fi
    git apply "$patch"
}

echo "Applying PyTorch patches in $REPO_ROOT"

# put your patch applies here

# Windows: restore the torch\lib DLL preload removed by pytorch/pytorch#202206, so that
# `import torch` finds the oneAPI DLLs on PATH. Drop once upstream fixes it.
# https://github.com/intel/intel-xpu-backend-for-triton/issues/9177
apply_patch patch/202206.patch

# The dill-based by-value pickling fallback hits a thread-local, so upstream skips this subprocess test on cpu/cuda but not xpu.
# Drop once xpu is added to the skip in test_compile_subprocess.py.
apply_patch patch/skip-regional-fallback-xpu.patch
