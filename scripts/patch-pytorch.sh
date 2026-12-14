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

# Apply a remote patch from URL or local patch from SCRIPTS_DIR
apply_patch() {
    echo "Applying patch $1"
    cd "$REPO_ROOT"
    if [[ -f $SCRIPTS_DIR/$1 ]]; then
        git apply "$SCRIPTS_DIR/$1"
    else
        fetch_patch "$1"
        git apply "$SCRIPTS_DIR/$(basename "$1")"
    fi
}

echo "Applying PyTorch patches in $REPO_ROOT"

# put your patch applies here

# Windows: restore the torch\lib DLL preload removed by pytorch/pytorch#202206, so that
# `import torch` finds the oneAPI DLLs on PATH. Drop once upstream fixes it.
# https://github.com/intel/intel-xpu-backend-for-triton/issues/9177
apply_patch patch/202206.patch

# Triton's CompiledKernel gained an RLock (`_init_lock`) and a launcher in `_run`/`_launcher`
# (triton-lang/triton#13087). TritonCompileResult.__getstate__ copies kernel.__dict__, so
# pickling a precompiled template choice fails with "cannot pickle '_thread.RLock' object".
# Drop once PyTorch handles these fields upstream.
apply_patch patch/compiled-kernel-init-lock.patch
