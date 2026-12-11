# Testing triton-intel

`testing/run_tests.py` runs, against the `triton` and `triton-intel` installed in the current environment:

| suite | what runs |
| --- | --- |
| `core`, `gluon`, `interpreter`, `tutorial`, `triton-kernels`, `proton`, `instrumentation`, `inductor`, ... | this repository's CI suites, through `scripts/test-triton.sh --<suite> --skip-pip-install --skip-pytorch-install` with the skip lists of `scripts/skiplist/<--skip-list>` |
| `extension` | `tests/`: behaviour of the out-of-tree package the repository's suites do not exercise (kernel overrides with `.spv`, the `TRITON_STORE_BINARY_ONLY` error, import isolation when the native library cannot load, the compat aliases) |
| `lit` | the backend's lit tests with the drivers of a tools build (`--lit-dir <build>/lit`): the lit files the fork adds under `test/`, and the core lit files they run on (`%S/...`) |

```
python extension/testing/run_tests.py --suites core,extension --skip-list default --reports test-reports
```

One log per suite, and the junit reports of `scripts/test-triton.sh` under `<reports>/<suite>/`.

## The fork's test helpers

The repository's test files import helpers the fork adds to core's `triton._internal_testing` (`is_xpu_<arch>`,
`get_arch`, `run_in_process`). `testing/pytest_plugin` runs those definitions, taken from the repository's copy of
that module (derived by `scripts/sources.py test-helpers`), inside the installed core's module, so the test files run
unchanged; `TRITON_INTEL_FORK_TEST_HELPERS=1` makes `testing/sitecustomize.py`
do the same in every Python process a test starts. `run_tests.py` sets this up (`PYTHONPATH=extension/testing`,
`PYTEST_PLUGINS=pytest_plugin`). Nothing of it ships in the wheel.

## Smoke test

`python extension/testing/smoke.py` (either stack) prints one JSON line: a vector add, a DPAS matmul, a bf16
accumulator, a host tensor descriptor, the backend's artifacts in `CompiledKernel.asm` and their pickling.

## In CI

What a CI job for the extension runs, next to the in-tree build (not wired into `.github/workflows` yet):

```
python extension/scripts/sources.py check                    # the derivations hold (e.g. LLVM is core's)
python extension/scripts/core_delta.py --check               # every change to an upstream file is classified
extension/scripts/build-core-wheel.sh wheels/core           # upstream at the last upstream merge (manylinux image)
extension/scripts/build-wheel-manylinux.sh wheels/core/triton-*.whl wheels/ext
pip install wheels/core/triton-*.whl wheels/ext/triton_intel-*.whl <PyTorch, test requirements>
python extension/testing/run_tests.py --suites core,gluon,tutorial,triton-kernels,proton,extension
```

`sources.py` and `core_delta.py` need the pinned upstream commit's objects: a full clone, or
`git fetch https://github.com/triton-lang/triton <commit>` after a shallow one.
