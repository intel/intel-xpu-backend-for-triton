# triton-intel

This directory builds the repository's Intel XPU backend as **`triton-intel`**, an out-of-tree extension of an
**unmodified** Triton core. After `pip install triton triton-intel`, Triton finds the backend through the
`triton.backends` entry point. The in-tree build (`pip install .` at the root) is unchanged.

Both builds compile the same backend sources in place. Nothing outside `extension/` is edited or copied, so merging
`main` never conflicts and every backend change reaches the next extension build.

## Linux host (development)

Needs an activated Python 3.11+ environment, `clang` and `lld`. The `extension` test suite also needs `spirv-dis`.

```bash
extension/scripts/linux/build-core-wheel.sh --install       # upstream core, as upstream builds it
extension/scripts/linux/build-extension-wheel.sh --install  # triton-intel against that core
source scripts/pytest-utils.sh && ensure_spirv_dis          # spirv-dis on PATH, as CI does
python extension/testing/run_tests.py --suites core,gluon,extension --skip-list default
```

- Clang is required. GCC spells MLIR's implicit TypeIDs differently from the clang-built `libtriton`, which breaks
  the backend's passes at run time. The clang version does not have to match core's.
- `--out <dir>` keeps a wheel. `BUILD_DIR=<dir>` keeps the extension's build tree for incremental builds.
- `ensure_spirv_dis` uses the first `spirv-dis` with `SPV_INTEL_predicated_io` support (or `TRITON_SPIRV_DIS_PATH`)
  and otherwise builds one into `~/.local/bin`. Without it `test_asm_spvdis_and_pickle` fails with
  `Cannot find spirv-dis`.
- `extension/scripts/linux/build-tools.sh <build dir>` builds the lit-test drivers (`triton-intel-opt`,
  `triton-intel-llvm-opt`, `triton-intel-translate`, not in the wheel). They link the active Python's shared
  libpython, or the one passed as a second argument. The CMake options behind it are `TRITON_INTEL_BUILD_TOOLS=ON`
  and `TRITON_INTEL_TOOLS_LIBPYTHON=<path>`.

## Portable wheels (CI and releases)

Inside `quay.io/pypa/manylinux_2_28_x86_64` with the repository mounted:

```bash
extension/scripts/linux/build-core-wheel.sh      wheels/core
extension/scripts/linux/build-extension-wheel.sh wheels/core/triton-*.whl wheels/ext
pip install wheels/core/triton-*.whl wheels/ext/triton_intel-*.whl
```

- An optional last argument picks the image's Python (default `cp311`). From `cp312` on, both wheels are `abi3`.
- The scripts install clang and lld with `dnf` when missing and repair the wheels with `auditwheel`. The extension
  wheel never bundles core's libraries.
- `build-tools.sh <build dir> <libpython.so>` builds the lit-test drivers in the extension's build venv. Run
  `lit <build dir>/lit` where that libpython is installed.

## Windows

Upstream ships no Windows wheel. The core is `triton-windows`, built for extensions with Proton off
(`TRITON_INTEL_BUILD_PROTON=OFF`) via `extension/scripts/windows/build-core-wheel.ps1` and
`build-extension-wheel.ps1`. See [`docs/windows.md`](docs/windows.md).

## Testing

`extension/testing/run_tests.py` runs the repository's test suites the way CI does, against the `triton` and
`triton-intel` of the Python that runs it. It puts that Python first on `PATH` for the suites.

- It stops early if that core has an in-tree backend (`IN_TREE_BACKEND`) or the native module is disabled
  (`NATIVE_ERROR`). Passing `--venv` after `--` works only when that Python is the repository's `.venv`.
- It skips the installs of `scripts/test-triton.sh`. Install `scripts/requirements-test.txt` first, and PyTorch
  (`scripts/install-pytorch.sh`) for the suites that need it.
- `extension` runs `extension/tests/`: compat aliases, the status of all 3 bridges, `.spv` and `.zebin` overrides,
  `asm["spvdis"]` and pickling, the `TRITON_STORE_BINARY_ONLY` error, import order, isolation on a native failure or
  an in-tree core, and the runner's guards. Tests that launch kernels skip without an XPU device.
- `lit` runs the backend's lit tests with the drivers from `build-tools.sh` / `build-tools.ps1`
  (`--lit-dir <build dir>/lit`, relative paths are fine).
- Any other suite (`core`, `gluon`, `interpreter`, `tutorial`, `triton-kernels`, `proton`, `instrumentation`,
  `inductor`, ...) runs `scripts/test-triton.sh --<suite>`. `testing/pytest_plugin` and `testing/sitecustomize.py`
  supply the fork's `triton._internal_testing` helpers (derived by `scripts/sources.py test-helpers`).
- `--reports <dir>` collects the logs and reports (default `test-reports`).

CI gates, in order:

1. `python extension/scripts/sources.py check`
2. `python extension/scripts/core_delta.py --check`
3. The [portable wheels](#portable-wheels-ci-and-releases) build and install.
4. `python extension/testing/run_tests.py --suites core,gluon,tutorial,triton-kernels,proton,extension`

## How it works

| part | in-tree build (root `setup.py`) | extension build (`extension/`) |
| --- | --- | --- |
| backend C++ (`third_party/intel`) | compiled into `libtriton` | compiled in place into `triton_intel/_C_intel` |
| backend Python (`third_party/intel/backend`) | installed as `triton.backends.intel` | installed as `triton_intel.backend` |
| `language/intel`, Gluon `intel` | installed inside `triton` | installed in `triton_intel`, aliased under the fork's module names (`_compat`) |
| XPU profiler (`third_party/proton/.../Xpu*`) | compiled into core's `libproton` | compiled into `libproton_xpu`, registered with core's `libproton` at load time |
| knobs, `IntelGPUError`, launcher build, env vars | owned by the backend | the same files |
| core | this repository's fork | upstream wheel at the repository's last upstream merge |

- **Build inputs.** The extension builds against an installed core at the repository's last upstream merge
  (`scripts/sources.py pin`), with core's LLVM (the repository's `cmake/llvm-info.json`, fetched by
  `cmake/fetch_llvm.py`) and core's build type (`TritonRelBuildWithAsserts` on Linux, `Release` on Windows).
- **Python ABI.** The extension follows the installed core. Against an `abi3` core (`TRITON_STABLE_ABI=ON`, like
  upstream's cp312 wheel), `nanobind` and `_C_intel` build with core's `Py_LIMITED_API` and the `.abi3.so` suffix,
  and `build-extension-wheel.sh` passes core's tag (`-Cwheel.py-api=cp312`) so the wheel is `cp312-abi3`. A manual
  `pip wheel` or `pip install` of `extension/` needs the same flag (or `SKBUILD_WHEEL_PY_API=cp312`). A `py-api`
  older than core's fails the configure.
- **Symbols.** `_C_intel` links `libtriton` first, so LLVM, MLIR and core symbols resolve there.
  `cmake/check_symbols.py` fails the build if a strong data symbol is defined in both, or if the extension defines a
  function that must resolve to `libtriton` (MLIR's TypeID registration).
- **Core identity check.** `libtriton`'s C++ symbols have no stable ABI. At import, `_native.py` compares
  `libtriton`'s identity with the one recorded at build time in `_core_pin.py` (the ELF build ID on Linux, the size
  and a hash of the first and last MiB elsewhere). On a mismatch or a load failure, `triton_intel` warns, sets
  `CORE_MISMATCH` or `NATIVE_ERROR` and disables the backend without breaking `import triton`.
- **Version boundary.** That check covers other builds of the supported Triton release. With another release (3.8
  instead of 3.9, say), core's backend discovery imports the backend's `compiler.py` and `driver.py` itself, and
  importing a core name that release lacks can raise `ImportError` from `import triton`. Install `triton-intel` only
  next to the core release it was built for.
- **In-tree coexistence.** If the installed `triton` already has an in-tree `intel` backend, `triton_intel` sets
  `IN_TREE_BACKEND`, serves that backend as `triton_intel.backend`, warns, and installs no compat aliases or bridges.

### Compat aliases

`_compat` provides the fork's public Python names on unmodified core (#8313): `triton.language.extra.intel`,
`triton.experimental.gluon.language.intel` (`ttgl.intel`) and `triton.backends.intel`. The backend itself sets
`triton.knobs.intel` in both builds, and FP fusion follows core's `knobs.language.*` defaults.

### Temporary bridges

`_bridges` monkeypatches core where it still lacks a generic change tracked under #8042. Each bridge detects that
change upstream and switches itself off. `triton_intel.bridges()` reports their status, and
[`docs/maintenance.md`](docs/maintenance.md) explains the values.

- `bf16_dot` (#8264, `_bridges/bf16_dot.py`) adds `tl.dot` with a bf16 accumulator on Intel. It retires when core's
  `TritonSemantic.dot` asks for `supports_bf16_dot_accumulator` and turns `off` when the SHA-256 of that function
  changes.
- `binary_artifacts` (#8263, `_bridges/binary_artifacts.py`) adds multi-binary `.zebin`/`.spv` artifacts,
  `asm["spvdis"]` through `AsmDict.__missing__`, and binary `.spv`/`.zebin` files for `TRITON_KERNEL_OVERRIDE`.
  Everything but the override `parse` fallback retires when core has `BaseBackend.binary_exts`.
- `gluon_dpas_layout` (#8384, `_bridges/gluon_dpas_layout.py`) adds Intel DPAS layouts to
  `GluonOpBuilder.get_gluon_layout_from_tensor`. It retires when core has `gluon_ir.register_layout_converter`.

### Limits

- Fork changes that exist only in core have no out-of-tree equivalent until they are upstreamed (`core-delta.json`
  lists all): `TRITON_STORE_BINARY_ONLY=1` (#8263), the autotune warm-up worker pool (#8462), the signed div/rem
  AxisInfo fix (#8610), the DPAS verifier checks in core, and the Proton instrumentation mode (#8552).
- Upstream's compile warm-up pool (`triton._compile_warmup_pool`) hands its workers core's cache-invalidating env
  vars, not the backend's as the fork's does (#9160). A worker that started before an Intel one changed compiles under
  its own cache key, so the real run misses that warm-up entry and compiles the kernel itself: a lost cache hit, not a
  wrong kernel. `intel/test_knob_cache_key.py::test_knob_env_var_is_cache_invalidating` is a strict expected failure
  on the extension for that reason (`testing/pytest_plugin`).
- The tests of two more fork-only core changes are strict expected failures too: 4-byte tensor descriptor strides
  (#9198) and debug info for tensor variables (#9093).
- The extension compiles the fork's `Signedness` analysis from `lib/Analysis/Signedness.cpp`. The AOT tools live in
  `triton_intel.backend.tools`.
- For host tensor descriptor launches, core returns its generic kernel while the launcher runs the backend's
  specialized variant (`triton.backends.intel.driver.launched_kernel` returns it).
- Building needs the surrounding repository checkout. There is no standalone `extension/` sdist.

## Directory layout

| path | what |
| --- | --- |
| `CMakeLists.txt`, `cmake/`, `pyproject.toml` | scikit-build-core build and symbol checks |
| `scripts/` | `sources.py` (derivations and checks), `core_delta.py` (delta gate), `linux/` and `windows/` build scripts |
| `core-delta.json` | classified fork changes to upstream files (checked by `core_delta.py --check`) |
| `python/triton_intel/` | entry point, `_native`, `_fingerprint`, `_hooks`, `_bridges`, `_compat` |
| `src/`, `proton/`, `tools/` | `_C_intel` module, `libproton_xpu`, lit-test drivers |
| `testing/`, `tests/` | test runner, fork-helper pytest plugin, lit config, extension tests |
| `docs/` | [`docs/windows.md`](docs/windows.md), [`docs/maintenance.md`](docs/maintenance.md) |
