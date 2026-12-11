# triton-intel: this repository's backend as a Triton extension

This directory builds the Intel XPU backend of this repository as **`triton-intel`**, an out-of-tree extension of
an **unmodified** Triton core: `pip install triton triton-intel` and Triton finds the XPU backend through the
`triton.backends` entry point. The repository's own build is unchanged: `pip install .` at the root still builds
the in-tree `triton` wheel with the backend inside.

Both builds use the same files. This directory only adds files: nothing outside it is edited, copied or replaced
for the extension, so merging `main` into a branch that carries it never conflicts, and every backend change on
`main` is in the next extension build.

| part | in-tree build (root `setup.py`) | extension build (this directory) |
| --- | --- | --- |
| backend C++ (`third_party/intel`) | compiled into `libtriton` | compiled where it is, into `triton_intel/_C_intel` |
| backend Python (`third_party/intel/backend`) | installed as `triton.backends.intel` | installed as `triton_intel.backend`, unchanged |
| `language/intel`, Gluon `intel` | installed inside core's package | installed in `triton_intel`, loaded under the fork's module names (`_compat`) |
| XPU profiler (`third_party/proton/.../Xpu*`) | compiled into core's `libproton` | compiled into `libproton_xpu`, registered with core's `libproton` at run time |
| knobs, `IntelGPUError`, launcher build, environment variables and their cache key | owned by the backend (`third_party/intel/backend`, `intel/include/Utils/GetEnv.h`) | the same files |
| core | this repository's, with the fork's changes | upstream's wheel at the repository's last upstream merge |

## How it works

* **The core.** The extension is built against, and only runs with, upstream's core at the commit this
  repository's core files are at: its last upstream merge, derived from the git history each time
  (`scripts/sources.py pin`). `_C_intel` links libtriton's C++ symbols, which have no stable ABI, so the build
  records libtriton's build identity and the backend disables itself (with the reason) on any other core.
  `scripts/build-core-wheel.sh` builds that wheel from the commit's objects in this repository, never from the
  working tree, whose core files carry the fork's changes. The core headers the wheel does not ship (private
  headers, Proton's headers) are taken from the same commit at configure time. When the core wheel is abi3
  (upstream's cp312 wheel, `TRITON_STABLE_ABI`), nanobind is built with the same `Py_LIMITED_API`, read from the
  wheel's tag; with another ABI, core's `ir.context` would not convert to the backend's `MLIRContext`.
* **The C++ backend** compiles in place: `CMakeLists.txt` points at `third_party/intel` and makes only that
  directory reachable under the include paths the sources use (`cmake/TritonIntelSourceTree.cmake`); core's
  headers come from the installed wheel, LLVM is the build `cmake/llvm-info.json` pins.
* **The Python backend** is the repository's `third_party/intel/backend`, installed as `triton_intel.backend`.
  It imports its siblings relatively and its C++ module through `native.py`; this package adds
  `backend/_C_intel.py`, which loads `triton_intel._C_intel` after the core check.
* **Bridges** (`python/triton_intel/_bridges`, [`docs/bridges.md`](docs/bridges.md)) supply the core changes the
  backend needs that upstream does not have yet. Each one is tracked under intel/intel-xpu-backend-for-triton#8042,
  detects the core change and then switches itself off.
* **The fork's public names** (`tl.extra.intel`, `ttgl.intel`, `triton.backends.intel`) are provided by
  `python/triton_intel/_compat` ([`docs/compat.md`](docs/compat.md)), with the deprecated alias
  `triton.runtime.errors.IntelGPUError`; `knobs.intel` is set by the backend itself, in both builds.
* **Only on its own core.** The bridges and the compat names are installed only when the core is the one the
  extension was built against. On another core the backend disables itself with the reason and changes nothing.
  Next to a `triton` that already contains the backend (this repository's own wheel), which registers a backend
  named `intel` as well, triton-intel serves that in-tree backend, so whichever of the two entry points core
  keeps, the in-tree backend is used (a warning says triton-intel is not used).

Nothing here lists the repository's files: what the extension takes from around it (the pin, the core headers,
the lit tests, the profiler sources, the test helpers the fork adds to `triton._internal_testing`) is derived from
the repository by `scripts/sources.py` at build or test time. `scripts/sources.py check` verifies that the
derivations hold (e.g. that `cmake/llvm-info.json` is upstream's at the pin).

**The fork's changes to upstream files** cannot reach the extension by a merge. They are classified in
`core-delta.json` (what each one means for the extension: not needed, supplied by a bridge, carried on the
extension's side, a core feature the extension does not have, a gap, ...), each keyed by the fork's own changed
lines, and `scripts/core_delta.py --check` fails when the fork changes an upstream file in a way that is not
classified yet, e.g. a new default in a core module that the extension would otherwise silently not have. Run it
in CI on every change to `main`; `--summary` prints the counts per kind.

## Build

Linux, in the image upstream's wheels are built in (`quay.io/pypa/manylinux_2_28_x86_64`), with this repository
mounted (see [`docs/building.md`](docs/building.md)):

```
extension/scripts/build-core-wheel.sh  wheels/core               # upstream at the repository's last upstream merge
extension/scripts/build-wheel-manylinux.sh wheels/core/triton-*.whl wheels/ext
pip install wheels/core/triton-*.whl wheels/ext/triton_intel-*.whl
```

A development build against a core already installed in the environment, with clang like core's wheels:
`CC=clang CXX=clang++ pip install --no-build-isolation extension/` (scikit-build-core; `-Cbuild-dir=...` keeps an
incremental build tree).

## Test

```
python extension/testing/run_tests.py --suites core,gluon,extension --skip-list default
```

runs this repository's CI suites (`scripts/test-triton.sh`) against the installed core + triton-intel, plus the
extension's own tests (`tests/`) and, with a tools build, the backend's lit tests
([`docs/testing.md`](docs/testing.md)).

## Layout

| path | what |
| --- | --- |
| `CMakeLists.txt`, `cmake/`, `pyproject.toml` | the build (scikit-build-core) |
| `scripts/sources.py` | what the extension takes from the repository, derived each time, and its check |
| `core-delta.json`, `scripts/core_delta.py` | the fork's changes to upstream files, classified, and their check |
| `python/triton_intel/` | the extension's own package files: entry point, native-library check, bridges, compat names |
| `src/` | the extension's own C++ (`_C_intel`'s module definition) |
| `proton/` | `libproton_xpu` and its registration with core's profiler |
| `tools/` | lit-test drivers (`TRITON_INTEL_BUILD_TOOLS=ON`, not in the wheel) |
| `testing/`, `tests/` | test runner, pytest plugin, smoke test, lit configuration; the extension's own tests |
| `docs/` | building, bridges, compat names, testing, keeping up with core, Windows |

## Limits

* Windows: upstream ships no Windows wheel; triton-windows must be built for extensions, and the XPU profiler is
  off there (`TRITON_INTEL_BUILD_PROTON=OFF`) until core exports `libproton` ([`docs/windows.md`](docs/windows.md)).
  Not part of this directory's CI yet.
* What the fork changes in core's own files has no out-of-tree equivalent until core changes land:
  `TRITON_STORE_BINARY_ONLY` (#8263), the autotune warm-up worker pool (`TRITON_AUTOTUNE_WARMUP_WORKERS`, #8462),
  the signed div/rem fix in core's AxisInfo (#8610), the DPAS checks in core's verifiers, Proton's instrumentation
  mode (#8552); `core-delta.json` lists them all. The fork's Signedness analysis, which the backend uses, is
  compiled into the extension from `lib/Analysis/Signedness.cpp`. The AOT tools are the backend's own
  (`python -m triton_intel.backend.tools.compile`, `... .link`).
* An sdist of this directory alone cannot be built: the build needs the repository around it.
