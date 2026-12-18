# Keeping up with core

## What ties the extension to core

| tie | where | what breaks when core changes |
| --- | --- | --- |
| C++ ABI | `_C_intel` links `libtriton`'s C++ symbols | any core rebuild: `_native.py` compares `libtriton`'s build identity and disables the backend with the reason instead of crashing |
| C++ API | core wheel `include/` + private headers from `scripts/sources.py core-private` | a changed core API is a compile error, same as in-tree at that commit |
| core target stubs | `cmake/TritonIntelCoreTargets.cmake` | if `third_party/intel` starts referencing a new core CMake target, add it to the list |
| pin & derived sources | `scripts/sources.py` (pin, core headers, lit tests, profiler sources, test helpers) | derived from git on every build/test; no manual file lists |
| fork's changes to upstream files | `core-delta.json` (`scripts/core_delta.py --check`) | new or modified fork changes fail `--check` until classified/rehashed |
| lit driver registrations | `tools/triton-intel-opt/RegisterIntelDialects.h` | a new core pass/dialect used by an Intel lit test must be registered there |
| core compile flags | `CMakeLists.txt` | new flags added in core's `CMakeLists.txt` (e.g. for an LLVM bump) must be mirrored |
| Python bridges | `python/triton_intel/_bridges/` (`bf16_dot`, `binary_artifacts`, `gluon_dpas_layout`) | each bridge checks for the upstream opening; `bf16_dot` turns `off` if core's `TritonSemantic.dot` changes |

## After an upstream merge

1. The merge moves `scripts/sources.py pin` and `cmake/llvm-info.json`. Rebuild and install the core and
   `triton-intel` with `scripts/linux/build-core-wheel.sh --install`, then
   `scripts/linux/build-extension-wheel.sh --install` (the README covers portable wheels; on Windows use
   `scripts/windows/`, see [`windows.md`](windows.md)).
2. Run `python extension/scripts/sources.py check` and `python extension/scripts/core_delta.py --check`.
   For any changed fork delta, review its effect on the extension, then update with `--classify` / `--rehash` /
   `--prune`.
3. Check all three bridges (`triton_intel.bridges()`, verified by `tests/test_compat.py`): every entry
   (`bf16_dot`, `binary_artifacts`, `gluon_dpas_layout`) must be `bridge`, `bridge (override only)`
   (`binary_artifacts` once core has `binary_exts`) or `core` (`off` means `bf16_dot`'s copy needs updating; `core`
   means the bridge has retired and can be deleted). An entry reads `pending` until core imports the module it patches.
4. Run `python extension/testing/run_tests.py --suites core,gluon,extension --skip-list default`.

## Changes to `main`

Changes to `third_party/intel/` reach the extension automatically. Changes to upstream core files do not (the
extension runs on unmodified upstream core): keep backend needs in `third_party/intel/`, upstream generic core
changes, or document/bridge them via `core-delta.json` (`core_delta.py --check` enforces this in CI).
