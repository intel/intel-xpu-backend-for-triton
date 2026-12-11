# Keeping up with core

## What ties the extension to core

| tie | where | what breaks when core changes |
| --- | --- | --- |
| C++ ABI | `_C_intel` links libtriton's C++ symbols | any core rebuild: the import-time check (libtriton's build identity) disables the backend with the reason instead of crashing |
| C++ API | core's public headers in the wheel, plus the private headers taken from the pinned commit at configure time | a changed core API is a compile error, as it is for the in-tree build at the same commit |
| the pin | the repository's last upstream merge (`scripts/sources.py pin`) | nothing to edit: an upstream merge moves it |
| what the extension takes from the repository | derived by `scripts/sources.py` (lit tests, profiler sources, test helpers, core headers) | nothing to edit: a new lit test, test helper or profiler file is picked up |
| the fork's changes to upstream files | `core-delta.json` (`scripts/core_delta.py --check`) | a new or changed one fails the check until it is classified (e.g. a new default in a core module, which the extension would otherwise silently not have) |
| core passes and dialects the lit drivers register | `tools/triton-intel-opt/RegisterIntelDialects.h` (the Intel ones come from the backend's `registerIntelDialectsAndPasses`; Proton's dialect from libtriton) | a core pass or dialect an Intel lit test starts to use is missing from `triton-intel-opt` |
| core's compile flags | `CMakeLists.txt` follows core's `CMakeLists.txt` | a flag core adds (e.g. `-Wno-error=deprecated-declarations` with an LLVM bump) must be added here |
| Python internals the bridges touch | `python/triton_intel/_bridges` | each bridge has a guard; E17 switches itself off when core's `dot` differs from the copied one |

## An upstream merge

The repository merges upstream regularly; the extension follows each merge without an edit in this directory in
the common case:

1. The merge moves the pin (`scripts/sources.py pin`); CI builds the core wheel of the new commit
   (`scripts/build-core-wheel.sh`) and the extension against it. LLVM follows `cmake/llvm-info.json`.
2. `scripts/sources.py check` and `scripts/core_delta.py --check`: a fork change the merge altered asks for a
   re-review (re-classify it, then `--rehash` it).
3. Check the bridges (`triton_intel.bridges()`, printed by `testing/smoke.py`): every bridge reports `bridge` or
   `core`; one that reports `off` needs its copy updated, one that reports `core` has retired and is deleted.
4. Run the suites (`testing/run_tests.py`).

Because the extension is always built for the repository's own upstream base, the backend's C++ needs no
forward ports: the merge adapts it for both builds at once.

## What a merge of `main` cannot bring

A change on `main` to the repository's own files reaches the extension with the next build. A change to an
upstream file does not: the extension runs on upstream's core. Such a change is either a backend need that belongs
in the backend's own files (knobs, environment variables, pass registration have their places there), a generic
feature of core's (upstream it, or accept that the extension does not have it), or a bridge. `core_delta.py
--check` in CI on every change to `main` makes the choice explicit.
