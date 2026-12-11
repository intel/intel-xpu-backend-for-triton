# Windows

Upstream ships no Windows wheel. The core is [triton-lang/triton-windows](https://github.com/triton-lang/triton-windows)
(`main-windows`), whose distribution is named `triton-windows` (the extension's dependency on Windows, see
`pyproject.toml`). Its default build cannot host a C++ extension:

| triton-windows build | what an extension gets |
| --- | --- |
| default (as built without options) | no C++ headers in the wheel (`setup.py` installs them only with `TRITON_EXT_ENABLED`): the extension's CMake stops at configure |
| `TRITON_EXT_ENABLED=ON` | headers, but `libtriton.pyd` exports 22 symbols (nanobind's exception members): a DLL exports only what is `dllexport`ed or listed in a `.def`, and Windows has no equivalent of `-fvisibility=default` |

## The core build for extensions

1. **LLVM with MLIR fallback TypeIDs** (`-DMLIR_USE_FALLBACK_TYPE_IDS=1` when building LLVM/MLIR, same commit as
   core's pin). Without it MLIR identifies types by the address of a per-DLL static, so a type created in the
   extension is not the same type in libtriton.
2. **`windows-core/0001-windows-extension-exports.patch`** on core (CMake only, +12 lines): with `TRITON_EXT_ENABLED` on Windows,
   compile core with `MLIR_USE_FALLBACK_TYPE_IDS=1` and link libtriton with an optional `.def`
   (`TRITON_WIN_EXPORTS_DEF`).
3. **The export set**, computed from the extension: core is built once without a `.def`, linked with `/MAP` (the
   map lists every public symbol of the link); the extension's objects are compiled against it, and
   `cmake/windows/win_exports.py` lists every symbol they and the static libraries linked into them need that the
   core link contains or that LLVM/MLIR's libraries define (2 185 when measured; the DLL limit is 65 535).
   Core is relinked with that `.def` and every LLVM/MLIR library, so libtriton exports exactly what the
   extension imports.
4. **Same build type** for core, LLVM and the extension (here `Release`; MSVC's debug and release runtimes do not
   mix).

The export set depends on the extension's code: a change that references a new LLVM/MLIR/core symbol needs a
core relink with the new set. A core release for extensions would export a superset chosen by core (for example
everything libtriton contains, within the limit) instead.

## The extension's side

`cmake/TritonIntelWindows.cmake`:

* no LLVM/MLIR code is linked into `_C_intel`: LLVM/MLIR libraries are stripped from the link interface of every
  target of the build (including inside `$<LINK_ONLY:...>`); the SPIR-V translator, which libtriton does not
  contain, stays static;
* nanobind comes first on the link line, because libtriton exports its own nanobind's exception classes;
* nine LLVM/MLIR declarations whose *addresses* are shared with libtriton get `__declspec(dllimport)` in private
  header copies (`cmake/windows/win_overrides.py`): APFloat semantics, analysis keys, the `void` TypeID,
  `DebugFlag` and `install_fatal_error_handler` (which seeds LLVM's hashing with assertions on); without it each
  would be a different address on each side of the DLL boundary;
* core API changes are detected in the installed core's headers (`TRITON_INTEL_CORE_*`, `cmake/TritonIntelCore.cmake`),
  because the triton-windows base can be older than this repository's upstream base; a backend source that follows
  such a change needs it under that macro.

**Proton.** triton-windows ships `libproton.pyd` without an import library, so `libproton_xpu` cannot link
against it: configure with `-DTRITON_INTEL_BUILD_PROTON=OFF` (the configuration says so) until core exports
`libproton`.

This directory's build was run on Windows (Arc B580, 2026-12-02, Python 3.11, Proton off); it is not in CI.
