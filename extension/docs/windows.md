# Windows

Upstream ships no Windows wheel. The core is [triton-lang/triton-windows](https://github.com/triton-lang/triton-windows)
(`main-windows`, distribution `triton-windows`). Its default build cannot host a C++ extension:

| triton-windows build | what an extension gets |
| --- | --- |
| default | no C++ headers in the wheel (`setup.py` installs `include/` only with `TRITON_EXT_ENABLED=ON`) |
| `TRITON_EXT_ENABLED=ON` without `.def` | headers, but `libtriton.pyd` exports only ~22 symbols (Windows DLLs export only `dllexport`/`.def` symbols) |

So the core is built twice: once to see which symbols the extension needs, then relinked to export them.
Two scripts do it.

## Prerequisites

- **Visual Studio 2022 (Build Tools)** with the C++ x64 tools. The scripts load `vcvars64.bat` themselves when
  `cl.exe` is not on `PATH`.
- **Python 3.11+** and **Git** on `PATH`. Run the scripts from the venv the wheels are for.
- **LLVM/MLIR with fallback TypeIDs:** LLVM at core's pinned commit (`cmake/llvm-info.json`), `Release`, with
  `-DCMAKE_CXX_FLAGS=/DMLIR_USE_FALLBACK_TYPE_IDS=1` so MLIR type identity survives the DLL boundary,
  `LLVM_BUILD_TOOLS=ON` (the export set needs `llvm-nm` and `llvm-undname`), and `LLVM_INSTALL_UTILS=ON` if you
  also run `lit` (`FileCheck`, `not`, `split-file`).
- **Symlink privilege:** `cmake/TritonIntelSourceTree.cmake` creates directory symlinks. Enable **Developer Mode**
  or run from an elevated shell.
- **Build type:** `Release` everywhere (LLVM, `triton-windows`' default, `extension/pyproject.toml` on `win32`).
  MSVC's debug and release CRTs do not mix.
- **Proton is off:** `triton-windows` ships `libproton.pyd` without an import library.

## Build

From the repository root, in the venv the wheels are for:

```powershell
extension\scripts\windows\build-core-wheel.ps1      -LlvmDir C:\llvm-fallback-typeids -Install
extension\scripts\windows\build-extension-wheel.ps1 -LlvmDir C:\llvm-fallback-typeids -Install
```

Both wheels land in `build-windows\wheels`. `-Help` lists all options. The main ones:

| script | option | what it does |
| --- | --- | --- |
| both | `-LlvmDir` | the LLVM above (default `$env:LLVM_SYSPATH`) |
| both | `-Jobs` | parallel compile jobs (default sized to RAM: MSVC runs out of heap, C1060, at the default job counts on 32 GB hosts) |
| both | `-WorkDir`, `-OutDir` | work tree (default `build-windows`) and wheel directory |
| core | `-TritonWindowsRef` | the `triton-windows` branch or commit whose changes are used (default `main-windows`) |
| core | `-TritonWindowsDir` | use an existing `triton-windows` checkout instead |
| core | `-WithTools` | also export the symbols the lit-test drivers (`build-tools.ps1`) need |
| extension | `-BuildDir` | keep the CMake build tree for incremental rebuilds |

`build-core-wheel.ps1` builds the core in its own venv (`build-windows\venv`) and does four steps:

1. **Sources:** this repository's upstream base (`scripts/sources.py pin`) plus the changes `triton-windows` makes
   to upstream. If those changes conflict with the pin,
   the script stops. Resolve the files marked `U` in `build-windows\triton-windows`, `git add` them and rerun.
2. **Pass 1:** the core without an export list, linked with a map (`/MAP /OPT:NOREF`).
3. **Export set:** the extension's CMake target `triton_intel_win_exports` (`cmake/windows/win_exports.py`)
   compiles the extension's objects and writes `triton_win_exports.def` and `llvm_libs.rsp`: every symbol they and
   the static SPIR-V translator need from core or LLVM/MLIR (about 2 300, vs the 65 535 DLL export limit).
4. **Pass 2:** the core relinked with that export set. Its wheel and import library (`build-windows\core\triton.lib`)
   are what the extension builds against.

`build-extension-wheel.ps1` checks that the installed core is that Pass 2 build, then builds `triton-intel` with
scikit-build-core and Ninja (no build isolation). With `-Install` it also checks that the backend loads.

Rerun `build-core-wheel.ps1` when the extension starts to use a core or LLVM symbol the core does not export yet
(the extension then fails to link), and after every upstream merge. After an upstream merge the script stops if
`build-windows\triton-windows` is still at the previous pin and prints the commands that move it:

- `git stash`, `git checkout --detach <pin>` and `git stash pop` in that tree keep your conflict resolutions. If the
  pop stops on conflicts, resolve them, `git add` them and run `git stash drop`.
- `git worktree remove --force <tree>` instead lets the next run prepare the tree from scratch.

A `-TritonWindowsDir` checkout is used as it is.

### Lit tools and tests

To build and run the backend's `lit` drivers (`triton-intel-opt.exe`, `triton-intel-llvm-opt.exe`,
`triton-intel-translate.exe`), build the core with `-WithTools` so `libtriton.pyd` also exports the symbols they
use, then build the tools and run the `lit` suite:

```powershell
extension\scripts\windows\build-core-wheel.ps1      -LlvmDir C:\llvm-fallback-typeids -WithTools -Install
extension\scripts\windows\build-extension-wheel.ps1 -LlvmDir C:\llvm-fallback-typeids -Install
extension\scripts\windows\build-tools.ps1           -LlvmDir C:\llvm-fallback-typeids
python extension\testing\run_tests.py --suites lit --lit-dir build-windows\tools\lit
```

`lit.cfg.py` adds `triton\_C`, Python's runtime DLL directory (`sys.base_prefix`) and Git's `usr\bin` (for `sed`)
to `PATH` automatically.

### By hand

The scripts only wrap these commands. `triton-windows`' `setup.py` takes extra CMake arguments only from
`TRITON_APPEND_CMAKE_ARGS`, split with `shlex.split`: quote values with spaces and write paths with forward
slashes.

```powershell
# in the triton-windows checkout
$env:TRITON_EXT_ENABLED = "ON"; $env:LLVM_SYSPATH = "C:/llvm-fallback-typeids"; $env:MAX_JOBS = "24"
$env:TRITON_APPEND_CMAKE_ARGS = '"-DCMAKE_SHARED_LINKER_FLAGS=/MAP /OPT:NOREF"'
pip wheel --no-build-isolation --no-deps -w p1 .          # Pass 1; copy build\...\triton.lib and libtriton.map to p1

# in this repository
cmake -S extension -B build-exports -G Ninja -DCMAKE_BUILD_TYPE=Release -DTRITON_INTEL_BUILD_PROTON=OFF `
  -DLLVM_ROOT=C:/llvm-fallback-typeids -DTRITON_INTEL_CORE_IMPORT_LIB=C:/tw/p1/triton.lib `
  -DTRITON_INTEL_CORE_LINK_MAP=C:/tw/p1/libtriton.map
cmake --build build-exports --target triton_intel_win_exports

# Pass 2, back in the triton-windows checkout
$env:TRITON_APPEND_CMAKE_ARGS = '"-DCMAKE_SHARED_LINKER_FLAGS=/MAP /OPT:NOREF" ' + `
  '-DTRITON_WIN_EXPORTS_DEF=C:/src/build-exports/triton_win_exports.def -DTRITON_WIN_EXPORTS_RSP=C:/src/build-exports/llvm_libs.rsp'
pip wheel --no-build-isolation --no-deps -w p2 .
pip install --force-reinstall --no-deps (Get-Item p2/triton_windows-*.whl).FullName

# the extension, against Pass 2's triton.lib (in build\)
$env:TRITON_INTEL_BUILD_PROTON = "OFF"; $env:CMAKE_GENERATOR = "Ninja"; $env:CMAKE_BUILD_PARALLEL_LEVEL = "8"
pip wheel --no-build-isolation --no-deps -w wheels "-Ccmake.define.LLVM_ROOT=C:/llvm-fallback-typeids" `
  "-Ccmake.define.TRITON_INTEL_CORE_IMPORT_LIB=C:/tw/build/<cmake dir>/triton.lib" ./extension
```

Quote the `-C` options in Windows PowerShell 5.1 (it splits them at the first `.`) and keep the `./` in
`./extension` (pip resolves a bare `extension` on PyPI).

## How `cmake/TritonIntelWindows.cmake` links `_C_intel.pyd`

- Strips all `LLVM*`/`MLIR*` libraries (except static `LLVMSPIRVLib`) from every target's link interface so all
  LLVM/MLIR globals live once in `libtriton.pyd`.
- Links `nanobind-static` before core's import library (`triton.lib`) so `_C_intel` resolves its own nanobind
  exception classes.
- Generates private header overrides (`cmake/windows/win_overrides.py`) adding `__declspec(dllimport)` to nine
  LLVM/MLIR globals/functions whose addresses are shared across the DLL boundary (`APFloat` semantics, analysis
  keys, `void` TypeID, `DebugFlag`, `install_fatal_error_handler`), and comparing `SideEffects::Resource` by
  `TypeID` in `isSubresourceOf` (header-inline static resource singletons have distinct addresses per DLL).

Verified on Windows 11 (Arc B580, 2026-12-16, Python 3.11, MSVC 19.44, Windows PowerShell 5.1; wheels and `lit`
tools). Not wired into CI yet.
