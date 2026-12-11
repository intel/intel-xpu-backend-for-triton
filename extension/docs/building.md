# Building triton-intel

`triton-intel` builds against an installed Triton core: core's headers and `libtriton` come from the installed
`triton` package, LLVM/MLIR from the LLVM build core was compiled with, the backend's sources from this
repository. The build must match core exactly: same commit (at import the package compares libtriton's build
identity, the GNU build ID or the PE CodeView record, with the one recorded at build time, or its sha256 with
`TRITON_INTEL_STRICT_CORE_CHECK=1`, and disables the backend with a warning on a mismatch), same LLVM, same
compiler family, same build type.

## The core wheel

The pin is the upstream commit of this repository's core files, its last upstream merge (`scripts/sources.py
pin`). `scripts/build-core-wheel.sh <out>` builds
upstream's wheel of that commit the way upstream's `wheels.yml` does (`TRITON_EXT_ENABLED=ON`, clang + lld, and
`TRITON_STABLE_ABI=ON` for the abi3 cp312 wheel), from
the commit's objects in this repository (`git archive`); a shallow clone needs `git fetch <upstream> <commit>` first.

## Linux

Inside `quay.io/pypa/manylinux_2_28_x86_64` (clang/lld from dnf), with this repository mounted:

```
extension/scripts/build-wheel-manylinux.sh <core wheel> <output dir> [cp311]
```

It creates a build venv (scikit-build-core, nanobind 2.10.2, CMake < 4, Ninja), installs the core wheel into it,
runs `pip wheel` with clang and lld, and `auditwheel repair` without bundling core's libraries (`libtriton*.so`,
`libproton*.so`). `BUILD_DIR=<dir>` keeps an incremental build tree.

| setting | value | why |
| --- | --- | --- |
| build type | `TritonRelBuildWithAsserts` (`-O2 -g`, assertions on) | core's `setup.py` default, which its official wheels use |
| `TRITON_EXT_ENABLED` | on | core is built with it (default visibility), so is the extension |
| LLVM | the repository's `cmake/llvm-info.json`, fetched by `cmake/fetch_llvm.py` | the hash, build number and sha256 core pins (`scripts/sources.py check` checks the fork did not change it) |
| Python ABI | nanobind with core's `Py_LIMITED_API` when the core wheel is abi3 (`cmake/TritonIntelCore.cmake` reads the `cp3XX-abi3` tag of `triton` or `triton-windows`) | upstream's cp312 wheel is abi3 (`TRITON_STABLE_ABI`); a nanobind of another ABI keeps its own type registry, and core's `ir.context` would not convert to the backend's `MLIRContext` |
| core headers missing from the wheel | `<build>/core-private` | from the pinned commit (`scripts/sources.py core-private`), listed in `CORE_PRIVATE.json` |
| backend sources | `third_party/intel`, in place | `cmake/TritonIntelSourceTree.cmake` exposes only that directory (and the installed core's headers as `include/triton`) under the include paths the sources use |
| Python package | `python/triton_intel` and the repository's `third_party/intel/backend`, `language/intel`, Gluon `intel` | installed as they are |

The link of `_C_intel` puts libtriton first, so every LLVM/MLIR/core symbol libtriton exports resolves there;
LLVM/MLIR archives only supply what libtriton does not contain (e.g. MLIR's SPIR-V dialect). `cmake/check_symbols.py`
runs after the link and fails the build if a strong data symbol is defined in both (two copies of real state).

**The compiler must be clang**, as for core's wheels: MLIR keys the TypeIDs of types without an explicit one
(op traits, patterns) by the compiler's spelling of the type's name, which differs between GCC and Clang, so a
GCC-built extension has other TypeIDs than the clang-built libtriton for the same traits and its passes fail
(measured: "unexpected op in rewrite" for a dot with a bf16 accumulator). Set `CC=clang CXX=clang++`; the
configuration stops on another compiler (`-DTRITON_INTEL_ALLOW_ANY_COMPILER=ON` builds anyway, for experiments).
The clang version need not be core's (measured: the host's clang 18.1.3 against the clang 21.1.8-built wheel).

The lit-test drivers (`tools/`, not part of the wheel) build with `TRITON_INTEL_BUILD_TOOLS=ON`, see
`scripts/build-tools-manylinux.sh`; they link a shared libpython because libtriton is a Python extension.

## Windows

There is no upstream Windows wheel; the core is triton-lang/triton-windows built for extensions
([`windows.md`](windows.md)). The extension's side is `cmake/TritonIntelWindows.cmake`.
