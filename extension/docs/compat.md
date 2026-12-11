# The fork's public Python names

Users and PyTorch rely on these names in core's namespaces. `_compat` provides them on an unmodified core
(tracking: intel/intel-xpu-backend-for-triton#8313); `IntelGPUError` and `knobs.intel` are the backend's own
(`third_party/intel/backend/errors.py`, `knobs.py`). The backend sets `triton.knobs.intel` in both builds, and in
tree core's `runtime/errors.py` keeps a deprecated alias of `IntelGPUError` (#8472), which `_compat` sets out of
tree:

| name | provided as | used by |
| --- | --- | --- |
| `triton.runtime.errors.IntelGPUError` | attribute set on core's module at import (the deprecated alias of `triton.backends.intel.errors.IntelGPUError`) | PyTorch Inductor (`torch/_inductor/runtime/triton_compat.py`; the autotuner skips configs that raise it) |
| `triton.language.extra.intel` (`libdevice`, ...) | module alias (import hook) for `triton_intel.language.intel` (from `third_party/intel/language/intel`) | PyTorch's Triton kernel tests, user kernels |
| `triton.experimental.gluon.language.intel` | module alias for `triton_intel.gluon` (from `python/triton/experimental/gluon/language/intel`); attached as `ttgl.intel` | Gluon kernels |
| `triton.knobs.intel` | attribute set on core's module | the fork's tests and users |
| `triton.backends.intel` | alias of the `triton_intel.backend` package | code importing the backend by its in-tree path |

The language and Gluon modules are loaded under the fork's module names because code looks them up by
name (core's Gluon bindings import `triton.experimental.gluon.language.intel._layouts`).

**Gluon DPAS layouts.** The fork adds a DPAS branch to core's C++ `layoutToGluon`
(`python/src/gluon_ir.cc`), which turns a tensor's layout into its Gluon Python class. The extension
wraps `GluonOpBuilder.get_gluon_layout_from_tensor`: DPAS layouts (and slice/dot-operand layouts of them)
are converted by `triton.experimental.gluon.language.intel._layouts.layout_from_ir`; every other layout
goes to core's function. This is a monkeypatch of a core binding, tracked as #8384.

Test-only names (`is_xpu_<arch>`, `get_arch`, the fork's `run_in_process` helpers in `triton._internal_testing`)
are not part of the package: the test plugin (`testing/pytest_plugin`) provides them to the fork's test files.

**Floating-point fusion.** Off by default in both builds, as in upstream's core: the backend follows core's
`knobs.language.default_fp_fusion` and `allow_fp_fusion` (`TRITON_DEFAULT_FP_FUSION`, `TRITON_ALLOW_FP_FUSION`)
and sets no default of its own.
