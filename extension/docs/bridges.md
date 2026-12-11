# Bridges: temporary monkeypatches of core

A bridge supplies, from the extension, a core behaviour the Intel backend needs and that core does not
have yet. Each one:

* is listed with its tracking issue and the upstream change that retires it,
* has a guard that detects the core change and then does nothing (`triton_intel.bridges()` reports
  `core` instead of `bridge`),
* can be switched off for measurements: `TRITON_INTEL_DISABLE_BRIDGES=e17,e20` (also `gluon_dpas_layout`),
* never raises during `import triton` (a failure is reported by `triton_intel.bridges()` instead).

| bridge | core behaviour it supplies | tracking | guard (retires when) | where |
| --- | --- | --- | --- | --- |
| E20 | binary artifacts besides `binary_ext` (`.zebin` with native code) read as bytes, the kernel taken from `metadata.binary_ext`, the derived `asm["spvdis"]`, and `.spv`/`.zebin` overrides (`TRITON_KERNEL_OVERRIDE`) read as bytes | #8263 | `BaseBackend.binary_exts` exists; the override part separately: core's `parse` returns bytes for a `.spv` (`bridge (override only)` when only that part is needed) | `_bridges/e20_binary_artifacts.py`: `CompiledKernel.__init__`, `triton.compiler.compiler.parse` |
| E17 | `tl.dot` with a bf16 accumulator on Intel | #8264 | core's `TritonSemantic.dot` asks `codegen_fns["supports_bf16_dot_accumulator"]`; also off whenever core's `dot` is not byte-identical to the one copied | `_bridges/e17_bf16_dot.py`: a copy of core's `dot` with the fork's bf16 branch |

What the backend does itself, in both builds, so no bridge is needed: the compile metadata `load_binary` needs and
the build flags a GRF retry selected (the launcher records them, #8262), host tensor descriptors specialized by the
launcher when core passes no key (#8099, off in tree, where the fork's core keys them), the kernel handle as an
integer (#8383), the DRAM bandwidth through core's formula (#8312), the AOT tools (`backend/tools`, #8532).

Not covered by any bridge (behaviour differs from the fork):

* `TRITON_STORE_BINARY_ONLY=1` stores only cubin/hsaco/json (a tuple inside core's `compile()`), so the
  XPU kernel's `.spv` is never written; compiling then raises an error that names this gap (E20, #8263).
* The kernel core returns for a host tensor descriptor launch is core's generic one (`asm`, `n_regs`, `metadata`),
  the launch runs the backend's variant (`triton.backends.intel.driver.launched_kernel` returns it).

The fork's public Python names (`IntelGPUError`, `knobs.intel`, `tl.extra.intel`, `ttgl.intel`,
`triton.backends.intel`, #8313) and the Gluon DPAS layout hook (#8384) are provided by `_compat`, see
[`compat.md`](compat.md).
