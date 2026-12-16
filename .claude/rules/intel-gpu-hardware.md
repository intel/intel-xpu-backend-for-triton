---
description: 'Intel GPU hardware architecture: Xe generations, GRF modes, DPAS encoding, target capabilities, register pressure, compilation pipeline'
paths:
  - "**/TritonIntelGPUTransforms/**/*.cpp"
  - "**/TritonIntelGPUTransforms/**/*.h"
  - "**/Dialect/TritonIntelGPU/**/*.td"
  - "**/Dialect/TritonIntelGPU/**/*.cpp"
  - "**/Dialect/TritonIntelGPU/**/*.h"
  - "**/backend/compiler.py"
  - "**/backend/driver.c"
  - "**/backend/driver.py"
  - "**/Analysis/**/*.h"
  - "**/Analysis/**/*.cpp"
  - "**/Analysis/**/*.tpp"
---

# Intel GPU Hardware Architecture

## Xe Architecture Overview

> **IMPORTANT**: Before writing any hardware-dependent code, you MUST read the full hardware specs in `.claude/reference/hardware-reference.md` using the Read tool.

**Do not guess** architecture specs (generation details, XVE/XMX specs, terminology mapping) — read them from `.claude/reference/hardware-reference.md`.

## GRF (General Register File)

Each hardware thread has a private register file. **Do not guess** GRF register specs or mode details (128/256/512/auto flags) — read them from `.claude/reference/hardware-reference.md`.

### Auto-GRF Mode Selection (`grf_mode='default'`)
1. Compile with no GRF flag (IGC sizes it, up to 192 GRF on CRI without losing threads)
2. Extract spill size from ZEBIN `.ze_info` section (AOT) or query Level Zero
   `spillMemSize` (JIT) — both are **bytes per hardware thread**
3. If the spill reaches **1024 B per hardware thread** → recompile with the
   largest GRF mode this target auto-escalates to (256-GRF on every non-`cri`
   target; 512-GRF on `cri`; see the `GRF_MODES` table in `compiler.py`,
   exposed as `properties['max_grf_mode']`)
4. Normalize to **dword-equivalents per lane** (`bytes / (4 × sub-group size)`) for
   *reporting* `n_spills`, the unit CUDA/HIP use and external consumers threshold on

The threshold is a constant in bytes per hardware thread, the unit both spill probes
report: `REBUILD_SPILL_BYTES_PER_THREAD` in `compiler.py` and
`kRebuildSpillBytesPerThread` in `driver.c`. The compiled sub-group size is not an
input to the gate — only to `n_spills`' presentation (`Spills::slotsPerLane` in
`driver.c`, the only producer of `n_spills` on either path).

1024 B is the largest threshold that keeps every *accepted* kernel strictly below
PyTorch inductor's `spill_threshold` (16 dword-equivalents/lane by default off HIP) at
every width the backend can compile at. SIMD16 is the binding case, being the narrowest
(`warp_size` defaults to 32 and `setThreadsPerWarp` only ever lowers it to 16): 16
slots/lane is 16 × 4 × 16 = 1024 B there, so 1025 would let a SIMD16 kernel reach
inductor's threshold on the default-GRF build. Inductor prunes strictly above 16, so
this leaves a slot of margin at SIMD16, and the threshold only prunes configs from
inductor's timing contest — a spill below it is not one inductor has approved.

Bytes, not slots, is what makes that bound hold: 16 slots/lane is 2048 B at SIMD32, so
comparing slots at the *compiled* width lets the byte budget float up with it. #7959 did
exactly that and the gate went silent from 1024 B up to 2175 B at SIMD32 — the band
issue #8077 reported as an inductor regression. Taking the minimum over widths means the
wider width fires early (8 slots/lane at SIMD32), the safe direction.

Rolling only. On LTS, `accepts_default_grf` rebuilds for **any** positive spill
(issue #8106); `driver.c` takes no `is_lts` input at all, so the two gates are not
symmetric there.

### Constraints
- **256-GRF and 512-GRF require `num_warps ≤ 32`** (256-GRF and, on CRI, 512-GRF halve the hardware threads available per subslice, capping the launchable work-group size below what `num_warps > 32` needs; see the occupancy column in `.claude/reference/hardware-reference.md`'s GRF mode table)
- `grf_mode` options: `'default'`, `'auto'`, `'128'`, `'256'`; CRI also accepts `'160'`, `'192'` and `'512'` (`GRF_MODES` in `compiler.py`, exposed as `properties['grf_modes']`)

## Subgroups and SIMD Execution

### Subgroup-to-Warp Mapping
In the Intel backend: **subgroup = warp**.
- Default `warp_size = 32` (configurable)
- DPAS operations use `threadsPerWarp = 16` (fixed)
- `warp_size` must be in device's `sub_group_sizes` list
- Workgroup size = `num_warps × warp_size`
- `num_warps` must be ≤ device's `max_num_sub_groups`

**Do not guess** per-architecture subgroup sizes — read them from `.claude/reference/hardware-reference.md`.

### DPAS Execution Size
The DPAS N dimension equals `min(sub_group_sizes)`:
- **PVC, BMG**: execution_size = 16
- **DG2**: execution_size = 8

## Target Architectures

**Do not guess** target architecture details (arch strings, DPAS/2D block IO support) — read the full table from `.claude/reference/hardware-reference.md`.

## Device Capabilities

**Do not guess** device capability-to-module-attribute mappings — read the full table from `.claude/reference/hardware-reference.md`.

### LTS Driver Detection
LTS (Long Term Support) driver version threshold: `(1, 6, 35096, 9)`.
When `is_lts=true`, certain lowering paths use GenISA intrinsics instead of SPIR-V builtins.

## DPAS Hardware Constants and Engine Types

**Do not guess** DPAS hardware constants or engine type combinations (Xe2/Xe3P) — read them from `.claude/reference/hardware-reference.md`. DpasEncodingAttr parameters and layout details are in `intel-layout-encodings.md`.

## Register Pressure Management

### ReduceVariableLiveness Pass
Activated when `opt.reduce_variable_liveness = true`. Takes a `grf-mode` option
(`'default'`, `'auto'`, `'128'`, `'160'`, `'192'`, `'256'`, `'512'`) that must match the `grf_mode`
the kernel is compiled with.

Gate: a 2D operand load that is live-in to a loop is sunk into it (leaving a
prefetch behind) when the loop body's **peak** register pressure, from
`RegisterPressureAnalysis::peakPressure(loop)`, is at or above the **per-lane**
GRF budget, `getPerLaneGRFBudgetInBytes(grfMode, mod)`.
The budget is the mode's register count times the target's register width
(`ttig.grf_register_size`, stamped from `properties['grf_register_size']`:
4 B times the smallest sub-group size, 64 B on
PVC/BMG/LNL/PTL/NVL/CRI, 32 B on DG2/MTL/ARL, 32 B if the attribute is absent or
not 32/64). At `threads-per-warp = 16` with 64 B registers that is 512 B/lane
for `'128'`, 1024 for `'256'`, and 2048 for `'512'` (half that with 32 B
registers). `'default'` and `'auto'` get the budget of `ttig.default_grf_count`
(`properties['default_grf_count']`, 128 if absent): the largest GRF count with
128 GRF's threads per XVE, 192 on CRI and 128 elsewhere. IGC grows a
`'default'` kernel up to it for free; past it a mode costs threads, so sinking
against a larger budget would leave the pressure that pushes it there.
`HoistLayoutConversions` takes a hoist that raises a point only if the points it newly spans fit this
budget. There is no fixed tensor-size floor; sizes only matter through their
contribution to the measured pressure.

Peak, not live-in, pressure is the gate: `liveInPressure` derives from
`LivenessBlockInfo::in()`, which excludes block arguments and so never counts the
loop-carried DPAS accumulator.

For loads defined outside the loop the decision is per loop: once the loop is
over budget, every eligible one is sunk. Spill cost vs. redundant-reload cost is
not modelled, and the loop trip count is not consulted. A dot operand load inside
the loop is sunk to its first use only if the pressure between the two, nested
regions included, reaches the budget.

### Design Rationale
Intel GPUs load dot operands directly into registers from memory (no intermediate SLM staging for A/B matrices). The hardware I/O buffer and cache handle redundant accesses. This differs from NVIDIA GPUs which typically stage through shared memory.

### Optimization Passes for Register Pressure
- `ReduceVariableLiveness`: minimizes live register ranges
- `ReduceDataDuplication`: eliminates redundant register copies

## Compilation Pipeline

### Stage 1: TTIR (Triton IR)
```
inliner → convert_block_pointer_to_tdesc → rewrite_tensor_descriptor_to_pointer →
cse → triton_licm → remove_boundary_checks → remove_masks →
stride_versioning → fuse_reshape → canonicalizer → combine →
simplify_signed_arithmetic → reorder_broadcast → cse → symbol_dce →
loop_unroll
```

### Stage 2: TTGIR (GPU IR)
```
--- separate pass manager ---
annotate_module
--- main pass manager ---
convert_to_ttgpuir →
coalesce → share_descriptor_vector_width → rewrite_tensor_descriptor_gather_scatter →
[widen_load_store_encoding] → remove_layout_conversions →
[canonicalize_pointers → canonicalizer] →
accelerate_matmul → stage_large_fma_dots_via_slm → tail_unaligned_width_loads →
materialize_block_pointer → remove_layout_conversions →
fold_fp_to_fp → hoist_layout_conversions →
[assign_latencies → schedule_loops] →
pipeline(num_stages, use_barrier, tile_barrier) →
[reduce_variable_liveness] → [code_sinking] →
loop_aware_cse → fuse_nested_loops →
canonicalizer → triton_licm → canonicalizer →
combine_tensor_select_and_if → optimize_thread_locality →
optimize_dot_operands(upstream) → cse → prefetch → optimize_dot_operands(upstream) →
remove_layout_conversions → [annotate_cache_control] → reduce_data_duplication →
reorder_instructions → loop_aware_cse → symbol_dce → sccp → canonicalizer →
arith_emulate_unsupported_floats(bf16→f32) →
[fp_sanitizer → remove_layout_conversions → canonicalizer → cse]
```
Bracketed passes are conditional. On by default: `reduce_variable_liveness` and `annotate_cache_control`
(off with `TRITON_INTEL_DISABLE_ANNOTATE_CACHE_CONTROL`). Off by default: `canonicalize_pointers`
(on with `TRITON_INTEL_DISABLE_CANONICALIZE_POINTERS=0`), `assign_latencies`/`schedule_loops`
(`TRITON_INTEL_ANNOTATE_LATENCIES=1`), `code_sinking` (`TRITON_INTEL_ENABLE_CODE_SINKING`) and the `fpsan`
tail. `widen_load_store_encoding` runs on targets with 256-bit load/store (`has_256b_load_store`).

### Stage 3: LLIR (LLVM IR)
```
scf_to_cf → gluon_inliner → index_to_llvmir → allocate_shared_memory →
allocate_global_scratch_memory → [instrumentation] →
to_llvmir → gen_to_llvm → canonicalizer → rewrite_stack_ptr →
cse → arith_to_llvmir → canonicalizer → cse → symbol_dce → [di_scope]
→ MLIR-to-LLVM → set_fast_math → [link_extern_libs] →
optimize_module(O3) → post_process_llir
```

### Stage 4: SPIR-V
LLVM IR → SPIR-V translation via `translate_to_spirv()`. An explicit `grf_mode` (`'128'`/`'160'`/`'192'`/`'256'`/`'512'`/`'auto'`) is carried by the kernel's `SPV_INTEL_maximum_registers` execution mode (`!MaximumRegisters` metadata set in `make_llir`); only LTS still adds the `-cl-intel-*-GRF-*` build flags (and rejects `'160'` and `'192'`, which have none). The default-mode large-GRF retry still uses build flags.

### Stage 5: ZEBIN
SPIR-V → native binary via `ocloc compile`. Auto-GRF spill detection may trigger recompilation.

## Memory Hierarchy

**Do not guess** cache sizes per architecture — read them from `.claude/reference/hardware-reference.md`.
