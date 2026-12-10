//===-- Passes.td - TritonIntelGPU pass definition file ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_INTEL_GPU_PASSES
#define TRITON_INTEL_GPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonIntelGPUAccelerateMatmul
    : Pass<"tritonintelgpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "Intel accelerate matmul";

  let description = [{
    Optimize the input/output layout of the `tl.dot` operation to make them
    compatible with the Intel DPAS instruction requirements. With `fold-trans`,
    first fold a `tt.trans` of a computed tile that feeds a dot as operand A
    into its producers, so the tile is computed transposed.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::intel::TritonIntelGPUDialect",
    "mlir::arith::ArithDialect",
    // DecomposeScaledBlocked emits `math.fma` to turn the +inf that the E8M0
    // NaN encoding (byte 0xFF) decodes to into NaN.
    "mlir::math::MathDialect"
  ];

  let options = [
    Option<"grfMode", "grf-mode", "std::string", /*default*/"\"default\"",
         "GRF mode the kernel is compiled with">,
    Option<"foldTrans", "fold-trans", "bool", /*default*/"false",
         "Fold a tt.trans of a computed tile that feeds a dot as operand A "
         "into its producers">,
  ];
}

def TritonIntelGPUFoldFpToFp
    : Pass<"tritonintelgpu-fold-fp-to-fp", "mlir::ModuleOp"> {
  let summary = "Fold redundant tt.fp_to_fp cast chains";

  let description = [{
    Fold an `A -> B -> C` chain of `tt.fp_to_fp` casts into a single `A -> C`
    cast when the outer cast `B -> C` is lossless (`B` is a subset of `C`),
    dropping the redundant narrow intermediate `B`. Losslessness is decided from
    `llvm::APFloat` semantics (mantissa precision + exponent range), so type
    width alone is never trusted.

    Two regimes:
      * Inner cast `A -> B` is itself lossless (a pure widen, e.g.
        `f8E5M2 -> f16 -> f32`). Dropping `B` preserves the result exactly, so
        the fold runs unconditionally (strict-FP legal).
      * Inner cast `A -> B` is lossy (a real downcast, e.g. user-inserted
        `f32 -> f8 -> f16`). Dropping `B` changes the numerical result, so the
        fold runs only under fast-math.

    Fast-math is read from the `ttig.fast_math` module attribute (set from the
    `TRITON_INTEL_FAST_MATH` environment variable by the annotate-module pass),
    not a pass option.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonIntelGPUMarkFastMathReassocBarriers
    : Pass<"tritonintelgpu-mark-fast-math-reassoc-barriers", "mlir::ModuleOp"> {
  let summary = "Mark the fp8e4m3 -> fp16 upcasts that need a fast-math "
                "reassociation barrier";

  let description = [{
    The software fp8e4m3 -> fp16 upcast rebiases with a multiply by 256.0.
    Under TRITON_INTEL_FAST_MATH=1 (the `ttig.fast_math` module attribute)
    every floating-point instruction gets `fast`, and LLVM and IGC would then
    reassociate that multiply with a multiply of the converted value:
    `x.to(f16) * s` becomes `x * (256 * s)`, which overflows fp16 for s >= 256.

    In a `ttig.fast_math` module, this pass sets
    `ttig.fast_math_reassoc_barrier` on each such `tt.fp_to_fp` whose result
    reaches anything other than a DPAS dot, directly or through layout
    conversions and shared memory; the lowering then passes the product through
    an opaque copy. An upcast that only feeds DPAS dots feeds no such multiply
    and keeps the faster sequence. The attribute is removed everywhere else.

    It runs on TritonGPU IR right before the conversion to LLVM, so that the
    lowering does not have to analyze other operations.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonIntelGPUStageLargeFMADotsViaSLM
    : Pass<"tritonintelgpu-stage-large-fma-dots-via-slm", "mlir::ModuleOp"> {
  let summary =
      "Stage large blocked-encoding dot operands via SLM and tile K";

  let description = [{
    On non-DPAS Intel GPUs, large `tt.dot` operations with `BlockedEncoding`
    cause per-thread scratch space (PTSS) overflow because the FMA lowering
    fully unrolls the K dimension. This pass operates at the
    `ttg.convert_layout` boundary (or reuses an existing `ttg.local_load`
    from the software pipeliner): full-shape operands are staged into SLM
    via `ttg.local_alloc`, then the dot is unrolled into N concrete
    `ttg.memdesc_subslice` + `ttg.local_load` + `tt.dot` chunks, each with
    the K-dim narrowed to `K_TILE`.

    Operating at `ttg.convert_layout` (rather than rewriting at the load)
    preserves global-memory coalescing and composes with software
    pipelining (which already stages SLM).

    On DPAS-capable hardware (PVC, BMG, ARL-H Xe2) the pass only applies to
    dots that keep a `BlockedEncoding`, i.e. that are lowered to FMA (e.g.
    fp32 dots with `inputPrecision = ieee`, fp64 dots, or fp8 dots without
    DPAS support).

    An fp8 operand that AccelerateMatmul decoded before its layout conversion
    can be staged either as fp8, with the decode replayed per K tile in the
    replicated dot operand layout, or already decoded, at twice the shared
    memory. Dots whose operands fit 56 KB as they are are staged as before;
    decoded operands, and operands beyond 56 KB, are staged while all the
    dots staged in the function fit in the target's shared memory.
  }];

  let options = [
    Option<"slmSize", "slm-size", "unsigned", /*default*/"0",
           "Shared local memory per work-group, in bytes; the pass leaves "
           "8 KB of it for other passes. 0 means 64 KB">,
    Option<"stageDecoded", "stage-decoded", "bool", /*default*/"true",
           "Stage fp8 operands decoded before their layout conversion as "
           "decoded values when they fit">
  ];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::gpu::intel::TritonIntelGPUDialect"
  ];
}

def TritonIntelGPUHoistLayoutConversions
    : Pass<"tritonintelgpu-hoist-layout-conversions", "mlir::ModuleOp"> {
  let summary = "Hoist layout conversions out of loops";
  let description = [{
    Hoist `ttg.convert_layout` operations out of `scf.for` loops when the
    destination encoding is `DotOperandEncodingAttr` and the source is defined
    outside the loop, so a loop-invariant dot operand is converted once instead
    of on every iteration. A refusal that survives the shared-source phase below
    stamps `tt.no_licm` so later generic LICM does not hoist the conversion
    anyway.

    ### Rule

    A hoist is a *substitution*: the result becomes live at every point it
    newly spans, the *corridor*, and the source stops being live there once
    nothing left reads it. The corridor runs from the insertion point through
    the loop, then covers the loop-body operations above the conversion and the
    body operations after its last use (the back edge keeps a hoisted result
    live through the whole body). The hoist's *delta* is the result's per-lane
    bytes, minus the source's if the source is provably dead after the move at
    every corridor point (a rematerializable source counts zero).

    * delta <= 0: the hoist is taken with no budget test. No point rises, so a
      refusal buys back no register and only keeps the conversion in the loop.
      This applies only to a source the allocation count (see Counting) charges
      in full and with no view (`tt.splat`, `tt.broadcast`, `tt.expand_dims`)
      still read at or after the point the conversion lands, through which
      that count keeps charging the source; any other is decided as delta > 0.
    * delta > 0: the hoist is taken iff the peak over the corridor and the
      *new program point* (where source and result are both live) fits the
      per-lane GRF budget. It is projected without mutating IR: each corridor
      operation is charged the arriving result and credited the departing
      source only where the source is provably dead. Points outside the
      corridor do not change, so the peak elsewhere in the function is not
      compared. A peak equal to the budget fits, while ReduceVariableLiveness
      sinks at equality.

    Counting. The delta uses the plain count, one copy per live value. The
    corridor, new-point and group-trial figures use the allocation count
    (`RegisterPressureOptions::modelAllocation`), which also charges an
    in-loop descriptor load ReduceVariableLiveness is predicted to sink only
    from the use it sinks to (from its load when `in-loop-sink` is false).

    Candidates in one loop are decided cheapest delta first (a hoist can lower
    the pressure a later one sees), and loops last-to-first (so no later hoist
    can add a use below a source under consideration). A source shared by
    several conversions in one loop is credited once, to the last of them to
    leave.

    A region-holding operation on the corridor is priced at its internal peak
    plus the arriving result. When the conversion's last use is one level down
    in such an operation, the rest of that block and every sibling block are
    priced too; a deeper use, uses in several blocks, or a use that holds a
    region fall back to the operation's whole-region peak.

    Where a term cannot be established (a corridor spanning two blocks or
    longer than `corridor-op-cap`, or an insertion point at the end of its
    block) the projection charges the arriving result on top of the function's
    current peak, and in the whole-region fallback above on top of that
    region's peak. Either charge only overstates the real one, so the hoist is
    still taken when it fits the budget; an unread conversion is charged zero
    bytes and always fits. Reaching `peak-rebuild-cap` refuses a delta > 0
    hoist outright: each accepted hoist invalidates the analysis, and a
    projection from a stale analysis bounds nothing. Conservative refusals are
    counted apart from measured ones (`rejected_function_peak_fallback` versus
    `rejected_function_peak_exact`).

    The departing source's credit has its own fallbacks. It is withheld whenever
    something other than the conversion may still read the source at a corridor
    operation, which is usually the true answer: a reader below the loop does
    hold it live throughout. Five cases withhold it only conservatively, and so
    count as fallbacks: a reader unorderable against the loop, a body reader
    *above* the conversion (the source dies mid-corridor, so later corridor
    operations are overpriced), a CFG cycle around the conversion, a reader in
    an enclosing loop, and a source whose only blocking readers are refused
    twins (see Twins), which the projection does not credit past.

    ### Twins

    A twin is a refused conversion of the same source to the same result type.
    `remove_layout_conversions` later replaces a twin the hoisted conversion
    dominates with its result, except a dot operand with a `BlockedEncodingAttr`
    parent (never merged) and a block-argument source's twin in an earlier loop
    (not dominated). The merge is not priced. A `tt.no_licm` stamp means only
    that this pass did not move the conversion: a refused twin can still be
    merged.

    ### Shared-source phase

    Priced one at a time, conversions sharing a source each see the others keep
    it live, so none earns the credit. After a function's loops are decided,
    the refusals of each source shared by two or more refusals, or by a refusal
    and a hoist, are moved together and measured on the moved IR by the same
    rule: the group is kept if no point its results newly span rises, or if
    every such point and each member's new position fits the budget. Identical
    members (same source and type, non-blocked parent) are charged once, as
    the loop-aware CSE after this pass merges them. A failing group is moved
    back exactly; subsets are not tried and groups are not retried. Refusals
    are then stamped and counted once, under the reason first given.

    Cost. The analysis is built on the first candidate with delta > 0, the
    first delta <= 0 candidate a live view sends to the projection, or the
    first group trial, and rebuilt when a later one needs it after an accepted
    hoist; its query caches live for one build. Each group trial spends one
    `peak-rebuild-cap` unit. Unless `in-loop-sink` is false, a function with
    candidates and a descriptor load read only as A or B by dots of its block
    also builds one plain analysis up front, to predict
    ReduceVariableLiveness's sinks.

    ### Non-goals, all deliberate

    * No retry at a cheaper insertion point; the point is fixed, after the
      source's defining operation or before the loop if it has none.
    * A block-argument source's hoisted conversion lands just above its own
      loop, so it never frees a twin in an earlier loop.
    * Groups are formed per source and tried whole, once.
    * Neither trip count nor conversion cost is weighed against the pressure
      change.
  }];
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];

  let options = [
    Option<"grfMode", "grf-mode", "std::string", /*default*/"\"default\"",
           "GRF mode ('default', 'auto', '128', '256' or '512')">,
    Option<"inLoopSink", "in-loop-sink", "bool", /*default*/"true",
           "Whether ReduceVariableLiveness will sink in-loop dot operand "
           "loads; when false, the count charges every load from its "
           "definition.">,
    Option<"corridorOpCap", "corridor-op-cap", "unsigned", /*default*/"512",
           "Maximum corridor length (see the description) the peak projection "
           "prices op by op; past it the hoist is charged conservatively.">,
    Option<"peakRebuildCap", "peak-rebuild-cap", "unsigned", /*default*/"32",
           "Maximum analysis rebuilds per function: one per accepted hoist a "
           "later candidate needs, and one per shared-source group trial. "
           "Past the cap, candidates with delta > 0 are rejected and groups "
           "are not tried.">,
  ];
}

def TritonIntelGPUPipeline : Pass<"tritonintelgpu-pipeline", "mlir::ModuleOp"> {
  let summary = "Pipeline loops";

  let description = [{
    Apply software pipelining to loops containing `tt.dot` or `tt.dot_scaled` operations.
    The pass supports prefetching their A and B operands. The scales of a `tt.dot_scaled`
    are not prefetched as dot operands, but on a module with `ttig.support_prefetch_256b`
    (Xe3P and later) a `ttig.block_io` scale load can still be prefetched as an elementwise
    load. The `num-stages` argument controls the prefetching and distance (i.e. the number
    of iterations to prefetch in advance).
    On a device for which the prefetch cost model has constants (`device-arch`) and
    whose facts are given (`core-clock-khz`, `mem-clock-mhz`), the
    prefetch of one dot operand is dropped when the model predicts that demand-loading
    it is faster. The XPU backend passes those facts only when the `prefetch_cost_model`
    option (default `TRITON_INTEL_ENABLE_PREFETCH_COST_MODEL`, off) is set.
    With `tile-barrier`, a pipelined loop nested in a work-group-uniform `scf.for` puts a
    `ttg.barrier none` at the top of that loop's body, so the warps of a persistent kernel
    re-align at every tile instead of drifting apart.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::spirv::SPIRVDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::gpu::intel::TritonIntelGPUDialect"];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"3",
           "number of pipeline stages">,
    Option<"useBarrier", "use-barrier", "bool", /*default*/"false",
           "generate barriers">,
    Option<"tileBarrier", "tile-barrier", "bool", /*default*/"true",
           "re-align the warps at each iteration of a loop enclosing a pipelined loop">,
    Option<"deviceArch", "device-arch", "std::string", /*default*/"\"\"",
           "device architecture, e.g. 'bmg' (empty if unknown)">,
    Option<"coreClockKhz", "core-clock-khz", "unsigned", /*default*/"0",
           "core clock in kHz (0 if unknown)">,
    Option<"memClockMhz", "mem-clock-mhz", "unsigned", /*default*/"0",
           "memory clock in MHz, as the device reports it (0 if unknown)">,
  ];
}

def TritonIntelGPURemoveLayoutConversions : Pass<"tritonintelgpu-remove-layout-conversions", "mlir::ModuleOp"> {
  let summary = "remove superfluous layout conversions";

  let description = [{
    This is a customized remove layout conversion for Intel GPU arch.
    Different GPUs characteristics make it profitable for Intel HW to load the
    operands of a `tt.dot` operation into registers.
    Therefore given the following example:

    ```mlir
    #blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
    #blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
    #dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], A = [8, 16], B = [16, 16], C = [8, 16]}>
    ...
    %28 = tt.descriptor_load %desc_a[%off_m, %off_k] : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #blocked>
    %29 = tt.descriptor_load %desc_b[%off_k, %off_n] : !tt.tensordesc<32x256xf16> -> tensor<32x256xf16, #blocked1>
    %30 = ttg.convert_layout %28 : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas}>>
    %31 = ttg.convert_layout %29 : tensor<32x256xf16, #blocked1> -> tensor<32x256xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas}>>
    %32 = tt.dot %30, %31, %arg10, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas}>> * tensor<32x256xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas}>> -> tensor<64x256xf32, #dpas>
    ```

    After this pass, the convert layout ops is removed which deviates from the
    common TTGIR remove layout conversion.
    Like this:

    ```mlir
    #dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], A = [8, 16], B = [16, 16], C = [8, 16]}>
    ...
    %28 = tt.descriptor_load %desc_a[%off_m, %off_k] : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas}>>
    %29 = tt.descriptor_load %desc_b[%off_k, %off_n] : !tt.tensordesc<32x256xf16> -> tensor<32x256xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas}>>
    %32 = tt.dot %28, %29, %arg10, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas}>> * tensor<32x256xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas}>> -> tensor<64x256xf32, #dpas>
    ```

    On NVidia GPUs it is profitable to load the operands of a tt.dot operation
    into shared local memory (therefore the layout conversion operations are
    necessary). On Intel GPUs loading into SLM is not profitable because it
    would require synchronization operations that are expensive. Therefore it
    is better to load the operands directly into registers and incur the cost
    of duplicating the load, because the HW can combine redundant memory
    accesses in the IO buffer or cache them.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];

  let options = [
    Option<"maxBackwardRematIterations", "max-backward-remat-iterations",
           "unsigned", /*default*/"1",
           "Maximum number of backward rematerialization iterations">,
  ];
}

def TritonIntelGPUReduceDataDuplication: Pass<"tritonintelgpu-reduce-data-duplication", "mlir::ModuleOp"> {
  let summary = "Reduce data duplication in register by decomposing convert[distributed -> dotOperand] "
                "into convert[distributed -> shared -> dotOperand]";

  let description = [{
    Decomposing conversions this way makes it possible to use CSE and reuse #shared tensors.
    This Intel pass supports the Intel DPAS layout in additional to the upstream Triton pass.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::gpu::intel::TritonIntelGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonIntelGPUMaterializeBlockPointer : Pass<"tritonintelgpu-materialize-block-pointer", "mlir::ModuleOp"> {
  let summary = "annotate load operations with information required to exploit 2D block HW instructions, "
                "and optionally re-encode descriptor loads to use them";

  let description = [{
    This pass annotates load operations using a block pointer with information required to exploit 2D
    block HW instructions during lowering (e.g. whether the memory access pattern is row or column major).

    With `enable-descriptor-relayout`, the pass may also re-encode a rank-2, row-major descriptor load
    whose blocked layout does not lower to 2D block reads, in a function without `tt.dot` or
    `tt.dot_scaled`. It does so only when the load's users are layout converts, elementwise ops or
    reductions along a single axis (not stores), the 2D block load lowering accepts the new layout, and the
    new layout needs fewer HW messages. The load is marked `ttig.block_io_anchor` and converted back to its
    old layout, so RemoveLayoutConversions carries the new layout to its users.
    A load is not re-encoded when its reductions and the conversion of their results to a `tt.store` (reached
    through elementwise ops and at most one convert) need no shared memory in the current layout but would in
    the new one.
    Nor is it re-encoded when, along any grid axis, the tiles read by programs pid and pid+1 are a power of two
    above 256 KiB apart, or that distance is not a compile-time constant. Since that check only sees descriptor
    loads, a function with a pointer `tt.load` tagged `ttig.block_io` is not re-encoded at all.
    Every tagged descriptor load in the function also needs zero padding, and with 16 lanes every value computed from a reduction must be f32 or i32 (an op the check
    does not recognize refuses too), since such kernels miscompile. These gates are function-wide: a function
    relays out all its eligible loads or none.
    `TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0` disables the re-encoding.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::gpu::intel::TritonIntelGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];

  let options = [
    Option<"enableDescriptorRelayout", "enable-descriptor-relayout",
           "bool", /*default=*/"false",
           "Allow re-encoding eligible rank-2 row-major descriptor loads in "
           "functions without a dot so they lower to 2D block reads">
  ];
}

def TritonIntelGPUTailUnalignedWidthLoads : Pass<"tritonintelgpu-tail-unaligned-width-loads", "mlir::ModuleOp"> {
  let summary = "load an unaligned-width descriptor through its granule-aligned prefix";

  let description = [{
    Load a zero-padded descriptor whose constant width is not whole 2D block granules through a descriptor of width
    alignDown(W, granule); merge the dropped columns only in the iterations of an innermost scf.for split at runtime that reach
    them, else under an scf.if.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonIntelGPUWidenLoadStoreEncoding : Pass<"tritonintelgpu-widen-load-store-encoding", "mlir::ModuleOp"> {
  let summary = "Widen a load/store's blocked encoding from 128b to 256b per thread";

  let description = [{
    On Xe3P (gated by the `ttig.support_256b_load_store` module attribute), this pass
    rewrites `tt.load`, `tt.store` and `ttig.descriptor_gather` operations whose tensor
    uses a `BlockedEncodingAttr` with a 128-bit-per-thread contiguous tile into a
    256-bit-per-thread contiguous tile, when alignment (of the pointer, or of the
    descriptor and y offset for a gather), contiguity, and tensor shape allow it.
    Descriptor loads/stores (`tt.descriptor_load`, `tt.descriptor_store`) and atomic ops
    (`tt.atomic_rmw`) are out of scope. The pass relies on the downstream
    `tritonintelgpu-remove-layout-conversions` pass to absorb any `ttg.convert_layout`
    ops introduced by the rewrite.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::gpu::intel::TritonIntelGPUDialect"];
}

def TritonIntelGPUShareDescriptorVectorWidth
    : Pass<"tritonintelgpu-share-descriptor-vector-width", "mlir::ModuleOp"> {
  let summary = "Widen pointer loads to the vector width of related descriptor loads and stores";

  let description = [{
    Meant to run right after `tritongpu-coalesce`, which gives a pointer load the widest per-thread
    width among its related pointer accesses but leaves descriptor ops out. This pass re-encodes a
    `tt.load` of a tensor of pointers with a `BlockedEncodingAttr` to the widest
    `sizePerThread[order[0]]` of its related `tt.descriptor_load` results and `tt.descriptor_store`
    sources. A descriptor load is related if its result and the load's result reach a common value,
    and a descriptor store, a sink, if the load's result reaches its source. Values reach forward
    only, through `ttg.convert_layout` and elementwise ops without memory effects or regions whose
    tensors are all blocked, with int or float elements, and share their shape, order, CGA layout,
    warp count and lanes per warp. Every other op stops them, such as pointer arithmetic, memory
    ops, `tt.dot` and `tt.broadcast`, and so does every block argument, including a loop-carried
    value. As Coalesce does, the pass caps that width by the load's extent along `order[0]` and by
    its elements per thread, and it rewrites the load only if the result is wider than the load's
    own width.
    A load whose pointer is a block argument (looking through the one `ttg.convert_layout` Coalesce
    inserts) keeps its width, and stores are never rewritten. `tt.descriptor_gather`,
    `tt.descriptor_scatter` and `tt.descriptor_reduce` do not contribute a width. The pass relies on
    `tritonintelgpu-remove-layout-conversions` to fold the `ttg.convert_layout` ops it adds.
  }];

  let options = [
    Option<"maxOrigins", "max-origins", "unsigned", /*default*/"16",
           "Maximum number of candidate loads (narrower than a descriptor "
           "load or store of the same shape and order) that may reach one "
           "value; past it the function is left unchanged. The default, 16, "
           "is a bound, not a tuned value">,
  ];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonIntelGPUOptimizeReductionLocality
    : Pass<"tritonintelgpu-optimize-reduction-locality", "mlir::ModuleOp"> {
  let summary = "Minimize number of reductions within sub-groups";

  let description = [{
    This pass performs layout conversions so `tt.reduce` operations resulting in
    sub-group reductions are converted to `tt.reshape`, `tt.reduce`, and
    `ttg.convert_layout` operations, e.g.:
    ```mlir
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [2, 2]}>
tt.func @test(%arg0: tensor<16x32xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> {
  %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
  ^bb0(%arg1: f32, %arg2: f32):
    %1 = arith.addf %arg1, %arg2 : f32
    tt.reduce.return %1 : f32
  }) : (tensor<16x32xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
  tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
}
    ```
    Is converted to:
    ```mlir
#blocked = #ttg.blocked<{sizePerThread = [1, 8, 2, 2, 1, 1, 1], threadsPerWarp = [16, 1, 1, 1, 1, 1, 1], warpsPerCTA = [1, 1, 1, 1, 1, 1, 1], order = [0, 1, 2, 3, 4, 5, 6]}>
#blocked1 = #ttg.blocked<{sizePerThread = [16, 1, 1, 1, 1], threadsPerWarp = [1, 8, 2, 1, 1], warpsPerCTA = [1, 1, 1, 1, 1], order = [0, 1, 2, 3, 4]}>
#blocked2 = #ttg.blocked<{sizePerThread = [16, 1, 1, 1], threadsPerWarp = [1, 16, 1, 1], warpsPerCTA = [1, 1, 1, 1], order = [0, 1, 2, 3]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
tt.func @test(%arg0: tensor<16x32xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>> {
  %0 = tt.reshape %arg0 efficient_layout : tensor<16x32xf32, #mma> -> tensor<16x8x2x2x1x1x1xf32, #blocked>
  %1 = "tt.reduce"(%0) <{axis = 2 : i32}> ({
  ^bb0(%arg1: f32, %arg2: f32):
    %9 = arith.addf %arg1, %arg2 : f32
    tt.reduce.return %9 : f32
  }) : (tensor<16x8x2x2x1x1x1xf32, #blocked>) -> tensor<16x8x2x1x1x1xf32, #ttg.slice<{dim = 2, parent = #blocked}>>
  %2 = "tt.reduce"(%1) <{axis = 4 : i32}> ({
  ^bb0(%arg1: f32, %arg2: f32):
    %9 = arith.addf %arg1, %arg2 : f32
    tt.reduce.return %9 : f32
  }) : (tensor<16x8x2x1x1x1xf32, #ttg.slice<{dim = 2, parent = #blocked}>>) -> tensor<16x8x2x1x1xf32, #ttg.slice<{dim = 4, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
  %3 = ttg.convert_layout %2 : tensor<16x8x2x1x1xf32, #ttg.slice<{dim = 4, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<16x8x2x1x1xf32, #blocked1>
  %4 = tt.reshape %3 efficient_layout : tensor<16x8x2x1x1xf32, #blocked1> -> tensor<16x16x1x1xf32, #blocked2>
  %5 = "tt.reduce"(%4) <{axis = 0 : i32}> ({
  ^bb0(%arg1: f32, %arg2: f32):
    %9 = arith.addf %arg1, %arg2 : f32
    tt.reduce.return %9 : f32
  }) : (tensor<16x16x1x1xf32, #blocked2>) -> tensor<16x1x1xf32, #ttg.slice<{dim = 0, parent = #blocked2}>>
  %6 = "tt.reduce"(%5) <{axis = 1 : i32}> ({
  ^bb0(%arg1: f32, %arg2: f32):
    %9 = arith.addf %arg1, %arg2 : f32
    tt.reduce.return %9 : f32
  }) : (tensor<16x1x1xf32, #ttg.slice<{dim = 0, parent = #blocked2}>>) -> tensor<16x1xf32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 0, parent = #blocked2}>}>>
  %7 = tt.reshape %6 efficient_layout : tensor<16x1xf32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 0, parent = #blocked2}>}>> -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked3}>>
  %8 = ttg.convert_layout %7 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
  tt.return %8 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
}
    ```
    The `tt.reshape` operation is a NOP so that the following `tt.reduce`
    operation performs a reduction within the work-item. Then,
    `ttg.convert_layout` performs the actual data movement to prevent
    within the sub-group reductions so that the following `tt.reduce` performs
    a reduction within the work-item again. Finally, we convert back to the
    original type. Note the order of the operations to go back to the original
    type is important: reshape to original shape and set an anchor for the
    layout conversion removal pass, and convert to original layout.

    Note this pass only supports `ttig.dpas` input layouts at the
    moment, but it should be easily extended.

    See pass implementation for more detailed implementation documentation.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonIntelGPURewriteStackPtr
    : Pass<"tritonintelgpu-rewrite-stack-ptr", "mlir::ModuleOp"> {
  let summary = "rewrite the getStackPointer for Intel by addressofOp replacement";

  let description = [{
    This pass rewrites the addressOfOps referring to the `global_smem` symbol,
    depending on how shared memory was allocated by the TritonIntelGPU to LLVM
    conversion:

    - statically (internal linkage): nothing to do, the address of `global_smem`
      is a valid shared memory base.
    - dynamically (external linkage): a shared memory pointer argument is
      appended to every kernel and the addressOfOps are replaced by it.

    In both cases, kernels not using shared memory (`ttg.shared` is 0) get a
    PoisonOp instead, as a zero sized array cannot be materialized in SPIR-V.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::gpu::intel::TritonIntelGPUDialect", "mlir::scf::SCFDialect",
    "mlir::arith::ArithDialect"
  ];
}

def TritonIntelGPUReduceVariableLiveness
    : Pass<"tritonintelgpu-reduce-variable-liveness", "mlir::ModuleOp"> {
  let summary = "Attempt to reduce the variable liveness";

  let description = [{
    This pass attempts to reduce the variable liveness
    by reducing the distance between loads and usage.

    A 2D operand load defined outside a loop and used inside it is sunk into the
    loop (leaving a prefetch behind at the original site) when the loop body's
    *peak* register pressure, as measured by RegisterPressureAnalysis, is at or
    above the per-lane GRF budget of the given GRF mode. The budget is the
    hardware thread's GRF size divided by "ttg.threads-per-warp", because the
    analysis weighs each live tensor by its per-work-item element count.

    For loads defined outside the loop the decision is per loop: once the loop
    is over budget every eligible one is sunk. Sinking trades one extra
    (prefetched, and so normally cache-resident) 2D block load per iteration for
    a shorter live range, which is only worth doing when the loop would
    otherwise spill. The pass does not model spill cost against reload cost, and
    does not take the loop trip count into account.

    A dot operand load inside the loop is sunk to its first use only if the
    pressure between the two, nested regions included, reaches the budget.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];

  let options = [
    Option<"grfMode", "grf-mode", "std::string", /*default*/"\"default\"",
           "GRF mode ('default', 'auto', '128', '256' or '512')">,
    Option<"disableInLoopSink", "disable-in-loop-sink", "bool",
           /*default*/"false",
           "Leave dot operand loads already inside a loop in place">,
  ];
}

def TritonIntelGPUCodeSinking
    : Pass<"tritonintelgpu-code-sinking", "mlir::ModuleOp"> {
  let summary = "Sink pure ops past a region-bearing op to their first use after the region";

  let description = [{
    Moves a pure (read-only or effect-free, non-volatile) operation defined
    before a region-bearing op (e.g. `scf.for`, `scf.while`, `scf.if`), whose
    results are never used inside the region, down to just before its first use
    after the region. This shortens the live range of a value that would
    otherwise be live across the entire region, reducing register pressure that
    competes with DPAS accumulators and A/B operand tiles. Loads (e.g. the
    SwiGLU bias loads of #7250) are the motivating case, but the transform
    applies to any pure op.

    An op is sunk only when: it is defined in the same block as and before the
    region-bearing op; it has no use inside the region (including uses that flow
    through `scf.yield` or as operands to the barrier op itself); every
    remaining use is strictly after the region; and there is no write side
    effect (including writes inside the region) on the path between the op and
    the sink point.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::scf::SCFDialect"];
}

def TritonIntelGPUAnnotateCacheControl
    : Pass<"tritonintelgpu-annotate-cache-control", "mlir::ModuleOp"> {
  let summary = "Annotate tt.load ops with .cg cache control unless reuse analysis indicates L1 reuse";
  let description = [{
    Sets `.cg` (L1UC_L3C) cache control on `tt.load` operations for which
    reuse analysis finds no evidence of L1 reuse: streaming / elementwise
    loads bypass L1 to avoid thrashing. Loads with reuse (typically GEMM
    operand loads) keep the default cache modifier, and loads with proven
    reuse may be promoted to EVICT_LAST. User-specified cache modifiers and
    eviction policies are never overridden.

    `.cg` on loads is always coherence-safe: it reads from the shared coherent
    L3 rather than the incoherent per-core L1. The filters below are
    cost-model heuristics that preserve L1 locality for loads likely to benefit
    from L1 reuse (e.g. matmul operand loads in complex kernels).

    The pass runs **after** `remove_layout_conversions`, so load-result
    encodings are stable. Reuse is decided by `ReuseAnalysis` on the load's
    result layout, not by its encoding kind:
      - spatial (`SpatialReuseAnalysis`): an axis of the result is shared by
        all warps (zero warp basis in the LinearLayout), e.g. the K axis of a
        DPAS dot operand broadcast across warps, or a dot_scaled scale
        operand. A layout with a single warp has no other subgroup to share
        with, so it reports no spatial reuse;
      - temporal (`TemporalReuseAnalysis`): an enclosing loop re-reads the
        same addresses (loop-invariant or overlapping per-iteration tiles).
    Loads whose lanes broadcast the same address are also left unannotated.

    To avoid unnecessary L1 bypass, loads are additionally skipped when their
    pointer root-traces to a kernel argument that falls into any of the
    following excluded cases (computed per `tt.FuncOp`):

      1. Read-write args: arguments that are both loaded and stored within the
         same function (producer/consumer scratch buffers where L1 reuse is
         likely beneficial).
      2. Atomic kernels: if the function contains any `tt.atomic_rmw` or
         `tt.atomic_cas`, every pointer-typed entry-block argument is
         conservatively excluded, even if only some of them are loaded.
         Atomic kernels often mix matmul operand loads with streaming loads;
         excluding all args avoids regressing matmul operand L1 reuse.
      3. Unresolved stores: if any `tt.store` has a pointer SSA chain that
         cannot be resolved to known roots, every pointer-typed entry-block
         argument is excluded (we cannot prove which args are written).
      4. Unresolved load pointer: if a `tt.load`'s own pointer SSA chain hits
         an op the pass does not whitelist, the load is skipped.
      5. Forward flow into excluded store: if the loaded value transitively
         feeds a `tt.store` whose destination resolves to an excluded arg, the
         load is skipped even if its own pointer is read-only. This is a
         defensive filter that may be redundant.

    Stores are intentionally left untouched: unlike loads, annotating stores
    with `.cg` on cross-kernel producer/consumer buffers (e.g. layer-norm
    backward partial-sum scratch) introduces data races — a true coherence
    concern.
  }];
  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::scf::SCFDialect"];
}

def TritonIntelGPULowerTo2DBlockLoad
    : Pass<"tritonintelgpu-lower-to-2d-block-load", "mlir::ModuleOp"> {
  let summary = "Lower loads to ttig.2d_block_load ops or tt.load";

  let description = [{
    Converts eligible `tt.load` and `tt.descriptor_load` operations into
    `ttig.2d_block_load` operations with decomposed surface parameters. This
    separates the decision to use 2D block I/O from the LLVM lowering mechanics.
    A `tt.load` that cannot be converted remains unchanged. A
    `tt.descriptor_load` that cannot be converted, or every one when the module
    lacks 2D block IO support, is lowered to a masked `tt.load` of a tensor of
    pointers; one with no valid lowering (e.g. divergent padding) is an error.
    After this pass every load is a 2D block load or a `tt.load`.
    `TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD=1` leaves those descriptor
    loads unchanged for the LLVM lowering instead.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::intel::TritonIntelGPUDialect"
  ];
}

def TritonIntelGPUCanonicalizePointers
    : Pass<"tritonintelgpu-canonicalize-pointers", "mlir::ModuleOp"> {
  let summary = "Canonicalize pointers: decompose tensor-pointer arithmetic "
                "into scalar-base + tensor-offset form";
  let description = [{
    Traces every tt.ptr-typed function argument through its transitive uses and
    decomposes tensor pointer arithmetic into a FatPtr{scalar_base,
    tensor_offset} pair. Uniform (scalar-extractable) parts of each offset are
    hoisted onto the scalar base pointer; only the non-uniform residual remains
    as the tensor offset. At load/store sites the pass materializes
    splat(scalar_base) + tensor_offset.

    This reduces register pressure for pointer-heavy kernels by replacing
    loop-carried tensor<Nx!tt.ptr> iter_args with scalar !tt.ptr iter_args.
  }];
  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::cf::ControlFlowDialect"
  ];
  let options = [
    Option<"enableLargeTensorPtrCanon", "enable-large-tensor-ptr-canon",
           "bool", /*default=*/"false",
           "Enable canonicalization for pointers to tensors larger than 2GB">
  ];
}

def TritonIntelGPULoopDistribute
    : Pass<"tritonintelgpu-loop-distribute", "mlir::ModuleOp"> {
  let summary = "Distribute dot operations in loops into separate loops";

  let description = [{
    Split an `scf.for` loop containing multiple `tt.dot` operations into
    separate loops, each containing a single `tt.dot`. Each resulting loop
    updates one accumulator instead of all of them, and holds fewer live
    2D block I/O descriptors, at the cost of re-loading the operands the
    dots shared and of running the loop body more than once.

    This is a *conditional* win, not an unconditional one: it pays off only
    when the accumulators of the fused loop do not fit in the register
    budget. When they already fit, the duplicated operand loads and the
    extra loop make this pass a net loss, so it is off by default
    (`TRITON_INTEL_ENABLE_LOOP_DISTRIBUTION`) and is exposed as an
    autotunable option instead.

    `use-cost-model` makes the pass distribute only the loops a
    profitability model accepts:

    ```
    distribute iff  sum(accumulator bytes of the loop's dots) / num_warps
                    >  grf_bytes_per_thread
    ```

    The threshold is the register-file size rather than a fitted constant:
    measurements on BMG show the spill onset moving by exactly 2x when the
    GRF budget doubles. `threads_per_warp` cancels out of the comparison, so
    the model needs only the dots' result types, `num-warps`, `grf-mode` and
    `max-grf-mode` -- no liveness analysis, and nothing that is unavailable
    this early in the pipeline.

    The model is deliberately *one-sided*: it only rejects loops whose
    accumulators already fit. It does not reject loops that exceed the
    budget by a large factor, even though distribution can lose there,
    because no upper bound is derivable -- at 8x the budget `grf_mode=256`
    still wins where `grf_mode=128` loses. It also misses wins at high
    `num_warps` where nothing spills; those depend on the runtime problem
    shape (which a compile-time pass cannot see: the same binary wins on one
    shape and loses on another), so they belong to autotuning instead.
    Empirically the model never rejects the best pass-off configuration of a
    kernel, i.e. gating never regresses autotuned code.

    Note that distribution does not eliminate the spill. Measurements on BMG
    show the spill size after distribution going either way -- smaller on
    some configurations, larger on others -- but never down to zero, while
    the loop still runs several times faster. Peak register pressure is not
    halved either: an accumulator produced by an earlier loop stays live
    across the later ones. The likely explanation is the smaller
    *per-iteration* working set -- each loop hot-loops over a single
    accumulator -- but that mechanism has not been confirmed directly, so do
    not use the spill size to decide whether this pass helped.

    Distributing a spilling loop also does not necessarily make it
    competitive; it mainly recovers a badly-chosen tiling. Reducing the tile
    size or raising `num_warps` so the fused loop fits is generally the
    better fix when those knobs are available.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::scf::SCFDialect"
  ];

  let options = [
    Option<"useCostModel", "use-cost-model", "bool", /*default*/"false",
           "Distribute only loops the profitability cost model accepts">,
    Option<"numWarps", "num-warps", "unsigned", /*default*/"4",
           "Number of warps the kernel is compiled for (cost model input)">,
    Option<"grfMode", "grf-mode", "std::string", /*default*/"\"default\"",
           "GRF mode: default, auto, or a GRF count (128, 160, 192, 256, 512) "
           "(cost model input)">,
    Option<"maxGRFMode", "max-grf-mode", "std::string", /*default*/"\"256\"",
           "Largest GRF count default and auto can escalate to (cost model "
           "input)">,
  ];
}

def TritonIntelGPURewriteDescriptorGatherScatter
    : Pass<"tritonintelgpu-rewrite-descriptor-gather-scatter", "mlir::ModuleOp"> {
  let summary = "Rewrite tt descriptor gather/scatter to ttig descriptor gather/scatter";

  let description = [{
    Rewrites `tt.descriptor_gather` and `tt.descriptor_scatter` operations to
    `ttig.descriptor_gather` and `ttig.descriptor_scatter` operations.
    This pass is intended to run after descriptor-to-pointer rewriting.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::gpu::intel::TritonIntelGPUDialect"
  ];
}

#endif // TRITON_INTEL_GPU_PASSES
