//===-- Passes.td - Intel TritonDialect passes definition --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_DIALECT_TRITON_INTEL_TRANSFORMS_PASSES
#define TRITON_DIALECT_TRITON_INTEL_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def TritonRewriteTensorDescriptorToPointer : Pass</*cli-arg*/"triton-intel-rewrite-tensor-descriptor-to-pointer", /*Op*/"mlir::ModuleOp"> {
  let summary = "Rewrite load/stores of tensor descriptors into pointer load/stores";
  let description = [{
    This pass rewrites tensor descriptor accesses into pointer semantics, generating the pointer/mask/other for each
    rewritten load/store. Accesses the backend lowers directly from the descriptor can stay native instead, with their
    `tt.make_tensor_descriptor`: loads and stores on a descriptor the pass can trace to its definition, and gathers
    admitted by the native-gather rules, which later become `ttig.descriptor_gather`. With
    TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_GATHER=1 the pass rewrites every gather. Scatters admitted by the
    native-scatter rules stay native too and later become `ttig.descriptor_scatter`; with
    TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_SCATTER=1 the pass rewrites every scatter.
  }];
  let options = [
    Option<"numWarps", "num-warps", "int32_t", /*default*/"4",
           "number of warps, which sizes a native descriptor gather's per-warp tile">,
    Option<"nativeGatherClasses", "native-gather-classes", "bool", /*default*/"true",
           "keep native descriptor gathers only in the measured tile classes">,
  ];

  let dependentDialects = ["mlir::triton::TritonDialect", "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonIntelRemoveMasks
    : Pass<"triton-intel-remove-masks", "mlir::ModuleOp"> {
  let summary = "Remove masks from tt.load and arith.select operations";

  let description = [{
    This pass attempts to remove the mask of tt.load operations and the
    condition of arith.select operations. Stores are not handled.
    If the masked operation is in a loop, the pass attempts to find a loop
    invariant condition equivalent to the mask condition, and then use it to
    version the loop.
    With TRITON_INTEL_SYMBOLIC_MASKS=1, the symbolic bounds prover decides the
    masks instead, with no fallback to the pattern-based validators; the
    versioning condition is then sufficient for the mask, not equivalent to it.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect"
  ];
}

def TritonIntelFuseReshape
    : Pass<"triton-intel-fuse-reshape", "mlir::ModuleOp"> {
  let summary = "Fuse tt.reshape operations into tensor-descriptor loads and stores";

  let description = [{
    This pass attempts to fuse a tt.reshape operation with a tt.descriptor_load operation.
    For example, given:
        %desc = tt.make_tensor_descriptor %base_ptr, [%s0, %s1, %s2], [%a, %b, %c]
                                          : !tt.tensordesc<1x512x64xf16>
        %load = tt.descriptor_load %desc[%x, %y, %z]
                                   : !tt.tensordesc<1x512x64xf16> -> tensor<1x512x64xf16>
        %A = tt.reshape %load : tensor<1x512x64xf16> -> tensor<512x64xf16>
        dot %A, ... : tensor<512x64xf16> x tensor<64x32xf16> -> tensor<512x32xf16>

    The transformation drops the reshape operation, and generates:
        %div = %a / %b
        %desc = tt.make_tensor_descriptor %base_ptr, [%s0 * %div + %s1, %s2], [%b, %c]
                                          : !tt.tensordesc<512x64xf16>
        %A = tt.descriptor_load %desc[%x * %div + %y, %z]
                                : !tt.tensordesc<512x64xf16> -> tensor<512x64xf16>
        dot %A, ... : tensor<512x64xf16> x tensor<64x32xf16> -> tensor<512x32xf16>

    Before fusing, a reshape that drops the leading unit dimension of a 3-dim tensor is moved
    up until it uses the tt.descriptor_load result directly, even without a dot user, in which
    case Combine rank-reduces the load instead. It crosses single-use elementwise operations,
    retyped in place, whose other tensor operands must be constants or splats, and tt.trans
    operations that keep dimension 0 in place; those operands and the tt.trans operations are
    rebuilt at rank 2. Inline asm, multi-result operations, and any operation or load carrying
    tt.contiguity, tt.divisibility or tt.constancy block the move.

    It also folds a tt.reshape that only prepends unit dimensions to a value of rank 2 or more
    into the tt.descriptor_store of its result, which then stores the value directly (a
    rank-reduced store):
        %r = tt.reshape %x : tensor<128x64xf16> -> tensor<1x128x64xf16>
        tt.descriptor_store %desc[%b, %y, %z], %r : !tt.tensordesc<1x128x64xf16>, tensor<1x128x64xf16>
    becomes:
        tt.descriptor_store %desc[%b, %y, %z], %x : !tt.tensordesc<1x128x64xf16>, tensor<128x64xf16>

    The same rank-reduced store is reached when elementwise operations (a cast, an epilogue) or
    tt.broadcast operations follow a tt.reshape or tt.expand_dims that prepends a unit dimension
    to a rank-2 value: those operations are retyped to rank 2 and the store takes their result.
    Their other tensor operands must be constants or splats, rebuilt at rank 2, or come from a
    tt.descriptor_load, in which case they get a reshape dropping the unit dimension that ends up
    folded into the load. Inline asm, multi-result operations, operations with other users, and
    tt.contiguity, tt.divisibility or tt.constancy on any of these operations block it.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect"
  ];
}

def TritonIntelStrideVersioning
    : Pass<"triton-intel-stride-versioning", "mlir::ModuleOp"> {
  let summary = "Version loops containing tensor descriptor loads if none of the strides is 1";

  let description = [{
    This pass versions loops that contain tt.descriptor_load on a tensor descriptor, if none of the descriptor strides is 1.
    For example, given:

    %cst = arith.constant ...
    %desc = tt.make_tensor_descriptor %base, [%s0, %s1], [%cst, %b]
            : !tt.tensordesc<512x64xf16>
    scf.for ... {
      %load = tt.descriptor_load %desc[%x, %y]
              : !tt.tensordesc<512x64xf16> -> tensor<512x64xf16>
      ...
    }

    The transformation creates:

    %desc = tt.make_tensor_descriptor %base, [%s0, %s1], [%a, %b]
            : !tt.tensordesc<512x64xf16>
    %desc' = tt.make_tensor_descriptor %base, [%s0, %s1], [%a, 1]
             : !tt.tensordesc<512x64xf16>
    if (%b == 1)
      scf.for ... {
        %load = tt.descriptor_load %desc'[%x, %y]
                : !tt.tensordesc<512x64xf16> -> tensor<512x64xf16>
        ...
      }
    else
      scf.for ... {
        %load = tt.descriptor_load %desc[%x, %y]
                : !tt.tensordesc<512x64xf16> -> tensor<512x64xf16>
        ...
      }
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect"
  ];
}

def TritonIntelDescriptorVersioning
    : Pass<"triton-intel-descriptor-versioning", "mlir::ModuleOp"> {
  let summary = "Version persistent tensor-descriptor loops on a runtime row length so the 2D-block fast path can fire";

  let description = [{
    Versions a persistent `scf.while` tile loop on the runtime row length of a
    tensor descriptor that `MaterializeBlockPointer` must prove divisible by the
    surface-width granularity (2 for fp16) at compile time to enable the
    2D-block fast path.

    In grouped GEMM the row length is a runtime `gk = tl.load(...)`, so the gate
    cannot prove it divisible. Clone the persistent loop under `if (gk % d == 0)`
    and rewrite the then-branch row length to `(gk / d) * d` (== gk under the
    predicate, and structurally divisible so the gate fires); the else-branch
    keeps the runtime `gk` for the correct gather path:

       %a  = tt.make_tensor_descriptor %base, [%gm, %gk], [%lda, 1]
       %a' = tt.make_tensor_descriptor %base, [%gm, (%gk / 2) * 2], [%lda, 1]
       if (%gk % 2 == 0) scf.while ... { scf.for ... { ...%a'... } }
       else              scf.while ... { scf.for ... { ...%a...  } }
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect"
  ];
}

def TritonIntelSimplifySignedArithmetic
    : Pass<"triton-intel-simplify-signed-arithmetic", "mlir::ModuleOp"> {
  let summary = "Simplify signed arithmetic ops by converting to unsigned when operands are non-negative";

  let description = [{
    Converts signed arithmetic operations (remsi, divsi) to their unsigned
    equivalents when operands are provably non-negative. This enables simpler
    code generation (e.g., power-of-2 remainder becomes bitwise AND, division
    becomes logical shift right).

    Conversions:
    - arith.remsi -> arith.remui (when dividend >= 0, divisor > 0)
    - arith.divsi -> arith.divui (when dividend >= 0, divisor > 0)

    Sources of non-negative values:
    - tt.get_program_id (always [0, 2^31-1])
    - tt.get_num_programs (always [1, 2^31])
    - tt.make_range(start, end) with start >= 0
    - Non-negative integer constants
    - arith.addi/muli of non-negative operands
    - arith.divsi/divui/remui with non-negative dividend and positive divisor
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect"
  ];
}

def TritonIntelLoopInvariantCodeMotion
    : Pass<"triton-intel-licm", "mlir::ModuleOp"> {
  let summary = "Core's triton-licm, leaving ops marked tt.no_licm in their loop and loads the loop may clobber";
  let description = [{
    A copy of core's triton-licm (lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp) that does not move
    an op carrying the `tt.no_licm` attribute out of its loop. TritonIntelGPUHoistLayoutConversions stamps that
    attribute on the layout conversions it decides to leave in place. A load leaves its loop only when
    mayClobberGlobalRead reports no op in the loop that may change what it reads.
  }];
  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonIntelGPUFoldTrueCmpI
    : Pass<"triton-intel-fold-true-cmpi", "mlir::ModuleOp"> {
  let summary = "Fold provably true/false arith.cmpi to constants";
  let description = [{
    Uses integer range analysis to fold arith.cmpi comparisons that are
    provably always true or always false into constant values. Cleans up
    dead branches created by RemoveMasks loop versioning.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def TritonIntelGPUPrepareIfCombining
    : Pass<"triton-intel-prepare-if-combining", "mlir::triton::FuncOp"> {
  let summary = "Move ops between scf.if pairs to enable combining";
  let description = [{
    Moves operations from between scf.if pairs that share the same condition
    (the pass first runs CSE on the whole function, so guards computed by
    identical expressions are the same value), enabling canonicalization to
    combine them into a single scf.if.
    Pure operations that do not depend on the first if are moved above it; the
    others are copied into both of its branches when the condition is uniform
    across the program. An operation containing an scf.if is never copied.
  }];
  let options = [
    Option<"maxClonedOps", "max-cloned-ops", "unsigned", /*default*/"32",
           "maximum source operations cloned per if pair, including nested ones">,
  ];
  let dependentDialects = ["mlir::scf::SCFDialect"];
}

def TritonIntelReassociateDotScale
    : Pass<"triton-intel-reassociate-dot-scale", "mlir::ModuleOp"> {
  let summary = "Reassociate a scalar scale across a dot to enable hoisting";
  let description = [{
    Rewrites `scale * tt.dot(a, b, 0)` into `tt.dot(scale * a, b, 0)` (or scaling
    `b` instead), when `scale` is a uniform scalar broadcast. This is a
    floating-point reassociation that changes rounding, so it only fires when
    fast-math is enabled. The rewrite is applied only when it exposes a loop
    invariant code motion opportunity: the dot must be inside a loop, the dot
    itself loop-variant, the scalar and the chosen operand loop-invariant, and
    the other operand loop-variant. After the rewrite the scaled operand is
    hoisted out of the loop by `triton-intel-licm`.

    The transformation requires a zero accumulator: the algebra
    `c * (a @ b) = (c * a) @ b` only holds when the dot accumulator is zero.

    The rewrite is floating-point only by design. The reassociation is
    algebraically valid for integer dots, but scaling a narrow integer DPAS
    operand (i8/u8/i4) overflows, and widening it to avoid overflow defeats the
    integer DPAS lowering this rewrite is meant to preserve.
  }];
  let options = [
    Option<"fastMath", "fast-math", "bool", /*default*/"false",
           "enable the fast-math-gated reassociation">,
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect"
  ];
}

def TritonIntelOptimizeLoadMasks
    : Pass<"triton-intel-optimize-load-masks", "mlir::ModuleOp"> {
  let summary = "Reduce masked-load work using the conditions selects carry";

  let description = [{
    Removes memory reads that Inductor-generated kernels perform but do not
    need.

    Inductor typically asks "is this index in range?" twice -- once as the mask
    of a `tt.load`, once as an `arith.select` on the loaded value afterwards --
    and emits the two independently. Two costs follow, and a kernel may show
    either alone: the same addresses are read twice under masks differing only
    by a condition the select already establishes, and a read fetches lanes
    whose values a downstream select discards. Neither is visible to CSE, which
    compares mask operands for identity, or to canonicalization, which has no
    rule relating a select's condition to a nearby load's mask.

    This pass relates the two -- what LLVM's GVN does for a conditional branch
    (`propagateEquality`), applied to the branch-free form Triton emits. On the
    lanes an arm decides, the select's condition holds (true arm) or does not
    (false arm), and the rule that pays off is that `%c & %w` is just `%w` in
    the true arm of `select %c`, and false in the false arm.

    Weakening a mask lets a load coincide with one already present:

        %cst = arith.constant dense<0.000000e+00>
        %m   = arith.andi %c, %w
        %v0  = tt.load %ptr, %w
        %v1  = tt.load %ptr, %m, %cst
        %r   = arith.select %c, %v1, %v0

    `%v1` is observed only where `%c` holds, and there `%m` is `%w`, so `%v1` is
    `%v0`. The arm's use is redirected to `%v0`; `%v1` and the select are then
    dead and the pass erases them, leaving one predicated read where there were
    two. This needs the two loads to agree on their masked-off lanes -- an
    absent `other` counts as zero -- and nothing that writes memory in between.

    Strengthening a mask stops a load reading lanes nothing observes. Following
    a load's single-use chain through pure elementwise operations and selects:

        %v = tt.load %ptr, %w, %cst
        %r = arith.select %c, %v, %z

    `%v` is read only where `%c` holds, so the mask becomes `%w & %c` -- and
    `%w & !%c` for the false arm. The condition usually sits after the load and
    is hoisted above it when the mask arithmetic that computes it can be moved.
    Where the strengthened mask is provably false the load contributes only its
    `other` on every lane observed, so it is dropped outright; that applies at
    any rank, whereas ANDing a routinely data-dependent condition into the mask
    of a load of rank 2 or more would cost the `ttig.block_io` tile a later pass
    grants on the strength of the mask's per-dimension constancy, so that
    rewrite is limited to rank < 2. It is also skipped for a vector that is
    broadcast into a tile (`tt.expand_dims`, or a `tt.reshape` adding a unit
    dimension), as a workaround for an IGC crash (#8788, #9408).

    Only strengthening may be applied to an existing load's mask: it reads a
    subset of what the load already read, so it can neither fault nor change an
    observed value, where weakening one would read addresses the program never
    read. The reuse direction therefore never edits a mask; it only redirects a
    use to a load already present.

    Reuse runs first, because dropping an unobserved load would retire one reuse
    would have retired anyway, and because reuse gives the load it keeps an extra
    consumer -- narrowing first would forfeit the reuse and see fewer loads as
    unobserved. A clean-up runs in between: reuse can duplicate the operations
    between a load and the select arm it feeds, and until those are unified the
    load has several consumers and the single-use walk cannot reach the
    condition on the far end.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect"
  ];
}

#endif // TRITON_DIALECT_TRITON_INTEL_TRANSFORMS_PASSES
