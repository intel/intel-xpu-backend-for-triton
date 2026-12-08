// Core's triton-licm, except that ops marked tt.no_licm stay in their loop and
// a tt.load leaves its loop unless an op in the loop may clobber it
// (AliasAnalysis::mayClobber).
// clang-format off
// copied-from: lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp
// copied-from-sha256: c4cbd027766c8787f7cd827afd2c7ebeebbdb7147062c0931249997fd61e3757
// clang-format on
#include "intel/include/Analysis/AliasAnalysis.h"
#include "intel/include/Dialect/Triton/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/Support/Debug.h"

namespace mlir::triton::intel {

#define GEN_PASS_DEF_TRITONINTELLOOPINVARIANTCODEMOTION
#include "intel/include/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-intel-licm"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

class LoopInvariantCodeMotionPass
    : public impl::TritonIntelLoopInvariantCodeMotionBase<
          LoopInvariantCodeMotionPass> {

  bool isLICMDisabled(LoopLikeOpInterface loopLike) {
    auto loopMD = loopLike->getAttrOfType<LLVM::LoopAnnotationAttr>(
        LLVM::LoopAnnotationAttr::name);
    if (!loopMD)
      return false;

    auto licmMD = loopMD.getLicm();
    if (!licmMD)
      return false;

    auto disable = licmMD.getDisable();
    return disable && disable.getValue();
  }

  bool isMemoryEffectFreeOrOnlyRead(Operation *op) {
    std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
        getEffectsRecursively(op);
    if (!effects)
      return false;
    return llvm::all_of(*effects,
                        [&](const MemoryEffects::EffectInstance &effect) {
                          return isa<MemoryEffects::Read>(effect.getEffect());
                        });
  }

  void runOnOperation() override {
    // Walk through all loops in a function in innermost-loop-first order.
    // This way, we first LICM from the inner loop, and place the ops in the
    // outer loop, which in turn can be further LICM'ed.
    getOperation()->walk([&](LoopLikeOpInterface loopLike) {
      if (isLICMDisabled(loopLike))
        return;
      // Whether an op in the loop may clobber a read at an unknown address.
      // Hoisting cannot change it: only effect-free ops and non-volatile reads
      // (none of which mayClobber reports) leave the loop.
      std::optional<bool> loopMayClobber;
      moveLoopInvariantCode(
          loopLike.getLoopRegions(),
          // isDefinedOutsideOfRegion
          [&](Value value, Region *region) {
            return loopLike.isDefinedOutsideOfLoop(value);
          },
          // shouldMoveOutOfRegion
          [&](Operation *op, Region *region) {
            if (op->hasAttr("tt.no_licm"))
              return false;
            auto loadOp = dyn_cast<LoadOp>(op);
            if (!loadOp)
              return isSpeculatable(op) && isMemoryEffectFree(op);
            // Only a load the loop does not feed is hoisted; testing that
            // first keeps the loop walk in mayClobber to those loads.
            if (!llvm::all_of(op->getOperands(), [&](Value v) {
                  return loopLike.isDefinedOutsideOfLoop(v);
                }))
              return false;
            if (!isMemoryEffectFreeOrOnlyRead(op))
              return false;
            if (!loopMayClobber)
              loopMayClobber =
                  AliasAnalysis::mayClobber(loopLike.getOperation(), Value());
            return !*loopMayClobber;
          },
          // moveOutOfRegion
          [&](Operation *op, Region *) {
            // Create the new mask for load op.
            if (auto loadOp = dyn_cast<LoadOp>(op)) {
              IRRewriter rewriter(loopLike);
              Location loc = loopLike->getLoc();
              Value cond;
              if (auto forOp = dyn_cast<scf::ForOp>(loopLike.getOperation())) {
                cond = arith::CmpIOp::create(
                    rewriter, loc, arith::CmpIPredicate::slt,
                    forOp.getLowerBound(), forOp.getUpperBound());
              } else if (auto whileOp =
                             dyn_cast<scf::WhileOp>(loopLike.getOperation())) {
                // TODO: Support Load Op hoisting for while loop.
                return;
              } else {
                return;
              }
              Value newMask = getPredMask(rewriter, loadOp.getPtr().getType(),
                                          loadOp.getMask(), cond);
              loadOp.getMaskMutable().assign(newMask);
            }
            loopLike.moveOutOfLoop(op);
          });
    });
  }
};

} // namespace mlir::triton::intel
