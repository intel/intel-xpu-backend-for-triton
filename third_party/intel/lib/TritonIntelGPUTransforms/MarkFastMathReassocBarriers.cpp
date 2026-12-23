#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUMARKFASTMATHREASSOCBARRIERS
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

namespace {

// Whether the result of \p op reaches anything other than a DPAS dot, directly
// or through layout conversions and shared memory. A dot with another layout
// lowers to multiply-adds. A local_store is not followed (the loads of its
// buffer are not tracked), so it counts as a multiply, as does a value carried
// out of a loop or a function.
bool reachesNonDPASUse(tt::FpToFpOp op) {
  SmallVector<Value> worklist{op.getResult()};
  while (!worklist.empty()) {
    Value val = worklist.pop_back_val();
    for (Operation *user : val.getUsers()) {
      if (isa<tt::DotOp>(user)) {
        auto resultTy = cast<RankedTensorType>(user->getResult(0).getType());
        if (isa<ttgi::DpasEncodingAttr>(resultTy.getEncoding()))
          continue;
        return true;
      }
      // A dealloc of a buffer does no arithmetic.
      if (isa<ttg::LocalDeallocOp>(user))
        continue;
      if (!isa<ttg::ConvertLayoutOp, ttg::LocalAllocOp, ttg::LocalLoadOp>(user))
        return true;
      llvm::append_range(worklist, user->getResults());
    }
  }
  return false;
}

class TritonIntelGPUMarkFastMathReassocBarriersPass
    : public ttgi::impl::TritonIntelGPUMarkFastMathReassocBarriersBase<
          TritonIntelGPUMarkFastMathReassocBarriersPass> {
public:
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    StringRef name =
        ttgi::TritonIntelGPUDialect::getFastMathReassocBarrierAttrName();
    bool fastMath =
        mod->hasAttr(ttgi::TritonIntelGPUDialect::getFastMathAttrName());
    Builder builder(mod.getContext());
    mod.walk([&](tt::FpToFpOp op) {
      // An upcast to f32 (through f16) feeds f32 multiplies, where 256 * s
      // does not overflow.
      bool barrier =
          fastMath &&
          isa<Float8E4M3FNType>(getElementTypeOrSelf(op.getSrc().getType())) &&
          getElementTypeOrSelf(op.getType()).isF16() && reachesNonDPASUse(op);
      if (barrier)
        op->setAttr(name, builder.getUnitAttr());
      else
        op->removeAttr(name);
    });
  }
};

} // namespace
