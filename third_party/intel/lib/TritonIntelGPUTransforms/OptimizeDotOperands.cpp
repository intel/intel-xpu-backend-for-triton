#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include <optional>

#define DEBUG_TYPE "tritonintelgpu-optimize-dot-operands"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUOPTIMIZEDOTOPERANDS
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

namespace {

// Move a convert_layout to a dot operand above the tt.trans of a 2D block IO
// descriptor load, so the transpose stays a register relabeling that
// LowerTo2DBlockLoad folds into a transposed 2D block load:
//   %t = tt.trans %load
//   %b = ttg.convert_layout %t : -> #dot
// into:
//   %c = ttg.convert_layout %load : -> trans(#dot)
//   %b = tt.trans %c : -> #dot
void moveConvertAboveTrans(ModuleOp moduleOp) {
  if (!moduleOp->hasAttr(
          ttgi::TritonIntelGPUDialect::getSupport2DBlockIOAttrName()))
    return;

  SmallVector<ttg::ConvertLayoutOp> cvtOps;
  moduleOp.walk([&](ttg::ConvertLayoutOp cvtOp) { cvtOps.push_back(cvtOp); });
  for (ttg::ConvertLayoutOp cvtOp : cvtOps) {
    if (!cvtOp->hasOneUse() ||
        !isa<tt::DotOp, tt::DotScaledOp>(*cvtOp->getUsers().begin()))
      continue;
    auto dotEnc =
        dyn_cast<ttg::DotOperandEncodingAttr>(cvtOp.getType().getEncoding());
    auto transOp = cvtOp.getSrc().getDefiningOp<tt::TransOp>();
    if (!dotEnc || !transOp || !transOp->hasOneUse() ||
        !ttgi::isInnerDimsTranspose(transOp.getOrder()))
      continue;
    auto loadOp = transOp.getSrc().getDefiningOp<tt::DescriptorLoadOp>();
    if (!loadOp || !loadOp->hasOneUse() ||
        !loadOp->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName()))
      continue;

    Attribute srcEnc;
    auto inferLayout =
        cast<tt::DialectInferLayoutInterface>(&dotEnc.getDialect());
    if (failed(inferLayout->inferTransOpEncoding(
            dotEnc, cvtOp.getType().getShape(), transOp.getOrder(), srcEnc,
            cvtOp.getLoc())))
      continue;

    OpBuilder builder(cvtOp);
    auto newCvtOp = ttg::ConvertLayoutOp::create(
        builder, cvtOp.getLoc(), loadOp.getType().cloneWithEncoding(srcEnc),
        loadOp.getResult());
    auto newTransOp =
        tt::TransOp::create(builder, transOp.getLoc(), cvtOp.getType(),
                            newCvtOp.getResult(), transOp.getOrder());
    cvtOp.replaceAllUsesWith(newTransOp.getResult());
    cvtOp.erase();
    transOp.erase();
  }
}

} // namespace

class TritonIntelGPUOptimizeDotOperandsPass
    : public ttgi::impl::TritonIntelGPUOptimizeDotOperandsBase<
          TritonIntelGPUOptimizeDotOperandsPass> {

public:
  using ttgi::impl::TritonIntelGPUOptimizeDotOperandsBase<
      TritonIntelGPUOptimizeDotOperandsPass>::
      TritonIntelGPUOptimizeDotOperandsBase;

  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    moveConvertAboveTrans(moduleOp);
    assert(succeeded(verify(moduleOp)) && "Module verification failed");
  }
};
