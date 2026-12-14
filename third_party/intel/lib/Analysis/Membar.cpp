#include "intel/include/Analysis/Membar.h"
#include "intel/include/Analysis/Utility.h"
#include "triton/Analysis/Membar/SmemModel.h"

namespace mlir::intel {
namespace {
triton::gpu::ConvertLayoutOp dynCastToSubGroupTranspose(Operation *op) {
  auto convertLayout = dyn_cast<triton::gpu::ConvertLayoutOp>(op);
  if (!convertLayout)
    return nullptr;

  if (!triton::gpu::intel::cvtIsSubGroupTranspose(
          convertLayout.getSrc().getType(),
          convertLayout.getResult().getType()))
    return nullptr;

  return convertLayout;
}

/// Check if `lhsOp` and `rhsOp` are safe to execute back-to-back sub-group
/// transpose layout conversions.
///
/// Sub-group transposes are implemented as follows:
///
/// - Each sub-group writes all the elements it is handling in a memory block
/// - Each sub-group reads all the elements it is handling from the same memory
/// region.
///
/// Data is never shared between sub-groups, and each lowering orders its own
/// sub-group's accesses (the block-write lowering by itself; the per-lane
/// SIMD32 lowering on 32-byte GRF targets, performSubGroupTranspose in
/// ConvertLayoutOpToLLVM.cpp, with sub-group barriers around its row loads), so
/// executing these operations back-to-back with no workgroup barrier in between
/// is safe.
bool areSafeToOverlapSubGroupTransposeOps(Operation *lhsOp, Operation *rhsOp) {
  // Check both are lowered to sub-group transpose operations.
  auto lhsTranspose = dynCastToSubGroupTranspose(lhsOp);
  if (!lhsTranspose)
    return false;
  auto rhsTranspose = dynCastToSubGroupTranspose(rhsOp);
  if (!rhsTranspose)
    return false;

  // Check the types of source and result are the same, i.e., we are expressing
  // the same kind of transposition.
  if (lhsTranspose.getSrc().getType() != rhsTranspose.getSrc().getType() ||
      lhsTranspose.getResult().getType() != rhsTranspose.getResult().getType())
    return false;

  // Check both have the same offset and thus these operation can be overlapped.
  return lhsTranspose->getAttr("allocation.offset") ==
         rhsTranspose->getAttr("allocation.offset");
}
} // namespace
bool membarFilter(const triton::membar::SMemAccess &source,
                  const triton::membar::SMemAccess &sink,
                  Allocation & /*allocation*/) {
  // For now, we only check these aren't layout conversions implemented as the
  // same sub-group transposition.
  assert(source.issuer && sink.issuer && "Expecting valid operations");
  return areSafeToOverlapSubGroupTransposeOps(source.issuer, sink.issuer);
}
} // namespace mlir::intel
