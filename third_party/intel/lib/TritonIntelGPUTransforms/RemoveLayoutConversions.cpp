// clang-format off
// copied-from: lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
// copied-from-sha256: d0cde776ac0d9789c0552df9ca2d0b7dbd149e7178c03c9b4c97917b27a78b20
// clang-format on
#include "intel/include/Utils/GetEnv.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"

#include "intel/include/Analysis/Utility.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/Sys/GetEnv.h"
#include <deque>

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUREMOVELAYOUTCONVERSIONS
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

#define DEBUG_TYPE "tritonintelgpu-remove-layout-conversions"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace {

// Utility function for cloning elementwise operations
Operation *cloneElementwiseImpl(
    OpBuilder &rewriter, Operation *op, Attribute encoding,
    std::function<Attribute(Operation *, Attribute)> inferSrcEncoding,
    std::function<Value(Value, Attribute)> getValueAs) {
  Operation *newOp = rewriter.clone(*op);

  Attribute operandEnc = inferSrcEncoding(op, encoding);
  assert(operandEnc ||
         op->getNumOperands() == 0 && "invalid new operand encoding");

  for (OpOperand &operand : op->getOpOperands())
    newOp->setOperand(operand.getOperandNumber(),
                      getValueAs(operand.get(), operandEnc));

  for (unsigned i = 0, e = op->getNumResults(); i < e; ++i) {
    auto origType = dyn_cast<RankedTensorType>(op->getResult(i).getType());
    if (!origType)
      continue;
    RankedTensorType newType = origType.cloneWithEncoding(encoding);
    newOp->getResult(i).setType(newType);
  }
  return newOp;
}

void rewriteGenericOpInPlaceImpl(
    Operation *op, Attribute encoding,
    std::function<Attribute(Operation *, Attribute)> inferSrcEncoding,
    std::function<Value(Value, Attribute)> getValueAs,
    std::function<void(Value, Attribute)> setEncodingInPlace) {

  Attribute operandEnc = inferSrcEncoding(op, encoding);
  assert(operandEnc ||
         op->getNumOperands() == 0 && "invalid new operand encoding");

  for (OpOperand &operand : op->getOpOperands())
    op->setOperand(operand.getOperandNumber(),
                   getValueAs(operand.get(), operandEnc));

  for (Value result : op->getResults()) {
    auto tensorType = dyn_cast<RankedTensorType>(result.getType());
    if (!tensorType)
      continue;
    setEncodingInPlace(result, encoding);
  }
}

Value getValueAsImpl(
    Value value, Attribute encoding,
    std::function<Value(Value, Attribute)> getRewrittenValue,
    std::function<void(Value, Attribute, Value)> cacheRewrittenValue) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType())) {
    Value rewrittenValue = getRewrittenValue(value, encoding);
    if (cast<RankedTensorType>(rewrittenValue.getType()).getEncoding() ==
        encoding)
      return rewrittenValue;
    OpBuilder rewriter(value.getContext());
    rewriter.setInsertionPointAfterValue(rewrittenValue);
    auto tmpType = tensorType.cloneWithEncoding(encoding);
    Value converted = ttg::ConvertLayoutOp::create(rewriter, value.getLoc(),
                                                   tmpType, rewrittenValue);
    cacheRewrittenValue(value, encoding, converted);
    return converted;
  }
  return value;
}

void eraseUnusedOps(SetVector<Operation *> &opsToDelete) {
  for (Operation *op : llvm::reverse(opsToDelete))
    if (op->getUsers().empty())
      op->erase();
}

// Erase the trivially dead ops in `funcOp`. Ops with regions are kept, so no
// queued op can be erased along with its parent.
static void eraseTriviallyDeadOps(tt::FuncOp funcOp) {
  auto isDead = [](Operation *op) {
    return op->getNumRegions() == 0 && isOpTriviallyDead(op);
  };
  SetVector<Operation *> worklist;
  funcOp.walk([&](Operation *op) {
    if (isDead(op))
      worklist.insert(op);
  });
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    SmallVector<Operation *> producers;
    for (Value operand : op->getOperands())
      if (Operation *defOp = operand.getDefiningOp())
        producers.push_back(defOp);
    op->erase();
    for (Operation *defOp : producers)
      if (isDead(defOp))
        worklist.insert(defOp);
  }
}

// Return the distinct DPAS result encodings of the tt.dot ops in `funcOp`, in
// walk order.
static SmallVector<ttgi::DpasEncodingAttr>
collectDotDpasEncodings(tt::FuncOp funcOp) {
  SmallVector<ttgi::DpasEncodingAttr> encodings;
  funcOp.walk([&](tt::DotOp dotOp) {
    auto dpas = dyn_cast<ttgi::DpasEncodingAttr>(dotOp.getType().getEncoding());
    if (dpas && !llvm::is_contained(encodings, dpas))
      encodings.push_back(dpas);
  });
  return encodings;
}

// -----------------------------------------------------------------------------
//
// -----------------------------------------------------------------------------

// The current algorithm works by analyzing the IR and doing a one-shot rewrite
// based on the analysis. The algorithm is as follows.
//
// 1. Find all the anchor ops. These are ops that have a layout we want to
//    preserve.
//
// 2. For each anchor, propagate its layout to all its descendants.
//    An op can have multiple ancestors that are anchors, so at this stage an op
//    may have multiple layouts associated with it.
//
// 3. Resolve conflicts by deciding which of the multiple layouts the op should
//    keep, inserting convert-layout ops to resolve conflicts.  After this
//    stage, each value has only one layout associated with it.
//
// 4. Rewrite the IR by walking the function in dominance order. Since we
//    assume the IR is structured we just need to process the regions in the
//    correct order. For each op, rewrite it using the layout decided by the
//    analysis phase.
class LayoutPropagation {
public:
  // Structure to keep track of the layout associated to a value.
  struct LayoutInfo {
    LayoutInfo(Attribute encoding) { encodings.insert(encoding); }
    LayoutInfo() {}
    llvm::SmallSetVector<Attribute, 8> encodings;
  };
  LayoutPropagation(tt::FuncOp F)
      : funcOp(F), dotDpasEncodings(collectDotDpasEncodings(F)) {}
  // Find the anchor ops and set their layout in the data structure.
  void initAnchorLayout();
  // Recursively Propagate the layout to all the users of the anchor ops until
  // we reach a fix point.
  void propagateLayout();
  // Add layouts given in `Info` to the uses of `value`.
  SmallVector<Value> propagateToUsers(Value value, LayoutInfo &info);
  // Like inferDstEncoding, but a reshape result whose #linear equals a dot's
  // DPAS layout gets that DPAS encoding, which resolveConflicts prefers.
  Attribute inferDstEncodingPreferDpas(Operation *op, Attribute encoding) const;
  // Set the encoding to all the values and fill out the values with new layout
  // in `changed`.
  void setEncoding(ValueRange values, LayoutInfo &info,
                   SmallVector<Value> &changed, Operation *op);
  // Resolve cases where a value has multiple layouts associated to it.
  void resolveConflicts();
  // Rewrite the IR for the full module.
  void rewrite();
  // Rewrite the IR for a region.
  void rewriteRegion(Region &R);
  // Rewrite an op based on the layout picked by the analysis.
  void rewriteOp(Operation *op);
  // Rewrite a for op based on the layout picked by the analysis.
  void rewriteForOp(scf::ForOp forOp);
  void rewriteWhileOp(scf::WhileOp whileOp);
  void rewriteIfOp(scf::IfOp ifOp);
  void rewriteYieldOp(scf::YieldOp yieldOp);
  void rewriteConditionOp(scf::ConditionOp conditionOp);
  void rewriteReduceToScalar(Operation *reduceOp);
  void rewriteAssertOp(tt::AssertOp assertOp);
  bool rewriteStoreOp(tt::StoreOp storeOp);
  bool rewriteDescriptorStoreOp(tt::DescriptorStoreOp storeOp);
  bool rewriteDescriptorScatterOp(ttgi::DescriptorScatterOp scatterOp);
  Attribute getEncodingBeforeRewrite(Value value) const;
  void setEncodingInPlace(Value value, Attribute encoding);
  void rewriteGenericOpInPlace(Operation *op, Attribute encoding);
  // Return the mapped value in the given encoding. This will insert a convert
  // if the encoding is different than the encoding decided at resolve time.
  Value getValueAs(Value value, Attribute encoding);
  // Dump the current stage of layout information.
  void dump();

private:
  // map from value to layout information.
  llvm::MapVector<Value, LayoutInfo> layouts;
  // original encodings of tensor values rewritten in place.
  DenseMap<Value, Attribute> originalEncodings;
  tt::FuncOp funcOp;
  // candidates for inferDstEncodingPreferDpas.
  SmallVector<ttgi::DpasEncodingAttr> dotDpasEncodings;
};

class LayoutRematerialization {
public:
  LayoutRematerialization(tt::FuncOp F,
                          DenseMap<std::pair<Type, Attribute>, int64_t> &cache)
      : funcOp(F), convertCostCache(cache) {}

  // Map the original value to the remat'ed one.
  void addRematValue(Value old, Attribute encoding, Value newV);
  // Get the remat'ed value in the given encoding, if one already exists and
  // is different then the layout conversion root.
  Value getRematValue(Value value, Attribute encoding) const {
    return rematMapping.lookup({value, encoding});
  }

  void cleanup();
  bool backwardRematerialization();
  void backwardRematerialization(ttg::ConvertLayoutOp convertOp);
  // TODO: Merge the three hoistConvert*(); functions as they are duplicate code
  bool hoistConvertDotOperand();
  void hoistConvertDotOperand(ttg::ConvertLayoutOp convertOp);
  bool hoistConvertOnTopOfExtOrBroadcast();
  void hoistConvertOnTopOfExtOrBroadcast(ttg::ConvertLayoutOp convertOp);
  bool hoistConvertIntoConditionals();
  void hoistConvertIntoConditionals(ttg::ConvertLayoutOp convertOp);
  void foldDotOperandConvertsIntoLoads();
  void rewriteSlice(
      SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
      const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      ttg::ConvertLayoutOp convertOp, IRMapping &mapping,
      const DenseMap<OpOperand *, Attribute> &yieldConversions = {});
  void rewriteSlice(
      SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
      const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      ttg::ConvertLayoutOp convertOp);
  // Any value that has an existing rematerialization for all of its uses will
  // have that rematerialization inserted in `existingRemats`, and will not
  // have its operands traversed for inclusion in `slice`.
  // A use it does not dominate records a null entry, which later accepts
  // do not overwrite, so one such use disables reuse in either visit order.
  LogicalResult getConvertBackwardSlice(
      OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
      DenseMap<Value, Attribute> &layout,
      DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      std::function<bool(Operation *)> stopPropagation);

  LogicalResult getRematerializableSlice(
      OpOperand &root, Attribute rootEncoding, SetVector<Value> &sliceArg,
      DenseMap<Value, Attribute> &layoutArg,
      DenseMap<std::pair<Value, Attribute>, Value> &existingRematsArg,
      std::function<bool(Operation *)> stopPropagation = nullptr);

private:
  LogicalResult rematerializeUpToAnchors(ttg::ConvertLayoutOp convertOp);

  /**
  Forward propagate a rematerialized value to its users.
  This is needed to clean up the IR after backward rematerialization. For
  example, if we have a convert layout op that converts from layout A to layout
  B, and we backward propagate it through an expression, we will end up with two
  versions of the same expression with different layouts. The forward
  propagation will propagate the rematerialized value with layout B to the users
  of the original expression with layout A, and clean up the original expression
  if it is no longer used.

  Example:

   ┌─┐ // layout A
   └┬┘
    ├───────┐
    │      ┌┴┐ // cvt_layout (A->B)
    │      └┬┘
   ┌┴┐     ┌┴┐ // Uses layout B
   └─┘     └─┘

  After backward propagating layout B through the convert layout op, the
  original expression is going to be duplicated (to use layout B), and the
  cvt_layout operation is rendered useless. The original expression using layout
  A however is still used.

  ┌─┐ // layout A          ┌─┐ // layout B
  └┬┘                      └┬┘
   ├───────┐                │
   │      ┌┴┐ // cvt_layout |
   │      └─┘               │
   │       ┌────────────────┘
  ┌┴┐     ┌┴┐ // Uses layout B
  └─┘     └─┘

  In order to eliminate the original expression we need to forward propagate the
  rematerialized value to clean up the IR as what we did in forward layout
  propagation. After forward propagating the rematerialized value, the original
  expression is no longer used and can be deleted.

  ┌─┐ // layout A          ┌─┐ // layout B
  └┬┘                      └┬┘
   └───────┐                │
          ┌┴┐ // cvt_layout │
          └─┘               │
   ┌───────┬────────────────┘
  ┌┴┐     ┌┴┐ // both use layout B
  └─┘     └─┘

  */
  void setEncoding(DenseMap<Value, Attribute> &values, ValueRange ops,
                   Attribute &layout, SmallVector<Value> &changed,
                   Operation *op);
  SmallVector<Value> propagateToUsers(DenseMap<Value, Attribute> &values,
                                      Value value, Attribute &layout);
  void propagateLayout(DenseMap<Value, Attribute> &values);
  Value getValueAs(Value value, Attribute encoding, Operation *user);
  Operation *cloneElementwise(OpBuilder &rewriter, Operation *op,
                              Attribute encoding);
  Operation *rewriteOp(Operation *op, Attribute encoding);
  void forwardPropagateRemat(DenseMap<Value, Attribute> &values);

  void updateRematMapping(SmallVector<std::tuple<Value, Value>> &values);

  // Existing tuples of (value, layout) that needs to be updated when recreating
  // scf ops. This prevents keeping track of Values that have been delete when
  // rewriting slices. The Value maybe mapped to different attributes in remove
  // layout. A set, because a duplicate encoding would make updateRematMapping
  // look up a key it has already moved.
  DenseMap<Value, llvm::SmallSetVector<Attribute, 4>> mappedValues;
  // map of the values remat based on encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rematMapping;
  // DenseMap<std::pair<Operation*, Attribute>, Operation*>
  SetVector<Operation *> opToDelete;
  tt::FuncOp funcOp;
  DominanceInfo domInfo;
  PostDominanceInfo postDomInfo;
  // Pass-level memoization cache for getConvertCost results. Keyed by
  // (srcType, resultEncoding) — the cost is a pure function of these two.
  DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache;
};

void LayoutRematerialization::addRematValue(Value old, Attribute encoding,
                                            Value newV) {
  LDBG("addRematValue " << old << " encoding " << encoding << " " << newV);
  rematMapping[{old, encoding}] = newV;
  mappedValues[old].insert(encoding);
}

// Remove unneeded values now that we are done with the rematMapping.
void LayoutRematerialization::cleanup() { eraseUnusedOps(opToDelete); }

// Return true if the op is an op with a layout we don't want to change. We will
// propagate the layout starting from anchor ops.
bool isLayoutAnchor(Operation *op) {
  if (isa<tt::LoadOp, tt::StoreOp, tt::DescriptorLoadOp, tt::DescriptorStoreOp,
          tt::DescriptorGatherOp, ttgi::DescriptorGatherOp>(op))
    return ttgi::isExpensiveLoadOrStore(op);
  // TODO: we should estimate the cost of the not propagating layout for
  // AtomicCAS for further performance consideration.
  if (isa<tt::DotOp, tt::DotScaledOp, tt::AtomicCASOp>(op))
    return true;
  if (auto gatherOp = dyn_cast<tt::GatherOp>(op))
    return gatherOp.getEfficientLayout();

  if (isa<tt::AtomicRMWOp>(op))
    if (auto tensorType =
            dyn_cast<RankedTensorType>(op->getResult(0).getType()))
      return isa<ttg::MmaEncodingTrait>(tensorType.getEncoding());

  // Anchor a convert_layout that feeds a descriptor store when folding it would
  // demote the store from a 2D block write to a scalar scatter.
  //
  // The descriptor-store fast path emits a 2D block write iff consecutive lanes
  // of the store operand's layout advance along the memory-contiguous tensor
  // dimension. Coalesce inserts this convert to give the store its coalesced
  // (row-major) layout, so dst is block-write-eligible by construction. Forward
  // propagation from an (expensive) load would otherwise strip the convert and
  // replace the store operand with the chain's root layout; if root distributes
  // lanes along a different dimension than dst, that fold turns the block write
  // into a scatter (issue #7093). Unlike a store (no result, cannot be
  // anchored), the convert has a result and can.
  //
  // The lane-fast-dim is compared across the whole convert chain (root source
  // -> store-feeding convert), not on a single convert: the store-feeding
  // convert is frequently a same-order re-tiling whose lane transpose lives one
  // convert upstream. Comparing lane-fast-dims (not the `order` attribute)
  // distinguishes a genuine within-subgroup transpose -- which can keep the
  // SAME `order` while flipping the lane distribution (#7093) -- from a pure
  // re-tiling that ends with the same lane-fast-dim it started (e.g. a dot
  // result re-tiled for the store, issue #4866), which still folds.
  if (auto convertOp = dyn_cast<ttg::ConvertLayoutOp>(op)) {
    bool feedsDescStore =
        llvm::any_of(convertOp.getResult().getUsers(), [](Operation *user) {
          return isa<tt::DescriptorStoreOp>(user);
        });
    if (feedsDescStore) {
      // Walk up consecutive converts to the root source of the chain.
      Value root = convertOp.getSrc();
      while (auto upConvert = root.getDefiningOp<ttg::ConvertLayoutOp>())
        root = upConvert.getSrc();
      auto rootTy = dyn_cast<RankedTensorType>(root.getType());
      auto dstTy = dyn_cast<RankedTensorType>(convertOp.getType());
      if (rootTy && dstTy) {
        // The descriptor-store fast path is a 2D block write iff consecutive
        // lanes advance along the memory-contiguous tensor dim. Folding this
        // convert replaces the store operand's layout (dst) with root's; if the
        // two layouts distribute lanes along different dims, that fold turns a
        // block write into a scalar scatter. Anchor to prevent it.
        MLIRContext *ctx = op->getContext();
        std::optional<unsigned> rootLaneDim =
            ttgi::getLaneFastChangeDim(ttg::toLinearLayout(rootTy), ctx);
        std::optional<unsigned> dstLaneDim =
            ttgi::getLaneFastChangeDim(ttg::toLinearLayout(dstTy), ctx);
        // Conservative fallback: if either lane base is not a clean single-dim
        // stride, the store can't be a 2D block write anyway -> nothing to
        // protect -> don't anchor (fold by default, as before).
        if (rootLaneDim && dstLaneDim) {
          // Keep the lane-transpose guard (#7093): a convert that changes the
          // lane-fast dim must be anchored or the row-major store demotes to a
          // scatter.
          if (*rootLaneDim != *dstLaneDim)
            return true;
          // The canonical-coalesced anchor below protects a 2D block write
          // from demotion. A rank<2 store can never be a 2D block write, and a
          // 1D store operand is frequently produced by a tt.reshape whose
          // RLC-chosen (reshape-free) layout is NOT the coalesced canonical;
          // forcing the canonical layout onto the reshape output corrupts the
          // store (issue #7104 follow-up: test_trans_4d). Nothing to protect
          // for rank<2 -> fold by default.
          if (dstTy.getRank() < 2)
            return false;
          // Same lane-fast dim. Anchor iff dst is the canonical coalesced
          // descriptor-store layout that tritongpu-coalesce assigns AND the
          // chain root is not a dot result.
          //
          // Folding a canonical dst back to the producer's (compute) layout
          // demotes global store coalescing (issue #7104), so anchor by
          // default. The one exception is a dot result re-tiled for the store
          // (issue #4866): there the store SHOULD take the dot-result layout
          // and the convert must fold, so a dot-defined root suppresses the
          // anchor. The root is the value the convert-chain walk stopped on;
          // its defining op is the layout the store would actually fold to
          // (elementwise/load producers read as non-dot and still anchor).
          // Block args / iter_args / non-dot producers return false from both
          // getDefiningOp<tt::DotOp>() and getDefiningOp<tt::DotScaledOp>(), so
          // rootIsDot is false and the predicate anchors -- the safe default,
          // since anchoring an already-canonical dst is
          // performance-neutral-or-better and only #4866-style dot folding must
          // be preserved.
          // A descriptor-store operand is always a distributed (tensor)
          // encoding; guard so a non-distributed encoding can't reach the
          // unsafe shared-layout toLinearLayout path below.
          if (!isa<ttg::DistributedEncodingTrait>(dstTy.getEncoding()))
            return false;
          bool rootIsDot = root.getDefiningOp<tt::DotOp>() ||
                           root.getDefiningOp<tt::DotScaledOp>();
          int numWarps = ttg::lookupNumWarps(op);
          int threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(
              op->getParentOfType<ModuleOp>());
          Attribute canonical = ttgi::canonicalCoalescedDescStoreLayout(
              dstTy, numWarps, threadsPerWarp);
          // dst and the canonical coalesced layout may be spelled differently
          // (different sizePerThread / warp tiling) yet describe the same
          // physical thread->element mapping. Compare via LinearLayout so any
          // encoding physically identical to the coalesced layout matches
          // (issue #7104).
          bool dstIsCanonical = ttg::areLayoutsEquivalent(
              dstTy.getShape(),
              cast<ttg::LayoutEncodingTrait>(dstTy.getEncoding()),
              cast<ttg::LayoutEncodingTrait>(canonical));
          return dstIsCanonical && !rootIsDot;
        }
      }
    }
  }

  return false;
}

void LayoutPropagation::initAnchorLayout() {
  auto addAnchor = [&](Value v) {
    if (auto tensorType = dyn_cast<RankedTensorType>(v.getType())) {
      layouts.insert({v, LayoutInfo(tensorType.getEncoding())});
    }
  };

  // Consider function args as anchors.  This makes it easier to write tests --
  // you can pass a tensor with an encoding as an arg, instead of explicitly
  // calling tt.load.
  for (auto arg : funcOp.getArguments()) {
    addAnchor(arg);
  }

  funcOp.walk([&](Operation *op) {
    if (isLayoutAnchor(op)) {
      for (auto result : op->getResults()) {
        addAnchor(result);
      }
    }
  });

  LLVM_DEBUG({
    DBGS() << "Anchors: \n";
    for (auto [v, info] : layouts) {
      DBGS().indent(2) << "Value:  " << v << "\n";
      DBGS().indent(2) << "Encodings (" << info.encodings.size() << "):\n";
      for (Attribute encoding : info.encodings)
        DBGS().indent(4) << encoding << "\n";
    }
  });
}

Attribute
LayoutPropagation::inferDstEncodingPreferDpas(Operation *op,
                                              Attribute encoding) const {
  Attribute dstEncoding = inferDstEncoding(op, encoding);
  auto reshapeOp = dyn_cast<tt::ReshapeOp>(op);
  auto linearEnc = dyn_cast_if_present<ttg::LinearEncodingAttr>(dstEncoding);
  if (!reshapeOp || !linearEnc)
    return dstEncoding;
  ArrayRef<int64_t> shape = reshapeOp.getType().getShape();
  for (ttgi::DpasEncodingAttr dpas : dotDpasEncodings) {
    // DPAStoLinearLayout asserts that the ranks match.
    if (dpas.getWarpsPerCTA().size() != shape.size())
      continue;
    if (ttg::areLayoutsEquivalent(shape, linearEnc, dpas))
      return dpas;
  }
  return dstEncoding;
}

void LayoutPropagation::setEncoding(ValueRange values, LayoutInfo &info,
                                    SmallVector<Value> &changed,
                                    Operation *op) {
  for (Value value : values) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    bool hasChanged = false;
    for (auto encoding : info.encodings) {
      Attribute dstEncoding;
      if (isa<tt::StoreOp, tt::DescriptorStoreOp, ttg::ConvertLayoutOp>(op)) {
        // Try to remove the convert by making the dst encoding match the source
        // encoding.
        dstEncoding = encoding;
      } else {
        dstEncoding = inferDstEncodingPreferDpas(op, encoding);
      }
      if (dstEncoding)
        hasChanged |= layouts[value].encodings.insert(dstEncoding);
    }
    if (hasChanged)
      changed.push_back(value);
  }
}

static bool checkMMAorMMADerived(Attribute encoding) {
  bool isMMAorMMADerived = isa<ttg::MmaEncodingTrait>(encoding);
  if (isa<ttg::SliceEncodingAttr>(encoding)) {
    isMMAorMMADerived |= isa<ttg::MmaEncodingTrait>(
        cast<ttg::SliceEncodingAttr>(encoding).getParent());
  } else if (isa<ttg::DotOperandEncodingAttr>(encoding)) {
    isMMAorMMADerived |= isa<ttg::MmaEncodingTrait>(
        cast<ttg::DotOperandEncodingAttr>(encoding).getParent());
  }
  return isMMAorMMADerived;
}

// A generic store scalarizes an MMA layout, so a rank-reduced descriptor store
// without 2D block I/O keeps its layout. Full-rank stores take it (#4866).
static bool keepsStoreLayout(tt::DescriptorStoreOp storeOp,
                             Attribute encoding) {
  return checkMMAorMMADerived(encoding) &&
         storeOp.getSrc().getType().getRank() <
             storeOp.getDesc().getType().getBlockType().getRank() &&
         !storeOp->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
}

// rewriteOp aborts on a non-scf op unless this holds for its new encoding.
static bool canRewriteInPlace(Operation *op, Attribute encoding) {
  return canUseResultEncoding(op, encoding) ||
         op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
         op->hasTrait<OpTrait::Elementwise>() ||
         isa<tt::BroadcastOp, tt::ReduceOp, tt::ExpandDimsOp, tt::ReshapeOp,
             tt::TransOp, tt::JoinOp, tt::SplitOp, tt::GatherOp,
             ttg::ConvertLayoutOp>(op);
}

// resolveConflicts' choice among encodings; op is null for a block argument.
static Attribute
pickEncoding(Operation *op,
             const llvm::SmallSetVector<Attribute, 8> &encodings) {
  // Hacky resolve, prefer block encoding.
  // TODO: add a proper heuristic.
  bool isLoadOrStore =
      op && isa<tt::LoadOp, tt::StoreOp, tt::DescriptorLoadOp,
                tt::DescriptorStoreOp, tt::AtomicRMWOp, tt::AtomicCASOp>(op);
  for (Attribute e : encodings) {
    if ((isLoadOrStore && isa<ttg::BlockedEncodingAttr>(e)) ||
        (!isLoadOrStore && isa<ttg::MmaEncodingTrait>(e)))
      return e;
  }
  return *encodings.begin();
}

SmallVector<Value> LayoutPropagation::propagateToUsers(Value value,
                                                       LayoutInfo &info) {
  SmallVector<Value> changed;
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (auto forOp = dyn_cast<scf::ForOp>(user)) {
      Value arg = forOp.getTiedLoopRegionIterArg(&use);
      Value result = forOp.getTiedLoopResult(&use);
      setEncoding({arg, result}, info, changed, user);
      continue;
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
      Value arg = whileOp.getBeforeArguments()[use.getOperandNumber()];
      setEncoding({arg}, info, changed, user);
      continue;
    }
    if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
      auto parent = yieldOp->getParentOp();
      SmallVector<Value> valuesToPropagate;
      if (isa<scf::ForOp, scf::IfOp>(parent))
        valuesToPropagate.push_back(parent->getResult(use.getOperandNumber()));
      if (auto forOp = dyn_cast<scf::ForOp>(parent))
        valuesToPropagate.push_back(
            forOp.getRegionIterArg(use.getOperandNumber()));
      if (auto whileOp = dyn_cast<scf::WhileOp>(parent))
        valuesToPropagate.push_back(
            whileOp.getBeforeArguments()[use.getOperandNumber()]);
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
        setEncoding(valuesToPropagate, info, changed, user);
      continue;
    }
    if (auto conditionOp = dyn_cast<scf::ConditionOp>(user)) {
      auto whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
      // Skip arg 0 as it is the condition.
      unsigned argIndex = use.getOperandNumber() - 1;
      Value afterArg = whileOp.getAfterArguments()[argIndex];
      Value result = whileOp->getResult(argIndex);
      setEncoding({afterArg, result}, info, changed, user);
      continue;
    }
    if (auto atomicRMWOp = dyn_cast<tt::AtomicRMWOp>(user)) {
      bool isBlockedOrMma = std::all_of(
          info.encodings.begin(), info.encodings.end(), [](Attribute encoding) {
            return isa<ttg::BlockedEncodingAttr, ttg::MmaEncodingTrait>(
                encoding);
          });
      if (isBlockedOrMma)
        setEncoding(user->getResults(), info, changed, user);
      continue;
    }
    if (auto gatherOp = dyn_cast<tt::GatherOp>(user)) {
      // Propagate the layout through the indices only, and if the layout does
      // not have an efficient layout set.
      if (!gatherOp.getEfficientLayout() &&
          &use == &gatherOp.getIndicesMutable()) {
        setEncoding(gatherOp.getResult(), info, changed, user);
        continue;
      }
    }
    if (auto reshapeOp = dyn_cast<tt::ReshapeOp>(user);
        reshapeOp && reshapeOp.getEfficientLayout())
      continue;
    if (auto storeOp = dyn_cast<tt::StoreOp>(user)) {
      if (llvm::all_of(info.encodings, checkMMAorMMADerived)) {
        SmallVector<Value> valuesToChange{storeOp.getPtr(), storeOp.getValue()};
        if (storeOp.getMask())
          valuesToChange.emplace_back(storeOp.getMask());
        // rewriteOp aborts on a producer it cannot retype (#8896). scf.if is
        // safe; scf.for/while would retype region args but not their users.
        // An anchor is safe if resolveConflicts keeps its own layout.
        bool canPush = llvm::all_of(valuesToChange, [&](Value v) {
          auto type = dyn_cast<RankedTensorType>(v.getType());
          if (!type || v == use.get() || isa<BlockArgument>(v))
            return true;
          Operation *defOp = v.getDefiningOp();
          auto canRetype = [&](Attribute encoding) {
            return type.getEncoding() == encoding ||
                   canRewriteInPlace(defOp, encoding);
          };
          auto keepsOwnEncoding = [&] {
            LayoutInfo afterPush = layouts.lookup(v);
            afterPush.encodings.set_union(info.encodings);
            return pickEncoding(defOp, afterPush.encodings) ==
                   type.getEncoding();
          };
          if (isa<scf::IfOp>(defOp) ||
              llvm::all_of(info.encodings, canRetype) ||
              (isLayoutAnchor(defOp) && keepsOwnEncoding()))
            return true;
          LDBG("store push blocked by operand " << v);
          return false;
        });
        if (canPush)
          setEncoding(valuesToChange, info, changed, user);
      }
      continue;
    }
    if (auto descStoreOp = dyn_cast<tt::DescriptorStoreOp>(user)) {
      if (llvm::all_of(info.encodings, checkMMAorMMADerived)) {
        SmallVector<Value> valuesToChange{descStoreOp.getDesc(),
                                          descStoreOp.getSrc()};
        setEncoding(valuesToChange, info, changed, user);
      }
      continue;
    }
    if (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
        user->hasTrait<OpTrait::Elementwise>() ||
        isa<tt::BroadcastOp, tt::ReduceOp, tt::ExpandDimsOp, tt::ReshapeOp,
            tt::TransOp, tt::JoinOp, tt::SplitOp, ttg::ConvertLayoutOp>(user)) {
      setEncoding(user->getResults(), info, changed, user);
      continue;
    }
  }
  return changed;
}

void LayoutPropagation::propagateLayout() {
  SmallVector<Value> queue;
  for (auto it : layouts) {
    queue.push_back(it.first);
  }
  while (!queue.empty()) {
    Value currentValue = queue.back();
    LayoutInfo info = layouts[currentValue];
    queue.pop_back();
    SmallVector<Value> changed = propagateToUsers(currentValue, info);

    LLVM_DEBUG({
      DBGS() << "propagateLayout considering " << currentValue << ", which has "
             << info.encodings.size() << " candidate encoding(s):\n";
      for (Attribute encoding : info.encodings)
        DBGS() << "  " << encoding << "\n";
      DBGS() << "changed: " << changed.size() << "\n";
    });

    queue.insert(queue.end(), changed.begin(), changed.end());
  }
}

void LayoutPropagation::resolveConflicts() {
  for (auto &it : layouts) {
    Operation *op = it.first.getDefiningOp();
    LayoutInfo &info = it.second;
    if (info.encodings.size() <= 1)
      continue;
    Attribute encoding = pickEncoding(op, info.encodings);
    info.encodings.clear();
    info.encodings.insert(encoding);
  }
}

void LayoutPropagation::dump() {
  for (auto it : layouts) {
    llvm::errs() << "Value: ";
    OpPrintingFlags flags;
    flags.skipRegions();
    it.first.print(llvm::errs(), flags);
    llvm::errs() << " \n encoding:\n";
    for (auto encoding : it.second.encodings) {
      encoding.print(llvm::errs());
      llvm::errs() << "\n";
    }
    llvm::errs() << "--\n";
  }
}

void LayoutPropagation::rewrite() { rewriteRegion(funcOp->getRegion(0)); }

bool reduceToScalar(Operation *op) {
  // For reductions returning a scalar we can change the src encoding without
  // affecting the output.
  return isa<tt::ReduceOp>(op) &&
         !isa<RankedTensorType>(op->getResultTypes()[0]);
}

void LayoutPropagation::rewriteRegion(Region &region) {
  std::deque<Region *> queue = {&region};
  while (!queue.empty()) {
    Region *currentRegion = queue.front();
    queue.pop_front();
    for (Operation &op : currentRegion->getOps()) {
      bool needRewrite = false;
      SmallVector<Value> results = op.getResults();
      for (Value result : results) {
        auto it = layouts.find(result);
        // If we haven't mapped this value skip.
        if (it == layouts.end())
          continue;
        LayoutInfo &info = it->second;
        assert(info.encodings.size() == 1 &&
               "we should have resolved to a single encoding");
        auto encoding = cast<RankedTensorType>(result.getType()).getEncoding();
        // If the encoding is already what we want skip.
        if (encoding == *info.encodings.begin())
          continue;
        needRewrite = true;
      }
      if (needRewrite) {
        rewriteOp(&op);
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      } else if (auto yieldOp = dyn_cast<scf::YieldOp>(&op)) {
        rewriteYieldOp(yieldOp);
      } else if (auto conditionOp = dyn_cast<scf::ConditionOp>(&op)) {
        rewriteConditionOp(conditionOp);
      } else if (reduceToScalar(&op)) {
        rewriteReduceToScalar(&op);
      } else if (auto assertOp = dyn_cast<tt::AssertOp>(&op)) {
        rewriteAssertOp(assertOp);
      } else {
        if (auto storeOp = dyn_cast<tt::StoreOp>(&op)) {
          if (rewriteStoreOp(storeOp))
            continue;
        }
        if (auto descStoreOp = dyn_cast<tt::DescriptorStoreOp>(&op)) {
          if (rewriteDescriptorStoreOp(descStoreOp))
            continue;
        }
        if (auto scatterOp = dyn_cast<ttgi::DescriptorScatterOp>(&op)) {
          if (rewriteDescriptorScatterOp(scatterOp))
            continue;
        }
        // If we don't need to rewrite the op we still need to remap the
        // operands.
        for (OpOperand &operand : op.getOpOperands()) {
          auto it = layouts.find(operand.get());
          if (it == layouts.end())
            continue;
          Attribute encoding = getEncodingBeforeRewrite(operand.get());
          Value newOperand = getValueAs(operand.get(), encoding);
          op.setOperand(operand.getOperandNumber(), newOperand);
        }
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      }
    }
  }
}

Value LayoutPropagation::getValueAs(Value value, Attribute encoding) {
  return getValueAsImpl(
      value, encoding, [this](Value v, Attribute) { return v; },
      [](Value v, Attribute enc, Value converted) {
        // TODO: we could cache the conversion.
      });
}

Attribute LayoutPropagation::getEncodingBeforeRewrite(Value value) const {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return {};
  if (auto it = originalEncodings.find(value); it != originalEncodings.end())
    return it->second;
  return tensorType.getEncoding();
}

void LayoutPropagation::setEncodingInPlace(Value value, Attribute encoding) {
  auto tensorType = cast<RankedTensorType>(value.getType());
  if (!originalEncodings.count(value))
    originalEncodings[value] = tensorType.getEncoding();
  auto newType = tensorType.cloneWithEncoding(encoding);
  if (auto constantOp = value.getDefiningOp<arith::ConstantOp>()) {
    auto newValue =
        cast<DenseElementsAttr>(constantOp.getValue()).reshape(newType);
    constantOp.setValueAttr(newValue);
  }
  value.setType(newType);
}

void LayoutPropagation::rewriteGenericOpInPlace(Operation *op,
                                                Attribute encoding) {
  rewriteGenericOpInPlaceImpl(
      op, encoding,
      [this](Operation *op, Attribute encoding) {
        Attribute operandEnc;
        if (op->getNumOperands() > 0) {
          for (Value operand : op->getOperands()) {
            auto it = layouts.find(operand);
            if (it == layouts.end())
              continue;
            Attribute enc = it->second.encodings[0];
            if (inferDstEncoding(op, enc) == encoding) {
              operandEnc = enc;
              break;
            }
          }
          if (!operandEnc)
            operandEnc = ttgi::inferSrcEncoding(op, encoding);
          assert(operandEnc);
        }
        return operandEnc;
      },
      [this](Value value, Attribute encoding) {
        return getValueAs(value, encoding);
      },
      [this](Value value, Attribute encoding) {
        setEncodingInPlace(value, encoding);
      });
}

void LayoutPropagation::rewriteForOp(scf::ForOp forOp) {
  for (auto [i, operand, result, regionArg] :
       llvm::enumerate(forOp.getInitArgs(), forOp.getResults(),
                       forOp.getRegionIterArgs())) {
    auto resultTy = dyn_cast<RankedTensorType>(result.getType());
    if (!resultTy)
      continue;
    auto it = layouts.find(result);
    if (it == layouts.end())
      continue;
    Attribute encoding = it->second.encodings[0];
    Value convertedOperand = getValueAs(operand, encoding);
    forOp.getInitArgsMutable()[i].assign(convertedOperand);
    setEncodingInPlace(result, encoding);
    setEncodingInPlace(regionArg, encoding);
  }
}

void LayoutPropagation::rewriteWhileOp(scf::WhileOp whileOp) {
  for (auto [i, operand, beforeArg] :
       llvm::enumerate(whileOp->getOperands(), whileOp.getBeforeArguments())) {
    auto it = layouts.find(beforeArg);
    if (it == layouts.end())
      continue;
    Attribute encoding = it->second.encodings[0];
    Value convertedOperand = getValueAs(operand, encoding);
    whileOp->setOperand(i, convertedOperand);
    setEncodingInPlace(beforeArg, encoding);
  }

  for (auto [result, afterArg] :
       llvm::zip(whileOp.getResults(), whileOp.getAfterArguments())) {
    auto it = layouts.find(result);
    if (it == layouts.end())
      continue;
    Attribute encoding = it->second.encodings[0];
    setEncodingInPlace(result, encoding);
    setEncodingInPlace(afterArg, encoding);
  }
}

void LayoutPropagation::rewriteIfOp(scf::IfOp ifOp) {
  for (unsigned i = 0, e = ifOp->getNumResults(); i < e; ++i) {
    auto it = layouts.find(ifOp.getResult(i));
    if (it == layouts.end())
      continue;
    auto origType = cast<RankedTensorType>(ifOp->getResult(i).getType());
    Attribute encoding = *(it->second.encodings.begin());
    setEncodingInPlace(ifOp.getResult(i), encoding);
  }
}

void LayoutPropagation::rewriteYieldOp(scf::YieldOp yieldOp) {
  Operation *parentOp = yieldOp->getParentOp();
  for (OpOperand &operand : yieldOp->getOpOperands()) {
    Type yieldType = operand.get().getType();
    if (isa<scf::ForOp, scf::IfOp>(parentOp))
      yieldType = parentOp->getResult(operand.getOperandNumber()).getType();
    if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp))
      yieldType =
          whileOp.getBeforeArguments()[operand.getOperandNumber()].getType();
    auto tensorType = dyn_cast<RankedTensorType>(yieldType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    yieldOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteConditionOp(scf::ConditionOp conditionOp) {
  scf::WhileOp whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
  for (unsigned i = 1; i < conditionOp->getNumOperands(); ++i) {
    OpOperand &operand = conditionOp->getOpOperand(i);
    Type argType = whileOp->getResult(operand.getOperandNumber() - 1).getType();
    auto tensorType = dyn_cast<RankedTensorType>(argType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    conditionOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteReduceToScalar(Operation *reduceOp) {
  OpBuilder rewriter(reduceOp);
  Attribute srcEncoding;
  // Since all the operands need to have the same encoding pick the first one
  // and use it for all the operands.
  for (Value operand : reduceOp->getOperands()) {
    auto it = layouts.find(operand);
    if (it != layouts.end()) {
      srcEncoding = it->second.encodings[0];
      break;
    }
  }
  if (!srcEncoding)
    return;
  for (OpOperand &operand : reduceOp->getOpOperands()) {
    Value newOperand = getValueAs(operand.get(), srcEncoding);
    reduceOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteAssertOp(tt::AssertOp assertOp) {
  Attribute srcEncoding;
  // Only need to deal with the first operand which is the condition tensor.
  Value operand = assertOp->getOperand(0);
  auto it = layouts.find(operand);
  if (it == layouts.end())
    return;
  srcEncoding = it->second.encodings[0];
  Value newOperand = getValueAs(operand, srcEncoding);
  assertOp->setOperand(0, newOperand);
}

bool LayoutPropagation::rewriteStoreOp(tt::StoreOp storeOp) {
  Operation *op = storeOp.getOperation();
  llvm::MutableArrayRef<OpOperand> operands = op->getOpOperands();
  // Check if all store op operands should use new encoding.
  bool usesNewEncoding = llvm::all_of(operands, [&](OpOperand &operand) {
    auto it = layouts.find(operand.get());
    if (it == layouts.end())
      return false;
    LayoutInfo &info = it->second;
    assert(info.encodings.size() == 1 &&
           "we should have resolved to a single encoding");
    auto encoding = getEncodingBeforeRewrite(operand.get());
    return encoding != *info.encodings.begin();
  });
  if (usesNewEncoding) {
    for (OpOperand &operand : op->getOpOperands()) {
      auto it = layouts.find(operand.get());
      Attribute encoding = getEncodingBeforeRewrite(operand.get());
      LayoutInfo &info = it->second;
      encoding = info.encodings[0];
      Value newOperand = getValueAs(operand.get(), encoding);
      op->setOperand(operand.getOperandNumber(), newOperand);
    }
    return true;
  }

  return false;
}

bool LayoutPropagation::rewriteDescriptorStoreOp(
    tt::DescriptorStoreOp storeOp) {
  Value src = storeOp.getSrc();
  auto it = layouts.find(src);
  if (it == layouts.end())
    return false;

  LayoutInfo &info = it->second;
  assert(info.encodings.size() == 1 &&
         "we should have resolved to a single encoding");
  Attribute srcEncoding = getEncodingBeforeRewrite(src);
  Attribute targetEncoding = info.encodings[0];
  // The caller then converts src back to srcEncoding.
  if (keepsStoreLayout(storeOp, targetEncoding))
    return false;

  if (auto convertOp = src.getDefiningOp<ttg::ConvertLayoutOp>()) {
    Attribute convertSrcEncoding = getEncodingBeforeRewrite(convertOp.getSrc());
    // Forward through the trailing convert only when analysis selected the
    // source encoding as the descriptor store target.
    if (convertSrcEncoding == targetEncoding) {
      storeOp.getSrcMutable().assign(convertOp.getSrc());
      return true;
    }
  }

  if (srcEncoding == targetEncoding)
    return false;

  Value newSrc = getValueAs(src, targetEncoding);
  storeOp.getSrcMutable().assign(newSrc);
  return true;
}

// The scatter takes the analysis encoding only if that layout admits sub-group
// block writes on this target; otherwise the caller converts both operands
// back.
bool LayoutPropagation::rewriteDescriptorScatterOp(
    ttgi::DescriptorScatterOp scatterOp) {
  Value src = scatterOp.getSrc();
  auto it = layouts.find(src);
  if (it == layouts.end())
    return false;

  LayoutInfo &info = it->second;
  assert(info.encodings.size() == 1 &&
         "we should have resolved to a single encoding");
  Attribute targetEncoding = info.encodings[0];
  // Nothing to sink; this also keeps encoding-less sources (null anchors) away
  // from the helper.
  if (getEncodingBeforeRewrite(src) == targetEncoding)
    return false;
  RankedTensorType newSrcType =
      scatterOp.getSrc().getType().cloneWithEncoding(targetEncoding);
  if (!ttg::intel::supportsSubGroupBlockIO(
          scatterOp->getParentOfType<ModuleOp>()) ||
      !ttgi::getScatterBlockWriteRuns(newSrcType))
    return false;

  scatterOp.getSrcMutable().assign(getValueAs(src, targetEncoding));

  Value x = scatterOp.getXOffsets();
  OpBuilder builder(scatterOp);
  scatterOp.getXOffsetsMutable().assign(ttgi::buildConvertedXOffsets(
      builder, scatterOp.getLoc(), getValueAs(x, getEncodingBeforeRewrite(x)),
      newSrcType));
  return true;
}

void LayoutPropagation::rewriteOp(Operation *op) {
  if (auto forOp = dyn_cast<scf::ForOp>(op))
    rewriteForOp(forOp);
  else if (auto whileOp = dyn_cast<scf::WhileOp>(op))
    rewriteWhileOp(whileOp);
  else if (auto ifOp = dyn_cast<scf::IfOp>(op))
    rewriteIfOp(ifOp);
  else {
    Attribute encoding = *layouts[op->getResult(0)].encodings.begin();
    if (canUseResultEncoding(op, encoding)) {
      setEncodingInPlace(op->getResult(0), encoding);
    } else if (canRewriteInPlace(op, encoding)) {
      rewriteGenericOpInPlace(op, encoding);
    } else {
      llvm::report_fatal_error("unexpected op in rewrite");
    }
  }
}

bool canBeRemat(Operation *op) {
  if (hasEffect<MemoryEffects::Write>(op))
    return false;
  if (isa<tt::LoadOp, tt::StoreOp, tt::DescriptorLoadOp, tt::DescriptorStoreOp,
          tt::DescriptorGatherOp, ttgi::DescriptorGatherOp>(op))
    return !ttgi::isExpensiveLoadOrStore(op);
  if (isa<tt::AtomicRMWOp, tt::AtomicCASOp, tt::DotOp>(op))
    return false;
  if (auto gather = dyn_cast<tt::GatherOp>(op))
    return !gather.getEfficientLayout();
  if (auto reshape = dyn_cast<tt::ReshapeOp>(op))
    return !reshape.getEfficientLayout();

  if (isa<scf::WhileOp, scf::ConditionOp>(op))
    return false;

  return true;
}

// Returns true for shape-changing ops that carry no encoding constraint of
// their own (ExpandDims, Trans, Broadcast). Ops such as ReshapeOp and GatherOp
// are deliberately excluded: they may carry an efficient_layout attribute that
// ties them to a specific encoding, so rematerializing a load into their input
// encoding could violate that constraint.
static bool isUnconstrainedShapeOp(Operation *op) {
  return isa<tt::ExpandDimsOp, tt::TransOp, tt::BroadcastOp>(op);
}

// Returns true if \p v is the x offsets of the descriptor gather \p op, which
// takes them in the dim-1 slice of its result as expand_dims takes its source.
static bool isGatherXOffsets(Operation *op, Value v) {
  if (auto gather = dyn_cast<tt::DescriptorGatherOp>(op))
    return gather.getXOffsets() == v;
  if (auto gather = dyn_cast<ttgi::DescriptorGatherOp>(op))
    return gather.getXOffsets() == v;
  return false;
}

// Return true if the op is an expensive load that is a candidate for
// rematerialization in the specific safe pattern below. The load has exactly
// one use (a ttg::ConvertLayoutOp), and that convert feeds a linear
// single-use chain of unconstrained shape ops (see isUnconstrainedShapeOp)
// before reaching the real compute consumer, or a gather's x offsets. Example:
//
//   %0 = tt.descriptor_load %desc[%c0] : ... -> tensor<1024xf16, #src>
//   %1 = ttg.convert_layout %0 : tensor<1024xf16, #src>
//                             -> tensor<1024xf16, #ttg.slice<{dim=1, ...}>>
//   %2 = tt.expand_dims %1 {axis = 1} : ... -> tensor<1024x1xf16, #A>
//   %3 = tt.trans %2 ...
//   %4 = tt.broadcast %3 ...
//
// The convert is eliminated and the load is rematerialized directly into the
// slice encoding. Multi-use loads and loads feeding dot-operands or other
// expensive consumers are correctly rejected by the canBeRemat anchor, which
// this helper should NOT bypass.
bool isExpensiveLoadRematCandidate(Operation *op) {
  // Cloning a volatile load would read it twice (the original stays).
  if (hasEffect<MemoryEffects::Write>(op))
    return false;

  // 1. Must be a Load, DescriptorLoad or DescriptorGather
  if (!isa<tt::LoadOp, tt::DescriptorLoadOp, tt::DescriptorGatherOp,
           ttgi::DescriptorGatherOp>(op))
    return false;

  // 2. Must be expensive (only expensive loads need the bypass; cheap loads
  //    already pass canBeRemat)
  if (!ttgi::isExpensiveLoadOrStore(op))
    return false;

  // 3. Must have exactly one use
  Value loadResult = op->getResult(0);
  if (!loadResult.hasOneUse())
    return false;

  // 4. That single use must be a ConvertLayoutOp
  Operation *user = *loadResult.getUsers().begin();
  if (!isa<ttg::ConvertLayoutOp>(user))
    return false;

  // 5. The ConvertLayoutOp must feed a single-use linear chain of unconstrained
  //    shape ops (see isUnconstrainedShapeOp), not a real-layout consumer such
  //    as a dot or store. A fork in the chain would duplicate the load; reject.
  Value current = user->getResult(0);
  if (current.hasOneUse() &&
      isGatherXOffsets(*current.getUsers().begin(), current))
    return true;
  if (!current.hasOneUse() ||
      !isUnconstrainedShapeOp(*current.getUsers().begin()))
    return false;

  while (current.hasOneUse() &&
         isUnconstrainedShapeOp(*current.getUsers().begin()))
    current = (*current.getUsers().begin())->getResult(0);

  if (!current.hasOneUse() &&
      llvm::any_of(current.getUsers(), isUnconstrainedShapeOp))
    return false;

  return true;
}

// Return true if \p op may be rematerialized as part of a backward slice:
// either it is rematerializable by kind (canBeRemat), or it is the narrow
// expensive-load exception that is provably a non-duplicating relabel
// (isExpensiveLoadRematCandidate). canBeRemat anchors expensive loads; this
// wrapper lets that one safe pattern through without weakening the anchor for
// any other caller of canBeRemat.
static bool isRematerializableInSlice(Operation *op) {
  return canBeRemat(op) || isExpensiveLoadRematCandidate(op);
}

// Helper function to get the base pointer by tracing through AddPtrOp and
// SplatOp operations.
static Value getBasePointer(Value ptr) {
  Value base = ptr;
  // Trace through AddPtrOp chains
  while (auto addPtrOp = base.getDefiningOp<tt::AddPtrOp>())
    base = addPtrOp.getPtr();
  // Trace through SplatOp to get the scalar pointer
  if (auto splatOp = base.getDefiningOp<tt::SplatOp>())
    base = splatOp.getSrc();
  return base;
}

// Check if a pointer is stored to anywhere in the function with a DIFFERENT
// encoding than the target encoding. Used to reject rematerializations that
// could create race conditions when the same pointer is accessed with different
// encodings. If the store uses the SAME encoding, it's safe.
static bool isPointerStoredWithDifferentEncoding(Value basePtr,
                                                 tt::FuncOp funcOp,
                                                 Attribute targetEncoding) {
  // Lambda to check if a store conflicts with the target encoding
  auto checkStoreEncoding = [&](Value storePtr, Value storeValue) -> bool {
    if (getBasePointer(storePtr) == basePtr) {
      auto valueTy = dyn_cast<RankedTensorType>(storeValue.getType());
      if (valueTy) {
        Attribute storeEncoding = valueTy.getEncoding();
        if (storeEncoding != targetEncoding)
          return true; // Different encoding - conflict!
      }
    }
    return false;
  };

  auto result = funcOp.walk([&](Operation *op) {
    if (auto storeOp = dyn_cast<tt::StoreOp>(op)) {
      if (checkStoreEncoding(storeOp.getPtr(), storeOp.getValue()))
        return WalkResult::interrupt();
    } else if (auto descStoreOp = dyn_cast<tt::DescriptorStoreOp>(op)) {
      if (checkStoreEncoding(descStoreOp.getDesc(), descStoreOp.getSrc()))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}

void LayoutRematerialization::updateRematMapping(
    SmallVector<std::tuple<Value, Value>> &values) {
  for (auto [old, newV] : values) {
    auto it = mappedValues.find(old);
    if (it != mappedValues.end()) {
      llvm::SmallSetVector<Attribute, 4> encodings = it->second;
      for (Attribute encoding : encodings) {
        auto rematIt = rematMapping.find({old, encoding});
        assert(rematIt != rematMapping.end());
        Value replacedValue = rematIt->second;
        rematMapping.erase(rematIt);
        // Loop through the replacement value to find the new version of remat
        // value. This should be okay as the number of values should be small.
        for (auto [before, after] : values) {
          if (before == replacedValue) {
            replacedValue = after;
            break;
          }
        }
        rematMapping[{newV, encoding}] = replacedValue;
      }
      mappedValues.erase(it);
      mappedValues[newV].insert(encodings.begin(), encodings.end());
    }
  }
}

static SetVector<Value> getNonSliceOnlyValues(const SetVector<Value> &slice,
                                              ttg::ConvertLayoutOp convertOp);

void LayoutRematerialization::rewriteSlice(
    SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
    const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    ttg::ConvertLayoutOp convertOp, IRMapping &mapping,
    const DenseMap<OpOperand *, Attribute> &yieldConversions) {
  bool enableForLoopSupport = mlir::triton::intel_env::getBoolEnv(
      "TRITON_INTEL_REMOVELAYOUTCONVERSION_SUPPORT_FOR_LOOP");
  // Slice values that are used outside the slice and so keep their old form.
  SetVector<Value> nonSliceOnlyValues = getNonSliceOnlyValues(slice, convertOp);

  SetVector<Operation *> opsToRewrite;
  // Keep track of yield operands that need to be duplicated.
  // Use SetVector to avoid duplicates when both ForOp result and its
  // corresponding iter arg are in the slice.
  DenseMap<Operation *, SetVector<int>> yieldOperandsMap;
  // Keep these around to remove them from the slice after our collection pass
  // This ensures we don't duplicate them during an for rewrite or causing the
  // for/yield to fall out of sync
  SetVector<Value> valuesWithExistingRemat;
  for (Value v : slice) {
    auto layoutIt = layout.find(v);
    assert(layoutIt != layout.end());
    // If we found a valid rematerialization for this value while constructing
    // the slice, use that.
    if (Value remat = existingRemats.lookup({v, layoutIt->second})) {
      assert(getRematValue(v, layoutIt->second) == remat && "remat mismatch");
      mapping.map(v, remat);
      valuesWithExistingRemat.insert(v);
      continue;
    }
    if (v.getDefiningOp()) {
      opsToRewrite.insert(v.getDefiningOp());
      if (auto ifOp = v.getDefiningOp<scf::IfOp>()) {
        unsigned operandIdx = cast<OpResult>(v).getResultNumber();
        opsToRewrite.insert(ifOp.thenYield().getOperation());
        yieldOperandsMap[ifOp.thenYield()].insert(operandIdx);
        opsToRewrite.insert(ifOp.elseYield().getOperation());
        yieldOperandsMap[ifOp.elseYield()].insert(operandIdx);
      }
      if (enableForLoopSupport)
        if (auto forOp = v.getDefiningOp<scf::ForOp>()) {
          unsigned operandIdx = cast<OpResult>(v).getResultNumber();
          auto yieldOp = forOp.getBody()->getTerminator();
          yieldOperandsMap[yieldOp].insert(operandIdx);
          opsToRewrite.insert(yieldOp);
        }
    } else {
      BlockArgument blockArg = cast<BlockArgument>(v);
      Operation *parentOp = blockArg.getOwner()->getParentOp();
      if (auto loopOp = cast<LoopLikeOpInterface>(parentOp)) {
        opsToRewrite.insert(loopOp.getOperation());
        OpOperand *operand = loopOp.getTiedLoopYieldedValue(blockArg);
        auto yieldOp = blockArg.getOwner()->getTerminator();
        yieldOperandsMap[yieldOp].insert(operand->getOperandNumber());
        opsToRewrite.insert(yieldOp);
      }
    }
  }
  slice.set_subtract(valuesWithExistingRemat);
  opsToRewrite = mlir::topologicalSort(opsToRewrite);

  // replaceAllUsesWith calls delayed until after initial rewrite.
  // This is required for slice.count(value) to work mid rewrite.
  SmallVector<std::tuple<Value, Value>> replacements;

  SmallVector<Operation *> deadOps;
  // Loop results whose iter_arg is used in the loop only by the slice being
  // rewritten, paired with the result of the new slot that replaces them.
  SmallVector<std::pair<Value, Value>> supersededSlots;
  // Hoisting or remat reuse can legitimately leave the slice empty.
  IRRewriter builder(convertOp.getContext());
  for (Operation *op : opsToRewrite) {
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      // Each loop-carried index the slice touches gets one new slot, whose
      // init is the remapped init operand.
      SmallVector<std::pair<unsigned, bool>> carried;
      SmallVector<Value> newOperands;
      for (auto [i, arg] : llvm::enumerate(forOp.getRegionIterArgs())) {
        bool argInSlice = slice.count(arg);
        if (!argInSlice &&
            !(enableForLoopSupport && slice.count(forOp.getResult(i))))
          continue;
        carried.emplace_back(i, argInSlice);
        newOperands.push_back(mapping.lookup(forOp.getInitArgs()[i]));
      }
      scf::ForOp newForOp = replaceForOpWithNewSignature(
          builder, forOp, newOperands, replacements);
      deadOps.push_back(forOp.getOperation());
      Block &loopBody = *newForOp.getBody();
      unsigned numIndVars = newForOp.getNumInductionVars();
      for (auto [k, entry] : llvm::enumerate(carried)) {
        auto [i, argInSlice] = entry;
        unsigned newIdx = forOp.getNumResults() + k;
        Value oldArg = loopBody.getArgument(i + numIndVars);
        Value newArg = loopBody.getArgument(newIdx + numIndVars);
        Attribute enc = layout.lookup(argInSlice ? oldArg : forOp.getResult(i));
        // A result that reuses an existing remat keeps that mapping.
        if (!valuesWithExistingRemat.contains(forOp.getResult(i)))
          mapping.map(forOp.getResult(i), newForOp.getResult(newIdx));
        if (argInSlice) {
          mapping.map(oldArg, newArg);
          LLVM_DEBUG({
            DBGS() << "mapping forOp " << oldArg << " to " << newArg << '\n';
          });
        }
        addRematValue(newForOp.getResult(i), enc, newForOp.getResult(newIdx));
        if (argInSlice)
          addRematValue(oldArg, enc, newArg);
        // The old slot carries the same value as the new one. If nothing in the
        // loop uses the old argument outside the slice, only users after the
        // loop still need it.
        if (argInSlice && !nonSliceOnlyValues.contains(oldArg))
          supersededSlots.emplace_back(newForOp.getResult(i),
                                       newForOp.getResult(newIdx));
      }
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      SmallVector<Type> newTypes;
      for (auto res : ifOp.getResults()) {
        if (slice.count(res)) {
          auto it = layout.find(res);
          assert(it != layout.end());

          auto oldType = cast<RankedTensorType>(res.getType());
          Type newType = oldType.cloneWithEncoding(it->second);
          newTypes.push_back(newType);
        }
      }
      scf::IfOp newIfOp =
          replaceIfOpWithNewSignature(builder, ifOp, newTypes, replacements);
      unsigned oldIdx = 0;
      unsigned newIdx = ifOp.getNumResults();
      for (auto res : ifOp.getResults()) {
        if (slice.count(res)) {
          // Why can't we use res instead of ifOp.getResult(oldIdx)?
          mapping.map(ifOp.getResult(oldIdx), newIfOp.getResult(newIdx));
          addRematValue(ifOp.getResult(oldIdx), layout[res],
                        newIfOp.getResult(newIdx));
          ++newIdx;
        }
        ++oldIdx;
      }
      deadOps.push_back(ifOp.getOperation());
      continue;
    }
    builder.setInsertionPoint(op);
    if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
      auto yieldOperands = llvm::to_vector(yieldOp.getOperands());
      auto &operandsSet = yieldOperandsMap[op];
      SmallVector<int> operandsToRewrite(operandsSet.begin(),
                                         operandsSet.end());
      // Sort so that operands are added in the same order as the new scf
      // results/arguments.
      std::sort(operandsToRewrite.begin(), operandsToRewrite.end());
      for (int operandIdx : operandsToRewrite) {
        OpOperand &edge = op->getOpOperand(operandIdx);
        Value value = mapping.lookupOrDefault(edge.get());
        if (Attribute encoding = yieldConversions.lookup(&edge)) {
          // If %x is rematerialized as %x_new before the if, %x_new
          // dominates both yields and can feed the else conversion. If
          // %x_new is defined inside then, convert the original %x in else.
          if (!domInfo.dominates(value, op))
            value = edge.get();
          auto type = cast<RankedTensorType>(value.getType());
          value = ttg::ConvertLayoutOp::create(
              builder, op->getLoc(), type.cloneWithEncoding(encoding), value);
        }
        yieldOperands.push_back(value);
      }
      scf::YieldOp::create(builder, op->getLoc(), yieldOperands);
      op->erase();
      continue;
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      auto tensorType = cast<RankedTensorType>(constant.getType());
      auto newType = tensorType.cloneWithEncoding(layout[constant.getResult()]);
      auto value =
          cast<DenseElementsAttr>(constant.getValue()).reshape(newType);
      auto newOp = arith::ConstantOp::create(builder, op->getLoc(), value);
      mapping.map(constant.getResult(), newOp.getResult());
      addRematValue(constant.getResult(), layout[constant.getResult()],
                    newOp.getResult());
      continue;
    }
    Operation *newOp = builder.clone(*op, mapping);
    for (auto [old, newV] : llvm::zip(op->getResults(), newOp->getResults())) {
      auto it = layout.find(old);
      if (it == layout.end())
        continue;
      auto newType =
          cast<RankedTensorType>(old.getType()).cloneWithEncoding(it->second);
      newV.setType(newType);
      addRematValue(old, it->second, newV);
    }
  }
  // Add the rewritten convert to the replacements so it is removed from the
  // remat maps and has its uses replaced like the other ops we delete.
  replacements.emplace_back(convertOp.getResult(),
                            mapping.lookup(convertOp.getSrc()));
  opToDelete.insert(convertOp);

  updateRematMapping(replacements);
  assert(!mappedValues.contains(convertOp.getResult()) &&
         "rewritten conversion remains in rematerialization maps");
  for (auto &kv : replacements) {
    builder.replaceAllUsesWith(std::get<0>(kv), std::get<1>(kv));
  }

  // Do not carry the same value twice, in two layouts: serve the users after
  // the loop from the new slot through one convert, which leaves the old slot
  // dead for the loop cleanup. Carrying both made the conversion to LLVM
  // leave a tensor -> tensor cast chain it could not fold.
  for (auto [oldResult, newResult] : supersededSlots) {
    if (oldResult.use_empty())
      continue;
    builder.setInsertionPointAfter(newResult.getDefiningOp());
    auto cvt = ttg::ConvertLayoutOp::create(builder, oldResult.getLoc(),
                                            oldResult.getType(), newResult);
    builder.replaceAllUsesWith(oldResult, cvt);
  }

  for (Operation *op : deadOps)
    opToDelete.insert(op);
}

void LayoutRematerialization::rewriteSlice(
    SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
    const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    ttg::ConvertLayoutOp convertOp) {
  IRMapping mapping;
  rewriteSlice(slice, layout, existingRemats, convertOp, mapping);
}

void LayoutRematerialization::setEncoding(DenseMap<Value, Attribute> &values,
                                          ValueRange ops, Attribute &layout,
                                          SmallVector<Value> &changed,
                                          Operation *op) {
  for (Value value : ops) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    Attribute dstEncoding;
    if (isa<ttg::ConvertLayoutOp>(op)) {
      // Try to remove the convert by making the dst encoding match the source
      // encoding.
      dstEncoding = layout;
    } else {
      dstEncoding = inferDstEncoding(op, layout);
    }
    // Don't propagate a failed (null) layout inference; it later crashes
    // layout inference for the sort+cumsum tt.scan kernel (#7336).
    if (!dstEncoding)
      continue;
    if (!values.contains(value)) {
      values[value] = dstEncoding;
      changed.push_back(value);
    }
  }
}

SmallVector<Value>
LayoutRematerialization::propagateToUsers(DenseMap<Value, Attribute> &values,
                                          Value value, Attribute &layout) {
  SmallVector<Value> changed;
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    // Do not propagate layout through side-effecting operations like atomics.
    // Cloning them with a different encoding would cause them to execute
    // multiple times, producing incorrect results (e.g., double-counting).
    if (!canBeRemat(user))
      continue;
    if (!user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() &&
        !user->hasTrait<OpTrait::Elementwise>())
      continue;
    // Rewriting a user whose other operands are not available in `layout`
    // converts each of them, so propagating into it trades the user's convert
    // for one per operand and leaves the rest of its slice in both layouts.
    // An operand is available if it is propagated to `layout`, has a remat in
    // it, or is a value whose convert canonicalization folds away: a splat, a
    // make_range or a splat constant. Like those folds, it looks only at the
    // operand's definition: for an operand such as muli(splat, splat) the user
    // is not rewritten, and the slice values it uses are then made in both
    // layouts, without a convert. A remat that does not dominate the user is a
    // convert that survived its own remat; getValueAs converts the operand
    // again, and a later CSE merges the two converts.
    // Still propagate through a user whose results already have a remat in
    // `layout`: forwardPropagateRemat does not rewrite it, so its users are
    // still propagated.
    auto isAvailable = [&](Value operand) {
      if (!isa<RankedTensorType>(operand.getType()) ||
          values.lookup(operand) == layout || getRematValue(operand, layout))
        return true;
      Operation *def = operand.getDefiningOp();
      if (isa_and_nonnull<tt::SplatOp, tt::MakeRangeOp>(def))
        return true;
      auto cst = dyn_cast_or_null<arith::ConstantOp>(def);
      return cst && isa<SplatElementsAttr>(cst.getValue());
    };
    auto hasRemat = [&](Value result) {
      return static_cast<bool>(getRematValue(result, layout));
    };
    if (!llvm::all_of(user->getOperands(), isAvailable) &&
        !llvm::all_of(user->getResults(), hasRemat))
      continue;
    setEncoding(values, user->getResults(), layout, changed, user);
  }
  return changed;
}

void LayoutRematerialization::propagateLayout(
    DenseMap<Value, Attribute> &values) {
  SmallVector<Value> queue;
  for (auto it : values)
    queue.push_back(it.first);

  while (!queue.empty()) {
    Value currentValue = queue.back();
    Attribute layout = values[currentValue];
    queue.pop_back();
    SmallVector<Value> changed = propagateToUsers(values, currentValue, layout);

    LLVM_DEBUG({
      DBGS() << "propagateLayout considering " << currentValue
             << ", which has layout:\n";
      DBGS() << "  " << layout << "\n";
      DBGS() << "changed: " << changed.size() << "\n";
      for (auto &v : changed) {
        DBGS().indent(2) << "value: " << v << "\n";
      }
    });

    queue.insert(queue.end(), changed.begin(), changed.end());
  }
}

Value LayoutRematerialization::getValueAs(Value value, Attribute encoding,
                                          Operation *user) {
  return getValueAsImpl(
      value, encoding,
      [this, user](Value v, Attribute enc) {
        // Only reuse an existing remat if it dominates the op being rewritten;
        // otherwise fall back to `v`, which getValueAsImpl converts right after
        // its definition if the encoding differs. Checking `user` stands in for
        // checking its clone because rewriteOp inserts the clone immediately
        // before `user`.
        Value rematValue = getRematValue(v, enc);
        if (!rematValue)
          return v;
        if (domInfo.properlyDominates(rematValue, user))
          return rematValue;
        LDBG("getValueAs: skip non-dominating remat " << rematValue);
        return v;
      },
      [this](Value v, Attribute enc, Value converted) {
        addRematValue(v, enc, converted);
      });
}

Operation *LayoutRematerialization::cloneElementwise(OpBuilder &rewriter,
                                                     Operation *op,
                                                     Attribute encoding) {
  return cloneElementwiseImpl(
      rewriter, op, encoding,
      [](Operation *op, Attribute encoding) {
        return ttgi::inferSrcEncoding(op, encoding);
      },
      [this, op](Value value, Attribute encoding) {
        return getValueAs(value, encoding, op);
      });
}

Operation *LayoutRematerialization::rewriteOp(Operation *op,
                                              Attribute encoding) {
  opToDelete.insert(op);
  OpBuilder rewriter(op);

  if (op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
      op->hasTrait<OpTrait::Elementwise>()) {
    Operation *newOp = cloneElementwise(rewriter, op, encoding);
    for (auto [oldResult, newResult] :
         llvm::zip(op->getResults(), newOp->getResults())) {
      if (oldResult.getType() == newResult.getType()) {
        oldResult.replaceAllUsesWith(newResult);
        continue;
      }
      addRematValue(oldResult, encoding, newResult);
    }
    return newOp;
  }

  llvm::report_fatal_error("unexpected op in rewrite");
  return nullptr;
}

void LayoutRematerialization::forwardPropagateRemat(
    DenseMap<Value, Attribute> &valuesToPropagate) {
  if (valuesToPropagate.empty())
    return;

  propagateLayout(valuesToPropagate);

  LLVM_DEBUG({
    DBGS() << "forwardPropagateRemat remat the value with new layout:\n";
    for (auto &kv : valuesToPropagate) {
      DBGS().indent(2) << "value: " << kv.first << "\n";
      DBGS().indent(2) << "to layout:" << kv.second << "\n";
    }
  });

  std::deque<Region *> regQueue = {&funcOp->getRegion(0)};
  while (!regQueue.empty()) {
    Region *currentRegion = regQueue.front();
    regQueue.pop_front();
    for (Operation &op : currentRegion->getOps()) {

      bool needRewrite = false;
      for (Value result : op.getResults()) {
        // Only care about value in the given set.
        if (!valuesToPropagate.contains(result))
          continue;
        Attribute layout = valuesToPropagate[result];
        Value rematValue = getRematValue(result, layout);
        // If the value is already rematerialized, skip it.
        if (rematValue)
          continue;
        auto encoding = cast<RankedTensorType>(result.getType()).getEncoding();
        // If the encoding is already what we want, skip it.
        if (encoding == layout)
          continue;
        needRewrite = true;
      }

      if (needRewrite) {
        // The scf::ForOp and scf::IfOp are handled separately in
        // rewriteSlice. Just skip those two ops here.
        if (!isa<scf::ForOp, scf::IfOp>(op)) {
          // Create the op with the new layout.
          rewriteOp(&op, valuesToPropagate[op.getResult(0)]);
        }
      } else if (auto assertOp = dyn_cast<tt::AssertOp>(&op)) {
        // Only need to deal with the first operand which is the condition
        // tensor.
        Value operand = assertOp->getOperand(0);
        if (!valuesToPropagate.contains(operand))
          continue;
        Value newOperand = getRematValue(operand, valuesToPropagate[operand]);
        // A surviving convert recorded as a remat can sit after the assert.
        if (!newOperand || !domInfo.properlyDominates(newOperand, assertOp)) {
          LDBG("forwardPropagateRemat: no dominating remat for assert operand "
               << operand);
          continue;
        }
        assertOp->setOperand(0, newOperand);
      } else if (auto descStore = dyn_cast<tt::DescriptorStoreOp>(&op)) {
        // Only need to deal with the store value
        Value operand = descStore.getSrc();
        if (!valuesToPropagate.contains(operand) ||
            keepsStoreLayout(descStore, valuesToPropagate[operand]))
          continue;
        Value newOperand = getRematValue(operand, valuesToPropagate[operand]);
        if (!newOperand || !domInfo.properlyDominates(newOperand, descStore)) {
          LLVM_DEBUG({
            DBGS() << "forwardPropagateRemat no dominating remat src value for "
                      "desc store:\n";
            DBGS().indent(2) << "origin src: " << operand << "\n";
            DBGS().indent(2)
                << "to layout:" << valuesToPropagate[operand] << "\n";
          });
          continue;
        }
        descStore.getSrcMutable().assign(newOperand);
      }

      for (Region &R : op.getRegions())
        regQueue.push_back(&R);
    }
  }
}

LogicalResult LayoutRematerialization::getConvertBackwardSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
    DenseMap<Value, Attribute> &layout,
    DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    std::function<bool(Operation *)> stopPropagation) {
  // Allow re-using existing conversions for a value if it dominates the use.
  auto getExistingConversion = [&](OpOperand &value, Attribute encoding) {
    Value remat = getRematValue(value.get(), encoding);
    if (!remat)
      return Value();
    // `value` can be replaced with an existing rematerialization if it
    // dominates the current use of value.
    Operation *user = value.getOwner();
    if (domInfo.properlyDominates(remat, user)) {
      existingRemats.try_emplace({value.get(), encoding}, remat);
      return remat;
    }
    // FIXME: If the current user is a conversion, then we know it will become
    // a no-op when its operand is replaced with `remat`, but we need to check
    // that its users are all dominated by `remat` so the IR is valid.
    // if (isa<ConvertLayoutOp>(user) && remat.getDefiningOp() &&
    //     domInfo.properlyDominates(user, remat.getDefiningOp())) {
    //   for (Operation *op : user->getUsers()) {
    //     if (!domInfo.dominates(remat, op))
    //       return Value();
    //   }
    //   return remat;
    // }

    // There is an existing rematerialization, but it doesn't dominate all the
    // uses we care about, so ensure it isn't used.
    existingRemats[{value.get(), encoding}] = Value();
    return Value();
  };

  return ttgi::getConvertBackwardSlice(root, slice, rootEncoding, layout,
                                       stopPropagation, getExistingConversion);
}

LogicalResult LayoutRematerialization::getRematerializableSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &sliceArg,
    DenseMap<Value, Attribute> &layoutArg,
    DenseMap<std::pair<Value, Attribute>, Value> &existingRematsArg,
    std::function<bool(Operation *)> stopPropagation) {
  // Operate on copies of the input, we do not want to modify them unless we
  // have succeeded.
  SetVector<Value> slice = sliceArg;
  DenseMap<Value, Attribute> layout = layoutArg;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats =
      existingRematsArg;
  LogicalResult result = getConvertBackwardSlice(
      root, rootEncoding, slice, layout, existingRemats, stopPropagation);
  if (result.failed() || slice.empty())
    return failure();

  // Check if all the operations in the slice can be rematerialized.
  for (Value v : slice) {
    if (Operation *op = v.getDefiningOp()) {
      if (!isRematerializableInSlice(op))
        return failure();
    }
  }

  // Check to prevent rematerializing loads from pointers that are stored to
  // elsewhere with a DIFFERENT encoding.
  //
  // When rematerializing memory operations with different encodings, we must
  // ensure that operations on the same pointer use consistent thread-to-address
  // mappings. Otherwise, different work-items will access different addresses
  // for the same logical element, creating a race condition.
  //
  // Example: If in_out_ptr0 is loaded in this slice (to be rematerialized with
  // #blocked1), and there's a store to in_out_ptr0 elsewhere with #blocked,
  // we would create:
  //   - Path 1 (store): Lane 0 writes to address X (encoding #blocked)
  //   - Path 2 (load):  Lane 0 reads from address Y (encoding #blocked1,
  //   transposed)
  // This creates a race where lanes read/write each other's data.
  //
  // However, if the store uses the SAME encoding (rootEncoding), both the load
  // and store would use the same thread-to-address mapping, which is safe.
  for (Value v : slice) {
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;

    // Check loads - if the pointer is stored to with a different encoding,
    // reject
    Value ptr;
    if (auto loadOp = dyn_cast<tt::LoadOp>(op))
      ptr = loadOp.getPtr();
    else if (auto descLoadOp = dyn_cast<tt::DescriptorLoadOp>(op))
      ptr = descLoadOp.getDesc();
    else
      continue;

    Value basePtr = getBasePointer(ptr);
    if (isPointerStoredWithDifferentEncoding(basePtr, funcOp, rootEncoding)) {
      LDBG("Rejecting slice: pointer "
           << basePtr << " is loaded (in slice) with encoding " << rootEncoding
           << " but stored elsewhere with different encoding");
      return failure();
    }
  }

  sliceArg = std::move(slice);
  layoutArg = std::move(layout);
  existingRematsArg = std::move(existingRemats);
  return success();
}

bool LayoutRematerialization::backwardRematerialization() {
  // Go through each ConvertLayoutOp.
  SmallVector<ttg::ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ttg::ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  bool changed = false;
  for (ttg::ConvertLayoutOp convertOp : convertOps) {
    backwardRematerialization(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }

  return changed;
}

bool LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast() {
  // Go through each ConvertLayoutOp.
  SmallVector<ttg::ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ttg::ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  bool changed = false;
  for (ttg::ConvertLayoutOp convertOp : convertOps) {
    hoistConvertOnTopOfExtOrBroadcast(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }
  return changed;
}

bool LayoutRematerialization::hoistConvertIntoConditionals() {
  // Go through each ConvertLayoutOp.
  SmallVector<ttg::ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ttg::ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  bool changed = false;
  for (ttg::ConvertLayoutOp convertOp : convertOps) {
    hoistConvertIntoConditionals(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }
  return changed;
}

static bool isExpensiveMathOp(Operation *op) {
  // These operations are either multiple instructions or have throughput
  // lower than 16 according to the arithmetic instructions table in:
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions
  return isa<arith::DivFOp, math::ErfcOp, math::SinhOp, math::CoshOp,
             math::TanhOp, math::AsinhOp, math::AcoshOp, math::AtanhOp,
             math::CtPopOp, math::CountLeadingZerosOp,
             math::CountTrailingZerosOp, math::ExpOp, math::Exp2Op,
             math::ExpM1Op, math::LogOp, math::Log2Op, math::Log10Op,
             math::Log1pOp, math::SinOp, math::CosOp, math::TanOp, math::AsinOp,
             math::AcosOp, math::AtanOp, math::Atan2Op, math::PowFOp,
             math::SqrtOp, math::RsqrtOp, math::ErfOp, math::CbrtOp>(op);
}

static int64_t getByteCount(RankedTensorType tensorTy, int64_t minElementCount,
                            int64_t minBitWidth) {
  int64_t elementCount = tensorTy.getNumElements();
  int64_t dtypeBitWidth = 0;
  auto elemType = tensorTy.getElementType();
  if (!isa<tt::PointerType>(elemType)) {
    dtypeBitWidth = getIntOrFloatOrPtrBitWidth(elemType);
  }
  if (elementCount < minElementCount) {
    elementCount = minElementCount;
  }
  if (dtypeBitWidth < minBitWidth) {
    dtypeBitWidth = minBitWidth;
  }
  return (elementCount * dtypeBitWidth) >> 3;
}

static int64_t getByteCount(Value result, int64_t minElementCount = 0,
                            int64_t minBitWidth = 0) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType()))
    return getByteCount(tensorTy, minElementCount, minBitWidth);
  return (std::max<int64_t>(minElementCount, 0) *
          std::max<int64_t>(minBitWidth, 0)) >>
         3;
}

// Cost per byte of a sub-group shuffle convert, relative to load (8) / arith
// (1) / SLM (96). Set by cost-model reasoning: a shuffle is a small multiple
// of a register move, far below an SLM round-trip. No current representative
// kernel produces a shuffle convert that reaches this path, so the value could
// not be tuned from a benchmark sweep; refine if such a workload surfaces
// (#7731).
static constexpr int64_t SHUFFLE_RATE = 2;

/// Compute the cost of a ConvertLayoutOp from a tensor of type \p srcType
/// (placed in the region of \p scope) producing a tensor with encoding
/// \p resultEncoding. \p convertCostCache is a pass-level memoization cache
/// keyed by (srcType, resultEncoding); the cost is a pure function of these two
/// values so it is always safe to reuse a cached result. The cost depends on
/// the direction of the convert, so price the convert that is built.
static int64_t getConvertCost(
    RankedTensorType srcType, Attribute resultEncoding, Operation *scope,
    DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache) {
  // Consult the pass-level cache before doing any layout computation.
  std::pair<Type, Attribute> cacheKey{srcType, resultEncoding};
  if (auto it = convertCostCache.find(cacheKey); it != convertCostCache.end())
    return it->second;

  auto resultType = srcType.cloneWithEncoding(resultEncoding);
  // Compute once: register-reorder and sub-group-shuffle are disjoint
  // categories, so the expensive cvtIsSubGroupShuffle call is only needed when
  // the convert is not a register reorder.
  bool reordersRegisters = cvtReordersRegisters(srcType, resultType);
  int64_t cost;
  // A sub-group shuffle exchanges one register per element across the lanes
  // of a single warp; it never round-trips through SLM. It scales at roughly
  // one shuffle per element (#7731), so price it per byte like the other
  // register-resident ops in this model, not at the SLM rate below. The SLM
  // element-count floor does not apply (no banking), but a nonzero
  // minimum-work floor is kept (a shuffle of any nonempty tensor is not
  // free), and the 32-bit minimum still applies (a sub-word value occupies a
  // full register). Must stay > 0: a zero cost would make every shuffle
  // convert look worth removing and drive over-rematerialization (the `>=`
  // gate in isRematBeneficial; cf. @reduce_cvt2).
  if (!reordersRegisters &&
      ttgi::cvtIsSubGroupShuffle(srcType, resultType, ttgi::isLTS(scope))) {
    int64_t shuffleBytes =
        getByteCount(srcType, /*minElementCount=*/1, /*minBitWidth=*/32);
    cost = SHUFFLE_RATE * shuffleBytes;
  } else {
    // The minimum element count models the SLM round-trip granularity (one
    // element per bank). A convert that only reorders registers within a thread
    // performs no SLM round-trip, so that floor does not apply to it: it
    // inflated the cost of tiny converts (e.g. a single-element reduction
    // result) by orders of magnitude, which made rematerialization duplicate a
    // global load and a reduction in order to remove an almost-free convert
    // (#7540). The minimum bit width still applies, as sub-word values occupy a
    // full register.
    int64_t minElementCount = reordersRegisters ? 0 : 32;
    int64_t convertLayoutBytes = getByteCount(srcType, minElementCount, 32);
    // 32 × bytes × 3 = 96 × bytes is a coarse model for the SLM round-trip
    // rate (one load + one store through shared memory, plus synchronisation
    // barrier). The 32× base factor and ×3 multiplier should be refined with
    // measured Intel SLM load/store and synchronisation costs on each target
    // architecture (#7731).
    cost = 32 * convertLayoutBytes * 3;
  }
  convertCostCache[cacheKey] = cost;
  return cost;
}

static int64_t getConvertCost(
    Value convertSrc, Attribute resultEncoding,
    DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache) {
  return getConvertCost(
      cast<RankedTensorType>(convertSrc.getType()), resultEncoding,
      convertSrc.getParentRegion()->getParentOp(), convertCostCache);
}

/// Compute the set of values in \p slice that are transitively used outside
/// the slice (excluding uses by \p convertOp). Values used only within the
/// slice are "slice-only" and don't contribute to rematerialization cost. The
/// outside uses of the values in \p movedBoundary, if given, are not counted:
/// the caller redirects them to a convert of the new value (see
/// getMovableBoundary), so they keep nothing of the old slice alive.
static SetVector<Value>
getNonSliceOnlyValues(const SetVector<Value> &slice,
                      ttg::ConvertLayoutOp convertOp,
                      const SetVector<Value> *movedBoundary = nullptr) {
  SetVector<Operation *> sliceOps;
  for (Value v : slice)
    if (Operation *op = v.getDefiningOp())
      sliceOps.insert(op);

  SetVector<Value> nonSliceOnlyValues;
  for (Value v : slice) {
    for (auto &use : v.getUses()) {
      auto *user = use.getOwner();
      if (user == convertOp || sliceOps.contains(user))
        continue;
      // The outside uses of a moved boundary value are redirected to a convert
      // of the new value, so they keep nothing of the old slice alive.
      if (movedBoundary && movedBoundary->contains(v))
        continue;
      nonSliceOnlyValues.insert(v);
      break;
    }
  }
  // Expand the set to all transitive operands in the slice.
  for (size_t i = 0; i < nonSliceOnlyValues.size(); ++i) {
    Value v = nonSliceOnlyValues[i];
    if (auto *op = v.getDefiningOp()) {
      for (auto operand : op->getOperands())
        if (slice.contains(operand))
          nonSliceOnlyValues.insert(operand);
    }
    // TODO: Handle block arguments.
  }
  return nonSliceOnlyValues;
}

/// Ratio by which rematerializing \p result into \p rematEncoding increases
/// the number of unique elements each thread processes (at least 1). A layout
/// that replicates the tensor across lanes or warps makes every elementwise op
/// in the slice run once per replica (triton-lang/triton#10129, #8272).
static unsigned getCostFactor(Value result, Attribute rematEncoding) {
  if (!rematEncoding)
    return 1;
  auto tensorType = cast<RankedTensorType>(result.getType());
  unsigned oldElemsPerThread = ttg::getUniqueElemsPerThread(tensorType);
  unsigned newElemsPerThread =
      ttg::getUniqueElemsPerThread(rematEncoding, tensorType.getShape());
  return std::max(1u, newElemsPerThread / oldElemsPerThread);
}

/// Whether \p load, relabeled to the encoding \p layout gives it, still lowers
/// to a 2D block load. This is the layout-dependent part of the check
/// LowerTo2DBlockLoad makes, so that the two cannot drift apart: a load whose
/// only user is a tt.trans of the inner two dims folds into a transposed 2D
/// block load, whatever the row-major tile check says of the load itself.
static bool lowersTo2DBlockLoad(tt::DescriptorLoadOp load,
                                const DenseMap<Value, Attribute> &layout) {
  auto loadTy = cast<RankedTensorType>(load.getType());
  if (auto it = layout.find(load.getResult()); it != layout.end())
    loadTy = loadTy.cloneWithEncoding(it->second);
  // The clone only has the users that are in the slice, so those are the ones
  // LowerTo2DBlockLoad sees: a user outside the slice stays on the original.
  SmallVector<Operation *> sliceUsers;
  for (Operation *user : load->getUsers())
    if (llvm::any_of(user->getResults(),
                     [&](Value r) { return layout.count(r); }))
      sliceUsers.push_back(user);
  if (sliceUsers.size() == 1)
    if (auto trans = dyn_cast<tt::TransOp>(sliceUsers.front());
        trans && ttgi::isInnerDimsTranspose(trans.getOrder())) {
      auto it = layout.find(trans.getResult());
      auto transTy = trans.getType().cloneWithEncoding(it->second);
      if (ttgi::isDescriptorLoadTileLowerable(load, transTy,
                                              /*transposed=*/true))
        return true;
    }
  return ttgi::isDescriptorLoadTileLowerable(load, loadTy);
}

/// The work a relabeled tt.reduce adds when its operand moves to the encoding
/// \p layout gives it: the reduction along the axis is priced like the one
/// isRematBeneficial charges for a duplicated reduce (lanes, plus the warps
/// that exchange through SLM at the SLM rate), and only the increase over the
/// old layout counts.
static int64_t
getRelabeledReduceCost(tt::ReduceOp reduce,
                       const DenseMap<Value, Attribute> &layout) {
  Value src = reduce.getOperands().front();
  auto it = layout.find(src);
  if (it == layout.end())
    return 0;
  auto srcTy = cast<RankedTensorType>(src.getType());
  unsigned axis = reduce.getAxis();
  auto cost = [&](Attribute encoding) {
    return int64_t(ttg::getThreadsPerWarp(encoding, srcTy.getShape())[axis]) +
           8 * int64_t(ttg::getWarpsPerCTA(encoding, srcTy.getShape())[axis]);
  };
  return std::max<int64_t>(0, cost(it->second) - cost(srcTy.getEncoding()));
}

/// Determine whether rematerializing \p slice into the encodings in \p layout
/// is beneficial given that it will eliminate \p convertOp. \p newCvtCost is
/// the cost the caller adds on top of what is priced here: the new convert ops
/// it creates, and any other work the relabeled slice does that this function
/// does not see (it prices a load only when the load is duplicated).
///
/// \p movedBoundary, if given, is the set of values the caller moves instead
/// of cloning (see getMovableBoundary): their outside uses keep none of the
/// old slice alive, so nothing is duplicated and the slice-only work is
/// priced as relabeled, including the reductions whose layout changes.
///
/// A duplicated 2D block I/O descriptor load that would lower to a gather in
/// its new layout is never worth cloning (issue #9092), whatever the cost.
/// Then the function returns false, and sets \p vetoedGatherLoad (if given)
/// to whether the cost model alone would have accepted: the only case in which
/// the caller may move the slice instead. \p ignoreGatherLoadVeto skips the
/// veto, for a caller that knows the load is not duplicated in the end (see
/// onlyConvertSourceLeavesViaStores).
static bool isRematBeneficial(
    ttg::ConvertLayoutOp convertOp, const SetVector<Value> &slice,
    const DenseMap<Value, Attribute> &layout, int64_t newCvtCost,
    DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache,
    const SetVector<Value> *movedBoundary = nullptr,
    bool *vetoedGatherLoad = nullptr, bool ignoreGatherLoadVeto = false) {
  auto nonSliceOnlyValues =
      getNonSliceOnlyValues(slice, convertOp, movedBoundary);

  SetVector<Operation *> sliceOps;
  for (Value v : slice)
    if (Operation *op = v.getDefiningOp())
      sliceOps.insert(op);

  int64_t convertLayoutCost = getConvertCost(
      convertOp.getSrc(), convertOp.getType().getEncoding(), convertCostCache);
  int64_t rematerialisationCost = newCvtCost;
  bool duplicatesGatherLoad = false;

  for (Operation *op : sliceOps) {
    auto dialect = op->getDialect();
    bool isOpUsedOutsideSlice = llvm::any_of(op->getResults(), [&](Value v) {
      return nonSliceOnlyValues.contains(v);
    });

    if (isa<arith::ConstantOp>(op)) {
      continue;
    } else if (isa<arith::ArithDialect, math::MathDialect>(dialect)) {
      // An elementwise op used outside the slice is duplicated and pays its
      // full cost in the new layout; a slice-only op is merely relabeled and
      // pays only the per-thread work the new layout adds over the old one.
      int64_t multiplier = isExpensiveMathOp(op) ? 8 : 1;
      for (Value result : op->getResults()) {
        int64_t cost = multiplier * getByteCount(result);
        unsigned factor = getCostFactor(result, layout.lookup(result));
        if (!isOpUsedOutsideSlice)
          factor -= 1;
        rematerialisationCost += cost * factor;
      }
      continue;
    }

    // A moved reduce is not duplicated, but it runs in the new layout, which
    // may split its axis across more lanes or warps.
    if (movedBoundary)
      if (auto reduceOp = dyn_cast<tt::ReduceOp>(op))
        rematerialisationCost += getRelabeledReduceCost(reduceOp, layout);

    // If all of the results of the op are only used within the slice, when we
    // rematerialise, this operation does not get duplicated so it does not
    // contribute to our cost model.
    if (!isOpUsedOutsideSlice)
      continue;

    // `block_io` makes a load look free to canBeRemat because a 2D block
    // message would be shared with the original. When the load would lower to
    // a gather in its new layout, the clone reads the tile a second time
    // (issue #9092). It is vetoed here and not in isExpensiveLoadOrStore,
    // which would anchor the load for every other user too: that regressed
    // loads whose rematerialization is free of duplication. The load is still
    // priced as the old model priced it, so that the caller can tell whether
    // the veto is what stands in the way.
    if (auto descLoad = dyn_cast<tt::DescriptorLoadOp>(op);
        !ignoreGatherLoadVeto && descLoad &&
        descLoad.getType().getRank() >= 2 &&
        op->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName()) &&
        !lowersTo2DBlockLoad(descLoad, layout)) {
      duplicatesGatherLoad = true;
      rematerialisationCost += 8 * getByteCount(descLoad.getResult());
      continue;
    }

    if (isa<tt::LoadOp, tt::DescriptorLoadOp, tt::DescriptorGatherOp,
            ttgi::DescriptorGatherOp, ttg::LocalLoadOp>(op)) {
      for (Value result : op->getResults())
        rematerialisationCost += 8 * getByteCount(result);
    } else if (isa<tt::ReduceOp>(op)) {
      auto reduceOp = dyn_cast<tt::ReduceOp>(op);
      ReduceOpHelper helper(reduceOp);
      if (!helper.isAssociative()) {
        LDBG("  skipped rematerialization due to non-associative reduce");
        return false;
      }
      rematerialisationCost += helper.getIntraWarpSizeWithUniqueData();
      rematerialisationCost += 8 * helper.getInterWarpSizeWithUniqueData();
    }
  }

  LLVM_DEBUG({
    DBGS() << "  convert layout cost: " << convertLayoutCost << "\n";
    DBGS() << "  rematerialisation cost: " << rematerialisationCost << "\n";
  });

  bool beneficial = convertLayoutCost >= rematerialisationCost;
  // Cloning a gather load is never worth it, whatever the cost model says. Tell
  // the caller when that was the only thing standing in the way.
  if (duplicatesGatherLoad) {
    LDBG("  skipped rematerialization: duplicates a gather load");
    if (vetoedGatherLoad)
      *vetoedGatherLoad = beneficial;
    return false;
  }
  return beneficial;
}

/// Whether the only value of \p slice with a user outside it (other than
/// \p convertOp) is the source of \p convertOp, and those users are all
/// descriptor stores. Forward propagation moves such a store onto the
/// rematerialized value, which leaves the old slice dead, so cloning it does
/// not keep a second copy of its loads alive.
static bool onlyConvertSourceLeavesViaStores(const SetVector<Value> &slice,
                                             ttg::ConvertLayoutOp convertOp) {
  SetVector<Operation *> sliceOps;
  for (Value v : slice)
    if (Operation *op = v.getDefiningOp())
      sliceOps.insert(op);
  for (Value v : slice)
    for (Operation *user : v.getUsers()) {
      if (user == convertOp || sliceOps.contains(user))
        continue;
      if (v != convertOp.getSrc() || !isa<tt::DescriptorStoreOp>(user))
        return false;
    }
  return true;
}

/// Check whether rematerializing \p slice with the target layouts in \p layout
/// would degrade a load that currently uses the 2D block I/O hardware path by
/// relabeling it into a less efficient encoding (a worse block tile, or a
/// demotion to the per-element gather fallback).
///
/// The veto is intentionally scoped to loads whose CURRENT encoding is 2D
/// block I/O eligible. For ordinary (gather) loads the existing canBeRemat /
/// isRematBeneficial cost model already governs rematerialization correctly —
/// e.g. duplicating a cheap small load to remove a convert is desirable — and
/// the message-count proxy is not a meaningful signal there. Only the
/// 2D-block path has the silent cliff this guard protects against (issue
/// #7080): an encoding change that keeps the load legal but collapses its
/// hardware tile (e.g. tile height 32 → 1, 4× more messages).
static bool rematDegradesLoad(const SetVector<Value> &slice,
                              const DenseMap<Value, Attribute> &layout) {
  for (Value v : slice) {
    Operation *defOp = v.getDefiningOp();
    if (!defOp || !isa<tt::LoadOp, tt::DescriptorLoadOp>(defOp))
      continue;

    auto it = layout.find(v);
    if (it == layout.end())
      continue; // Not relabeled.

    auto curTy = dyn_cast<RankedTensorType>(v.getType());
    if (!curTy)
      continue;

    // Only guard loads that currently ride the 2D block I/O hardware path.
    if (!ttgi::isBlockIOEligible(defOp, curTy))
      continue;

    RankedTensorType tgtTy = curTy.cloneWithEncoding(it->second);

    unsigned cur = ttgi::estimateLoadHWCost(curTy, defOp);
    unsigned tgt = ttgi::estimateLoadHWCost(tgtTy, defOp);

    if (tgt > cur)
      return true; // STRICT > — equal-cost must NOT veto.
  }

  return false;
}

/// Collect the values of \p slice that are used outside it (the boundary), if
/// they are all small enough to be converted back to their own layout, so that
/// the slice can be moved to the new layout rather than cloned next to the old
/// one: the caller builds a convert of each boundary value from its new layout
/// to its old one for the outside users, and the old slice dies. \p cost
/// receives the price of those converts. Returns false when the slice cannot be
/// moved: it has control flow, a block argument or an already rematerialized
/// value, a boundary value is larger than 1 KiB, the source of \p convertOp is
/// itself on the boundary (the move would only swap the convert for its
/// inverse), or nothing leaves the slice.
static bool getMovableBoundary(
    const SetVector<Value> &slice, const DenseMap<Value, Attribute> &layout,
    const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    ttg::ConvertLayoutOp convertOp,
    DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache,
    SetVector<Value> &boundary, int64_t &cost) {
  // A boundary value this large would trade the clone for a bigger convert.
  constexpr int64_t MaxBoundaryBytes = 1024;
  if (!existingRemats.empty())
    return false;
  SetVector<Operation *> sliceOps;
  for (Value v : slice) {
    Operation *op = v.getDefiningOp();
    // Regions are control flow, except the combiner of a reduce.
    if (!op || (op->getNumRegions() != 0 && !isa<tt::ReduceOp>(op)))
      return false;
    sliceOps.insert(op);
  }
  for (Value v : slice) {
    bool usedOutside = llvm::any_of(v.getUsers(), [&](Operation *user) {
      return user != convertOp && !sliceOps.contains(user);
    });
    if (!usedOutside)
      continue;
    if (v == convertOp.getSrc())
      return false;
    // The same minimum bit width as the price of the convert, so that a tensor
    // of pointers counts as the 32-bit elements it is converted as.
    if (getByteCount(v, /*minElementCount=*/0, /*minBitWidth=*/32) >
        MaxBoundaryBytes)
      return false;
    // Price the convert that is built: from the new layout to the old one.
    auto oldTy = cast<RankedTensorType>(v.getType());
    cost += getConvertCost(
        oldTy.cloneWithEncoding(layout.lookup(v)), oldTy.getEncoding(),
        v.getParentRegion()->getParentOp(), convertCostCache);
    boundary.insert(v);
  }
  return !boundary.empty();
}

void LayoutRematerialization::backwardRematerialization(
    ttg::ConvertLayoutOp convertOp) {
  RankedTensorType targetType = convertOp.getType();
  // We don't backward propagate the dot layout with blocked layout as parent.
  // It introduces a lot of duplicated values in multiple-threads.
  if (auto dotLayout =
          dyn_cast<ttg::DotOperandEncodingAttr>(targetType.getEncoding()))
    if (isa<ttg::BlockedEncodingAttr>(dotLayout.getParent()))
      return;
  Value oldV = convertOp.getSrc();
  // When rematerializing an expensive load past the canBeRemat anchor, only do
  // so if the convert's target layout is non-degenerate (sizePerThread not
  // all-ones). Earlier RLC runs may still carry the initial placeholder layout
  // from convert_to_ttgpuir; baking that onto the load freezes a bad layout
  // that then forward-propagates onto the shared main tile. Example of the
  // degenerate case to skip:
  //
  //   %0 = tt.descriptor_load ... -> tensor<1024xf16, #src>
  //   %1 = ttg.convert_layout %0 -> tensor<1024xf16,
  //          #ttg.slice<{dim=1, parent=#blocked<sizePerThread=[1,1],...>}>>
  //
  // Deferring until the target layout has been healed by later passes
  // preserves the good fixpoint that the unrematerialized path reaches.
  if (Operation *defOp = oldV.getDefiningOp();
      defOp && isExpensiveLoadRematCandidate(defOp)) {
    Attribute targetEnc = targetType.getEncoding();
    Attribute parentEnc = targetEnc;
    if (auto sliceEnc = dyn_cast<ttg::SliceEncodingAttr>(targetEnc))
      parentEnc = sliceEnc.getParent();
    if (auto blockedEnc = dyn_cast<ttg::BlockedEncodingAttr>(parentEnc)) {
      bool degenerate = llvm::all_of(blockedEnc.getSizePerThread(),
                                     [](unsigned v) { return v == 1; });
      if (degenerate) {
        LDBG("  skip expensive-load remat: degenerate target layout");
        return;
      }
    }
  }
  LDBG("check backward remat with source " << oldV << " encoding "
                                           << targetType.getEncoding());
  // Check to see if there are existing remat'ed values for the pair of oldValue
  // and encoding. Make sure it dominates the current conversion.
  Value newV = getRematValue(oldV, targetType.getEncoding());
  if (newV && domInfo.properlyDominates(newV, convertOp)) {
    // Replace it with the remat'ed value.
    convertOp.replaceAllUsesWith(newV);
    opToDelete.insert(convertOp);
    LDBG("found remat'ed value" << newV);
    return;
  }

  // 1. Take a backward slice of all the tensor dependencies that can be
  // rematerialized.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      existingRemats);
  if (result.failed()) {
    LDBG("  getRematerializableSlice failed");
    if (succeeded(rematerializeUpToAnchors(convertOp)))
      LDBG("  rematerialized up to anchors");
    return;
  }

  // 2. Veto if rematerialization would degrade a load encoding.
  if (rematDegradesLoad(slice, layout)) {
    LDBG("  skip remat: would degrade a load encoding");
    return;
  }

  // 3. Determine whether rematerialisation is beneficial.
  SetVector<Value> movedBoundary;
  bool vetoedGatherLoad = false;
  if (!isRematBeneficial(convertOp, slice, layout, /*newCvtCost=*/0,
                         convertCostCache, /*movedBoundary=*/nullptr,
                         &vetoedGatherLoad)) {
    // Only where the cost model would have cloned the slice but for the gather
    // load it duplicates (otherwise it has already weighed the convert and
    // found it cheaper, and nothing changes): the slice may still move. When
    // only small values leave it, convert those back to their old layout and
    // let the old slice die instead of keeping it next to the new one.
    int64_t boundaryCost = 0;
    bool cloneAnyway =
        vetoedGatherLoad && onlyConvertSourceLeavesViaStores(slice, convertOp);
    if (cloneAnyway &&
        isRematBeneficial(convertOp, slice, layout, /*newCvtCost=*/0,
                          convertCostCache, /*movedBoundary=*/nullptr,
                          /*vetoedGatherLoad=*/nullptr,
                          /*ignoreGatherLoadVeto=*/true)) {
      LDBG("  rematerializing: the other users of the source are stores that "
           "follow the slice");
    } else if (!vetoedGatherLoad ||
               !getMovableBoundary(slice, layout, existingRemats, convertOp,
                                   convertCostCache, movedBoundary,
                                   boundaryCost) ||
               !isRematBeneficial(convertOp, slice, layout, boundaryCost,
                                  convertCostCache, &movedBoundary)) {
      LDBG("  skipped rematerialization");
      return;
    }
    if (!movedBoundary.empty())
      LDBG("  moving the slice, converting " << movedBoundary.size()
                                             << " boundary values back");
  }

  LLVM_DEBUG({
    DBGS() << "  remat convert op " << convertOp << '\n';
    for (Value v : slice)
      DBGS() << "    " << v << '\n';
  });

  // Compute external-use analysis before rewriteSlice mutates slice.
  auto nonSliceOnlyValues =
      getNonSliceOnlyValues(slice, convertOp, &movedBoundary);
  SmallPtrSet<Operation *, 16> oldSliceOps;
  for (Value v : slice)
    if (Operation *op = v.getDefiningOp())
      oldSliceOps.insert(op);

  // 4. Rewrite the slice.
  rewriteSlice(slice, layout, existingRemats, convertOp);

  // Hand the outside users of the moved values a convert of the new value.
  for (Value old : movedBoundary) {
    Value newV = getRematValue(old, layout.lookup(old));
    assert(newV && "moved boundary value has no remat");
    OpBuilder builder(newV.getDefiningOp());
    builder.setInsertionPointAfter(newV.getDefiningOp());
    auto cvt = ttg::ConvertLayoutOp::create(builder, old.getLoc(),
                                            old.getType(), newV);
    old.replaceUsesWithIf(cvt.getResult(), [&](OpOperand &use) {
      return use.getOwner() != cvt && !oldSliceOps.contains(use.getOwner());
    });
  }

  // Build forward propagation candidates using pre-rewrite analysis.
  DenseMap<Value, Attribute> forwardPropagateCandidates;
  for (Value v : slice) {
    Operation *op = v.getDefiningOp();
    if (!op) {
      if (isa<BlockArgument>(v)) {
        for (Operation *user : v.getUsers()) {
          if (user == convertOp)
            continue;
          Attribute encoding = layout[v];
          if (encoding)
            forwardPropagateCandidates[v] = encoding;
          break;
        }

        BlockArgument blockArg = cast<BlockArgument>(v);
        Operation *parentOp = blockArg.getOwner()->getParentOp();
        if (auto loopOp = dyn_cast<scf::ForOp>(parentOp)) {
          OpOperand *operand = loopOp.getTiedLoopYieldedValue(blockArg);
          if (!operand)
            continue;
          unsigned iterOpIdx = operand->getOperandNumber();
          Value loopResult = loopOp->getResult(iterOpIdx);
          for (Operation *user : loopResult.getUsers()) {
            if (user == convertOp)
              continue;
            // Use the layout same as the block arg.
            Attribute encoding = layout[v];
            if (encoding)
              forwardPropagateCandidates[loopResult] = encoding;
            break;
          }
        }
      }
    } else {
      bool isOpUsedOutsideSlice = llvm::any_of(op->getResults(), [&](Value v) {
        return nonSliceOnlyValues.contains(v);
      });
      if (!isOpUsedOutsideSlice)
        continue;
      for (Value result : op->getResults()) {
        for (Operation *user : result.getUsers()) {
          if (user == convertOp)
            continue;
          Attribute encoding = layout[result];
          if (encoding)
            forwardPropagateCandidates[result] = encoding;
          break;
        }
      }
    }
  }

  LLVM_DEBUG({
    DBGS() << "  forwardPropagateCandidates: "
           << forwardPropagateCandidates.size() << "\n";
    for (const auto &[candidate, encoding] : forwardPropagateCandidates)
      DBGS() << "    " << candidate << " -> " << encoding << "\n";
  });

  // 5. Forward propagate remat values created during backward propagation.
  forwardPropagateRemat(forwardPropagateCandidates);
}

/// Whether \p convertOp produces a scale operand of a tt.dot_scaled and
/// nothing else. Such a convert targets the linear layout the block scaled DPAS
/// takes its scales in, which no other op can consume in place of it.
static bool feedsDotScaledScale(ttg::ConvertLayoutOp convertOp) {
  Value result = convertOp.getResult();
  if (!result.hasOneUse() ||
      !isa<ttg::LinearEncodingAttr>(convertOp.getType().getEncoding()))
    return false;
  auto dotScaled = dyn_cast<tt::DotScaledOp>(*result.getUsers().begin());
  return dotScaled &&
         (dotScaled.getAScale() == result || dotScaled.getBScale() == result);
}

// When the backward slice of a convert in a loop to an MMA-derived layout is
// blocked by anchors, relabel single-use rank-1 loads into that layout and
// convert the other anchors defined outside the loop once.
//
// The scale operands of a tt.dot_scaled are handled the same way (#8931). Left
// alone, their convert goes from a blocked layout to a layout that replicates
// the scales across lanes and warps, which is a round trip through SLM between
// two work-group barriers in every iteration. When the convert's source is a
// load whose only use is the convert, that load is relabeled into the scale
// layout, wherever it is. When the source is computed from other values, the
// rules above apply to them: a load before the loop is converted once there.
// Every load relabeled for a scale, directly or through shape ops, is charged
// for the reads that the replication of the scale layout adds.
LogicalResult LayoutRematerialization::rematerializeUpToAnchors(
    ttg::ConvertLayoutOp convertOp) {
  auto loop = convertOp->getParentOfType<scf::ForOp>();
  if (!loop)
    return failure();
  Attribute targetEnc = convertOp.getType().getEncoding();
  Attribute parentEnc = targetEnc;
  if (auto sliceEnc = dyn_cast<ttg::SliceEncodingAttr>(targetEnc))
    parentEnc = sliceEnc.getParent();
  bool isScale = feedsDotScaledScale(convertOp);
  if (!isa<ttg::MmaEncodingTrait>(parentEnc) && !isScale)
    return failure();
  // The load a scale convert takes its source from directly, if any.
  Operation *scaleLoad = nullptr;
  if (Operation *def = convertOp.getSrc().getDefiningOp();
      isScale && isa_and_nonnull<tt::LoadOp, tt::DescriptorLoadOp>(def))
    scaleLoad = def;

  auto isRelabeledLoad = [&](Operation *op) {
    if (!isa<tt::LoadOp, tt::DescriptorLoadOp>(op) ||
        hasEffect<MemoryEffects::Write>(op) ||
        !ttgi::isExpensiveLoadOrStore(op))
      return false;
    Value result = op->getResult(0);
    if (!result.hasOneUse())
      return false;
    // The scale load's single use is the convert itself.
    if (op == scaleLoad)
      return true;
    auto type = dyn_cast<RankedTensorType>(result.getType());
    return type && type.getRank() == 1 &&
           isUnconstrainedShapeOp(*result.getUsers().begin());
  };
  auto isLoopInvariantAnchor = [&](Operation *op) {
    return !isRematerializableInSlice(op) && !isRelabeledLoad(op) &&
           !loop->isAncestor(op);
  };

  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  if (failed(getConvertBackwardSlice(convertOp.getSrcMutable(), targetEnc,
                                     slice, layout, existingRemats,
                                     isLoopInvariantAnchor)))
    return failure();

  SmallVector<Value> anchors;
  bool relabels = false;
  for (Value v : slice) {
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;
    if (isLoopInvariantAnchor(op))
      anchors.push_back(v);
    else if (isRelabeledLoad(op))
      relabels = true;
    else if (!isRematerializableInSlice(op))
      return failure();
  }
  slice.set_subtract(anchors);
  if (slice.empty() || (anchors.empty() && !relabels))
    return failure();
  // A relabeled load that is still used outside the slice would be loaded
  // twice.
  SetVector<Value> usedOutside = getNonSliceOnlyValues(slice, convertOp);
  if (llvm::any_of(slice, [&](Value v) {
        Operation *op = v.getDefiningOp();
        return op && isRelabeledLoad(op) && usedOutside.contains(v);
      }))
    return failure();

  for (Value v : slice) {
    Value ptr;
    if (auto loadOp = v.getDefiningOp<tt::LoadOp>())
      ptr = loadOp.getPtr();
    else if (auto descLoadOp = v.getDefiningOp<tt::DescriptorLoadOp>())
      ptr = descLoadOp.getDesc();
    else
      continue;
    if (isPointerStoredWithDifferentEncoding(getBasePointer(ptr), funcOp,
                                             targetEnc))
      return failure();
  }
  if (rematDegradesLoad(slice, layout))
    return failure();

  // The anchors are converted once, so they only need to cost less than one
  // iteration of the convert. isRematBeneficial prices the in-loop part.
  int64_t anchorCvtCost = 0;
  for (Value anchor : anchors)
    anchorCvtCost += getConvertCost(anchor, layout[anchor], convertCostCache);
  // isRematBeneficial prices a load only when it is duplicated. The scale
  // layout replicates the tensor, so a load relabeled into it, or into a
  // layout inferred from it through shape ops, reads each element once per
  // replica: charge every relabeled load for the reads this adds. Each
  // replicated element is a per-lane gather, so it is priced at 32 bits at
  // least, as the convert it replaces is.
  int64_t scaleLoadCost = 0;
  if (isScale) {
    for (Value v : slice) {
      Operation *op = v.getDefiningOp();
      if (!op || !isRelabeledLoad(op))
        continue;
      scaleLoadCost += 8 *
                       getByteCount(v, /*minElementCount=*/0,
                                    /*minBitWidth=*/32) *
                       (getCostFactor(v, layout.lookup(v)) - 1);
    }
  }
  if (anchorCvtCost >
          getConvertCost(convertOp.getSrc(), targetEnc, convertCostCache) ||
      !isRematBeneficial(convertOp, slice, layout, scaleLoadCost,
                         convertCostCache))
    return failure();

  IRMapping mapping;
  for (Value anchor : anchors) {
    OpBuilder builder(convertOp.getContext());
    builder.setInsertionPointAfterValue(anchor);
    auto newType = cast<RankedTensorType>(anchor.getType())
                       .cloneWithEncoding(layout[anchor]);
    mapping.map(anchor, ttg::ConvertLayoutOp::create(
                            builder, convertOp.getLoc(), newType, anchor));
  }
  rewriteSlice(slice, layout, existingRemats, convertOp, mapping);
  return success();
}

bool LayoutRematerialization::hoistConvertDotOperand() {
  // Go through each ConvertLayoutOp.
  SmallVector<ttg::ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ttg::ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  bool changed = false;
  for (ttg::ConvertLayoutOp convertOp : convertOps) {
    hoistConvertDotOperand(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }
  return changed;
}

void LayoutRematerialization::hoistConvertDotOperand(
    ttg::ConvertLayoutOp convertOp) {
  auto targetType = convertOp.getType();

  // Only hoist when the target is a dot operand backed by an MMA-family
  // parent encoding (NVIDIA MMA on upstream, DPAS on Intel).
  auto dotEnc = dyn_cast<ttg::DotOperandEncodingAttr>(targetType.getEncoding());
  if (!dotEnc || !isa<ttg::NvidiaMmaEncodingAttr, ttgi::DpasEncodingAttr>(
                     dotEnc.getParent()))
    return;

  auto canBePipelined = [&](ttg::ConvertLayoutOp convertOp) {
    // FIXME: Check that the parent is a for loop
    auto parent = convertOp->getParentOp();
    if (!parent)
      return false;

    // Find all the dot-like ops in the for loop that have a dot operand
    // encoding on the lhs and check if any of them post-dominates the load +
    // cvt
    SmallVector<Operation *> dotLikeOps;
    parent->walk([&](Operation *op) {
      if (!isa<mlir::triton::DotOpInterface>(op))
        return;
      auto opType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!opType)
        return;
      auto dotEnc = dyn_cast<ttg::DotOperandEncodingAttr>(opType.getEncoding());
      if (!dotEnc)
        return;
      if (isa<ttg::MmaEncodingTrait>(dotEnc.getParent()))
        dotLikeOps.push_back(op);
    });
    if (dotLikeOps.empty())
      return false;
    return llvm::any_of(dotLikeOps, [&](Operation *dot) {
      return postDomInfo.postDominates(dot, convertOp);
    });
  };

  // We move convert #dot_operand next to their loads. This is done
  // so that it's then easy to pipeline these loads
  if (!canBePipelined(convertOp))
    return;

  // We hoist over any operation that can be done without data movement between
  // threads We do views and elementwise pure ops for now
  auto noDataMovement = [](Operation *op) {
    return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
           isa<tt::BroadcastOp, ttg::Fp4ToFpOp, ttg::ConvertLayoutOp,
               ttg::CastFpOpInterface>(op) ||
           isView(op);
  };
  // Stop the slice as soon as we find an operation that cannot be done without
  // data movement between threads
  auto stop = std::not_fn(noDataMovement);

  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  // Set-up the conversion "cache"
  LogicalResult result = getConvertBackwardSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      existingRemats, stop);
  if (result.failed())
    return;

  // Bail if any leaf load has a different element bitwidth than the convert
  // target. The target DotOperandEncodingAttr's kWidth / opsPerChannel is
  // parameterized for the dot-operand element width; propagating it back
  // across a width-changing op (e.g. tt.fp_to_fp fp8->fp16, arith.extf)
  // produces a convert_layout on a narrower element with a layout that does
  // not match any efficient 2D block I/O or sub-group shuffle, forcing a
  // sub-group-transpose-through-SLM fallback and disabling block I/O on the
  // load. See issue #6737.
  Type elemType = targetType.getElementType();
  if (!isa<tt::PointerType>(elemType)) {
    unsigned targetBitwidth = getIntOrFloatOrPtrBitWidth(elemType);
    for (Value v : slice) {
      Operation *def = v.getDefiningOp();
      if (!def || !isa<tt::LoadOp, tt::DescriptorLoadOp>(def))
        continue;
      auto loadTy = cast<RankedTensorType>(v.getType());
      unsigned loadBitwidth =
          getIntOrFloatOrPtrBitWidth(loadTy.getElementType());
      if (loadBitwidth != targetBitwidth) {
        LDBG("  Leaf load element bitwidth ("
             << loadBitwidth << ") differs from convert target bitwidth ("
             << targetBitwidth
             << "); skipping hoist to avoid degrading dot-operand encoding");
        return;
      }
    }
  }

  IRMapping mapping;
  OpBuilder builder(convertOp.getContext());
  SetVector<Value> innerSlice;
  for (Value v : slice) {
    if (!v.getDefiningOp()) {
      LLVM_DEBUG(
          { DBGS() << "  Block arguments not supported. Got " << v << "\n"; });
      return;
    }

    // We expect the leaves of the slice to be Load, DescriptorLoad or
    // arith::Constant This could be generalised if necessary
    if (!isa<tt::LoadOp, tt::DescriptorLoadOp>(v.getDefiningOp())) {
      auto op = v.getDefiningOp();
      if (isa<arith::ConstantOp>(op) || noDataMovement(op)) {
        innerSlice.insert(v);
        continue;
      } else {
        LLVM_DEBUG({
          DBGS() << "  Leaves must be Load, DescriptorLoad or Constant. Got "
                 << v << "\n";
        });
        return;
      }
    }
    Operation *loadOp = v.getDefiningOp();
    builder.setInsertionPointAfter(loadOp);
    auto type = dyn_cast<RankedTensorType>(loadOp->getResult(0).getType());
    if (!type)
      continue;
    auto newType = type.cloneWithEncoding(layout[loadOp->getResult(0)]);
    auto newConvertOp = ttg::ConvertLayoutOp::create(
        builder, convertOp.getLoc(), newType, loadOp->getResult(0));
    mapping.map(loadOp->getResult(0), newConvertOp.getResult());
  }

  if (innerSlice.empty()) {
    return;
  }

  LLVM_DEBUG({
    DBGS() << "  Hoisting " << convertOp << '\n';
    for (Value v : innerSlice)
      DBGS() << "    " << v << '\n';
  });

  rewriteSlice(innerSlice, layout, existingRemats, convertOp, mapping);
}

// Retry backward rematerialization on dot operand converts of single-use loads,
// such as those hoistConvertDotOperand leaves when an anchor blocked the slice.
void LayoutRematerialization::foldDotOperandConvertsIntoLoads() {
  SmallVector<ttg::ConvertLayoutOp> convertOps;
  funcOp.walk([&](ttg::ConvertLayoutOp convertOp) {
    Value src = convertOp.getSrc();
    Operation *defOp = src.getDefiningOp();
    if (isa<ttg::DotOperandEncodingAttr>(convertOp.getType().getEncoding()) &&
        isa_and_nonnull<tt::LoadOp, tt::DescriptorLoadOp>(defOp) &&
        src.hasOneUse())
      convertOps.push_back(convertOp);
  });
  for (ttg::ConvertLayoutOp convertOp : convertOps) {
    backwardRematerialization(convertOp);
    if (opToDelete.contains(convertOp))
      LDBG("folded dot operand convert into load " << convertOp.getSrc());
  }
}

// For convert left we try to hoist them above type extension to reduce the cost
// of the convert.
void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast(
    ttg::ConvertLayoutOp convertOp) {
  // DotOperand is hoisted by hoistDotOperand
  RankedTensorType targetType = convertOp.getType();
  if (isa<ttg::DotOperandEncodingAttr>(targetType.getEncoding()))
    return;
  // Hoisting an anchored store convert lets the next RLC run re-layout the
  // store (#8555).
  if (isLayoutAnchor(convertOp))
    return;

  auto isExtOrBroadcastOp = [](Operation *op) {
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, tt::BroadcastOp,
            tt::ExpandDimsOp>(op)) {
      return true;
    }
    if (auto fpToFpOp = dyn_cast<tt::FpToFpOp>(op)) {
      auto srcType = cast<RankedTensorType>(fpToFpOp.getOperand().getType());
      return getElementBitWidth(srcType) <
             getElementBitWidth(cast<RankedTensorType>(fpToFpOp.getType()));
    }
    return false;
  };
  // 1. Take a backward slice of all the tensor dependencies.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      existingRemats, isExtOrBroadcastOp);
  if (result.failed())
    return;

  SmallVector<std::pair<Operation *, Attribute>> extOrBroadcastOps;
  int64_t newCvtCost = 0;
  unsigned sliceSize = slice.size();
  for (unsigned i = 0; i < sliceSize; i++) {
    Value v = slice[i];
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;
    if (isExtOrBroadcastOp(op)) {
      Attribute srcEncoding = ttgi::inferSrcEncoding(op, layout[v]);
      if (!srcEncoding)
        return;
      // If we can rematerialize the rest of the ext slice we can ignore this
      // ext as it won't need a convert.
      if (succeeded(getRematerializableSlice(op->getOpOperand(0), srcEncoding,
                                             slice, layout, existingRemats)))
        continue;
      extOrBroadcastOps.emplace_back(op, srcEncoding);
      newCvtCost +=
          getConvertCost(op->getOperand(0), srcEncoding, convertCostCache);
    }
  }

  if (extOrBroadcastOps.empty())
    return;
  // Check that hoisting the convert is actually beneficial.
  // Always apply the cost gate (matching upstream) — isRematBeneficial
  // accounts for slice values with external users, preventing hoists that
  // would duplicate expensive ops or break dominance.
  if (rematDegradesLoad(slice, layout)) {
    LDBG("  skip remat: would degrade a load encoding");
    return;
  }
  if (!isRematBeneficial(convertOp, slice, layout, newCvtCost,
                         convertCostCache))
    return;

  // Move the convert before each ext op and rewrite the slice.
  IRMapping mapping;
  for (auto [op, srcEncoding] : extOrBroadcastOps) {
    OpBuilder builder(op);
    auto tensorType = cast<RankedTensorType>(op->getOperand(0).getType());
    auto newType = tensorType.cloneWithEncoding(srcEncoding);
    auto newConvertOp = ttg::ConvertLayoutOp::create(
        builder, convertOp.getLoc(), newType, op->getOperand(0));
    Operation *newOp = builder.clone(*op);
    newOp->setOperand(0, newConvertOp.getResult());
    auto oldType = cast<RankedTensorType>(op->getResult(0).getType());
    newOp->getResult(0).setType(
        oldType.cloneWithEncoding(layout[op->getResult(0)]));
    mapping.map(op->getResult(0), newOp->getResult(0));
    slice.remove(op->getResult(0));
  }
  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, existingRemats, convertOp, mapping);
}

void LayoutRematerialization::hoistConvertIntoConditionals(
    ttg::ConvertLayoutOp convertOp) {
  // Take the backward slice of tensor dependencies rooted at the conversion,
  // stopping at conditionals. This subslice is used to initialize the analysis.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  auto isIfOp = [](Operation *op) { return isa<scf::IfOp>(op); };
  if (failed(getRematerializableSlice(convertOp.getSrcMutable(),
                                      convertOp.getType().getEncoding(), slice,
                                      layout, existingRemats, isIfOp)))
    return;

  // Only the new yield operand on a failed edge needs an explicit conversion.
  DenseMap<OpOperand *, Attribute> yieldConversions;

  // The list of `scf.if` op results in the slice that are not rematerializable.
  // Hoisting is terminated at these values.
  SmallVector<OpResult> terminals;

  // This loop recurses through the subslices of the backwards dependencies, so
  // re-query the size of `slice`.
  for (unsigned i = 0; i != slice.size(); ++i) {
    Value v = slice[i];
    auto ifOp = v.getDefiningOp<scf::IfOp>();
    if (!ifOp)
      continue;

    Attribute rootLayout = layout.at(v);
    unsigned resIdx = cast<OpResult>(v).getResultNumber();

    // Take the backward slice along each branch.
    auto thenYield =
        cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
    auto elseYield =
        cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());

    OpOperand &thenRes = thenYield.getResultsMutable()[resIdx];
    OpOperand &elseRes = elseYield.getResultsMutable()[resIdx];

    auto newSlice = slice;
    auto newLayout = layout;
    auto newExistingRemats = existingRemats;

    LogicalResult thenResult = getRematerializableSlice(
        thenRes, rootLayout, newSlice, newLayout, newExistingRemats, isIfOp);
    LogicalResult elseResult = getRematerializableSlice(
        elseRes, rootLayout, newSlice, newLayout, newExistingRemats, isIfOp);

    // If propagation across both edges of this conditional succeeded, then we
    // don't need to hoist across it. Merge into the current slice.
    if (succeeded(thenResult) && succeeded(elseResult)) {
      slice = std::move(newSlice);
      layout = std::move(newLayout);
      existingRemats = std::move(newExistingRemats);
      continue;
    }

    // If propagation across both edges failed, then this conditional
    // terminates backwards rematerialization.
    if (failed(thenResult) && failed(elseResult)) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    // Only hoist into conditionals inside loops. The assumption is that an if
    // inside a loop executes fewer than the total number of loop iterations,
    // making this hoist profitable.
    if (!isa<scf::ForOp>(ifOp->getParentOp())) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    slice = std::move(newSlice);
    layout = std::move(newLayout);
    existingRemats = std::move(newExistingRemats);
    // The layout conversion can be rematerialized along one edge but not the
    // other. We can hoist the conversion into the other branch. Push this
    // into the subslice list for analysis.
    yieldConversions[succeeded(thenResult) ? &elseRes : &thenRes] = rootLayout;
  }

  // Exit early if there is nothing to do.
  if (yieldConversions.empty())
    return;

  // Rematerialize failed hoists right before the condtional, and hoist those
  // that succeeded into the branch and then rewrite the slice.
  IRMapping mapping;
  SmallVector<Operation *> newConverts;
  auto hoistRemat = [&](OpBuilder &b, Value v, Attribute encoding) {
    auto tensorType = cast<RankedTensorType>(v.getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    Value newCvt =
        ttg::ConvertLayoutOp::create(b, convertOp.getLoc(), newType, v);

    newConverts.push_back(newCvt.getDefiningOp());
    mapping.map(v, newCvt);
    slice.remove(v);
  };
  for (Value v : terminals) {
    OpBuilder b(v.getContext());
    b.setInsertionPointAfter(v.getDefiningOp());
    hoistRemat(b, v, layout.at(v));
  }

  // Do not hoist a convert into conditionals if doing so would degrade a load
  // that currently rides the 2D block I/O hardware path (issue #7080).
  if (rematDegradesLoad(slice, layout)) {
    LDBG("  skip remat: would degrade a load encoding");
    for (auto it = newConverts.rbegin(); it != newConverts.rend(); ++it)
      (*it)->erase();
    return;
  }

  // Check that rematerializing the slice is actually beneficial before
  // rewriting. This prevents cloning expensive loads into conditional branches
  // when the duplication cost exceeds the convert cost. Use newCvtCost=0
  // (matching backwardRematerialization pattern) since we're hoisting into
  // branches where the convert would be eliminated.
  if (!isRematBeneficial(convertOp, slice, layout, /*newCvtCost=*/0,
                         convertCostCache)) {
    // Clean up orphaned convert ops created by hoistRemat before returning.
    for (auto it = newConverts.rbegin(); it != newConverts.rend(); ++it)
      (*it)->erase();
    return;
  }

  rewriteSlice(slice, layout, existingRemats, convertOp, mapping,
               yieldConversions);
}

bool backwardRematerialization(
    ModuleOp module,
    DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache) {
  bool changed = false;
  module.walk([&](tt::FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp, convertCostCache);
    changed |= layoutRemat.backwardRematerialization();
    layoutRemat.cleanup();
  });
  return changed;
}

void hoistConvert(
    ModuleOp module,
    DenseMap<std::pair<Type, Attribute>, int64_t> &convertCostCache) {
  module.walk([&](tt::FuncOp funcOp) {
    {
      LayoutRematerialization layoutRemat(funcOp, convertCostCache);
      layoutRemat.hoistConvertOnTopOfExtOrBroadcast();
      layoutRemat.cleanup();
    }
    {
      LayoutRematerialization layoutRemat(funcOp, convertCostCache);
      layoutRemat.hoistConvertIntoConditionals();
      layoutRemat.cleanup();
    }
    {
      LayoutRematerialization layoutRemat(funcOp, convertCostCache);
      layoutRemat.hoistConvertDotOperand();
      layoutRemat.cleanup();
    }
    // The hoists leave the original producers dead but alive; erase them so a
    // load whose convert was hoisted has a single use.
    eraseTriviallyDeadOps(funcOp);
    {
      LayoutRematerialization layoutRemat(funcOp, convertCostCache);
      layoutRemat.foldDotOperandConvertsIntoLoads();
      layoutRemat.cleanup();
    }
  });
}
} // namespace

class TritonIntelGPURemoveLayoutConversionsPass
    : public triton::gpu::intel::impl::
          TritonIntelGPURemoveLayoutConversionsBase<
              TritonIntelGPURemoveLayoutConversionsPass> {
  using Base =
      triton::gpu::intel::impl::TritonIntelGPURemoveLayoutConversionsBase<
          TritonIntelGPURemoveLayoutConversionsPass>;
  using Base::Base;

public:
  // Cleanup convert ops.
  void cleanupConvertOps() {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();
    RewritePatternSet cleanUpPatterns(context);
    ttg::ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns, context);
    if (applyPatternsGreedily(m, std::move(cleanUpPatterns)).failed()) {
      signalPassFailure();
    }

    LLVM_DEBUG({
      DBGS() << "Module after canonicalizing:\n";
      m.dump();
    });
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    // 1. Propagate layout forward starting from "anchor" ops.
    m.walk([](tt::FuncOp funcOp) {
      LayoutPropagation layoutPropagation(funcOp);
      layoutPropagation.initAnchorLayout();
      layoutPropagation.propagateLayout();
      layoutPropagation.resolveConflicts();
      layoutPropagation.rewrite();
    });

    LLVM_DEBUG({
      DBGS() << "Module after propagating layouts forward:\n";
      m.dump();
      assert(succeeded(verify(m)) && "Module verification failed");
    });

    cleanupConvertOps();

    // 2. For remaining convert ops, try to rematerialize the slice of producer
    // operation to avoid having to convert. Iterate until a fixed point since
    // one rematerialization may expose new opportunities.
    // Use an iteration cap as a safety guard: Intel-specific extensions
    // (forwardPropagateRemat) can create new ConvertLayoutOps during each
    // iteration, so bound the loop to prevent non-termination in pathological
    // cases.
    // TODO: Increase the default once the IGC crash on paged-attention kernels
    // is resolved (see
    // https://github.com/intel/intel-xpu-backend-for-triton/issues/6447).
    //
    // Pass-level memoization cache for getConvertCost: the cost is a pure
    // function of (srcType, resultEncoding), so results are valid for the
    // entire pass run. This avoids repeated toLinearLayout + quotient calls
    // for the same (type, encoding) pair across iterations.
    DenseMap<std::pair<Type, Attribute>, int64_t> convertCostCache;
    unsigned iteration = 0;
    bool changed = false;
    do {
      changed = backwardRematerialization(m, convertCostCache);
      LLVM_DEBUG({
        DBGS() << "Module after backward remat (iteration " << iteration
               << "):\n";
        m.dump();
        assert(succeeded(verify(m)) && "Module verification failed");
      });

      // Cleanup dummy converts created during backward remat.
      cleanupConvertOps();
    } while (changed && ++iteration < maxBackwardRematIterations);

    if (iteration >= maxBackwardRematIterations)
      LDBG("backward rematerialization reached iteration cap ("
           << maxBackwardRematIterations << ")");

    // 3. For remaining converts, try to hoist them above cast generating larger
    // size types in order to reduce the cost of the convert op.
    hoistConvert(m, convertCostCache);
    LLVM_DEBUG({
      DBGS() << "Module after hoisting converts:\n";
      m.dump();
      assert(succeeded(verify(m)) && "Module verification failed");
    });

    // 4. Prepare dead iter args to be cleaned up by dead code elimination in
    // the pattern rewriter below.
    runDeadIterArgElimination(m);

    // 5. Apply clean up patterns to remove dead convert and dead code generated
    // by the previous transformations.
    // ConvertLayoutOp canonicalization must converge.
    RewritePatternSet convertCleanup(context);
    ttg::ConvertLayoutOp::getCanonicalizationPatterns(convertCleanup, context);
    if (applyPatternsGreedily(m, std::move(convertCleanup)).failed()) {
      signalPassFailure();
    }

    // scf canonicalization is best-effort: deeply unrolled scf.if regions
    // carrying tensor values can drive the greedy rewriter to non-convergence
    // (see upstream PR #10132 / pytorch/pytorch#180908).
    RewritePatternSet scfCleanup(context);
    scf::ForOp::getCanonicalizationPatterns(scfCleanup, context);
    scf::IfOp::getCanonicalizationPatterns(scfCleanup, context);
    if (applyPatternsGreedily(m, std::move(scfCleanup)).failed()) {
      LDBG("scf cleanup did not converge");
    }
    LLVM_DEBUG({
      DBGS() << "Module after final cleanups:\n";
      m.dump();
      assert(succeeded(verify(m)) && "Module verification failed");
    });
  }
};
