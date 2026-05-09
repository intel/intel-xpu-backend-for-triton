#include "PrefetchCostModel.h"
#include "Schedule.h"
#include "include/triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "intel/include/Analysis/AliasAnalysis.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MathExtras.h"
#include <cstdlib>
#include <cstring>
#include <limits>

#define DEBUG_TYPE "tritonintelgpu-pipeline"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;
namespace prefetchcost = mlir::triton::gpu::intel::prefetchcost;

static Attribute allTransitiveUsesHaveDotLayout(Value val,
                                                bool viaLinear = false);
static bool addressSliceBlocksPrefetch(scf::ForOp forOp, Operation *load,
                                       int numStages,
                                       std::optional<bool> &bodyMayClobber);

namespace {

/// A load operation eligible for prefetching. Only tt::LoadOp and
/// tt::DescriptorLoadOp are valid. Static predicates centralize the
/// candidacy logic.
struct PrefetchCandidate {
  explicit PrefetchCandidate(Operation *op) : op(op) {
    assert(
        (isa<tt::LoadOp, tt::DescriptorLoadOp, tt::DescriptorGatherOp>(op)) &&
        "only tt::LoadOp, tt::DescriptorLoadOp and tt::DescriptorGatherOp can "
        "be prefetched");
  }
  Operation *op;

  /// Whether \p op has the block_io attribute and rank >= 2 result type,
  /// making it eligible for 2D block prefetching.
  static bool isCandidate(Operation *op) {
    if (!isa<tt::LoadOp, tt::DescriptorLoadOp, tt::DescriptorGatherOp>(op))
      return false;
    if (!op->getAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName()))
      return false;
    auto resultTy = dyn_cast<RankedTensorType>(op->getResultTypes()[0]);
    return resultTy && resultTy.getRank() >= 2;
  }

  /// Whether all transitive uses of \p op's result feed a dot operation.
  static bool feedsDot(Operation *op) {
    return allTransitiveUsesHaveDotLayout(op->getResult(0)) != nullptr;
  }
};

/// Return the multi-buffered byte cost of a load's result tensor.
/// Each prefetched load is kept live for \p numStages iterations.
/// Returns UINT_MAX when the tensor is non-ranked or has dynamic
/// dimensions, so callers that compare against a byte budget skip the
/// load conservatively. Uses ceil-div on bits/8 to avoid under-counting
/// sub-byte types, and widens arithmetic to int64_t to avoid overflow
/// on large tensors before saturating back to unsigned.
static unsigned getTileBytes(Operation *op, int numStages) {
  auto tensorType = dyn_cast<RankedTensorType>(op->getResultTypes()[0]);
  if (!tensorType || !tensorType.hasStaticShape())
    return std::numeric_limits<unsigned>::max();
  unsigned bits = getIntOrFloatOrPtrBitWidth(tensorType.getElementType());
  int64_t numElems = tensorType.getNumElements();
  int64_t bytesPerElem = llvm::divideCeil(bits, 8u);
  int64_t totalBytes = numElems * bytesPerElem * numStages;
  return (totalBytes > std::numeric_limits<unsigned>::max())
             ? std::numeric_limits<unsigned>::max()
             : static_cast<unsigned>(totalBytes);
}

/// Whether \p numIters steps of \p step fit the signed range of \p ty (index is
/// 64 bits); a longer walk wraps, so its step is not constant. A walk that fits
/// wraps \p ty at most once, so each value checked here adds at most one
/// irregular iteration to an otherwise constant walk.
static bool travelFits(Type ty, int64_t step, int64_t numIters) {
  unsigned width =
      ty.isIndex() ? 64 : std::min(ty.getIntOrFloatBitWidth(), 64u);
  std::optional<uint64_t> travel = llvm::checkedMulUnsigned<uint64_t>(
      llvm::AbsoluteValue(step), static_cast<uint64_t>(numIters));
  return travel && *travel <= static_cast<uint64_t>(llvm::maxIntN(width));
}

/// Return the constant amount by which \p v changes per iteration of \p forOp,
/// or std::nullopt when it is not a compile-time constant or a value it is
/// computed from does not travel within its type over \p numIters iterations.
static std::optional<int64_t> getConstantStep(scf::ForOp forOp, Value v,
                                              int64_t numIters,
                                              unsigned depth = 0) {
  if (depth > 8)
    return std::nullopt;
  if (forOp.isDefinedOutsideOfLoop(v) || getConstantIntValue(v))
    return 0;
  if (v == forOp.getInductionVar())
    return getConstantIntValue(forOp.getStep());
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    OpOperand *yielded = arg.getOwner() == forOp.getBody()
                             ? forOp.getTiedLoopYieldedValue(arg)
                             : nullptr;
    auto add = yielded ? yielded->get().getDefiningOp<arith::AddIOp>()
                       : arith::AddIOp();
    if (!add || (add.getLhs() != arg && add.getRhs() != arg))
      return std::nullopt;
    return getConstantIntValue(add.getLhs() == arg ? add.getRhs()
                                                   : add.getLhs());
  }
  Operation *def = v.getDefiningOp();
  if (def->getBlock() != forOp.getBody())
    return std::nullopt;
  auto step = [&](Value x) -> std::optional<int64_t> {
    std::optional<int64_t> s = getConstantStep(forOp, x, numIters, depth + 1);
    return s && travelFits(x.getType(), *s, numIters) ? s : std::nullopt;
  };
  return TypeSwitch<Operation *, std::optional<int64_t>>(def)
      .Case<arith::AddIOp, arith::SubIOp>(
          [&](auto op) -> std::optional<int64_t> {
            std::optional<int64_t> l = step(op.getLhs()), r = step(op.getRhs());
            if (!l || !r)
              return std::nullopt;
            if constexpr (std::is_same_v<decltype(op), arith::AddIOp>)
              return llvm::checkedAdd(*l, *r);
            return llvm::checkedSub(*l, *r);
          })
      .Case<arith::MulIOp>([&](arith::MulIOp op) -> std::optional<int64_t> {
        std::optional<int64_t> c = getConstantIntValue(op.getRhs());
        Value x = op.getLhs();
        if (!c) {
          c = getConstantIntValue(op.getLhs());
          x = op.getRhs();
        }
        std::optional<int64_t> s = c ? step(x) : std::nullopt;
        return s ? llvm::checkedMul(*s, *c) : std::nullopt;
      })
      .Case<arith::ExtSIOp, arith::IndexCastOp>(
          [&](auto op) { return step(op.getIn()); })
      // Zero extension makes a falling value jump when it passes zero.
      .Case<arith::ExtUIOp>([&](arith::ExtUIOp op) -> std::optional<int64_t> {
        std::optional<int64_t> s = step(op.getIn());
        return s && *s >= 0 ? s : std::nullopt;
      })
      .Default([](Operation *) { return std::nullopt; });
}

/// The walk of \p load's block: runs along its last dimension, advanced each
/// iteration by the step of the last index, or nullopt if that step is not a
/// compile-time constant over \p numIters iterations. A `block_io` descriptor
/// load has a unit last stride, so each run is contiguous.
static std::optional<prefetchcost::OperandWalk>
getOperandWalk(scf::ForOp forOp, tt::DescriptorLoadOp load, int64_t numIters) {
  RankedTensorType blockTy = load.getDesc().getType().getBlockType();
  ArrayRef<int64_t> shape = blockTy.getShape();
  int64_t elemBytes = llvm::divideCeil(blockTy.getElementTypeBitWidth(), 8u);
  Value index = load.getIndices().back();
  std::optional<int64_t> step = getConstantStep(forOp, index, numIters);
  if (!step || !travelFits(index.getType(), *step, numIters))
    return std::nullopt;
  std::optional<int64_t> stepBytes = llvm::checkedMul(*step, elemBytes);
  if (!stepBytes)
    return std::nullopt;
  return prefetchcost::OperandWalk{product<int64_t>(shape.drop_back()),
                                   shape.back() * elemBytes, *stepBytes};
}

/// Whether \p v is the same in every iteration of \p forOp: defined outside it,
/// or by a region-free pure op whose operands are; body block arguments vary.
static bool isLoopInvariant(scf::ForOp forOp, Value v, unsigned depth = 0) {
  if (forOp.isDefinedOutsideOfLoop(v))
    return true;
  Operation *def = v.getDefiningOp();
  if (depth > 8 || !def || !isPure(def) || def->getNumRegions() != 0)
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return isLoopInvariant(forOp, operand, depth + 1);
  });
}

/// 16-bit DPAS-equivalent work of one iteration over the dots in \p forOp, or
/// nullopt unless every dot is a DPAS dot fed by \p candidates through layout
/// conversions and tt.trans in the body, and every candidate feeds one: the
/// model prices dot operands only. Candidates that feed a B operand are added
/// to \p feedsB.
static std::optional<double>
getDotFlopsPerIter(scf::ForOp forOp, ArrayRef<PrefetchCandidate> candidates,
                   SmallPtrSetImpl<Operation *> &feedsB) {
  auto traceToCandidate = [&](Value v) -> Operation * {
    while (Operation *op = v.getDefiningOp()) {
      if (!isa<ttg::ConvertLayoutOp, tt::TransOp>(op) ||
          op->getBlock() != forOp.getBody())
        break;
      v = op->getOperand(0);
    }
    Operation *def = v.getDefiningOp();
    return llvm::any_of(candidates,
                        [&](const PrefetchCandidate &c) { return c.op == def; })
               ? def
               : nullptr;
  };

  SmallPtrSet<Operation *, 4> fed;
  double flops = 0;
  WalkResult result = forOp.getBody()->walk([&](tt::DotOp dot) {
    auto aTy = cast<RankedTensorType>(dot.getA().getType());
    RankedTensorType dTy = dot.getType();
    auto dpas = dyn_cast<ttgi::DpasEncodingAttr>(dTy.getEncoding());
    if (!dpas)
      return WalkResult::interrupt();
    Operation *a = traceToCandidate(dot.getA());
    Operation *b = traceToCandidate(dot.getB());
    if (!a || !b)
      return WalkResult::interrupt();
    fed.insert({a, b});
    feedsB.insert(b);
    // The DPAS rate scales with opsPerChannel, which is 2 for 16-bit operands.
    flops += 2.0 * dTy.getNumElements() * aTy.getShape().back() * 2 /
             dpas.getOpsPerChannel();
    return WalkResult::advance();
  });
  if (result.wasInterrupted() || fed.size() != candidates.size())
    return std::nullopt;
  return flops;
}

/// Index of the candidate whose prefetch the cost model drops, or nullopt to
/// keep them all, which is also the answer for any loop the model does not
/// price.
static std::optional<unsigned>
choosePrefetchToDrop(scf::ForOp forOp, int numStages,
                     const ttgi::PipelineTarget &target,
                     ArrayRef<PrefetchCandidate> candidates) {
  std::optional<prefetchcost::Device> dev = prefetchcost::getDevice(
      target.deviceArch, {.coreClockHz = target.coreClockKhz * 1e3,
                          .memClockHz = target.memClockMhz * 1e6});
  if (!dev || candidates.empty())
    return std::nullopt;

  auto keep = []([[maybe_unused]] StringRef why) -> std::optional<unsigned> {
    LDBG("prefetch cost model: keep (" << why << ")");
    return std::nullopt;
  };
  // Split barriers add synchronization the fit never measured.
  if (target.useBarrier)
    return keep("split barriers");
  // A dot_scaled is unpriced and would under-count the flops; a dot under an
  // scf.if can only over-count, and preCondition rejects inner loops.
  bool scaledDot = false;
  forOp.getBody()->walk(
      [&](Operation *op) { scaledDot |= isa<tt::DotScaledOp>(op); });
  if (scaledDot)
    return keep("dot_scaled");
  if (candidates.size() < 2)
    return keep("lone prefetch");
  // On the annotation path a prefetch is issued at its load's loop.stage, which
  // shortens the num_stages - 1 distance the model prices.
  if (llvm::any_of(candidates, [](const PrefetchCandidate &c) {
        auto stage = c.op->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
        return stage && stage.getInt() != 0;
      }))
    return keep("annotated stage");
  std::optional<APInt> tripCount = forOp.getStaticTripCount();
  int64_t numIters = tripCount && tripCount->getActiveBits() <= 62
                         ? static_cast<int64_t>(tripCount->getZExtValue())
                         : 0;
  if (numIters < numStages)
    return keep("trip count");
  SmallPtrSet<Operation *, 2> feedsB;
  std::optional<double> flops = getDotFlopsPerIter(forOp, candidates, feedsB);
  if (!flops)
    return keep("dot operands");

  prefetchcost::LoopShape shape{.flopsPerIter = *flops,
                                .tripCount = numIters,
                                .prefetchDistance =
                                    static_cast<unsigned>(numStages - 1)};
  for (const PrefetchCandidate &candidate : candidates) {
    auto load = dyn_cast<tt::DescriptorLoadOp>(candidate.op);
    if (!load)
      return keep("operand is not a descriptor load");
    ttgi::CachePolicy policy = ttgi::getCachePolicy(load.getCachePolicyAttr());
    if (policy.cacheModifier != tt::CacheModifier::NONE ||
        policy.evictionPolicy != tt::EvictionPolicy::NORMAL)
      return keep("cache policy");
    // The walk reads the step from the index, so the descriptor must not move.
    if (!isLoopInvariant(forOp, load.getDesc()))
      return keep("descriptor varies");
    std::optional<prefetchcost::OperandWalk> walk =
        getOperandWalk(forOp, load, numIters);
    if (!walk)
      return keep("index step");
    shape.operands.push_back(*walk);
  }
  // chooseDrop keeps it too, but the debug print below must not price it.
  if (shape.prefetchDistance > dev->arch.onsetItersByDistance.size())
    return keep("prefetch distance");

  std::optional<unsigned> drop = prefetchcost::chooseDrop(shape, *dev);
  // Every fit dropped a gapped A; dropping a gapped B was never measured.
  if (drop && feedsB.contains(candidates[*drop].op))
    return keep("gapped operand feeds B");
  LLVM_DEBUG({
    auto us = [&](std::optional<unsigned> plan) {
      return llvm::format("%.2f",
                          1e6 * prefetchcost::loopSeconds(shape, *dev, plan));
    };
    DBGS() << "prefetch cost model: distance=" << shape.prefetchDistance
           << " keep=" << us(std::nullopt) << "us";
    for (auto [idx, walk] : llvm::enumerate(shape.operands))
      if (walk.gapped(dev->arch.granuleBytes))
        llvm::dbgs() << " drop(" << idx
                     << ")=" << us(static_cast<unsigned>(idx)) << "us";
    llvm::dbgs() << " -> ";
    if (drop)
      llvm::dbgs() << "drop(" << *drop << ") " << candidates[*drop].op->getLoc()
                   << "\n";
    else
      llvm::dbgs() << "keep\n";
  });
  return drop;
}

/// Collect all prefetch candidates from the loop body. Dot-feeding loads
/// are collected unless the cost model drops one (see choosePrefetchToDrop);
/// elementwise loads are only collected on architectures with 256B prefetch
/// support (Xe3P+), where software prefetch can outpace the hardware
/// prefetcher.
static SmallVector<PrefetchCandidate>
collectPrefetchCandidates(scf::ForOp forOp, int numStages,
                          const ttgi::PipelineTarget &target,
                          std::optional<bool> &bodyMayClobber) {
  constexpr unsigned kMaxElementwisePrefetchOps = 4;
  constexpr unsigned kMaxPerLoadPrefetchBytes = 16384;

  auto moduleOp = forOp->getParentOfType<ModuleOp>();
  bool enableElementwisePrefetch = moduleOp->hasAttr(
      ttgi::TritonIntelGPUDialect::getSupportPrefetch256BAttrName());

  unsigned numElementwisePrefetch = 0;

  SmallVector<PrefetchCandidate> candidates;
  // We cannot use forOp.walk(...) here because we only want to visit the
  // operations in the loop body block.
  for (Operation &op : forOp) {
    if (!PrefetchCandidate::isCandidate(&op))
      continue;

    if (PrefetchCandidate::feedsDot(&op)) {
      if (addressSliceBlocksPrefetch(forOp, &op, numStages, bodyMayClobber))
        continue;
      candidates.emplace_back(&op);
    } else if (enableElementwisePrefetch &&
               numElementwisePrefetch < kMaxElementwisePrefetchOps) {
      unsigned tileBytes = getTileBytes(&op, numStages);
      if (tileBytes > kMaxPerLoadPrefetchBytes) {
        LDBG("Skipping elementwise prefetch: per-load budget exceeded ("
             << tileBytes << " > " << kMaxPerLoadPrefetchBytes << " bytes)");
        continue;
      }
      if (addressSliceBlocksPrefetch(forOp, &op, numStages, bodyMayClobber))
        continue;
      candidates.emplace_back(&op);
      ++numElementwisePrefetch;
    }
  }
  if (std::optional<unsigned> drop =
          choosePrefetchToDrop(forOp, numStages, target, candidates))
    candidates.erase(candidates.begin() + *drop);
  return candidates;
}

/// Return true iff upstream loop scheduling annotations are present on \p forOp
/// and cover every prefetch candidate, so Intel's pipeliner can validate the
/// upstream contract. The check is observational: callers do not branch on it
/// today, but a `false` return signals that we cannot rely on the annotations
/// being a faithful description of the candidate set.
///
/// All of the following must hold:
///   1. The opt-in env var TRITON_INTEL_ANNOTATE_LATENCIES is "1" (matching
///      the activation in third_party/intel/backend/compiler.py).
///   2. tt::CoarseSchedule::deSerialize succeeds, which requires
///      `tt.scheduled_max_stage` on the for-op.
///   3. Every candidate carries `loop.stage`. The only sanctioned exception is
///      the Xe3P+ elementwise carve-out (loads that do not feed a dot), which
///      upstream cannot annotate because the upstream scheduler keys on dot
///      operands -- see collectPrefetchCandidates.
static bool annotationsAreUsable(scf::ForOp forOp,
                                 ArrayRef<PrefetchCandidate> candidates) {
  // (1) Env-var gate. Exactly "1", as compiler.py's
  // `os.environ.get(...) == "1"`.
  const char *envVal = std::getenv("TRITON_INTEL_ANNOTATE_LATENCIES");
  if (!envVal || std::strcmp(envVal, "1") != 0) {
    LDBG(
        "annotationsAreUsable: env-off (TRITON_INTEL_ANNOTATE_LATENCIES != 1)");
    return false;
  }

  // (2) `tt.scheduled_max_stage` must be on the for-op. deSerialize returns
  // failure() when the attr is absent.
  tt::CoarseSchedule upstream;
  if (failed(upstream.deSerialize(forOp, /*normalizeClusterId=*/true))) {
    LDBG("annotationsAreUsable: no tt.scheduled_max_stage on for-op");
    return false;
  }

  // (3) Each candidate must carry loop.stage, except the Xe3P+ elementwise
  // carve-out (a candidate that does not feed a dot, on a module that supports
  // 256B prefetch -- see the elementwise branch of collectPrefetchCandidates).
  ModuleOp moduleOp = forOp->getParentOfType<ModuleOp>();
  bool enableElementwisePrefetch = moduleOp->hasAttr(
      ttgi::TritonIntelGPUDialect::getSupportPrefetch256BAttrName());
  for (const PrefetchCandidate &c : candidates) {
    if (c.op->hasAttr(tt::kLoopStageAttrName))
      continue;
    bool isElementwiseCarveOut =
        enableElementwisePrefetch && !PrefetchCandidate::feedsDot(c.op);
    if (isElementwiseCarveOut)
      continue;
    LDBG("annotationsAreUsable: candidate without loop.stage: " << *c.op);
    return false;
  }

  return true;
}

} // namespace

/// Replace the ForOp's yield with a new one with the given operands appended.
static void appendToYield(scf::ForOp forOp, ArrayRef<Value> newOperands) {
  assert(!newOperands.empty() && "Expecting at least one operand");

  Operation *yieldOp = forOp.getBody()->getTerminator();
  SmallVector<Value> operands(yieldOp->getOperands().begin(),
                              yieldOp->getOperands().end());
  operands.append(newOperands.begin(), newOperands.end());

  OpBuilder builder(yieldOp);
  scf::YieldOp::create(builder, yieldOp->getLoc(), operands);
  yieldOp->erase();
}

static Attribute getDotLayoutFromUser(Operation *user, bool viaLinear) {
  if (user->getNumResults() != 1)
    return nullptr;

  OpResult res = user->getResult(0);
  auto tensorType = dyn_cast<RankedTensorType>(res.getType());
  if (!tensorType)
    return nullptr;

  Attribute layout = tensorType.getEncoding();
  if (isa<ttg::SharedEncodingTrait, ttg::BlockedEncodingAttr,
          ttg::LinearEncodingAttr>(layout))
    return allTransitiveUsesHaveDotLayout(
        res, viaLinear || isa<ttg::LinearEncodingAttr>(layout));
  // Through a linear layout, the dot-operand value must still reach a
  // tt.dot_scaled.
  if (viaLinear && isa<ttg::DotOperandEncodingAttr>(layout))
    return allTransitiveUsesHaveDotLayout(res, viaLinear);
  return llvm::dyn_cast_or_null<ttg::DotOperandEncodingAttr>(layout);
}

/// If all the transitive uses of the given value are the A or B operand of a
/// dot in the same layout, return that layout. Otherwise return nullptr.
/// \p viaLinear: whether the uses are reached through a value in a linear
/// layout, which only the packed mxfp4 B of an emulated mixed tt.dot_scaled
/// has: such uses are followed to a tt.dot_scaled only.
static Attribute allTransitiveUsesHaveDotLayout(Value val, bool viaLinear) {
  Attribute attr;
  LDBG("Checking users of " << val);
  Attribute encoding = cast<RankedTensorType>(val.getType()).getEncoding();
  for (Operation *user : val.getUsers()) {
    Attribute dotAttr;
    if (isa<triton::DotOp>(user)) {
      if (!viaLinear)
        dotAttr = dyn_cast<ttg::DotOperandEncodingAttr>(encoding);
    } else if (auto scaledDot = dyn_cast<triton::DotScaledOp>(user)) {
      // A tt.dot_scaled takes its A and B operands in dot-operand layouts, or,
      // for the packed mxfp4 B of an emulated mixed dot, a linear one; its
      // scales are not followed.
      if (val == scaledDot.getA() || val == scaledDot.getB())
        dotAttr = encoding;
    } else {
      dotAttr = getDotLayoutFromUser(user, viaLinear);
    }
    if (!dotAttr || (attr != nullptr && attr != dotAttr)) {
      LDBG("no dot attribute found for user: " << *user);
      return nullptr;
    }
    attr = dotAttr;
  }
  return attr;
}

template <class> inline constexpr bool always_false_v = false;

/// Create a prefetch operation for the given load operation.
template <class OpType>
void createPrefetchOp(scf::ForOp &forOp, OpType loadOp, bool useAnnotations) {
  OpBuilder builder(forOp);
  builder.setInsertionPoint(loadOp);

  Operation *prefetchOp = nullptr;
  if constexpr (std::is_same_v<OpType, tt::DescriptorLoadOp>) {
    prefetchOp = ttgi::DescriptorPrefetchOp::create(
        builder, loadOp->getLoc(), loadOp.getDesc(), loadOp.getIndices(),
        loadOp.getCache(), loadOp.getEvict());
  } else if constexpr (std::is_same_v<OpType, tt::DescriptorGatherOp>) {
    prefetchOp = ttgi::DescriptorGatherPrefetchOp::create(
        builder, loadOp->getLoc(), loadOp.getDesc(), loadOp.getXOffsets(),
        loadOp.getYOffset(), triton::CacheModifier::CA,
        triton::EvictionPolicy::NORMAL);
  } else if constexpr (std::is_same_v<OpType, tt::LoadOp>) {
    ttgi::CachePolicy cachePolicy =
        ttgi::getCachePolicy(loadOp.getCachePolicyAttr());
    prefetchOp = ttgi::PrefetchOp::create(
        builder, loadOp->getLoc(), loadOp.getPtr(), loadOp.getMask(),
        cachePolicy.cacheModifier, cachePolicy.evictionPolicy,
        loadOp.getIsVolatile());
  } else {
    static_assert(always_false_v<OpType> &&
                  "Unsupported OpType for createPrefetchOp");
  }

  // inherit attributes from the load operation
  auto attrs = loadOp->getAttrDictionary();
  prefetchOp->setAttrs(attrs);
  // Drop upstream scheduling attrs that may have been attached by
  // `tritongpu-assign-latencies` / `tritongpu-schedule-loops`. The Intel
  // pipeliner owns scheduling for prefetch ops and would otherwise produce
  // self-inconsistent IR (legacy stage assignment + upstream stage attr).
  // `tt.latency` was already consumed by the upstream passes.
  prefetchOp->removeAttr(tt::kLoopStageAttrName);
  prefetchOp->removeAttr(tt::kLoopClusterAttrName);

  // When the upstream annotation contract is in effect, copy the source
  // load's `loop.stage` / `loop.cluster` onto the new prefetch op so that
  // `createSchedule` can read the upstream-picked stage instead of the
  // hardcoded legacy value (0). The load itself still carries the attrs;
  // the strip above only cleared the dictionary copy on the prefetch op.
  if (useAnnotations) {
    if (Attribute s = loadOp->getAttr(tt::kLoopStageAttrName)) {
      prefetchOp->setAttr(tt::kLoopStageAttrName, s);
      // Warn if upstream picked a non-zero stage (the legacy hardcoded
      // value is 0; any other value means this PR shifts the prefetch
      // off the legacy stage).
      if (auto stageAttr = dyn_cast<IntegerAttr>(s)) {
        int upstreamStage = stageAttr.getInt();
        if (upstreamStage != 0)
          LDBG("annotation-driven prefetch deviates from legacy stage 0: "
               "stage="
               << upstreamStage << " for load=" << *loadOp);
      }
    }
    if (Attribute c = loadOp->getAttr(tt::kLoopClusterAttrName))
      prefetchOp->setAttr(tt::kLoopClusterAttrName, c);
  }
}

/// Create a prefetch operation for the given load operation.
static void createPrefetchOp(scf::ForOp &forOp, tt::DescriptorLoadOp loadOp,
                             bool useAnnotations) {
  OpBuilder builder(forOp);
  builder.setInsertionPoint(loadOp);
  ttgi::CachePolicy cachePolicy =
      ttgi::getCachePolicy(loadOp.getCachePolicyAttr());
  auto prefetchOp = ttgi::DescriptorPrefetchOp::create(
      builder, loadOp->getLoc(), loadOp.getDesc(), loadOp.getIndices(),
      cachePolicy.cacheModifier, cachePolicy.evictionPolicy);

  // inherit attributes from the load operation
  auto attrs = loadOp->getAttrDictionary();
  prefetchOp->setAttrs(attrs);
  // See the LoadOp overload above for the rationale.
  prefetchOp->removeAttr(tt::kLoopStageAttrName);
  prefetchOp->removeAttr(tt::kLoopClusterAttrName);

  // See the LoadOp overload above for the rationale.
  if (useAnnotations) {
    if (Attribute s = loadOp->getAttr(tt::kLoopStageAttrName)) {
      prefetchOp->setAttr(tt::kLoopStageAttrName, s);
      if (auto stageAttr = dyn_cast<IntegerAttr>(s)) {
        int upstreamStage = stageAttr.getInt();
        if (upstreamStage != 0)
          LDBG("annotation-driven prefetch deviates from legacy stage 0: "
               "stage="
               << upstreamStage << " for load=" << *loadOp);
      }
    }
    if (Attribute c = loadOp->getAttr(tt::kLoopClusterAttrName))
      prefetchOp->setAttr(tt::kLoopClusterAttrName, c);
  }
}

/// Create prefetch operations for the given load candidates.
static void createPrefetchOps(scf::ForOp &forOp,
                              ArrayRef<PrefetchCandidate> candidates,
                              bool useAnnotations) {
  assert(!candidates.empty() && "Expecting at least one candidate");
  for (const PrefetchCandidate &candidate : candidates) {
    TypeSwitch<Operation *>(candidate.op)
        .Case<tt::LoadOp, tt::DescriptorLoadOp, tt::DescriptorGatherOp>(
            [&](auto loadOp) {
              createPrefetchOp(forOp, loadOp, useAnnotations);
            })
        .Default([](Operation *op) {
          llvm_unreachable("Unsupported load operation type");
        });
  }
}

/// Function to mask operations during scheduling.
static Operation *predicateOp(RewriterBase &rewriter, Operation *op,
                              Value pred) {
  OpBuilder::InsertionGuard guard(rewriter);
  if (mlir::isMemoryEffectFree(op))
    return op;

  return TypeSwitch<Operation *, Operation *>(op)
      .Case<tt::LoadOp, ttgi::PrefetchOp>([&](auto op) {
        rewriter.setInsertionPoint(op);
        Value mask = tt::getPredMask(rewriter, op.getPtr().getType(),
                                     op.getMask(), pred);
        op.getMaskMutable().assign(mask);
        return op;
      })
      .Default([](auto op) { return op; });
}

/// Helper to get the defining operation of a value.
static Operation *getDefOp(Value v, Operation *op, bool includeArg) {
  llvm::SmallDenseSet<Value> seen;
  while (auto arg = dyn_cast<BlockArgument>(v)) {
    if (!includeArg)
      break;
    if (!seen.insert(v).second)
      break;
    if (arg.getArgNumber() > 0 && arg.getOwner() == op->getBlock()) {
      Operation *termOp = op->getBlock()->getTerminator();
      if (auto yieldOp = dyn_cast<scf::YieldOp>(termOp)) {
        v = yieldOp->getOperand(arg.getArgNumber() - 1);
        continue;
      }
      break;
    }
    break;
  }
  return v.getDefiningOp();
}

/// Helper to recursively add dependencies to the same stage.
static void addDep(Operation *op, DenseSet<Operation *> &deps,
                   bool includeArg = true,
                   DenseSet<Operation *> *filter = nullptr) {
  if (filter && filter->count(op))
    return;
  if (!deps.insert(op).second)
    return;

  for (Value operand : op->getOperands()) {
    Operation *defOp = getDefOp(operand, op, includeArg);
    if (defOp && defOp->getBlock() == op->getBlock())
      addDep(defOp, deps, includeArg, filter);
  }
}

/// The operands of `op` that its prefetch reads: createPrefetchOp copies a
/// tt.load's pointer and mask but not its `other`, and a descriptor load's
/// descriptor and indices. A prefetch already in the body reads all of its
/// operands.
static SmallVector<Value> getPrefetchedOperands(Operation *op) {
  if (auto loadOp = dyn_cast<tt::LoadOp>(op)) {
    SmallVector<Value> operands{loadOp.getPtr()};
    if (Value mask = loadOp.getMask())
      operands.push_back(mask);
    return operands;
  }
  return SmallVector<Value>(op->getOperands());
}

/// Add the in-block slice of the operands `op`'s prefetch reads
/// (getPrefetchedOperands) to `deps`. `op` itself is added only when those
/// operands reach it through iter_args.
static void addPrefetchOperandDeps(Operation *op, DenseSet<Operation *> &deps,
                                   bool includeArg) {
  for (Value operand : getPrefetchedOperands(op)) {
    Operation *defOp = getDefOp(operand, op, includeArg);
    if (defOp && defOp->getBlock() == op->getBlock())
      addDep(defOp, deps, includeArg);
  }
}

/// True if prefetching `load` would run its address computation early in a
/// way that can change its result or repeat a side effect. `load` may also be
/// a prefetch already in the body, whose slice moves the same way. The
/// schedule puts the prefetch's backward slice in stage 0, which runs
/// numStages - 1 iterations ahead (ahead of the stores of earlier
/// iterations), and the slice it reaches through iter_args in stage 1. The
/// slice of the operands the prefetch reads (getPrefetchedOperands) through
/// iter_args covers both. It holds `load` itself when its result feeds its own
/// address; createSchedule then puts `load` in two stages and the expander
/// rejects the loop, so for such a load this check only keeps a stray prefetch
/// out. At numStages 2, stage 1 is the last stage, so a load reached only
/// through iter_args runs in its own iteration, where scheduleKeepsLoadOrder
/// checks it. A tt.load's `other` is not copied into the prefetch: it stays
/// with the load in the last stage, where scheduleKeepsLoadOrder checks it too.
/// predicateOp masks only tt.load and prefetches, so any other op with effects
/// in the slice, tt.descriptor_load included, would also run in the prologue,
/// unmasked.
/// `bodyMayClobber` caches whether an op in the body may clobber a global
/// read; it holds only while the body is unchanged, and
/// preProcessLoopAndGetSchedule changes the body only after
/// scheduleKeepsLoadOrder.
static bool addressSliceBlocksPrefetch(scf::ForOp forOp, Operation *load,
                                       int numStages,
                                       std::optional<bool> &bodyMayClobber) {
  DenseSet<Operation *> deps, sameIteration;
  addPrefetchOperandDeps(load, deps, /*includeArg=*/true);
  addPrefetchOperandDeps(load, sameIteration, /*includeArg=*/false);
  for (Operation *op : deps) {
    if (isa<tt::LoadOp, tt::DescriptorLoadOp>(op)) {
      if (numStages <= 2 && !sameIteration.contains(op))
        continue;
      if (isa<tt::DescriptorLoadOp>(op))
        return true;
      if (!bodyMayClobber)
        bodyMayClobber = llvm::any_of(
            forOp.getBody()->without_terminator(), [](Operation &bodyOp) {
              return tt::intel::mayClobberGlobalRead(&bodyOp);
            });
      if (*bodyMayClobber) {
        LDBG("No prefetch: the loop may clobber "
             << *op << " in the address of " << *load);
        return true;
      }
      continue;
    }
    if (!mlir::isMemoryEffectFree(op)) {
      LDBG("No prefetch: " << *op << " with side effects in the address of "
                           << *load);
      return true;
    }
  }
  return false;
}

// Add operations to the schedule with the given stage based on the filter
// function.
static void addOps(scf::ForOp forOp, int stage,
                   std::vector<std::pair<Operation *, unsigned>> &schedule,
                   std::function<bool(Operation *)> filter) {
  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (!filter(&op))
      continue;
    schedule.emplace_back(&op, stage);
  }
}

/// True if createSchedule emits `op` with its slice ahead of the other
/// last-stage ops, unless scheduleKeepsLoadOrder keeps it in place.
static bool isEarlyLoad(Operation &op) {
  // A tt.load that is not of a tensor of pointers is not prefetched and could
  // be used by prefetchOp dependencies (typically `advanceOp`). As prefetchOp
  // dependencies are assigned to stage 0, this type of loads must not be
  // explicitly assigned to stage `numStages - 1`.
  if (auto loadOp = dyn_cast<tt::LoadOp>(op))
    return isa<RankedTensorType>(loadOp.getPtr().getType());
  return isa<tt::DescriptorLoadOp, tt::DescriptorGatherOp>(op);
}

/// Create the schedule for a matmul loop. This is ad hoc based on how we know
/// matmul loops should be pipelined and is not a generic scheduler. The loads
/// in `loadsInPlace` keep their place among the last-stage ops.
static std::vector<std::pair<Operation *, unsigned>>
createSchedule(scf::ForOp forOp, int numStages,
               const DenseSet<Operation *> &loadsInPlace) {
  SmallVector<Operation *> prefetchOps;
  SmallVector<Operation *> loadOps;
  // Find the prefetch/load ops that will go respectively in stage 0 and stage
  // `numStages - 1`. All the other operations will go in stage `numStages - 1`.
  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (isa<ttgi::PrefetchOp, ttgi::DescriptorPrefetchOp,
            ttgi::DescriptorGatherPrefetchOp>(op))
      prefetchOps.emplace_back(&op);
    if (isEarlyLoad(op) && !loadsInPlace.contains(&op))
      loadOps.emplace_back(&op);
  }

  DenseSet<Operation *> prefetchAndDeps;
  for (Operation *op : prefetchOps)
    addDep(op, prefetchAndDeps, false);

  // Find depenencies with distance of 1.
  SmallVector<Operation *> distanceOneUsers;
  for (Operation *op : prefetchAndDeps) {
    for (Value operand : op->getOperands()) {
      Operation *defOp = getDefOp(operand, op, true);
      if (defOp)
        distanceOneUsers.push_back(defOp);
    }
  }

  // For the rest of the ops we can move then into stage 1 so that they can be
  // closer to their uses.
  DenseSet<Operation *> stage1deps;
  for (Operation *op : distanceOneUsers)
    addDep(op, stage1deps, true, &prefetchAndDeps);

  DenseSet<Operation *> loadAndDeps;
  for (Operation *op : loadOps)
    addDep(op, loadAndDeps, false, &prefetchAndDeps);

  std::vector<std::pair<Operation *, unsigned>> schedule;

  // Schedule some dependencies with distance of 1 into stage 1 to reduce
  // pressure.
  addOps(forOp, 1, schedule,
         [&](Operation *op) { return stage1deps.count(op); });

  // Then Schedule stage 0.
  // Prefetch ops: stage from `loop.stage` attr (set by `createPrefetchOp`
  // when `useAnnotations` is true) or 0 (legacy hardcoded value, also the
  // value upstream picks for direct-feed-to-dot loads in 3-stage matmul
  // loops). Non-prefetch members of `prefetchAndDeps` (the backward
  // dependencies) stay at stage 0.
  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (!prefetchAndDeps.count(&op))
      continue;
    unsigned stage = 0;
    if (isa<ttgi::PrefetchOp, ttgi::DescriptorPrefetchOp>(&op)) {
      if (auto stageAttr =
              op.getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName))
        stage = stageAttr.getInt();
    }
    schedule.emplace_back(&op, stage);
  }

  // Schedule stage `numStage - 1` first.
  // Finally schedule the dot ops in stage `numStage - 1` so that they get
  // pre-fetched and play well with pretech pass.
  addOps(forOp, numStages - 1, schedule,
         [&](Operation *op) { return loadAndDeps.count(op); });

  addOps(forOp, numStages - 1, schedule, [&](Operation *op) {
    return prefetchAndDeps.count(op) == 0 && stage1deps.count(op) == 0 &&
           loadAndDeps.count(op) == 0;
  });

  return schedule;
}

/// Give a load with a boundary-check mask (see `ttgi::matchBoundaryCheckMask`)
/// its own copy of the mask computation. The load and its prefetch otherwise
/// share the mask, which the schedule puts in the prefetch's stage, so the
/// expander carries it into the load's stage as a loop iteration argument.
/// LowerTo2DBlockLoad cannot see the compare through that, and keeps the
/// per-element mask instead of absorbing it into the 2D block surface. The
/// copy lands in the load's stage, where the expander offsets the induction
/// variable to the load's own iteration.
static void rematerializeBoundaryMask(scf::ForOp forOp, tt::LoadOp loadOp) {
  Value mask = loadOp.getMask();
  auto tensorTy = dyn_cast<RankedTensorType>(loadOp.getType());
  if (!mask || forOp.isDefinedOutsideOfLoop(mask) || !tensorTy ||
      tensorTy.getRank() < 2 ||
      !loadOp->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName()))
    return;
  unsigned rank = tensorTy.getRank();
  unsigned contiguousDim = ttgi::isMemoryRowMajor(loadOp) ? rank - 1 : rank - 2;
  // A broadcast pitch dim only refuses a row bound, which LowerTo2DBlockLoad
  // checks again; assuming none here at worst copies a mask it keeps.
  if (!ttgi::matchBoundaryCheckMask(mask, loadOp.getOther(),
                                    tensorTy.getShape(), contiguousDim,
                                    /*pitchDimIsBroadcast=*/false, loadOp))
    return;

  // The in-loop slice of the mask. Each value it reads must be the induction
  // variable or defined outside the loop: another iteration argument would
  // be read in the load's stage at a different iteration than the mask was.
  Block *body = forOp.getBody();
  DenseSet<Operation *> slice;
  SmallVector<Value> worklist{mask};
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (forOp.isDefinedOutsideOfLoop(v) || v == forOp.getInductionVar())
      continue;
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != body || def->getNumRegions() != 0 ||
        !isMemoryEffectFree(def))
      return;
    if (slice.insert(def).second)
      llvm::append_range(worklist, def->getOperands());
  }

  OpBuilder builder(loadOp);
  IRMapping mapping;
  for (Operation &op : body->without_terminator())
    if (slice.contains(&op))
      builder.clone(op, mapping);
  loadOp.getMaskMutable().assign(mapping.lookup(mask));
  LDBG("Rematerialized boundary-check mask for: " << *loadOp);
}

/// True if the schedule createSchedule builds for `forOp` keeps every load
/// behind the ops that may clobber it and moves no op with side effects
/// other than a load (a volatile load is ordered as a load). Ops the
/// schedule moves ahead of others: each candidate's prefetch slice through
/// iter_args (stages 0 and 1) and the slice of every early load
/// (isEarlyLoad) that createSchedule emits ahead of the other last-stage
/// ops. Once these are loads or effect-free, their order among themselves
/// does not matter, so a load can only move ahead of an op outside this set
/// that comes before it in the body. A prefetch already in the body has its
/// slice moved like a candidate's prefetch, so it gets the candidates' check
/// and its slice is in this set. An early load that comes after the first op
/// that stays in place and may clobber a global read goes into
/// `loadsInPlace` instead: it keeps its place, and its prefetch, which only
/// fills the cache, still runs ahead.
static bool scheduleKeepsLoadOrder(scf::ForOp forOp, int numStages,
                                   ArrayRef<PrefetchCandidate> candidates,
                                   std::optional<bool> &bodyMayClobber,
                                   DenseSet<Operation *> &loadsInPlace) {
  DenseSet<Operation *> moved;
  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (!isa<ttgi::PrefetchOp, ttgi::DescriptorPrefetchOp>(op))
      continue;
    if (addressSliceBlocksPrefetch(forOp, &op, numStages, bodyMayClobber)) {
      LDBG("Not pipelining: the address of " << op << " may change");
      return false;
    }
    addPrefetchOperandDeps(&op, moved, /*includeArg=*/true);
  }

  for (const PrefetchCandidate &candidate : candidates)
    addPrefetchOperandDeps(candidate.op, moved, /*includeArg=*/true);

  // Early loads after the first op that stays in place and may clobber a
  // global read keep their place, unless a prefetch slice moves them; the
  // check below then rejects the loop. The others move with their slices,
  // which come before them in the body, so they hold no such op.
  SmallVector<Operation *> earlyLoads;
  Operation *firstClobber = nullptr;
  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (isEarlyLoad(op)) {
      if (!firstClobber || moved.contains(&op)) {
        earlyLoads.push_back(&op);
        continue;
      }
      LDBG("Keeping in place: " << op << " comes after " << *firstClobber);
      loadsInPlace.insert(&op);
      continue;
    }
    if (!firstClobber && !moved.contains(&op) &&
        tt::intel::mayClobberGlobalRead(&op))
      firstClobber = &op;
  }
  for (Operation *op : earlyLoads)
    addDep(op, moved, /*includeArg=*/false);

  // With the slices above moved, the first op that stays in place and may
  // clobber a global read is the same: every moved load after it would move
  // ahead of it.
  firstClobber = nullptr;
  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (!moved.contains(&op)) {
      if (!firstClobber && tt::intel::mayClobberGlobalRead(&op))
        firstClobber = &op;
      continue;
    }
    if (!isa<tt::LoadOp, tt::DescriptorLoadOp>(op)) {
      if (!mlir::isMemoryEffectFree(&op)) {
        LDBG("Not pipelining: the schedule would move " << op);
        return false;
      }
      continue;
    }
    if (firstClobber) {
      LDBG("Not pipelining: " << op << " would move ahead of "
                              << *firstClobber);
      return false;
    }
  }
  return true;
}

bool ttgi::preProcessLoopAndGetSchedule(scf::ForOp &forOp, int numStages,
                                        const PipelineTarget &target,
                                        mlir::scf::PipeliningOption &options) {
  // 1. First collect "interesting" operations with a stage where to schedule
  // them. This gives a coarse scheduling for the loop.
  std::optional<bool> bodyMayClobber;
  SmallVector<PrefetchCandidate> candidates =
      collectPrefetchCandidates(forOp, numStages, target, bodyMayClobber);
  if (candidates.empty()) {
    LDBG("No loads to pipeline");
    return false;
  }
  DenseSet<Operation *> loadsInPlace;
  if (!scheduleKeepsLoadOrder(forOp, numStages, candidates, bodyMayClobber,
                              loadsInPlace))
    return false;

  LLVM_DEBUG({
    DBGS() << "Loads to pipeline:\n";
    unsigned prefetchBytes = 0;
    for (const PrefetchCandidate &candidate : candidates) {
      Operation *op = candidate.op;
      RankedTensorType tensorType =
          dyn_cast<RankedTensorType>(op->getResultTypes()[0]);
      if (tensorType) {
        ArrayRef<int64_t> shape = tensorType.getShape();
        auto numElems = product<int64_t>(shape);
        prefetchBytes +=
            numElems * getIntOrFloatOrPtrBitWidth(tensorType.getElementType()) /
            8;
      }
      DBGS() << "  " << *op << "\n";
    }
    prefetchBytes *= numStages;
    constexpr unsigned BYTES_PER_KB = 1024;
    DBGS() << "Total number of bytes to prefetch: "
           << (prefetchBytes > BYTES_PER_KB
                   ? std::to_string(prefetchBytes / BYTES_PER_KB) + " KB"
                   : std::to_string(prefetchBytes) + " B")
           << " in " << numStages << " stages\n";
  });

  // When the upstream annotation pipeline has run and covers every
  // candidate, drive the prefetch op's stage from upstream's
  // `loop.stage` / `loop.cluster` attrs instead of hardcoding stage 0.
  // Other ops keep the stages Intel picks today.
  bool useAnnotations = annotationsAreUsable(forOp, candidates);
  LDBG("Pipeline path: " << (useAnnotations ? "annotation-driven" : "legacy"));

  // 2. Create the prefetching operations for the loads collected.
  createPrefetchOps(forOp, candidates, useAnnotations);
  for (const PrefetchCandidate &candidate : candidates)
    if (auto loadOp = dyn_cast<tt::LoadOp>(candidate.op))
      rematerializeBoundaryMask(forOp, loadOp);

  // 3. Create the final schedule for the kernel loop. This will dictate the
  // stages and order of operations to the pipeline expander.
  std::vector<std::pair<Operation *, unsigned>> schedule =
      createSchedule(forOp, numStages, loadsInPlace);

  // 4. Fill out the pipeline options.
  options.getScheduleFn =
      [schedule](scf::ForOp forOp,
                 std::vector<std::pair<Operation *, unsigned>> &s) {
        s = std::move(schedule);
      };
  options.peelEpilogue = false;
  // Qualify with `::` so unqualified lookup doesn't pick up
  // `mlir::triton::predicateOp` (a different overload declared in
  // PipeliningUtility.h that would crash on `ttig.descriptor_prefetch`).
  options.predicateFn = ::predicateOp;
  options.supportDynamicLoops = true;
  options.annotateFn = [](Operation *op,
                          mlir::scf::PipeliningOption::PipelinerPart part,
                          unsigned iteration) {};

  return true;
}
