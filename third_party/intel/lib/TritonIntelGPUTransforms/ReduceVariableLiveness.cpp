#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"

#include "Dialect/TritonIntelGPU/IR/Attributes.h"
#include "Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/Analysis/DPAS.h"
#include "intel/include/Analysis/RegisterPressure.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUREDUCEVARIABLELIVENESS
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

using TensorValue = TypedValue<RankedTensorType>;

#define DEBUG_TYPE "tritonintelgpu-reduce-variable-liveness"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

/// Return true if \p v is a 2D tensor that is live-in to \p loopBody (defined
/// outside the loop and used inside it), i.e. a value that would otherwise
/// occupy registers for the whole duration of the loop.
bool isLiveIn2DTensor(Value v,
                      const ttg::intel::RegisterPressureAnalysis &analysis,
                      Block *loopBody) {
  auto tensorType = dyn_cast<RankedTensorType>(v.getType());
  return tensorType && tensorType.getRank() == 2 &&
         analysis.isLiveIn(loopBody, v);
}

/// The tt.trans that is the only user of \p loadOp, in its block: a transposed
/// dot operand is loaded in the block shape and transposed after, and the two
/// move together.
tt::TransOp getTransUser(tt::DescriptorLoadOp loadOp) {
  if (!loadOp->hasOneUse())
    return {};
  auto transOp = dyn_cast<tt::TransOp>(*loadOp->getUsers().begin());
  return transOp && transOp->getBlock() == loadOp->getBlock() ? transOp
                                                              : tt::TransOp();
}

/// The value \p loadOp provides to its users: its result, or the result of the
/// tt.trans returned by getTransUser.
Value getTile(tt::DescriptorLoadOp loadOp) {
  if (tt::TransOp transOp = getTransUser(loadOp))
    return transOp.getResult();
  return loadOp.getResult();
}

/// Return true if the \p loadOp is suitable to be moved.
/// \p expectedElementType is the element type expected for the load to be a
/// candidate,
/// \p forOp operation to which we want to move the loadOp
bool isLoadCandidate(tt::DescriptorLoadOp loadOp, Type expectedElementType,
                     Operation *forOp) {
  Value loadSource = loadOp.getDesc();
  auto loadType = cast<RankedTensorType>(loadOp.getResult().getType());
  Type loadElType = loadType.getElementType();
  // Types mismatch => Skip this case to avoid inserting too
  // many addtional operations in the loop.
  if (expectedElementType != loadElType)
    return false;
  Attribute blockIOAttr =
      loadOp->getAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
  if (!blockIOAttr)
    return false;
  // Only tensor with rank = 2 are considered to be moved
  if (loadType.getShape().size() != 2)
    return false;
  // Only loadOp out of the for loop body are considered to be moved
  if (loadOp->getParentOp() == forOp)
    return false;
  Value tile = getTile(loadOp);
  // Multiple users
  if (any_of(tile.getUsers(), [&](Operation *user) {
        return ((user->getBlock() == forOp->getBlock()) &&
                user->isBeforeInBlock(forOp));
      }))
    return false;
  // A user nested in a region *inside* the loop (e.g. an `scf.if` body) cannot
  // be redirected to the sunk copy: `moveOperand` only rewires uses sitting
  // directly in the loop body block, and the after-loop copy does not dominate
  // it either. Such a use keeps the original load live across the whole loop,
  // so sinking would add a redundant load and a prefetch while relieving no
  // register pressure at all.
  if (any_of(tile.getUsers(), [&](Operation *user) {
        return user->getParentOp() != forOp && forOp->isAncestor(user);
      }))
    return false;
  // We skip the load if the defining op is not is the same region.
  // To avoid prefetching this data in another region
  // (as the prefetch is added after the defining op).
  if (!loadSource.getDefiningOp())
    return false;
  return true;
}

/// Return true if any operation strictly between \p start and \p end may write
/// memory that a global load reads. \p start and \p end must be in the same
/// block, with \p start before \p end. Shared-memory writes (e.g. the SLM
/// round trip of a `tt.trans`) cannot change what a global load reads, so they
/// are skipped.
bool crossesAliasingWrite(Operation *start, Operation *end) {
  assert(start->getBlock() == end->getBlock() && "expecting the same block");
  for (Operation *op = start->getNextNode(); op && op != end;
       op = op->getNextNode())
    if (ttgi::mayWriteMemory(op, /*ignoreSharedMemory=*/true))
      return true;
  return false;
}

/// As `ttgi::mayWriteMemory` (shared memory ignored), but a barrier counts only
/// if it orders global writes (`ttg.barrier all`, from `tl.debug_barrier`);
/// split barriers, which the pipeliner adds for performance, never count.
bool mayWriteGlobalMemory(Operation *op) {
  if (isa<tt::TritonGEN::SplitBarrierArriveOp,
          tt::TritonGEN::SplitBarrierWaitOp>(op))
    return false;
  if (auto barrier = dyn_cast<ttg::BarrierOp>(op))
    return barrier.hasGlobalWrite();
  if (!op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
      isa<MemoryEffectOpInterface>(op))
    return ttgi::mayWriteMemory(op, /*ignoreSharedMemory=*/true);
  for (Region &region : op->getRegions())
    for (Operation &nestedOp : region.getOps())
      if (mayWriteGlobalMemory(&nestedOp))
        return true;
  return false;
}

/// Return true if a write between \p loadOp and a copy of it in or right after
/// \p forOp may change what the copy reads. The op of the load's block holding
/// \p forOp is checked whole: an enclosing loop runs its later ops in between.
/// No alias analysis: any op `mayWriteGlobalMemory` reports counts.
bool movedLoadCrossesAliasingWrite(tt::DescriptorLoadOp loadOp,
                                   scf::ForOp forOp) {
  Operation *loopAncestor =
      loadOp->getBlock()->findAncestorOpInBlock(*forOp.getOperation());
  if (!loopAncestor)
    return true;
  return llvm::any_of(
      llvm::make_range(std::next(Block::iterator(loadOp)),
                       std::next(Block::iterator(loopAncestor))),
      [](Operation &op) { return mayWriteGlobalMemory(&op); });
}

/// The first use in its loop body that \p loadOp is sunk to, or null when it
/// stays (see `sinkInLoopDotOperandLoads`).
Operation *
getSinkTargetInLoopBody(tt::DescriptorLoadOp loadOp,
                        const ttg::intel::RegisterPressureAnalysis &analysis,
                        unsigned perLaneGRFBudget) {
  Block *loop = loadOp->getBlock();
  tt::TransOp transOp = getTransUser(loadOp);
  Value tile = getTile(loadOp);
  auto tensorType = dyn_cast<RankedTensorType>(tile.getType());
  if (!tensorType || tensorType.getRank() != 2)
    return nullptr;
  if (!isa<ttg::DotOperandEncodingAttr>(tensorType.getEncoding()))
    return nullptr;

  // The earliest user, as seen from the loop body block. A user with no
  // ancestor there lives in an unrelated region: bail rather than guess.
  Operation *firstUse = nullptr;
  for (Operation *user : tile.getUsers()) {
    Operation *ancestor = loop->findAncestorOpInBlock(*user);
    if (!ancestor)
      return nullptr;
    if (!firstUse || ancestor->isBeforeInBlock(firstUse))
      firstUse = ancestor;
  }
  Operation *last = transOp ? transOp.getOperation() : loadOp.getOperation();
  if (!firstUse || (firstUse == last->getNextNode() &&
                    (!transOp || loadOp->getNextNode() == transOp)))
    return nullptr;
  if (crossesAliasingWrite(loadOp, firstUse))
    return nullptr;

  // Highest pressure over the live range this sink would remove, nested
  // regions included: the load stays live through them.
  ttg::intel::RegisterPressureAnalysis::QueryCache queryCache;
  unsigned rangePressure = 0;
  for (Operation *op = loadOp; op && op != firstUse; op = op->getNextNode())
    op->walk([&](Operation *nested) {
      rangePressure =
          std::max(rangePressure, analysis.pressureAt(nested, queryCache));
    });
  if (rangePressure < perLaneGRFBudget) {
    LDBG("Keeping in-loop dot operand load in place: its live range peaks at "
         << rangePressure << " B/lane, within the " << perLaneGRFBudget
         << " B/lane GRF budget: " << *loadOp);
    return nullptr;
  }

  LDBG("Sinking in-loop dot operand load to its first use (live range peaks "
       "at "
       << rangePressure << " B/lane, at or above the " << perLaneGRFBudget
       << " B/lane GRF budget): " << *loadOp);
  return firstUse;
}

/// Sink 2D dot-operand loads that already sit in \p forOp's body down to just
/// before the first operation that uses them. Returns `true` if any load moved.
///
/// Intel lowers DPAS A/B operands straight from a 2D block load into registers,
/// so an operand tile loaded near the top of a loop body but consumed by a dot
/// near the bottom holds its full per-lane footprint for the whole iteration.
/// A B operand is the expensive case: with `warpsPerCTA[N] == 1` it is
/// replicated in every warp, so its live range costs `K * N * elemBytes /
/// threadsPerWarp` bytes per lane with no `num_warps` divisor.
///
/// Upstream `ReorderInstructions` shortens exactly this kind of live range, but
/// only for `ttg.local_load`/`ttg.convert_layout` -- the shared-memory staging
/// that other backends route dot operands through and that Intel does not --
/// so it never sees these loads.
///
/// Unlike `moveOperand`, this leaves nothing behind at the original position,
/// so a load that is sunk without need has its latency exposed rather than
/// overlapped. Each load is therefore checked individually against a necessary
/// condition for the sink to relieve any spilling at all: shortening a live
/// range can only lower the pressure at program points *inside* the range it
/// removes, so unless some point between the load and its first use is already
/// at or above the GRF budget, the loop's over-budget region lies entirely
/// outside what the sink shortens and the move can only cost latency.
///
/// \p analysis describes the loop as it was on entry, so once a load has moved
/// the pressure reported for the loads examined after it is stale. It is stale
/// in the safe direction only: a sink can only lower the pressure over the
/// interval it vacates, so a later load can be sunk on the strength of pressure
/// an earlier sink has already relieved, but never kept in place because of
/// pressure that is no longer there.
bool sinkInLoopDotOperandLoads(
    scf::ForOp forOp, const ttg::intel::RegisterPressureAnalysis &analysis,
    unsigned perLaneGRFBudget) {
  Block *loop = forOp.getBody();
  bool changed = false;

  SmallVector<tt::DescriptorLoadOp> loads;
  for (Operation &op : *loop)
    if (auto loadOp = dyn_cast<tt::DescriptorLoadOp>(&op))
      loads.push_back(loadOp);

  for (tt::DescriptorLoadOp loadOp : loads) {
    if (Operation *firstUse =
            getSinkTargetInLoopBody(loadOp, analysis, perLaneGRFBudget)) {
      tt::TransOp transOp = getTransUser(loadOp);
      loadOp->moveBefore(firstUse);
      if (transOp)
        transOp->moveBefore(firstUse);
      changed = true;
    }
  }

  return changed;
}

/// True if `optimizeDotOperands` gets past its loop checks for \p loop: it has
/// a tt.dot and every one is DPAS-encoded.
bool admitsDotOperandSinks(Block *loop) {
  bool hasDot = false;
  for (auto dotOp : loop->getOps<tt::DotOp>()) {
    if (!ttgi::hasDpasEncoding(dotOp.getResult().getType()))
      return false;
    hasDot = true;
  }
  return hasDot;
}

/// Identifies the tile a descriptor load reads: the descriptor together with
/// the indices it is read at. Two loads of the same descriptor at different
/// indices touch different memory, so each one needs its own prefetch; keying
/// the bookkeeping on the descriptor alone would drop every prefetch but the
/// first.
using PrefetchKey = SmallVector<Value, 3>;

/// Return the prefetch key of \p loadOp.
PrefetchKey getPrefetchKey(tt::DescriptorLoadOp loadOp) {
  PrefetchKey key{loadOp.getDesc()};
  llvm::append_range(key, loadOp.getIndices());
  return key;
}

/// Create a prefetch operation for the given load operation.
void createPrefetchOp(tt::DescriptorLoadOp loadOp) {
  OpBuilder builder(loadOp);
  ttgi::CachePolicy cachePolicy =
      ttgi::getCachePolicy(loadOp.getCachePolicyAttr());
  auto prefetchOp = ttgi::DescriptorPrefetchOp::create(
      builder, loadOp->getLoc(), loadOp.getDesc(), loadOp.getIndices(),
      cachePolicy.cacheModifier, cachePolicy.evictionPolicy);

  // inherit attributes from the load operation
  auto attrs = loadOp->getAttrDictionary();
  prefetchOp->setAttrs(attrs);
}

/// Investigate opportunities for the reducing register pressure by moving DotOp
/// operands.
/// Loads already inside the loop are left in place when \p disableInLoopSink is
/// true.
/// Returns `true` if at least one operand has been moved.
bool optimizeDotOperands(scf::ForOp forOp,
                         SmallVector<PrefetchKey> &prefetchedTiles,
                         ttg::intel::RegisterPressureAnalysis &analysis,
                         unsigned perLaneGRFBudget, bool disableInLoopSink) {
  Block *loop = forOp.getBody();

  // Returns the DescriptorLoadOp that produces the value v, walking back
  // through ConvertLayoutOps and the tt.trans of getTransUser. Returns nullptr
  // if no DescriptorLoadOp is found.
  auto getLoad = [](Value v) -> tt::DescriptorLoadOp {
    Operation *op = v.getDefiningOp();
    while (op) {
      if (auto load = dyn_cast<tt::DescriptorLoadOp>(op))
        return load;
      if (auto transOp = dyn_cast<tt::TransOp>(op)) {
        auto load = transOp.getSrc().getDefiningOp<tt::DescriptorLoadOp>();
        return load && getTransUser(load) == transOp ? load : nullptr;
      }
      if (!isa<ttg::ConvertLayoutOp>(op))
        break;
      op = op->getOperand(0).getDefiningOp();
    }
    return nullptr;
  };

  // The in-loop copy created for a given load, so that a load feeding several
  // dot operands is cloned once instead of once per operand. Cloning it per
  // operand would emit several identical 2D block loads per iteration -- the
  // opposite of what this pass is for.
  DenseMap<Operation *, Operation *> sunkLoads;

  // Prefetch the dotOp operand and move it closer to dotOp.
  auto moveOperand = [&](uint8_t opId, tt::DotOp dotOp,
                         tt::DescriptorLoadOp loadOp) {
    assert(opId < 2 && "opId must be 0 or 1");
    OpBuilder b(dotOp);
    TensorValue tensorV = opId == 0 ? dotOp.getA() : dotOp.getB();
    auto tensorType = cast<RankedTensorType>(tensorV.getType());

    // Already sunk for another operand: reuse the copy. It was inserted before
    // the earliest in-loop user of the load, so it dominates this dot.
    if (Operation *sunkLoad = sunkLoads.lookup(loadOp)) {
      // Nothing to do when this operand already reads from the copy: making the
      // copy rewires every in-loop user of the load, which may well include the
      // op feeding this operand.
      if (getLoad(tensorV).getOperation() == sunkLoad)
        return;
      Value operand = getTile(cast<tt::DescriptorLoadOp>(sunkLoad));
      if (operand.getType() != tensorType)
        operand = ttg::ConvertLayoutOp::create(b, tensorV.getLoc(), tensorType,
                                               operand)
                      .getResult();
      dotOp.setOperand(opId, operand);
      return;
    }

    tt::TransOp transOp = getTransUser(loadOp);
    Value tile = getTile(loadOp);
    Operation *insertBeforeOp = dotOp;
    SmallVector<Operation *> usesInSameLoop;
    // Other use(s) in the same loop
    for (Operation *user : tile.getUsers()) {
      if (user == dotOp)
        continue;
      if (user->getParentOp() == dotOp->getParentOp()) {
        usesInSameLoop.push_back(user);
        if (user->isBeforeInBlock(insertBeforeOp))
          insertBeforeOp = user;
      }
    }

    PrefetchKey prefetchKey = getPrefetchKey(loadOp);
    if (!llvm::is_contained(prefetchedTiles, prefetchKey)) {
      createPrefetchOp(loadOp);
      prefetchedTiles.push_back(prefetchKey);
    }
    // Clones the load, and its tt.trans if any, returning the copied tile.
    auto cloneTile = [&]() {
      IRMapping mapping;
      Operation *copy = b.clone(*loadOp, mapping);
      if (transOp)
        b.clone(*transOp, mapping);
      return std::make_pair(copy, mapping.lookup(tile));
    };
    b.setInsertionPoint(insertBeforeOp);
    auto [newLoad, newTile] = cloneTile();
    sunkLoads.try_emplace(loadOp, newLoad);
    auto newCvt =
        ttg::ConvertLayoutOp::create(b, tensorV.getLoc(), tensorType, newTile);
    dotOp.setOperand(opId, newCvt.getResult());

    // Update other user in the same loop if any
    for (Operation *user : usesInSameLoop)
      user->replaceUsesOfWith(tile, newTile);

    // Multiple users: rematerialize the load after the loop for the users that
    // such a copy would dominate, so that the original load dies before the
    // loop instead of staying live across it.
    //
    // Only users the copy dominates may be rewired. A user nested in a region
    // that precedes the loop -- e.g. the body of an earlier sibling loop, as in
    // causal attention where one Q load feeds a dot in each of two loops -- is
    // not dominated by a definition placed after this loop, and must keep using
    // the original load. `isLoadCandidate` only rejects users sitting directly
    // in the loop's own block before the loop, so nested users reach here.
    if (!tile.use_empty()) {
      Operation *loopOp = dotOp->getParentOp();
      Block *loopBlock = loopOp->getBlock();
      // A use is dominated by the copy iff its ancestor in the loop's block
      // comes after the loop. Uses with no ancestor there live in an unrelated
      // region and conservatively keep the original load.
      auto dominatedByCopy = [&](OpOperand &use) {
        Operation *ancestor = loopBlock->findAncestorOpInBlock(*use.getOwner());
        return ancestor && loopOp->isBeforeInBlock(ancestor);
      };
      if (any_of(tile.getUses(), dominatedByCopy)) {
        b.setInsertionPointAfter(loopOp);
        tile.replaceUsesWithIf(cloneTile().second, dominatedByCopy);
      }
    }
    // A dead tt.trans keeps the original load alive.
    if (transOp && transOp->use_empty())
      transOp->erase();
  };

  // One entry per dot operand that could take its value from an in-loop copy of
  // a load defined outside the loop. Two entries may name the same load; it is
  // `moveOperand` that keeps the load itself to a single copy (see
  // `sunkLoads`), because every operand still needs its own layout conversion.
  struct Candidate {
    uint8_t opId;
    tt::DotOp dot;
    tt::DescriptorLoadOp loadOp;
  };
  SmallVector<Candidate> candidates;

  auto collectOperand = [&](uint8_t opId, tt::DotOp dot, Value operand) {
    tt::DescriptorLoadOp loadOp = getLoad(operand);
    if (!loadOp)
      return;
    // Check liveness on the load's result, not on the dot operand: the operand
    // may be a ConvertLayoutOp result defined inside the loop, while the load
    // result is the value that is actually live across the whole loop.
    if (!isLiveIn2DTensor(getTile(loadOp), analysis, loop))
      return;
    auto tensorType = cast<RankedTensorType>(operand.getType());
    if (!isLoadCandidate(loadOp, tensorType.getElementType(), forOp))
      return;
    candidates.push_back({opId, dot, loadOp});
  };

  // Only accepts dotOps encoded as DPAS MMA; don't rewrite if any other type
  // is found.
  if (!admitsDotOperandSinks(loop))
    return false;

  for (tt::DotOp dot : loop->getOps<tt::DotOp>()) {
    collectOperand(0, dot, dot.getA());
    collectOperand(1, dot, dot.getB());
  }

  // Gate on the *peak* pressure of the loop body rather than on its live-in
  // pressure: live-in pressure is computed from `LivenessBlockInfo::in()`,
  // which by construction excludes the block arguments, so it does not see the
  // loop-carried values -- including the DPAS accumulator, frequently the
  // largest live tensor in the loop. Peak pressure is what determines whether
  // the register allocator has to spill, which is the condition under which
  // trading a redundant (but prefetched and cached) 2D block load for a
  // shorter live range pays off.
  //
  // For the candidates handled by `moveOperand` the decision is per loop: sink
  // every eligible operand or none. Choosing a subset would need a model of how
  // much a given sink actually lowers the peak, which depends on where the peak
  // sits relative to each live range. Nothing here measures that, so a partial
  // choice would be arbitrary rather than selective -- and it would buy little,
  // since `moveOperand` leaves a prefetch behind and so costs almost nothing
  // when it sinks an operand that did not need sinking. The in-loop sink below
  // has no such fallback and is therefore gated per load instead; see
  // `sinkInLoopDotOperandLoads`.
  unsigned peakPressurePerLane = analysis.peakPressure(loop);
  if (peakPressurePerLane < perLaneGRFBudget) {
    LDBG("Keeping " << candidates.size()
                    << " dot operand(s) in place: peak pressure "
                    << peakPressurePerLane << " B/lane is within the "
                    << perLaneGRFBudget << " B/lane GRF budget");
    return false;
  }

  // After the gate, so loops it rejects are not scanned; once per load.
  DenseMap<Operation *, bool> crossesWrite;
  llvm::erase_if(candidates, [&](const Candidate &c) {
    auto [it, inserted] = crossesWrite.try_emplace(c.loadOp, false);
    if (inserted) {
      it->second = movedLoadCrossesAliasingWrite(c.loadOp, forOp);
      if (it->second)
        LDBG("Keeping dot operand load in place: a write may change the "
             "memory it reads before the loop or in it: "
             << *c.loadOp);
    }
    return it->second;
  });

  LDBG("Shortening dot operand live ranges ("
       << candidates.size() << " operand(s) to sink into the loop): peak "
       << "pressure " << peakPressurePerLane << " B/lane is at or above the "
       << perLaneGRFBudget << " B/lane GRF budget");
  // Operands already loaded inside the loop are not reached by `moveOperand`,
  // but their live range within one iteration is just as expensive; shorten
  // those too, per load (see `sinkInLoopDotOperandLoads`). Done first, while
  // `analysis` still describes the IR exactly: `moveOperand` inserts loads and
  // prefetches the analysis has no pressure information for.
  bool sunkInLoop =
      !disableInLoopSink &&
      sinkInLoopDotOperandLoads(forOp, analysis, perLaneGRFBudget);

  for (Candidate &c : candidates)
    moveOperand(c.opId, c.dot, c.loadOp);

  return !candidates.empty() || sunkInLoop;
}

class ReduceVariableLivenessPass
    : public triton::gpu::intel::impl::TritonIntelGPUReduceVariableLivenessBase<
          ReduceVariableLivenessPass> {
public:
  using triton::gpu::intel::impl::TritonIntelGPUReduceVariableLivenessBase<
      ReduceVariableLivenessPass>::TritonIntelGPUReduceVariableLivenessBase;

  void runOnOperation() override {
    // Canonicalize convert ops to make the pattern matching easier.
    SmallVector<PrefetchKey> prefetchedTiles;
    RewritePatternSet cleanUpPatterns(&getContext());
    ttg::ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns,
                                                      &getContext());
    if (mlir::applyPatternsGreedily(getOperation(), std::move(cleanUpPatterns))
            .failed()) {
      signalPassFailure();
    }

    Operation *rootOperation = getOperation();
    ModuleOp mod = getOperation();
    // "default"/"auto" get the 128-register budget: sinking against a larger
    // one leaves the pressure that would push the build to a larger mode.
    unsigned perLaneGRFBudget =
        ttgi::RegisterPressureAnalysis::getPerLaneGRFBudgetInBytes(grfMode,
                                                                   mod);
    ttg::intel::RegisterPressureAnalysis analysis(rootOperation);
    // TODO: extend the pass to handle `while` loops.
    rootOperation->walk([&](scf::ForOp forOp) {
      if (optimizeDotOperands(forOp, prefetchedTiles, analysis,
                              perLaneGRFBudget, disableInLoopSink)) {
        // The register pressure analysis must be re-performed before the
        // processing of each "for loop" given that the liveness of variables
        // may have changed as a result of the code, and specifically `LoadOps`,
        // being modified by the pass.
        analysis = ttg::intel::RegisterPressureAnalysis(rootOperation);
        return;
      }
    });
  }
};

} // namespace

namespace mlir::triton::gpu::intel {

/// The loop peak gate of `optimizeDotOperands` is not repeated: the live range
/// checked here lies in the loop, so a range at or above the budget puts the
/// loop there too.
Operation *getInLoopSinkTarget(tt::DescriptorLoadOp loadOp,
                               const RegisterPressureAnalysis &analysis,
                               unsigned perLaneGRFBudget) {
  if (!isa_and_nonnull<scf::ForOp>(loadOp->getParentOp()) ||
      !admitsDotOperandSinks(loadOp->getBlock()))
    return nullptr;
  return getSinkTargetInLoopBody(loadOp, analysis, perLaneGRFBudget);
}

} // namespace mlir::triton::gpu::intel
