#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Utils/GetEnv.h"

#include "intel/include/Analysis/RegisterPressure.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUHOISTLAYOUTCONVERSIONS
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

using namespace mlir;
namespace ttg = mlir::triton::gpu;

#define DEBUG_TYPE "tritonintelgpu-hoist-layout-conversions"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

STATISTIC(NumConsidered,
          "Number of convert_layout ops considered for hoisting");
STATISTIC(NumHoisted, "Number of convert_layout ops hoisted out of loops");
STATISTIC(NumRejectedFunctionPeakExact,
          "Number of convert_layout ops rejected because the exactly projected "
          "pressure at a point the result newly spans would exceed the "
          "budget");
STATISTIC(
    NumRejectedFunctionPeakFallback,
    "Number of convert_layout ops rejected because a conservatively charged "
    "projection (a cap, a structure that could not be walked, or a source "
    "credit withheld for a refused twin) exceeds the budget, or because the "
    "analysis rebuild cap was reached");
STATISTIC(NumSkippedOther,
          "Number of convert_layout ops skipped (not eligible)");

namespace {

/// Where one operation sits relative to another. `isBeforeInBlock` alone is the
/// wrong question: it sees neither of two ops as after the other when one
/// contains the other, and `findAncestorOpInBlock` maps a nested operation onto
/// the containing one, which also looks like "not after".
enum class SubtreeOrder {
  Same,    ///< The very same operation.
  Inside,  ///< Nested somewhere inside the reference operation.
  Before,  ///< Runs strictly before, compared in the reference's own block.
  After,   ///< Runs strictly after, compared in the reference's own block.
  Unknown, ///< Cannot be placed relative to the reference at all.
};

/// Why a candidate was refused. Refusals are recorded, not applied, so
/// `reconsiderSharedSources` can overturn them.
enum class RefusalReason {
  FunctionPeakExact,
  FunctionPeakFallback,
};

struct Refusal {
  ttg::ConvertLayoutOp cvtOp;
  scf::ForOp forOp;
  RefusalReason reason;
  /// Set once a joint hoist overturns this refusal.
  bool overturned = false;
};

/// Returns where \p subject sits relative to \p reference. `Unknown` means
/// \p subject lives in a region that does not nest under \p reference's block
/// (including a region *containing* it), so callers must take the conservative
/// branch rather than guess.
static SubtreeOrder subtreeOrder(Operation *subject, Operation *reference) {
  if (subject == reference)
    return SubtreeOrder::Same;
  if (reference->isProperAncestor(subject))
    return SubtreeOrder::Inside;
  Operation *ancestor = reference->getBlock()->findAncestorOpInBlock(*subject);
  if (!ancestor)
    return SubtreeOrder::Unknown;
  return reference->isBeforeInBlock(ancestor) ? SubtreeOrder::After
                                              : SubtreeOrder::Before;
}

// Twin merges. A twin is a refused conversion of the same source to the same
// type. Once the candidate is hoisted, remove_layout_conversions replaces every
// twin it dominates with its result (not for a dot operand with a blocked
// parent), so the twin's loop ends up as if the twin were hoisted. A refused
// twin reader therefore makes a withheld source credit a fallback rather than
// exact (`classifySource`); the merge itself is not priced.

/// True if \p type is a dot operand of a non-blocked parent: the only twins
/// that merge (see Twin merges).
static bool twinsCanMerge(Type type) {
  auto rtType = dyn_cast<RankedTensorType>(type);
  auto dotEnc =
      rtType
          ? dyn_cast_or_null<ttg::DotOperandEncodingAttr>(rtType.getEncoding())
          : ttg::DotOperandEncodingAttr();
  return dotEnc && !isa<ttg::BlockedEncodingAttr>(dotEnc.getParent());
}

/// Returns true if \p twin merges into \p cvtOp's result once \p cvtOp leaves
/// \p forOp. Below a defining op, the hoisted conversion dominates every use
/// of the source. For a block-argument source it lands just above \p forOp,
/// so it dominates only twins inside or after \p forOp.
static bool mergesIntoHoist(ttg::ConvertLayoutOp cvtOp, Operation *twin,
                            scf::ForOp forOp) {
  if (!twinsCanMerge(cvtOp.getType()))
    return false;
  if (cvtOp.getSrc().getDefiningOp())
    return true;
  SubtreeOrder order = subtreeOrder(twin, forOp);
  return order == SubtreeOrder::Inside || order == SubtreeOrder::After;
}

/// Returns true if hoisting \p cvtOp out of \p forOp retires \p cvtOp's source
/// from the loop, i.e. once \p cvtOp has moved out, nothing remaining inside
/// the loop reads the source *and* nothing after the loop does either, so it
/// stops being live-in to the loop body.
///
/// Both halves are asked of the *current* IR rather than of the (immutable)
/// liveness analysis, because hoists this pass has already performed must count
/// as moved. A source read below the loop occupies a register for the loop's
/// whole duration wherever the conversion sits, so hoisting frees nothing --
/// but "below the loop" must mean below it *now*: when the reader below is
/// itself a conversion this pass already hoisted above the loop, the credit is
/// real. Asking the frozen analysis made the answer depend on which of two
/// loops sharing a source the pass reached first (`runOnOperation` visits loops
/// last-to-first so this view is final).
///
/// \p priorRefusals excuses a refused twin (see Twin merges).
static bool hoistRetiresSource(ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp,
                               ArrayRef<Refusal> priorRefusals = {}) {
  auto isUnenforceableTwin = [&](Operation *user) {
    auto otherCvt = dyn_cast<ttg::ConvertLayoutOp>(user);
    if (!otherCvt || otherCvt.getSrc() != cvtOp.getSrc() ||
        otherCvt.getType() != cvtOp.getType() ||
        !mergesIntoHoist(cvtOp, user, forOp))
      return false;
    for (const Refusal &r : priorRefusals) {
      if (!r.overturned && r.cvtOp == otherCvt)
        return true;
    }
    return false;
  };
  for (Operation *user : cvtOp.getSrc().getUsers()) {
    if (user == cvtOp.getOperation() || isUnenforceableTwin(user))
      continue;
    switch (subtreeOrder(user, forOp)) {
    case SubtreeOrder::Inside:
      return false;
    case SubtreeOrder::After:
      return false;
    case SubtreeOrder::Unknown:
      // A user that cannot be placed in the loop's own block (a different
      // region altogether) might run after the loop, so refuse the credit.
      return false;
    case SubtreeOrder::Same:
      // The loop itself reads the source (an `iter_args` initializer or a
      // bound). That read happens before the body runs, so the source does not
      // cross the loop.
      break;
    case SubtreeOrder::Before:
      break;
    }
  }
  return true;
}

/// Returns the `scf.for` loop \p cvtOp could be hoisted out of, or a null
/// `scf::ForOp` when \p cvtOp is not a hoisting candidate at all (wrong
/// destination encoding, not directly in a loop body, or a loop-variant
/// source). Bumps the "considered" and "skipped" statistics.
static scf::ForOp getHoistCandidateLoop(ttg::ConvertLayoutOp cvtOp) {
  ++NumConsidered;
  // Check the destination has DotOperandEncodingAttr.
  auto rtType = dyn_cast<RankedTensorType>(cvtOp.getType());
  if (!rtType) {
    ++NumSkippedOther;
    return {};
  }
  Attribute encoding = rtType.getEncoding();
  if (!encoding || !isa<ttg::DotOperandEncodingAttr>(encoding)) {
    ++NumSkippedOther;
    return {};
  }

  // Find the enclosing scf.for loop.
  auto parentForOp = cvtOp->getParentOfType<scf::ForOp>();
  if (!parentForOp) {
    ++NumSkippedOther;
    return {};
  }

  // Only hoist if the cvtOp is directly in the ForOp's body, not nested
  // inside a conditional (e.g., scf.if with a loop-variant condition).
  if (cvtOp->getParentRegion() != &parentForOp.getRegion()) {
    ++NumSkippedOther;
    return {};
  }

  // Check the source is loop-invariant (defined outside the loop).
  // isDefinedOutsideOfLoop correctly rejects iter_args and induction vars.
  if (!parentForOp.isDefinedOutsideOfLoop(cvtOp.getSrc())) {
    ++NumSkippedOther;
    return {};
  }

  return parentForOp;
}

/// Returns the operation a hoisted \p cvtOp lands immediately *after*, or null
/// when it lands at the start of \p forOp's block (nothing precedes the loop
/// and the source has no defining operation to sit below).
///
/// The move itself is derived from this helper, so the point the projection
/// measures and the point the conversion lands at cannot drift apart.
static Operation *hoistAnchor(ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp) {
  if (Operation *srcDefOp = cvtOp.getSrc().getDefiningOp())
    return srcDefOp;
  return forOp->getPrevNode();
}

static void moveToHoistAnchor(ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp) {
  if (Operation *anchor = hoistAnchor(cvtOp, forOp))
    cvtOp->moveAfter(anchor);
  else
    cvtOp->moveBefore(forOp);
}

/// Returns the outermost loop-like ancestor of \p op, or null when \p op is not
/// in a loop. Anything nested inside that loop re-executes each iteration, so
/// its lexical position relative to \p op says nothing about whether it also
/// runs *after* \p op.
static Operation *outermostLoopAncestor(Operation *op) {
  Operation *outermost = nullptr;
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (isa<LoopLikeOpInterface>(parent))
      outermost = parent;
  return outermost;
}

/// Returns true if no region enclosing \p op can contain a CFG cycle, i.e.
/// every one holds a single block whose terminator has no successors.
///
/// `outermostLoopAncestor` keys on `LoopLikeOpInterface`, which misses a cycle
/// built from `cf.br` back edges, and nothing in the candidate predicate rules
/// one out (`test/Analysis/test-membar.mlir` has an irreducible one). Testing
/// \p op's own block for multiple predecessors would not do: a cycle's header
/// can carry the extra predecessor while \p op sits in a body block with one.
static bool hasNoBranchCycles(Operation *op) {
  for (Region *region = op->getParentRegion(); region;
       region = region->getParentRegion()) {
    if (!region->hasOneBlock())
      return false;
    // A region whose block has no terminator (a graph region such as a
    // `ModuleOp` body) has no CFG edges either.
    Block &block = region->front();
    if (block.mightHaveTerminator() &&
        block.getTerminator()->getNumSuccessors() != 0)
      return false;
  }
  return true;
}

/// The position-independent half of "is the conversion's source dead at this
/// corridor operation once the conversion has moved above it?", computed once
/// per candidate instead of once per corridor operation.
struct SourceLiveness {
  /// The latest operation in the loop's own block a remaining user of the
  /// source maps onto, or null when there is none. Only the latest matters:
  /// "some remaining user runs at or after this point" is "the last one does".
  Operation *lastUser = nullptr;
  /// False when no corridor operation may be credited for the source at all.
  bool creditable = false;
  /// False when reaching that answer took a conservative shortcut (the credit
  /// is withheld where it might be due), so a rejection based on it is not
  /// evidence of a real pressure rise; an acceptance still is a real fit.
  bool exact = true;
};

/// Classifies the remaining users of \p cvtOp's source once for the whole
/// corridor. \p srcUsers is the source's deduplicated user list (which
/// includes \p cvtOp). \p priorRefusals only decide whether the result is
/// exact.
static SourceLiveness classifySource(ttg::ConvertLayoutOp cvtOp,
                                     scf::ForOp forOp,
                                     ArrayRef<Operation *> srcUsers,
                                     ArrayRef<Refusal> priorRefusals) {
  SourceLiveness result;

  // Withholding is usually exact: a reader below the loop keeps the source live
  // through the corridor. Three cases are fallbacks: a body reader above the
  // conversion (the source dies mid-corridor), an unorderable reader, and a
  // reader that is only a refused twin, which merges into this hoist.
  if (!hoistRetiresSource(cvtOp, forOp)) {
    if (hoistRetiresSource(cvtOp, forOp, priorRefusals)) {
      result.exact = false;
      return result;
    }
    Block *cvtBlock = cvtOp->getBlock();
    for (Operation *user : srcUsers) {
      if (user == cvtOp.getOperation())
        continue;
      SubtreeOrder order = subtreeOrder(user, forOp);
      if (order == SubtreeOrder::Unknown) {
        result.exact = false;
        return result;
      }
      if (order != SubtreeOrder::Inside)
        continue;
      Operation *mapped = cvtBlock->findAncestorOpInBlock(*user);
      if (!mapped || mapped->isBeforeInBlock(cvtOp)) {
        result.exact = false;
        return result;
      }
    }
    return result;
  }

  if (!hasNoBranchCycles(cvtOp)) {
    result.exact = false;
    return result;
  }

  Block *loopBlock = forOp->getBlock();
  Operation *enclosingLoop = outermostLoopAncestor(forOp);
  for (Operation *user : srcUsers) {
    if (user == cvtOp.getOperation())
      continue;
    if (enclosingLoop && enclosingLoop->isProperAncestor(user)) {
      // An enclosing loop's back edge re-reads the source after the corridor.
      // That is not modelled: price as if the source stayed live, and mark the
      // result inexact.
      result.exact = false;
      return result;
    }
    Operation *mapped = loopBlock->findAncestorOpInBlock(*user);
    if (!mapped) {
      // Unreachable while `hoistRetiresSource` holds -- it already refuses the
      // credit for a user it cannot place in this block. Kept so the two cannot
      // drift apart into an unsound credit.
      result.exact = false;
      return result;
    }
    if (!result.lastUser || result.lastUser->isBeforeInBlock(mapped))
      result.lastUser = mapped;
  }

  result.creditable = true;
  return result;
}

/// Returns true if the conversion's source is dead at corridor operation \p op
/// once the conversion has moved above it. Callers must have established that
/// `SourceLiveness::creditable` holds.
static bool srcDeadAfterMoveAt(const SourceLiveness &srcLiveness, Operation *op,
                               scf::ForOp forOp) {
  if (!srcLiveness.lastUser)
    return true;
  // A corridor operation in the loop's own block compares directly against
  // `lastUser`, which lives there too.
  if (op->getBlock() == forOp->getBlock())
    return srcLiveness.lastUser->isBeforeInBlock(op);
  // For a body operation, no remaining user is inside the loop
  // (`hoistRetiresSource`), so only a user before the loop or the loop itself
  // is left -- and the loop's own read (an `iter_args` initializer or a bound)
  // also happens before the body runs. Either way the source is dead in the
  // body.
  return srcLiveness.lastUser == forOp.getOperation() ||
         srcLiveness.lastUser->isBeforeInBlock(forOp);
}

/// Returns the change, in per-lane bytes, that hoisting \p cvtOp out of
/// \p forOp makes at the points its result newly spans: the result arrives
/// there, and the source leaves only if it is dead after the move at every one
/// of them (`classifySource`, `srcDeadAfterMoveAt`). A source still read at
/// some of those points is not credited at all, so a non-positive delta means
/// that no point rises under \p analysis's count. The credit is also withheld
/// from a source an enclosing loop's back edge keeps live.
///
/// Sizes come from \p analysis (the pass's plain count): a constant source
/// never occupied the bytes its type suggests, and an unread result occupies
/// none.
static int64_t
substitutionDelta(ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp,
                  const ttg::intel::RegisterPressureAnalysis &analysis) {
  int64_t dstBytes = analysis.pressureContribution(cvtOp.getResult());
  SmallVector<Operation *> srcUsers =
      llvm::to_vector(cvtOp.getSrc().getUsers());
  SourceLiveness srcLiveness =
      classifySource(cvtOp, forOp, srcUsers, /*priorRefusals=*/{});
  if (!srcLiveness.creditable)
    return dstBytes;
  // The newly spanned points of the loop's own block start just below the
  // anchor and end at the loop, whose body follows: dead at the first of them
  // is dead at all of them.
  Block *loopBlock = forOp->getBlock();
  Operation *anchor = hoistAnchor(cvtOp, forOp);
  Operation *first = anchor && anchor->getBlock() == loopBlock
                         ? anchor->getNextNode()
                         : &loopBlock->front();
  if (srcLiveness.lastUser && !srcLiveness.lastUser->isBeforeInBlock(first))
    return dstBytes;
  return dstBytes -
         static_cast<int64_t>(analysis.pressureContribution(cvtOp.getSrc()));
}

/// Returns the last op in \p body that uses \p cvtOp's result, mapping a
/// nested use to its top-level op in \p body, or null if there is none.
static Operation *lastBodyUser(ttg::ConvertLayoutOp cvtOp, Block *body) {
  Operation *last = nullptr;
  for (Operation *user : cvtOp.getResult().getUsers()) {
    Operation *mapped = body->findAncestorOpInBlock(*user);
    if (!mapped)
      continue;
    if (!last || last->isBeforeInBlock(mapped))
      last = mapped;
  }
  return last;
}

/// Returns the last user of \p cvtOp's result, or null if it has none or its
/// users are in different blocks, which have no order.
static Operation *realLastUse(ttg::ConvertLayoutOp cvtOp) {
  Operation *last = nullptr;
  for (Operation *user : cvtOp.getResult().getUsers()) {
    if (!last) {
      last = user;
      continue;
    }
    if (last->getBlock() != user->getBlock())
      return nullptr;
    if (last->isBeforeInBlock(user))
      last = user;
  }
  return last;
}

/// Collects into \p corridor the ops at which a hoisted \p cvtOp's result
/// becomes newly live: the tail of \p anchor's block through \p forOp, the
/// body ops above \p cvtOp, and the body ops after its last body use, since
/// the back edge keeps a loop-invariant result live through the whole body.
/// Ops from \p cvtOp through that last use are skipped: the result is already
/// live there. Region-holding entries are not descended into;
/// `projectedFunctionPeak` prices their internal peak.
///
/// Returns false when the corridor cannot be walked, or is longer than
/// \p corridorOpCap; the caller must then fall back to a conservative charge.
static bool collectCorridor(ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp,
                            Operation *anchor, unsigned corridorOpCap,
                            SmallVectorImpl<Operation *> &corridor) {
  Block *loopBlock = forOp->getBlock();
  // The candidate predicate allows a source defined in an enclosing block (the
  // loop nested in an `scf.if`, say), but its corridor crosses region
  // boundaries this walk does not model.
  if (anchor && anchor->getBlock() != loopBlock)
    return false;
  if (!forOp.getRegion().hasOneBlock())
    return false;
  if (cvtOp->getBlock() != forOp.getBody())
    return false;

  // The tail of the loop's own block, from just below the anchor up to and
  // including the loop: the result is live across each of these once the
  // conversion sits above them.
  Operation *op = anchor ? anchor->getNextNode() : &loopBlock->front();
  while (op) {
    if (corridor.size() >= corridorOpCap)
      return false;
    corridor.push_back(op);
    if (op == forOp.getOperation())
      break;
    op = op->getNextNode();
  }
  if (!op)
    return false; // The loop does not follow the anchor in this block.

  // The loop body operations the conversion is being lifted over.
  for (Operation *bodyOp = &forOp.getBody()->front();
       bodyOp != cvtOp.getOperation(); bodyOp = bodyOp->getNextNode()) {
    if (corridor.size() >= corridorOpCap)
      return false;
    corridor.push_back(bodyOp);
  }

  Operation *lastUse = lastBodyUser(cvtOp, forOp.getBody());
  Operation *start =
      lastUse ? lastUse->getNextNode() : cvtOp.getOperation()->getNextNode();
  for (Operation *bodyOp = start; bodyOp; bodyOp = bodyOp->getNextNode()) {
    if (corridor.size() >= corridorOpCap)
      return false;
    corridor.push_back(bodyOp);
  }

  return true;
}

/// Memo of `regionPeakThroughOp`, keyed by the region-holding op and the values
/// its peak is asked with.
using RegionPeakCache =
    DenseMap<std::tuple<Operation *, Value, Value>, uint64_t>;

/// Returns the peak pressure over the blocks of \p op's regions with \p added
/// live and \p removed not, memoized in \p regionPeakCache.
static uint64_t regionPeakThroughOp(
    Operation *op, Value added, Value removed,
    const ttg::intel::RegisterPressureAnalysis &analysis,
    ttg::intel::RegisterPressureAnalysis::QueryCache &queryCache,
    RegionPeakCache &regionPeakCache) {
  auto [it, inserted] =
      regionPeakCache.try_emplace(std::make_tuple(op, added, removed), 0);
  if (!inserted)
    return it->second;

  uint64_t peak = 0;
  for (Region &region : op->getRegions())
    for (Block &block : region)
      peak = std::max(peak, static_cast<uint64_t>(analysis.peakPressureWith(
                                &block, added, removed, queryCache)));
  it->second = peak;
  return peak;
}

/// Prices each op after \p start in its block as the corridor does, with
/// \p cvtResult live (it may already be: an inner loop's back edge can keep it
/// live). Returns false past \p corridorOpCap ops.
static bool
priceTailAfter(Operation *start, Value src, Value cvtResult,
               const ttg::intel::RegisterPressureAnalysis &analysis,
               const SourceLiveness &srcLiveness, scf::ForOp forOp,
               unsigned corridorOpCap,
               ttg::intel::RegisterPressureAnalysis::QueryCache &queryCache,
               RegionPeakCache &regionPeakCache, uint64_t &peak) {
  peak = 0;
  unsigned walked = 0;
  for (Operation *op = start->getNextNode(); op; op = op->getNextNode()) {
    if (++walked > corridorOpCap)
      return false;

    bool credit = srcLiveness.creditable &&
                  analysis.isLiveAt(op, src, queryCache) &&
                  srcDeadAfterMoveAt(srcLiveness, op, forOp);
    Value removed = credit ? src : Value();
    peak = std::max<uint64_t>(
        peak, analysis.pressureAtWith(op, cvtResult, removed, queryCache));

    if (op->getNumRegions() > 0)
      peak =
          std::max(peak, regionPeakThroughOp(op, cvtResult, removed, analysis,
                                             queryCache, regionPeakCache));
  }
  return true;
}

/// Peak over \p op's blocks other than \p excluded, priced as in
/// `priceTailAfter`: the hoisted result is live through every branch.
static uint64_t siblingBlocksPeak(
    Operation *op, Block *excluded, Value src, Value cvtResult,
    const ttg::intel::RegisterPressureAnalysis &analysis,
    const SourceLiveness &srcLiveness, scf::ForOp forOp,
    ttg::intel::RegisterPressureAnalysis::QueryCache &queryCache) {
  uint64_t peak = 0;
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      if (&block == excluded || block.empty())
        continue;
      // Asking at the first op is exact here: no sibling block uses the result
      // (`realLastUse`) and no other in-loop op reads `src` (`creditable`), so
      // the source's liveness comes only from the ancestor set, which is the
      // same for every op in the block.
      Operation *rep = &block.front();
      bool credit = srcLiveness.creditable &&
                    analysis.isLiveAt(rep, src, queryCache) &&
                    srcDeadAfterMoveAt(srcLiveness, rep, forOp);
      peak = std::max<uint64_t>(
          peak, analysis.peakPressureWith(&block, cvtResult,
                                          credit ? src : Value(), queryCache));
    }
  }
  return peak;
}

/// The terms of the whole-function peak projection, kept apart so the debug log
/// can name the one that dominated.
struct PeakProjection {
  /// The peak over blocks the hoist does not touch, which it cannot lower. The
  /// peak commonly lives in such a block; without this term the projection
  /// could come out *below* the measured post-hoist peak.
  uint64_t prePeak = 0;
  /// The peak over the corridor, with the conversion's result charged and its
  /// source credited where the move really retires it.
  uint64_t corridorTerm = 0;
  /// The pressure at the conversion's new program point.
  uint64_t newPointTerm = 0;
  /// False when any term had to be charged conservatively. The terms are then
  /// still an upper bound, so the gate accepts a hoist they fit.
  bool exact = true;
  /// Corridor length actually walked, for the debug log.
  unsigned corridorLength = 0;

  uint64_t total() const {
    return std::max({prePeak, corridorTerm, newPointTerm});
  }
};

/// Returns an upper bound on the whole-function peak pressure -- as
/// `RegisterPressureAnalysis` reports it -- that hoisting \p cvtOp out of
/// \p forOp would leave behind, without mutating any IR. \p analysis must
/// describe the function as it stands now and \p prePeak must be its measured
/// whole-function peak. \p priorRefusals only decide `exact`.
///
/// Bounds the reported metric, not allocator demand. 64-bit arithmetic keeps
/// the added terms from wrapping.
static PeakProjection projectedFunctionPeak(
    ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp,
    const ttg::intel::RegisterPressureAnalysis &analysis, uint64_t prePeak,
    ArrayRef<Operation *> srcUsers, ArrayRef<Refusal> priorRefusals,
    unsigned corridorOpCap,
    ttg::intel::RegisterPressureAnalysis::QueryCache &queryCache,
    RegionPeakCache &regionPeakCache) {
  PeakProjection projection;
  projection.prePeak = prePeak;

  // Ask the analysis what the result weighs rather than deriving it from the
  // type: this must bound the figure the analysis *reports*, and it charges
  // nothing for a value nothing reads. Charging from the type would be sound
  // but would veto a hoist that provably cannot move the reported peak.
  Value dst = cvtOp.getResult();
  uint64_t dstBytes = analysis.pressureContribution(dst);
  Operation *anchor = hoistAnchor(cvtOp, forOp);

  // The new program point, named by the operation that will follow it: what is
  // live above that operation, plus the arriving result (the source is already
  // in that set). `pressureAt` would be wrong here -- it counts a value at its
  // defining operation, charging results that have not run yet.
  Operation *below =
      anchor ? anchor->getNextNode() : &forOp->getBlock()->front();
  if (below) {
    projection.newPointTerm = analysis.pressureBeforeWith(below, dst);
  } else {
    // Nothing follows the anchor in its block, so there is no program point
    // between two operations to measure.
    projection.exact = false;
    projection.newPointTerm = prePeak + dstBytes;
  }

  SmallVector<Operation *> corridor;
  if (!collectCorridor(cvtOp, forOp, anchor, corridorOpCap, corridor)) {
    // Charge every unwalked point as if the result were newly live there and
    // nothing retired. `prePeak` alone would be unsound: a point already at
    // `prePeak` becomes `prePeak + dstBytes` once the result is live across it.
    projection.exact = false;
    projection.corridorTerm = prePeak + dstBytes;
    return projection;
  }
  projection.corridorLength = corridor.size();

  SourceLiveness srcLiveness =
      classifySource(cvtOp, forOp, srcUsers, priorRefusals);
  projection.exact &= srcLiveness.exact;

  Value src = cvtOp.getSrc();
  for (Operation *op : corridor) {
    // The result is newly live at every corridor op (see `collectCorridor`); a
    // result yielded out of the loop is a different value. The source leaves
    // only where the analysis counted it and the move really does retire it.
    // The analysis prices the substitution: under its allocation model a
    // retired source can still be held through a live view.
    Value removed = srcLiveness.creditable &&
                            analysis.isLiveAt(op, src, queryCache) &&
                            srcDeadAfterMoveAt(srcLiveness, op, forOp)
                        ? src
                        : Value();
    projection.corridorTerm = std::max<uint64_t>(
        projection.corridorTerm,
        analysis.pressureAtWith(op, dst, removed, queryCache));

    // A region-holding entry can peak inside its region. `forOp` is excluded:
    // its body is priced op by op in this corridor. The same credit holds
    // inside the region: `srcLiveness` already rules out any reader of `src`
    // at or after `op` other than `cvtOp`.
    if (op->getNumRegions() > 0 && op != forOp.getOperation())
      projection.corridorTerm =
          std::max(projection.corridorTerm,
                   regionPeakThroughOp(op, dst, removed, analysis, queryCache,
                                       regionPeakCache));
  }

  // The corridor skipped a region-holding last use. Price the ops after the
  // nested use and the op's other blocks; exact only one level down and when
  // the use holds no region, else the op's whole-region peak, inexact.
  if (Operation *lastUse = lastBodyUser(cvtOp, forOp.getBody());
      lastUse && lastUse->getNumRegions() > 0) {
    Operation *nestedLast = realLastUse(cvtOp);
    uint64_t tailPeak = 0;
    if (nestedLast && nestedLast->getBlock()->getParentOp() == lastUse &&
        nestedLast->getNumRegions() == 0 &&
        priceTailAfter(nestedLast, src, dst, analysis, srcLiveness, forOp,
                       corridorOpCap, queryCache, regionPeakCache, tailPeak)) {
      projection.corridorTerm = std::max(projection.corridorTerm, tailPeak);

      // The mapped op's other blocks, such as an `else` branch.
      uint64_t siblingPeak =
          siblingBlocksPeak(lastUse, nestedLast->getBlock(), src, dst, analysis,
                            srcLiveness, forOp, queryCache);
      projection.corridorTerm = std::max(projection.corridorTerm, siblingPeak);
    } else {
      // Adding the result's bytes on top of the peak bounds every way the
      // analysis can charge it.
      uint64_t regionPriced =
          regionPeakThroughOp(lastUse, Value(), Value(), analysis, queryCache,
                              regionPeakCache) +
          dstBytes;
      projection.corridorTerm = std::max(projection.corridorTerm, regionPriced);
      projection.exact = false;
    }
  }

  return projection;
}

/// What the gate says about one candidate.
enum class PeakVerdict {
  Accept,
  /// The projection is exact and really does cross the budget.
  RejectExact,
  /// A conservatively charged projection crosses the budget (the real figure
  /// may well fit), or no analysis rebuild is left.
  RejectFallback,
};

/// The in-loop loads the gate's count charges only from the use
/// ReduceVariableLiveness sinks them to: tiles read only by tt.dot ops of
/// their own block, as A or B, that it will sink by its own condition on the
/// plain count. Predicted once per function, on the IR this pass receives:
/// no hoist moves a load, and a prediction redone after a hoist could stop
/// sinking a load and so raise points that hoist's projection never priced.
static DenseMap<Value, Operation *> predictInLoopSinks(FunctionOpInterface func,
                                                       unsigned budget) {
  // A load whose only user is a tt.trans in its block sinks with it, so the
  // tt.trans result is the tile.
  auto getTrans = [](triton::DescriptorLoadOp loadOp) -> triton::TransOp {
    if (!loadOp->hasOneUse())
      return {};
    auto transOp = dyn_cast<triton::TransOp>(*loadOp->getUsers().begin());
    return transOp && transOp->getBlock() == loadOp->getBlock()
               ? transOp
               : triton::TransOp();
  };
  SmallVector<triton::DescriptorLoadOp> tiles;
  func->walk([&](triton::DescriptorLoadOp loadOp) {
    triton::TransOp transOp = getTrans(loadOp);
    Value tile = transOp ? transOp.getResult() : loadOp.getResult();
    if (!tile.use_empty() && llvm::all_of(tile.getUses(), [&](OpOperand &use) {
          auto dotOp = dyn_cast<triton::DotOp>(use.getOwner());
          return dotOp && dotOp->getBlock() == loadOp->getBlock() &&
                 &use != &dotOp.getCMutable();
        }))
      tiles.push_back(loadOp);
  });

  DenseMap<Value, Operation *> sunkLoads;
  if (tiles.empty())
    return sunkLoads;
  ttg::intel::RegisterPressureAnalysis plain(func);
  for (triton::DescriptorLoadOp loadOp : tiles)
    if (Operation *target =
            ttg::intel::getInLoopSinkTarget(loadOp, plain, budget)) {
      sunkLoads.try_emplace(loadOp.getResult(), target);
      if (triton::TransOp transOp = getTrans(loadOp))
        sunkLoads.try_emplace(transOp.getResult(), target);
    }
  return sunkLoads;
}

/// True if a view of \p cvtOp's source (a chain of
/// `RegisterPressureAnalysis::isRegisterView` ops) is read at or after the
/// first point the hoisted result newly spans, the operation after
/// `hoistAnchor` (its block's front when there is none). A reader outside that
/// block counts as such a read. The allocation count charges the source there
/// through the view, so the plain delta's credit for the source does not hold.
static bool isSourceHeldByLiveView(ttg::ConvertLayoutOp cvtOp,
                                   scf::ForOp forOp) {
  Operation *anchor = hoistAnchor(cvtOp, forOp);
  Block *block = anchor ? anchor->getBlock() : forOp->getBlock();
  Operation *first = anchor ? anchor->getNextNode() : &block->front();
  SmallVector<Value> views;
  auto addViewsOf = [&](Value value) {
    for (Operation *user : value.getUsers())
      if (ttg::intel::RegisterPressureAnalysis::isRegisterView(user))
        views.push_back(user->getResult(0));
  };
  addViewsOf(cvtOp.getSrc());
  while (!views.empty()) {
    Value view = views.pop_back_val();
    for (Operation *user : view.getUsers()) {
      Operation *ancestor = block->findAncestorOpInBlock(*user);
      if (!first || !ancestor || !ancestor->isBeforeInBlock(first))
        return true;
    }
    addViewsOf(view);
  }
  return false;
}

/// Decides each hoist against the per-lane GRF budget at the points its result
/// newly spans, and owns the whole-function pressure analysis those points are
/// priced with, plus the bookkeeping that keeps it honest while hoists mutate
/// the IR.
///
/// The analysis charges registers as the backend shares them
/// (`RegisterPressureOptions::modelAllocation`): a delta > 0 hoist asks whether
/// it fits, which the plain count, one copy per live value, overstates. The
/// delta (`substitutionDelta`) keeps the plain count, so it shows that no
/// point rises only for a source this analysis charges in full and no view of
/// which is live past the landing; a hoist of any other source is decided as
/// delta > 0.
///
/// The analysis is rebuilt after each accepted hoist rather than corrected by
/// an accumulated term: a hoist moves the very points a later candidate's
/// corridor is priced at. (`ReduceVariableLiveness` rebuilds liveness after
/// moving operations for the same reason.)
class FunctionPeakGate {
public:
  /// \p inLoopSink: whether ReduceVariableLiveness runs and sinks in-loop
  /// loads; when false, no load is predicted sunk.
  FunctionPeakGate(FunctionOpInterface func, uint64_t budget, bool inLoopSink,
                   unsigned corridorOpCap, unsigned rebuildCap)
      : func(func), budget(budget), corridorOpCap(corridorOpCap),
        rebuildCap(rebuildCap) {
    countOptions.modelAllocation = true;
    if (inLoopSink)
      countOptions.sunkLoads =
          predictInLoopSinks(func, static_cast<unsigned>(budget));
  }

  /// Decides whether to hoist \p cvtOp out of \p forOp, \p delta being its
  /// `substitutionDelta`. On `Accept` the caller must perform the hoist and
  /// then call `noteHoisted`. \p priorRefusals only choose between the two
  /// rejections.
  PeakVerdict decide(ttg::ConvertLayoutOp cvtOp, scf::ForOp forOp,
                     int64_t delta, ArrayRef<Refusal> priorRefusals) {
    // The budget only vetoes a hoist that spends it. A hoist that raises no
    // point leaves every point exactly as far over (or under) budget as it
    // was, so rejecting it buys back no register and only forgoes the
    // loop-invariant conversion. The landing point is not checked for the same
    // reason.
    if (delta <= 0 && ttg::intel::RegisterPressureAnalysis::isChargedInFull(
                          cvtOp.getSrc(), countOptions)) {
      // The plain delta credits the source, but the allocation count still
      // charges it wherever a view of it is live, past the landing included.
      if (!isSourceHeldByLiveView(cvtOp, forOp)) {
        LDBG("Hoisting: thisHoist=" << delta << " B/lane raises no point");
        lastBound = std::numeric_limits<uint64_t>::max();
        return PeakVerdict::Accept;
      }
      LDBG("Pricing hoist: thisHoist="
           << delta << " B/lane, but a view keeps the source live");
    }

    if (!refreshAnalysis()) {
      LDBG("Skipping hoist: whole-function peak analysis rebuild cap ("
           << rebuildCap << ") reached; a stale analysis bounds nothing");
      return PeakVerdict::RejectFallback;
    }

    lastProjection = projectedFunctionPeak(
        cvtOp, forOp, *analysis, prePeak, sourceUsers(cvtOp.getSrc()),
        priorRefusals, corridorOpCap, *queryCache, regionPeakCache);
    // Only the points the result newly spans: the others do not change, and a
    // peak elsewhere in the function would hide a rise inside the loop.
    uint64_t spanned =
        std::max(lastProjection.corridorTerm, lastProjection.newPointTerm);

    // An inexact projection only ever overcharges (it withholds a credit or
    // charges the result on top of a peak), so it fits only if the real figure
    // does. Exactness only picks the statistic a refusal is counted under.
    if (spanned > budget) {
      LDBG("Skipping hoist: thisHoist="
           << delta << " B/lane, peak over the points it newly spans "
           << spanned << " B/lane (corridor=" << lastProjection.corridorTerm
           << " over " << lastProjection.corridorLength
           << " ops, newPoint=" << lastProjection.newPointTerm << ", "
           << (lastProjection.exact ? "exact" : "conservatively charged")
           << ") exceeds budget " << budget << " B/lane");
      return lastProjection.exact ? PeakVerdict::RejectExact
                                  : PeakVerdict::RejectFallback;
    }

    LDBG("Hoisting: thisHoist="
         << delta << " B/lane, peak over the points it newly spans " << spanned
         << " B/lane (corridor=" << lastProjection.corridorTerm << " over "
         << lastProjection.corridorLength
         << " ops, newPoint=" << lastProjection.newPointTerm << ", "
         << (lastProjection.exact ? "exact" : "conservatively charged")
         << ") within budget " << budget << " B/lane");
    lastBound = lastProjection.total();
    return PeakVerdict::Accept;
  }

  /// Starts a measured trial of moving \p group (a joint hoist `decide` cannot
  /// project): refreshes the analysis and records, before anything moves, the
  /// pressure at each operation and which members' results are live there.
  /// Returns false, and the caller must not apply the trial, when no rebuild
  /// is left to measure it.
  bool beginTrial(ArrayRef<ttg::ConvertLayoutOp> group) {
    if (!refreshAnalysis() || rebuilds >= rebuildCap) {
      LDBG("Skipping joint hoist: whole-function peak analysis rebuild cap ("
           << rebuildCap << ") reached");
      return false;
    }
    // Recorded now: the analysis answers from the current IR's uses and
    // positions, so once the group has moved it no longer describes the old
    // program points.
    trialPressureBefore.clear();
    trialLiveBefore.clear();
    func->walk([&](Operation *op) {
      if (op == func.getOperation())
        return;
      trialPressureBefore[op] = analysis->pressureAt(op, *queryCache);
      for (unsigned idx = 0, e = group.size(); idx != e; ++idx) {
        ttg::ConvertLayoutOp cvtOp = group[idx];
        if (analysis->isLiveAt(op, cvtOp.getResult(), *queryCache))
          trialLiveBefore.insert(std::make_pair(op, idx));
      }
    });
    return true;
  }

  /// Measures \p group, moved since `beginTrial`, by the rule `decide` applies:
  /// accepted if no point its results newly span rises, else if every such
  /// point and every member's new point fits the budget. On refusal (always
  /// exact) the caller must restore the IR exactly; on `Accept` the measured
  /// analysis becomes current. Either way one rebuild is spent.
  ///
  /// A member whose identical twin (same source, type and attributes) sits
  /// earlier in its block once moved is measured as that twin: CSE merges the
  /// two (`loop_aware_cse`, the first CSE after this pass in compiler.py).
  /// Measured as two values, a twin as wide as its source makes every point
  /// between the two loops rise, where the merged value replaces the source
  /// there and no point rises. Twins with a blocked parent are measured as two
  /// values (conservative: no kernel shows them merged).
  PeakVerdict endTrial(ArrayRef<ttg::ConvertLayoutOp> group) {
    ++rebuilds;
    SmallVector<ttg::ConvertLayoutOp> merged(group.begin(), group.end());
    for (unsigned idx = 0, e = group.size(); idx != e; ++idx) {
      ttg::ConvertLayoutOp twin = group[idx];
      for (ttg::ConvertLayoutOp into : group) {
        if (into->getBlock() == twin->getBlock() &&
            into->isBeforeInBlock(merged[idx]) &&
            into.getSrc() == twin.getSrc() &&
            into.getType() == twin.getType() &&
            into->getAttrDictionary() == twin->getAttrDictionary() &&
            twinsCanMerge(twin.getType()))
          merged[idx] = into;
      }
    }
    ttg::intel::RegisterPressureOptions trialOptions = countOptions;
    SmallPtrSet<Operation *, 8> mergedAway;
    for (unsigned idx = 0, e = group.size(); idx != e; ++idx) {
      ttg::ConvertLayoutOp member = group[idx];
      if (merged[idx] == member)
        continue;
      trialOptions.sameRegisters[member.getResult()] = merged[idx].getResult();
      mergedAway.insert(member.getOperation());
    }
    LDBG("Joint hoist trial: " << mergedAway.size() << " of " << group.size()
                               << " conversion(s) measured as a twin");

    ttg::intel::RegisterPressureAnalysis trial(func, trialOptions);
    ttg::intel::RegisterPressureAnalysis::QueryCache trialCache;
    SmallPtrSet<Operation *, 8> members;
    for (ttg::ConvertLayoutOp cvtOp : group)
      if (!mergedAway.contains(cvtOp.getOperation()))
        members.insert(cvtOp.getOperation());
    bool rose = false;
    uint64_t spanned = 0;
    func->walk([&](Operation *op) {
      if (op == func.getOperation() || mergedAway.contains(op))
        return;
      if (members.contains(op)) {
        spanned = std::max<uint64_t>(spanned, trial.pressureAt(op, trialCache));
        return;
      }
      auto before = trialPressureBefore.find(op);
      if (before == trialPressureBefore.end())
        return;
      bool newlySpanned = false;
      for (unsigned idx = 0, e = group.size(); idx != e; ++idx) {
        // A merged member's value is live wherever either copy is.
        ttg::ConvertLayoutOp member = group[idx];
        bool liveNow = trial.isLiveAt(op, member.getResult(), trialCache) ||
                       trial.isLiveAt(op, merged[idx].getResult(), trialCache);
        newlySpanned |=
            !trialLiveBefore.contains(std::make_pair(op, idx)) && liveNow;
      }
      if (!newlySpanned)
        return;
      uint64_t after = trial.pressureAt(op, trialCache);
      rose |= after > before->second;
      spanned = std::max(spanned, after);
    });
    if (rose && spanned > budget) {
      LDBG("Skipping joint hoist: measured peak over the newly spanned points "
           << spanned << " B/lane exceeds budget " << budget << " B/lane");
      return PeakVerdict::RejectExact;
    }
    LDBG("Joint hoist allowed: measured peak over the newly spanned points "
         << spanned << " B/lane, "
         << (rose ? "within budget " : "no point rises; budget ") << budget
         << " B/lane");
    uint64_t trialPeak = trial.peakPressure(func, trialCache);
    analysis.emplace(std::move(trial));
    countOptions = std::move(trialOptions);
    prePeak = trialPeak;
    dirty = false;
    resetPerGenerationCaches();
    return PeakVerdict::Accept;
  }

  /// Records that the hoist `decide` just accepted has been performed, so the
  /// analysis now describes stale IR.
  void noteHoisted() {
    dirty = true;
    pendingProjection = lastBound;
  }

  /// Re-measures the peak once after the function's last candidate, so the
  /// upper-bound invariant is checked even for a hoist no later candidate
  /// forces a rebuild for. Assertions-only, and outside the rebuild cap: it
  /// cannot change a verdict, and counting it would retire the invariant on
  /// exactly the functions that hit the cap.
  void flushInvariantCheck() {
#ifndef NDEBUG
    if (!dirty)
      return;
    ttg::intel::RegisterPressureAnalysis fresh(func, countOptions);
    uint64_t freshPeak = fresh.peakPressure(func);
    assert(freshPeak <= pendingProjection &&
           "hoist raised the reported function peak above its projection");
    (void)freshPeak;
    dirty = false;
#endif
  }

private:
  /// Brings `analysis`/`prePeak` up to date, and checks the upper-bound
  /// invariant at the only point where both the freshly measured peak and the
  /// projection that predicted it exist. (A rejected candidate is never
  /// applied, so it cannot be checked.)
  ///
  /// Returns false once the rebuild cap is spent. Reusing the last analysis
  /// would be unsound, not merely loose: after a hoist it describes pre-move
  /// IR, so neither its `prePeak` nor the pressure it reports at a corridor
  /// point bounds the current IR.
  bool refreshAnalysis() {
    if (!analysis) {
      // The first build is not a rebuild and does not spend the cap.
      analysis.emplace(func, countOptions);
      resetPerGenerationCaches();
      prePeak = analysis->peakPressure(func, *queryCache);
      // It describes the current IR, delta <= 0 hoists included.
      dirty = false;
      return true;
    }
    if (!dirty)
      return true;
    if (rebuilds >= rebuildCap)
      return false;
    ++rebuilds;
    analysis.emplace(func, countOptions);
    resetPerGenerationCaches();
    prePeak = analysis->peakPressure(func, *queryCache);
    assert(prePeak <= pendingProjection &&
           "hoist raised the reported function peak above its projection");
    dirty = false;
    return true;
  }

  /// Both caches describe the IR `analysis` was built on.
  void resetPerGenerationCaches() {
    queryCache.emplace();
    regionPeakCache.clear();
  }

  /// Returns \p src's users, deduplicated, so sibling candidates sharing one
  /// source share one scan of it. No generation key is needed: a hoist only
  /// *moves* a conversion, so this list is invariant across rebuilds. The
  /// position-dependent part is recomputed per candidate in `classifySource`.
  ArrayRef<Operation *> sourceUsers(Value src) {
    auto [it, inserted] = userCache.try_emplace(src);
    if (!inserted)
      return it->second;
    SmallPtrSet<Operation *, 8> seen;
    for (Operation *user : src.getUsers())
      if (seen.insert(user).second)
        it->second.push_back(user);
    return it->second;
  }

  FunctionOpInterface func;
  uint64_t budget;
  unsigned corridorOpCap;
  unsigned rebuildCap;
  /// Every analysis the gate builds counts with these; accepted joint hoists
  /// add their merged twins.
  ttg::intel::RegisterPressureOptions countOptions;

  std::optional<ttg::intel::RegisterPressureAnalysis> analysis;
  uint64_t prePeak = 0;
  PeakProjection lastProjection;
  /// The bound on the function peak the last accepted hoist leaves behind; the
  /// maximum when the hoist raises no point and so was not projected.
  uint64_t lastBound = 0;
  uint64_t pendingProjection = 0;
  /// Before the trial's moves: the pressure at each operation, and each
  /// (operation, member index) pair whose result is live there.
  DenseMap<Operation *, uint64_t> trialPressureBefore;
  DenseSet<std::pair<Operation *, unsigned>> trialLiveBefore;
  bool dirty = false;
  unsigned rebuilds = 0;
  DenseMap<Value, SmallVector<Operation *>> userCache;
  std::optional<ttg::intel::RegisterPressureAnalysis::QueryCache> queryCache;
  RegionPeakCache regionPeakCache;
};

/// Decision state for one function, shared by `hoistCvtDotOpsOutOfLoop` and
/// `reconsiderSharedSources`. Refusals are only recorded; `finalizeRefusals`
/// stamps and counts them once, so each candidate is counted once.
struct FunctionHoistState {
  /// In the order the refusals were made.
  SmallVector<Refusal> refusals;
  /// Every one-at-a-time hoist, for `reconsiderSharedSources`.
  SmallVector<ttg::ConvertLayoutOp> hoisted;
};

/// Decide, for every hoisting candidate of a single \p forOp, whether to hoist
/// it out of the loop or to reject it on register pressure grounds.
///
/// The candidates are *not* processed in program order. A hoist can lower
/// pressure as well as raise it, so a rejection is only safely conservative
/// once every pressure-reducing candidate has moved. A rejection this phase
/// makes is final unless `reconsiderSharedSources` overturns it, since it ends
/// up stamping `tt.no_licm` and the later generic LICM pass never revisits the
/// conversion. Deciding the smallest (most negative) `substitutionDelta` first
/// makes the outcome depend on measured costs rather than syntactic order. The
/// delta is re-measured per decision rather than sorted up front, because a
/// candidate sharing its source with a sibling only retires that source once
/// the sibling has left.
///
/// `FunctionPeakGate::decide` takes a candidate whose delta raises no point
/// and no view of whose source is live past the landing;
/// any other must fit the budget at every point its result newly spans.
/// Hoisting relocates the point where source and result are simultaneously
/// live from inside the loop into the straight-line code above it, which a
/// live-in figure cannot see: issue #7993's gap (b).
///
/// \p candidates are the candidates directly inside \p forOp's body, in program
/// order. Refusals are recorded in \p state, not applied; see
/// `FunctionHoistState`.
static void
hoistCvtDotOpsOutOfLoop(scf::ForOp forOp,
                        ArrayRef<ttg::ConvertLayoutOp> candidates,
                        const ttg::intel::RegisterPressureAnalysis &analysis,
                        FunctionPeakGate &peakGate, FunctionHoistState &state) {
  SmallVector<ttg::ConvertLayoutOp> pending(candidates);
  while (!pending.empty()) {
    // Pick the cheapest remaining candidate, breaking ties in program order.
    // Ties are outcome-neutral: equal deltas project the same values whichever
    // of the two is decided first.
    unsigned bestIdx = 0;
    int64_t bestDelta = substitutionDelta(pending[0], forOp, analysis);
    for (unsigned i = 1, e = pending.size(); i != e; ++i) {
      int64_t delta = substitutionDelta(pending[i], forOp, analysis);
      if (delta < bestDelta) {
        bestDelta = delta;
        bestIdx = i;
      }
    }
    ttg::ConvertLayoutOp cvtOp = pending[bestIdx];
    pending.erase(pending.begin() + bestIdx);

    PeakVerdict verdict =
        peakGate.decide(cvtOp, forOp, bestDelta, state.refusals);
    if (verdict != PeakVerdict::Accept) {
      state.refusals.push_back({cvtOp, forOp,
                                verdict == PeakVerdict::RejectExact
                                    ? RefusalReason::FunctionPeakExact
                                    : RefusalReason::FunctionPeakFallback});
      continue;
    }

    // Hoist the conversion out of the loop, to the program point the projection
    // above was measured at.
    moveToHoistAnchor(cvtOp, forOp);

    ++NumHoisted;
    state.hoisted.push_back(cvtOp);
    peakGate.noteHoisted();
  }
}

/// Second phase: retries, as one move, the refusals of each source shared by
/// two or more refusals or by a refusal and a hoist (priced alone, each sees
/// the others keep the source live). A group must pass the measured rule of
/// `FunctionPeakGate::endTrial`, or it is restored exactly.
static void reconsiderSharedSources(FunctionHoistState &state,
                                    FunctionPeakGate &peakGate) {
  llvm::MapVector<Value, SmallVector<Refusal *>> bySource;
  for (Refusal &refusal : state.refusals)
    bySource[refusal.cvtOp.getSrc()].push_back(&refusal);

  for (auto &[src, group] : bySource) {
    bool srcHoisted = llvm::any_of(
        state.hoisted, [s = src](auto &hoist) { return hoist.getSrc() == s; });
    if (group.size() < 2 && !srcHoisted)
      continue;
    SmallVector<ttg::ConvertLayoutOp> members = llvm::to_vector(llvm::map_range(
        group, [](Refusal *refusal) { return refusal->cvtOp; }));
    if (!peakGate.beginTrial(members))
      return;

    // Apply the group, remembering where each conversion came from. The body
    // terminator follows every candidate, so a next node always exists.
    SmallVector<std::pair<ttg::ConvertLayoutOp, Operation *>> undo;
    for (Refusal *refusal : group) {
      undo.push_back({refusal->cvtOp, refusal->cvtOp->getNextNode()});
      moveToHoistAnchor(refusal->cvtOp, refusal->forOp);
    }
    auto restore = [&]() {
      // In reverse, so a conversion whose old successor was another member of
      // the group finds that member back in place first.
      for (auto &[cvtOp, next] : llvm::reverse(undo))
        cvtOp->moveBefore(next);
    };

    if (peakGate.endTrial(members) != PeakVerdict::Accept) {
      restore();
      continue;
    }

    LDBG("Hoisting jointly a group of " << group.size()
                                        << " conversion(s) sharing a source");
    for (Refusal *refusal : group) {
      refusal->overturned = true;
      ++NumHoisted;
    }
  }
}

/// Applies every refusal no phase overturned: stamps `tt.no_licm`, so the later
/// generic LICM pass does not hoist the conversion anyway, and counts it under
/// the reason it was first refused for.
static void finalizeRefusals(FunctionHoistState &state) {
  for (Refusal &refusal : state.refusals) {
    if (refusal.overturned)
      continue;
    switch (refusal.reason) {
    case RefusalReason::FunctionPeakExact:
      ++NumRejectedFunctionPeakExact;
      break;
    case RefusalReason::FunctionPeakFallback:
      ++NumRejectedFunctionPeakFallback;
      break;
    }
    refusal.cvtOp->setAttr("tt.no_licm",
                           UnitAttr::get(refusal.cvtOp.getContext()));
  }
  state = FunctionHoistState();
}

class TritonIntelGPUHoistLayoutConversionsPass
    : public ttg::intel::impl::TritonIntelGPUHoistLayoutConversionsBase<
          TritonIntelGPUHoistLayoutConversionsPass> {

  using ttg::intel::impl::TritonIntelGPUHoistLayoutConversionsBase<
      TritonIntelGPUHoistLayoutConversionsPass>::
      TritonIntelGPUHoistLayoutConversionsBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    // A hoist that raises any point must fit this budget at every point its
    // result newly spans.
    unsigned grfBudget =
        ttg::intel::RegisterPressureAnalysis::getPerLaneGRFBudgetInBytes(
            grfMode, mod);
    ttg::intel::RegisterPressureAnalysis analysis(mod);

    // Group the candidates by the loop they would leave, so each loop's budget
    // is spent on its candidates as a set rather than in whatever order the
    // walk reaches them. Insertion order (program order) is preserved to keep
    // the tie-break in `hoistCvtDotOpsOutOfLoop` deterministic. Inner loops are
    // visited before their enclosing loop's later candidates, but the two never
    // share a body block, so their budgets are independent.
    llvm::MapVector<scf::ForOp, SmallVector<ttg::ConvertLayoutOp>> candidates;
    mod.walk([&](ttg::ConvertLayoutOp cvtOp) {
      if (scf::ForOp forOp = getHoistCandidateLoop(cvtOp))
        candidates[forOp].push_back(cvtOp);
    });

    // The whole-function peak gate owns one analysis per function, rebuilt as
    // hoists invalidate it. `mod.walk` groups a function's candidates together
    // and reversing preserves that grouping, so a single slot suffices.
    // Reaching one function twice would only rebuild its gate, not borrow
    // another function's peak: the slot is re-emplaced whenever the function
    // changes.
    std::optional<FunctionPeakGate> peakGate;
    FunctionOpInterface gatedFunc;
    // Scoped to `gatedFunc`, like `peakGate`.
    FunctionHoistState state;
    auto settleFunction = [&]() {
      if (!peakGate)
        return;
      reconsiderSharedSources(state, *peakGate);
      finalizeRefusals(state);
      peakGate->flushInvariantCheck();
    };

    // Decide the loops last to first. A hoist only moves a conversion *earlier*
    // in its block, so once every loop after `forOp` has been decided, no later
    // hoist can add or remove a use of a source below `forOp` and
    // `hoistRetiresSource`'s after-loop question has a final answer. Deciding
    // first-to-last instead denied the credit to the *earlier* of two loops
    // sharing a source, purely because the later loop's conversion had not
    // moved out from under it yet -- the same order-dependence
    // `hoistCvtDotOpsOutOfLoop` removes within one loop.
    for (auto &[forOp, loopCandidates] : llvm::reverse(candidates)) {
      auto func = forOp->getParentOfType<FunctionOpInterface>();
      // A null parent would compare equal to the default-constructed
      // `gatedFunc` and leave `peakGate` disengaged, so refuse rather than
      // dereference it.
      assert(func && "candidate loop outside a function");
      if (!func)
        continue;
      if (func != gatedFunc) {
        settleFunction();
        gatedFunc = func;
        peakGate.emplace(func, grfBudget, inLoopSink, corridorOpCap,
                         peakRebuildCap);
      }
      hoistCvtDotOpsOutOfLoop(forOp, loopCandidates, analysis, *peakGate,
                              state);
    }
    settleFunction();

    if (mlir::triton::intel_env::getBoolEnv("TRITON_INTEL_HLC_STATS")) {
      llvm::errs() << "[HoistLayoutConversions] considered=" << NumConsidered
                   << " hoisted=" << NumHoisted
                   << " rejected_function_peak_exact="
                   << NumRejectedFunctionPeakExact
                   << " rejected_function_peak_fallback="
                   << NumRejectedFunctionPeakFallback
                   << " skipped_other=" << NumSkippedOther << "\n";
    }
  }
};

} // namespace
