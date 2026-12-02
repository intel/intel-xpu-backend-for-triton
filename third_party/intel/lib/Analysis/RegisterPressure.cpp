#include "intel/include/Analysis/RegisterPressure.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::triton;

namespace mlir::triton::gpu::intel {

RegisterPressureAnalysis::RegisterPressureAnalysis(Operation *op,
                                                   RegisterPressureOptions opts)
    : liveness(op), options(opts) {}

unsigned RegisterPressureAnalysis::getPerThreadSizeInBytes(Type type) {
  // Handle RankedTensorType with distributed encoding
  if (auto tensorType = dyn_cast<RankedTensorType>(type)) {
    Type elType = tensorType.getElementType();
    // Packed fp4 (two e2m1 per byte) counts like the i8 it is stored as.
    if (!elType.isIntOrFloat() && !isa<triton::PackedFloat4E2M1Type>(elType))
      return 0;
    unsigned elemsPerThread = gpu::getTotalElemsPerThread(tensorType);
    // Round up to whole bytes so sub-byte types (fp8/fp4/i1) are not counted
    // as zero pressure, which would systematically under-count FP8 kernels.
    unsigned bytesPerElem = (getIntOrFloatOrPtrBitWidth(elType) + 7) / 8;
    return elemsPerThread * bytesPerElem;
  }

  // Handle scalar int/float types
  if (type.isIntOrFloat())
    return (type.getIntOrFloatBitWidth() + 7) / 8;

  // All other types contribute zero pressure
  return 0;
}

/// GRF register width in bytes assumed when the module carries no valid
/// `ttig.grf_register_size` attribute (e.g. a hand-written test module that
/// never went through TritonAnnotateModule). 32 B preserves the behaviour from
/// before the attribute existed; every compile through the Python pipeline
/// stamps the target's real size (the Intel backend's
/// `properties['grf_register_size']`).
static constexpr unsigned DefaultGRFRegisterSizeBytes = 32;

static unsigned getGRFRegisterSizeBytes(ModuleOp mod) {
  if (auto sizeAttr = mod->getAttrOfType<IntegerAttr>(
          TritonIntelGPUDialect::getGRFRegisterSizeAttrName())) {
    uint64_t size = sizeAttr.getValue().getLimitedValue();
    if (size == 32 || size == 64)
      return size;
  }
  return DefaultGRFRegisterSizeBytes;
}

static constexpr unsigned SmallestGRFModeRegisters = 128;

/// Maps an explicit GRF mode string ("128"/"160"/"192"/"256"/"512") to its
/// exact per-hardware-thread budget in bytes (one hardware thread executes a
/// whole subgroup/warp of lanes sharing one register file), for registers of
/// `registerSizeBytes` each. Returns 0 for anything else ("default", "auto",
/// empty, or an unrecognized value): 0 bytes is never a valid budget, so it
/// is an unambiguous "not an explicit mode" signal callers can test
/// directly, without needing std::optional.
static unsigned explicitGRFModeToBytes(StringRef grfMode,
                                       unsigned registerSizeBytes) {
  unsigned mode = 0;
  if (grfMode.getAsInteger(10, mode) ||
      (mode != 128 && mode != 160 && mode != 192 && mode != 256 && mode != 512))
    return 0;
  return mode * registerSizeBytes;
}

unsigned
RegisterPressureAnalysis::getGRFBytesPerHardwareThread(StringRef grfMode,
                                                       ModuleOp mod) {
  unsigned registerSizeBytes = getGRFRegisterSizeBytes(mod);
  if (unsigned explicitBytes =
          explicitGRFModeToBytes(grfMode, registerSizeBytes))
    return explicitBytes;
  assert((grfMode == "default" || grfMode == "auto") &&
         "grfMode must be an explicit mode (\"128\"/\"256\"/\"512\"), "
         "\"default\", or \"auto\"");
  // On BMG, PVC and DG2 "default" starts at the smallest mode and moves up
  // only if that build spills; "auto" uses the same budget.
  return SmallestGRFModeRegisters * registerSizeBytes;
}

unsigned RegisterPressureAnalysis::getPerLaneGRFBudgetInBytes(StringRef grfMode,
                                                              ModuleOp mod) {
  unsigned grfBudget = getGRFBytesPerHardwareThread(grfMode, mod);
  int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
  return grfBudget / static_cast<unsigned>(threadsPerWarp);
}

bool RegisterPressureAnalysis::isRematerializable(Value value) const {
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return false; // Block arguments are not rematerializable

  // Check for constant-like operations that are cheap to regenerate.
  if (isa<arith::ConstantOp>(defOp))
    return true;

  // make_range is always cheap to regenerate (no inputs).
  if (isa<triton::MakeRangeOp>(defOp))
    return true;

  // A splat is only free to rematerialize if its scalar source is itself
  // rematerializable. A splat of a loop-variant scalar is NOT free: it would
  // require the scalar to be live (or recomputed) at the point of use.
  if (auto splatOp = dyn_cast<triton::SplatOp>(defOp))
    return isRematerializable(splatOp.getSrc());

  // Check for constant splat patterns using MLIR pattern matchers.
  Attribute constVal;
  if (matchPattern(defOp, m_Constant(&constVal)))
    return true;

  return false;
}

/// Returns \p perLaneBytes, divided by the lane count (rounded up) when every
/// lane of a warp holds the same elements of \p type, i.e. every "lane" basis
/// of its linear layout is zero. IGC holds such a value once per warp and
/// reads it with a scalar region (`r53.9<0;1,0>`), e.g. a row vector sliced
/// from a DPAS result, so charging each lane the full copy overcounts.
static unsigned shareAcrossUniformLanes(Type type, unsigned perLaneBytes) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || perLaneBytes == 0 ||
      !isa_and_nonnull<gpu::DistributedEncodingTrait>(tensorType.getEncoding()))
    return perLaneBytes;
  LinearLayout layout = gpu::toLinearLayout(tensorType);
  StringAttr kLane = StringAttr::get(type.getContext(), "lane");
  if (!layout.hasInDim(kLane) ||
      !layout.sublayoutIsZero({kLane},
                              llvm::to_vector(layout.getOutDimNames())))
    return perLaneBytes;
  return llvm::divideCeil(perLaneBytes,
                          static_cast<unsigned>(layout.getInDimSize(kLane)));
}

unsigned RegisterPressureAnalysis::pressureContribution(Value value) const {
  // A value nothing reads never needs to occupy a register. This also keeps the
  // reported figures independent of which operation happens to come first in a
  // block; see the header for why that matters. Live-in based figures are
  // unaffected: a value is live-in to a block precisely because something below
  // reads it.
  //
  // It does lower `peakPressure(loop)` for a body that defines an unread value,
  // which `ReduceVariableLiveness` gates its sink on -- only ever downward, so
  // that gate can keep an operand it would have sunk, never the reverse.
  if (value.use_empty())
    return 0;
  if (options.excludeRematerializable && isRematerializable(value))
    return 0;
  auto [it, inserted] = typeSizeCache.try_emplace(value.getType(), 0);
  if (inserted) {
    it->second = getPerThreadSizeInBytes(value.getType());
    if (options.modelAllocation)
      it->second = shareAcrossUniformLanes(value.getType(), it->second);
  }
  return it->second;
}

bool RegisterPressureAnalysis::isRegisterView(Operation *op) {
  return isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(op);
}

/// The value whose registers \p value occupies: up its chain of views and of
/// `sameRegisters` entries to the first value that is neither.
static Value getRegisterRoot(Value value,
                             const DenseMap<Value, Value> &sameRegisters) {
  while (true) {
    if (Value shared = sameRegisters.lookup(value)) {
      value = shared;
      continue;
    }
    Operation *defOp = value.getDefiningOp();
    if (!defOp || !RegisterPressureAnalysis::isRegisterView(defOp))
      return value;
    value = defOp->getOperand(0);
  }
}

bool RegisterPressureAnalysis::isChargedInFull(
    Value value, const RegisterPressureOptions &opts) {
  if (!opts.modelAllocation)
    return true;
  if (getRegisterRoot(value, opts.sameRegisters) != value)
    return false;
  unsigned bytes = getPerThreadSizeInBytes(value.getType());
  return shareAcrossUniformLanes(value.getType(), bytes) == bytes;
}

/// True if \p value is a load `sunkLoads` maps to a use \p point runs before:
/// once sunk, the load is not issued yet there.
static bool isSunkPast(Value value, Operation *point,
                       const DenseMap<Value, Operation *> &sunkLoads) {
  Operation *target = sunkLoads.lookup(value);
  if (!target)
    return false;
  Operation *ancestor = target->getBlock()->findAncestorOpInBlock(*point);
  return ancestor && ancestor->isBeforeInBlock(target);
}

unsigned
RegisterPressureAnalysis::chargeValues(const Liveness::ValueSetT &values,
                                       Operation *point) const {
  unsigned pressure = 0;
  if (!options.modelAllocation) {
    for (Value value : values)
      pressure += pressureContribution(value);
    return pressure;
  }
  // A root is charged even where it is itself dead: its view still reads it.
  DenseSet<Value> chargedRoots;
  for (Value value : values) {
    if (value.use_empty() ||
        (options.excludeRematerializable && isRematerializable(value)))
      continue;
    if (isSunkPast(value, point, options.sunkLoads))
      continue;
    Value root = getRegisterRoot(value, options.sameRegisters);
    if (chargedRoots.insert(root).second)
      pressure += pressureContribution(root);
  }
  return pressure;
}

void RegisterPressureAnalysis::claimCache(QueryCache &cache) const {
  assert((!cache.owner || cache.owner == this) &&
         "QueryCache shared between two RegisterPressureAnalysis instances");
  cache.owner = this;
}

const Liveness::ValueSetT &
RegisterPressureAnalysis::getRawLiveValuesAt(Operation *point,
                                             LiveValuesCache &cache) const {
  // Memoize the unfiltered set: whether the point's own results count depends
  // on the query, so one key must not stand for two answers.
  auto [it, inserted] = cache.try_emplace(point);
  if (inserted) {
    // mlir::Liveness directly: the Intel wrapper asserts a direct child of the
    // root.
    if (const LivenessBlockInfo *blockInfo =
            liveness.getLiveness(point->getBlock()))
      it->second = blockInfo->currentlyLiveValues(point);
  }
  return it->second;
}

/// True if \p use is a loop init operand, which the body's own liveness counts.
static bool isLoopInitUse(OpOperand &use) {
  auto loopLike = dyn_cast<LoopLikeOpInterface>(use.getOwner());
  if (!loopLike)
    return false;
  for (OpOperand &init : loopLike.getInitsMutable())
    if (&init == &use)
      return true;
  return false;
}

/// Returns true if \p value has a use by or inside \p ancestor and every such
/// use is one of \p ancestor's own loop init operands. A use nested inside
/// \p ancestor never qualifies, even as an inner loop's init: the inner loop
/// re-reads it on every iteration of \p ancestor.
static bool isFullyForwardedThrough(Value value, Operation *ancestor) {
  bool hasRelevantUse = false;
  for (OpOperand &use : value.getUses()) {
    bool isAncestorsOwnOperand = use.getOwner() == ancestor;
    bool isInsideRegions = ancestor->isProperAncestor(use.getOwner());
    if (!isAncestorsOwnOperand && !isInsideRegions)
      continue;
    hasRelevantUse = true;
    if (!isAncestorsOwnOperand || !isLoopInitUse(use))
      return false;
  }
  return hasRelevantUse;
}

const Liveness::ValueSetT &RegisterPressureAnalysis::getLiveThroughAncestorSet(
    Operation *ancestor, LiveValuesCache &liveCache,
    AncestorLiveThroughCache &ancestorCache, Operation *rootOp) const {
  if (auto it = ancestorCache.find(ancestor); it != ancestorCache.end())
    return it->second;

  // Build locally: the recursive call below may rehash `ancestorCache`.
  Liveness::ValueSetT set;

  // A copy: the `getRawLiveValuesAt(ancestor, ...)` miss below may rehash
  // `liveCache`.
  Liveness::ValueSetT liveAfterAncestor;
  if (Operation *next = ancestor->getNextNode())
    liveAfterAncestor = getRawLiveValuesAt(next, liveCache);

  bool ancestorIsLoop = isa<LoopLikeOpInterface>(ancestor);

  for (Value liveVal : getRawLiveValuesAt(ancestor, liveCache)) {
    // `ancestor`'s results are not live while its region runs. The values
    // yielded into them are counted by the nested block.
    if (liveVal.getDefiningOp() == ancestor)
      continue;

    if (ancestorIsLoop) {
      // A back edge keeps any value read in the body live for the whole loop,
      // which per-block liveness misses. Skip only a value that is just this
      // loop's init operand and dead after it.
      if (isFullyForwardedThrough(liveVal, ancestor) &&
          !liveAfterAncestor.contains(liveVal))
        continue;
    } else {
      // No back edge: a value read only inside dies where block liveness
      // says. Charge it here only if it is also live after the region.
      if (!liveAfterAncestor.contains(liveVal))
        continue;
    }

    set.insert(liveVal);
  }

  if (Operation *parent = ancestor->getParentOp();
      parent && parent != rootOp && parent->getBlock()) {
    const Liveness::ValueSetT &parentSet =
        getLiveThroughAncestorSet(parent, liveCache, ancestorCache, rootOp);
    set.insert(parentSet.begin(), parentSet.end());
  }

  return ancestorCache.try_emplace(ancestor, std::move(set)).first->second;
}

Liveness::ValueSetT RegisterPressureAnalysis::computeLiveValues(
    Operation *op, LiveValuesCache &liveCache,
    AncestorLiveThroughCache &ancestorCache) const {
  Liveness::ValueSetT liveValues;
  for (Value liveVal : getRawLiveValuesAt(op, liveCache))
    liveValues.insert(liveVal);

  Operation *rootOp = liveness.getOperation();
  if (Operation *parent = op->getParentOp();
      parent && parent != rootOp && parent->getBlock()) {
    const Liveness::ValueSetT &liveThrough =
        getLiveThroughAncestorSet(parent, liveCache, ancestorCache, rootOp);
    liveValues.insert(liveThrough.begin(), liveThrough.end());
  }

  return liveValues;
}

/// True if \p value is a descriptor load whose only user is the tt.trans
/// \p point, in its block. A tt.trans moves no registers, so the two results
/// are one tile, as the column_major load that this pair replaced was.
static bool isFoldedIntoTrans(Value value, Operation *point) {
  auto transOp = dyn_cast<triton::TransOp>(point);
  return transOp && transOp.getSrc() == value && value.hasOneUse() &&
         value.getDefiningOp<triton::DescriptorLoadOp>() &&
         value.getParentBlock() == transOp->getBlock();
}

unsigned RegisterPressureAnalysis::chargeAt(Operation *op,
                                            const Liveness::ValueSetT &live,
                                            QueryCache &cache) const {
  if (!options.modelAllocation) {
    unsigned pressure = chargeValues(live, op);
    if (auto transOp = dyn_cast<triton::TransOp>(op);
        transOp && isFoldedIntoTrans(transOp.getSrc(), op) &&
        live.contains(transOp.getSrc()))
      pressure -= pressureContribution(transOp.getSrc());
    return pressure;
  }

  // Live just below `op`: at the next operation, or for the last one of a
  // block, through its parent (empty at the root's top level).
  Liveness::ValueSetT liveBelow;
  if (Operation *next = op->getNextNode()) {
    liveBelow = computeLiveValues(next, cache.liveCache, cache.ancestorCache);
  } else {
    Operation *rootOp = liveness.getOperation();
    if (Operation *parent = op->getParentOp();
        parent && parent != rootOp && parent->getBlock()) {
      const Liveness::ValueSetT &liveThrough = getLiveThroughAncestorSet(
          parent, cache.liveCache, cache.ancestorCache, rootOp);
      liveBelow.insert(liveThrough.begin(), liveThrough.end());
    }
  }

  // The values an operation reads and those it writes are never all held at
  // once: a result can take the registers of an operand dying there. So `op`
  // costs the larger of the set it reads from and the set it leaves.
  Liveness::ValueSetT liveInto, liveOutOf;
  for (Value liveVal : live) {
    if (liveVal.getDefiningOp() != op)
      liveInto.insert(liveVal);
    bool diesHere = llvm::is_contained(op->getOperands(), liveVal) &&
                    !liveBelow.contains(liveVal);
    if (!diesHere)
      liveOutOf.insert(liveVal);
  }
  return std::max(chargeValues(liveInto, op), chargeValues(liveOutOf, op));
}

unsigned RegisterPressureAnalysis::pressureAt(Operation *op) const {
  QueryCache cache;
  return pressureAt(op, cache);
}

unsigned RegisterPressureAnalysis::pressureAt(Operation *op,
                                              QueryCache &cache) const {
  claimCache(cache);
  // Charged over a set: a value live at several nesting levels counts once.
  return chargeAt(
      op, computeLiveValues(op, cache.liveCache, cache.ancestorCache), cache);
}

bool RegisterPressureAnalysis::isLiveAt(Operation *op, Value value,
                                        QueryCache &cache) const {
  claimCache(cache);
  if (getRawLiveValuesAt(op, cache.liveCache).contains(value))
    return true;
  Operation *rootOp = liveness.getOperation();
  Operation *parent = op->getParentOp();
  if (!parent || parent == rootOp || !parent->getBlock())
    return false;
  const Liveness::ValueSetT &liveThrough = getLiveThroughAncestorSet(
      parent, cache.liveCache, cache.ancestorCache, rootOp);
  return liveThrough.contains(value);
}

unsigned RegisterPressureAnalysis::pressureBefore(Operation *op) const {
  return pressureBeforeWith(op, Value());
}

unsigned RegisterPressureAnalysis::pressureBeforeWith(Operation *op,
                                                      Value added) const {
  QueryCache cache;

  Liveness::ValueSetT liveAbove;
  for (Value liveVal :
       computeLiveValues(op, cache.liveCache, cache.ancestorCache)) {
    // `pressureAt` counts a value at its defining op, which above `op` has not
    // run yet. Everything else live at `op` is also live immediately above it.
    if (liveVal.getDefiningOp() == op)
      continue;
    liveAbove.insert(liveVal);
  }
  if (added)
    liveAbove.insert(added);

  return chargeValues(liveAbove, op);
}

unsigned RegisterPressureAnalysis::pressureAtWith(Operation *op, Value added,
                                                  Value removed,
                                                  QueryCache &cache) const {
  claimCache(cache);
  Liveness::ValueSetT liveValues =
      computeLiveValues(op, cache.liveCache, cache.ancestorCache);
  if (removed)
    liveValues.erase(removed);
  if (added)
    liveValues.insert(added);
  return chargeAt(op, liveValues, cache);
}

unsigned RegisterPressureAnalysis::peakPressureWith(Block *block, Value added,
                                                    Value removed,
                                                    QueryCache &cache) const {
  unsigned peak = 0;
  block->walk([&](Operation *op) {
    peak = std::max(peak, pressureAtWith(op, added, removed, cache));
  });
  return peak;
}

unsigned RegisterPressureAnalysis::peakPressure(Block *block) const {
  QueryCache cache;
  return peakPressure(block, cache);
}

unsigned RegisterPressureAnalysis::peakPressure(Block *block,
                                                QueryCache &cache) const {
  claimCache(cache);
  if (auto it = cache.blockPeakCache.find(block);
      it != cache.blockPeakCache.end())
    return it->second;

  unsigned peak = 0;

  block->walk(
      [&](Operation *op) { peak = std::max(peak, pressureAt(op, cache)); });

  cache.blockPeakCache.try_emplace(block, peak);
  return peak;
}

unsigned
RegisterPressureAnalysis::peakPressure(LoopLikeOpInterface loop) const {
  unsigned peak = 0;
  QueryCache cache;

  // A loop may expose multiple body regions, each with multiple blocks; check
  // all blocks across all loop regions.
  for (Region *region : loop.getLoopRegions()) {
    if (!region)
      continue;
    for (Block &block : *region)
      peak = std::max(peak, peakPressure(&block, cache));
  }

  return peak;
}

unsigned
RegisterPressureAnalysis::peakPressure(FunctionOpInterface func) const {
  QueryCache cache;
  return peakPressure(func, cache);
}

unsigned RegisterPressureAnalysis::peakPressure(FunctionOpInterface func,
                                                QueryCache &cache) const {
  // A block's peak covers its nested blocks, so top-level blocks suffice.
  unsigned peak = 0;
  for (Region &region : func->getRegions())
    for (Block &block : region)
      peak = std::max(peak, peakPressure(&block, cache));
  return peak;
}

unsigned RegisterPressureAnalysis::liveInPressure(Block *block) const {
  const LivenessBlockInfo *blockInfo = liveness.getLiveness(block);
  if (!blockInfo)
    return 0;
  unsigned pressure = 0;
  for (Value liveVal : blockInfo->in())
    pressure += pressureContribution(liveVal);
  return pressure;
}

bool RegisterPressureAnalysis::isLiveIn(Block *block, Value value) const {
  const LivenessBlockInfo *blockInfo = liveness.getLiveness(block);
  return blockInfo && blockInfo->isLiveIn(value);
}

void RegisterPressureAnalysis::print(raw_ostream &os) const {
  Operation *rootOp = liveness.getOperation();
  if (!rootOp)
    return;

  os << "Register Pressure Analysis (per-thread bytes):\n";

  QueryCache cache;

  // Buffer the lines so the overall peak prints first without a second walk.
  unsigned overallPeak = 0;
  SmallVector<std::string> blockLines;
  rootOp->walk([&](Block *block) {
    unsigned peak = peakPressure(block, cache);
    overallPeak = std::max(overallPeak, peak);
    std::string line;
    llvm::raw_string_ostream lineOs(line);
    lineOs << "  Block ";
    block->printAsOperand(lineOs);
    // Qualify each block by its parent op name so blocks in different regions
    // (all named ^bb0) are distinguishable in the output.
    lineOs << " in " << block->getParentOp()->getName() << ": peak = " << peak
           << " bytes, live-in = " << liveInPressure(block) << " bytes\n";
    blockLines.push_back(std::move(line));
  });

  // The maximum over every block, not the maximum in any one of them, which
  // is what a per-kernel allocation must cover.
  os << "  Peak over all blocks in " << rootOp->getName() << ": " << overallPeak
     << " bytes\n";
  for (const std::string &line : blockLines)
    os << line;
}

} // namespace mlir::triton::gpu::intel
