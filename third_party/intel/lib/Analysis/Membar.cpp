#include "intel/include/Analysis/Membar.h"
#include "intel/include/Analysis/Utility.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Dependencies.h"
#include "triton/Analysis/Membar/Solver.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>

#define DEBUG_TYPE "membar-placement"

namespace mlir::intel {
namespace {
namespace mb = triton::membar;
namespace ttg = triton::gpu;
using MembarCFG = mb::MembarCFG<mb::OpModel>;
// Intel has no tensor memory and no warp barrier (TargetInfo::warpSync emits a
// workgroup barrier), so workgroup barriers are all we place.
constexpr std::array actions{mb::SyncKind::RegionBarrier};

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

/// IGC doesn't move a shared memory load across a barrier, so a barrier between
/// the load and the last use of what it read keeps that value alive across the
/// barrier. In direct ranges this can make the kernel spill a lot: float64
/// dot3d runs out of scratch space. Derived ranges are a workaround for the GRF
/// mode choice instead. In vLLM unified attention decode, a barrier there lets
/// the kernel fit in 128 GRF without spilling, so the driver keeps 128 GRF (see
/// kRebuildSpillBytesPerThread in driver.c). The placement without it spills at
/// 128 GRF and gets 256 GRF, which is faster. With 256 GRF both run about the
/// same, so derived ranges can go once such kernels get 256 GRF anyway.
struct SharedLoadRanges {
  /// From the load to the last use of the loaded value.
  llvm::BitVector direct;
  /// From there to the last use of a value computed from it.
  llvm::BitVector derived;
};

/// Find these ranges for every op that reads shared memory. Only uses in the
/// block of the load count.
SharedLoadRanges findSharedLoadRanges(const MembarCFG &cfg,
                                      ArrayRef<mb::Demand> demands) {
  // A barrier between adjacent dot operand loads can also protect the
  // first buffer from reuse in the next iteration. Penalizing this short
  // range can force a second barrier ahead of the first store (#9342).
  llvm::BitVector pairedLoads(cfg.nodes.size());
  for (const auto &d : demands) {
    auto load = dyn_cast<ttg::LocalLoadOp>(cfg.nodes[d.source].op);
    if (!load || !load->hasOneUse() ||
        load.getSrc().getDefiningOp() != cfg.nodes[d.sink].op)
      continue;
    // On B580, keeping A live across the barrier increased spills for
    // shared-linear DPAS and even for FMA with swizzled staging. Restrict
    // this heuristic to swizzled DPAS. The layout alone cannot bound spills.
    if (!isa<ttg::SwizzledSharedEncodingAttr>(
            load.getSrc().getType().getEncoding()))
      continue;
    auto b = dyn_cast<ttg::LocalLoadOp>(load->getNextNode());
    if (!b)
      continue;
    auto dot = dyn_cast<triton::DotOp>(b->getNextNode());
    if (dot && isa<ttg::intel::DpasEncodingAttr>(dot.getType().getEncoding()) &&
        dot.getA() == load.getResult() && dot.getB() == b.getResult())
      pairedLoads.set(d.source);
  }
  SharedLoadRanges ranges{llvm::BitVector(cfg.nodes.size()),
                          llvm::BitVector(cfg.nodes.size())};
  // Memory descriptors and tokens don't hold data.
  auto holdsData = [](Value value) {
    return !isa<ttg::MemDescType, ttg::AsyncTokenType>(value.getType());
  };
  for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
    // We want ops that read shared memory and return the data, like local_load
    // or a layout conversion through scratch.
    if (node.effects.shared.accesses.empty() ||
        llvm::none_of(node.op->getResults(), holdsData))
      continue;
    // Follow the loaded value through its users.
    Block *block = node.op->getBlock();
    Operation *lastDirect = nullptr, *last = nullptr;
    SmallVector<Operation *> worklist{node.op};
    DenseSet<Operation *> seen{node.op};
    while (!worklist.empty()) {
      Operation *def = worklist.pop_back_val();
      for (Value result : llvm::make_filter_range(def->getResults(), holdsData))
        for (Operation *user : result.getUsers()) {
          Operation *use = block->findAncestorOpInBlock(*user);
          if (!use)
            continue;
          if (!last || last->isBeforeInBlock(use))
            last = use;
          if (def == node.op &&
              (!lastDirect || lastDirect->isBeforeInBlock(use)))
            lastDirect = use;
          if (seen.insert(use).second)
            worklist.push_back(use);
        }
    }
    if (!last)
      continue;
    // The nodes of a block follow each other in order.
    for (unsigned next = id + 1; next < cfg.nodes.size(); ++next) {
      Operation *op = cfg.nodes[next].op;
      if (op->getBlock() != block || last->isBeforeInBlock(op))
        break;
      if (pairedLoads.test(id) && op == node.op->getNextNode())
        continue;
      if (lastDirect->isBeforeInBlock(op))
        ranges.derived.set(next);
      else
        ranges.direct.set(next);
    }
  }
  ranges.derived.reset(ranges.direct);
  return ranges;
}

/// The solver doesn't know about these ranges and may put barriers in them. If
/// it did, solve again with a small extra cost on the points in ranges, more in
/// direct ranges than in derived ones. Take the new cut if it costs no more and
/// has fewer such barriers.
void avoidSharedLoadRanges(const MembarCFG &cfg, ArrayRef<mb::Demand> demands,
                           mb::CutSolution &cut) {
  if (cut.sites.none())
    return;
  SharedLoadRanges ranges = findSharedLoadRanges(cfg, demands);
  auto countInRanges = [&](const llvm::BitVector &sites) {
    std::pair<unsigned, unsigned> count;
    for (unsigned site : sites.set_bits()) {
      count.first += ranges.direct.test(site / actions.size());
      count.second += ranges.derived.test(site / actions.size());
    }
    return count;
  };
  auto count = countInRanges(cut.sites);
  if (count == std::pair(0u, 0u))
    return;
  // Scale the real costs up, so that the extra costs only decide between cuts
  // that cost the same, and one barrier in a direct range weighs more than all
  // the barriers in derived ranges. A cut that costs no more than this one has
  // at most `n` barriers.
  unsigned minCost = std::numeric_limits<unsigned>::max(), maxCost = 0;
  for (const auto &node : cfg.nodes)
    if (node.insertionCost) {
      minCost = std::min(minCost, node.insertionCost);
      maxCost = std::max(maxCost, node.insertionCost);
    }
  uint64_t n = cut.cost / minCost;
  uint64_t directCost = n + 1;
  uint64_t scale = llvm::SaturatingMultiply(directCost, directCost);
  // Insertion costs are unsigned. Keep the cut if the scaled ones don't fit.
  if (llvm::SaturatingMultiply(uint64_t{maxCost} + 1, scale) >
      std::numeric_limits<unsigned>::max()) {
    LLVM_DEBUG(llvm::dbgs() << "scaled insertion costs overflow\n");
    return;
  }
  MembarCFG scaled = cfg;
  for (auto [id, node] : llvm::enumerate(scaled.nodes)) {
    // Zero means no barrier may go here. Keep it.
    if (!node.insertionCost)
      continue;
    node.insertionCost *= scale;
    if (ranges.direct.test(id))
      node.insertionCost += directCost;
    else if (ranges.derived.test(id))
      node.insertionCost += 1;
  }
  auto other = mb::solveMembarCut(scaled, demands, actions);
  // Dividing by `scale` drops the extra costs again.
  if (other && other->cost / scale <= cut.cost &&
      countInRanges(other->sites) < count) {
    cut.sites = std::move(other->sites);
    cut.cost = other->cost / scale;
  }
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

LogicalResult placeBarriers(ModuleAllocation &moduleAllocation,
                            triton::BufferRegionAnalysis &regions) {
  mb::MembarModel model(moduleAllocation, regions,
                        mb::SMemModel::Mode::AllEffects);
  mb::MembarCFGBuilder graphs(model, moduleAllocation.getModuleOp());
  for (auto function : moduleAllocation.getRoots()) {
    Allocation &allocation = *moduleAllocation.getFuncData(function);
    auto cfg =
        graphs.build(function.getFunctionBody(), /*expandWarpRoles=*/false);
    // We use the node index as the CFG point below. That is right as long as
    // every operation has one node.
    assert(llvm::all_of(llvm::enumerate(cfg.nodes),
                        [](auto node) {
                          return node.value().insertionPointId == node.index();
                        }) &&
           "expected one CFG point per operation");
    // Upstream gives implicit scratch no issuer, so membarFilter never sees it.
    // Use the op, so back-to-back sub-group transposes get no barrier between
    // them.
    for (auto &node : cfg.nodes)
      for (auto &access : node.effects.shared.accesses)
        if (!access.issuer)
          access.issuer = node.op;
    auto [required, optional] =
        mb::discoverDemands(cfg, allocation, membarFilter);
    // Only per-warp mbarrier arrivals make optional demands. Intel has none.
    assert(optional.empty() && "unexpected optional demands");
    auto cut = mb::solveMembarCut(cfg, required, actions);
    if (!cut)
      return function.emitError("synchronization demand has no legal cut");
    avoidSharedLoadRanges(cfg, required, *cut);
    LLVM_DEBUG({
      llvm::dbgs() << function.getName() << ": " << cfg.nodes.size()
                   << " CFG points, " << required.size() << " demands, "
                   << cut->sites.count() << " sites, cost " << cut->cost
                   << ", lower bound " << cut->lowerBound << "\n";
    });
    for (unsigned id : cut->sites.set_bits()) {
      Operation *before = cfg.nodes[id / actions.size()].op;
      OpBuilder builder(before);
      ttg::BarrierOp::create(builder, before->getLoc(), ttg::AddrSpace::Local,
                             ttg::BarrierScope::CTA);
    }
  }
  return success();
}
} // namespace mlir::intel
