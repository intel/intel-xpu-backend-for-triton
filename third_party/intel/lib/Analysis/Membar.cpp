#include "intel/include/Analysis/Membar.h"
#include "intel/include/Analysis/Utility.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Dependencies.h"
#include "triton/Analysis/Membar/Solver.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/Debug.h"

#include <array>
#include <utility>

#define DEBUG_TYPE "membar-placement"

namespace mlir::intel {
namespace {
namespace mb = triton::membar;
namespace ttg = triton::gpu;
using MembarCFG = mb::MembarCFG<mb::OpModel>;
// Intel GPUs have no tensor memory, and a warp sync is a full workgroup
// barrier on Intel (TargetInfo::warpSync), so we only insert workgroup
// barriers. They also cover what a warp barrier would.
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

/// Mark the points between a shared memory read and the last use of the value
/// it read, in the same block. IGC won't move a shared memory load across a
/// barrier, so a barrier there keeps the whole loaded value in registers until
/// it is used, which can make the kernel spill heavily.
llvm::BitVector findSharedLoadRanges(const MembarCFG &cfg) {
  llvm::BitVector inRange(cfg.nodes.size());
  for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
    // Look only at ops that return the data they read, like local_load or a
    // layout conversion through scratch. Skip allocations, which only return
    // memory descriptors or tokens.
    if (node.effects.shared.accesses.empty() ||
        llvm::all_of(node.op->getResultTypes(),
                     llvm::IsaPred<ttg::MemDescType, ttg::AsyncTokenType>))
      continue;
    Block *block = node.op->getBlock();
    Operation *lastUse = nullptr;
    for (Operation *user : node.op->getUsers())
      if (Operation *use = block->findAncestorOpInBlock(*user))
        if (!lastUse || lastUse->isBeforeInBlock(use))
          lastUse = use;
    if (!lastUse || !node.op->isBeforeInBlock(lastUse))
      continue;
    // The points of a block are numbered in order, so just walk forward.
    for (unsigned next = id + 1; next < cfg.nodes.size(); ++next) {
      Operation *op = cfg.nodes[next].op;
      if (op->getBlock() != block || lastUse->isBeforeInBlock(op))
        break;
      inRange.set(next);
    }
  }
  return inRange;
}

/// The solver may pick a cut with barriers inside shared load ranges, even
/// when an equally cheap cut avoids them. In that case solve again with the
/// points in these ranges forbidden, and keep the new cut only if it costs no
/// more and has fewer barriers in ranges.
void avoidSharedLoadRanges(MembarCFG &cfg, ArrayRef<mb::Demand> demands,
                           mb::CutSolution &cut) {
  llvm::BitVector inRange = findSharedLoadRanges(cfg);
  auto countInRange = [&](const llvm::BitVector &sites) {
    return llvm::count_if(sites.set_bits(), [&](unsigned site) {
      return inRange.test(site / actions.size());
    });
  };
  auto count = countInRange(cut.sites);
  if (!count)
    return;
  // A demand within one block can only be covered between its source and its
  // sink. If all those points are in ranges, keep them allowed. Otherwise the
  // second solve fails and the other demands don't get fixed either.
  llvm::BitVector forbidden = inRange;
  for (const mb::Demand &d : demands) {
    if (d.path != mb::Path::Any || d.sink <= d.source ||
        cfg.nodes[d.source].op->getBlock() != cfg.nodes[d.sink].op->getBlock())
      continue;
    auto between = llvm::seq(d.source + 1, d.sink + 1);
    if (llvm::all_of(between, [&](unsigned id) { return inRange.test(id); }))
      for (unsigned id : between)
        forbidden.reset(id);
  }
  // An insertion cost of zero tells the solver not to use a point.
  SmallVector<std::pair<unsigned, unsigned>> costs;
  for (unsigned id : forbidden.set_bits())
    costs.emplace_back(id, std::exchange(cfg.nodes[id].insertionCost, 0));
  auto other = mb::solveMembarCut(cfg, demands, actions);
  for (auto [id, cost] : costs)
    cfg.nodes[id].insertionCost = cost;
  // The new cut uses no forbidden point, so its cost is also right with the
  // original costs and the two cuts can be compared directly.
  if (other && other->cost <= cut.cost && countInRange(other->sites) < count)
    cut = std::move(*other);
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
    auto cfg =
        graphs.build(function.getFunctionBody(), /*expandWarpRoles=*/false);
    // Below we use the node index as the CFG point. That only holds while every
    // operation has exactly one node.
    assert(llvm::all_of(llvm::enumerate(cfg.nodes),
                        [](auto node) {
                          return node.value().insertionPointId == node.index();
                        }) &&
           "expected one CFG point per operation");
    // Upstream leaves the issuer of implicit scratch empty, and then
    // membarFilter is never called. Use the op itself, so back-to-back
    // sub-group transposes don't get a barrier between them.
    for (auto &node : cfg.nodes)
      for (auto &access : node.effects.shared.accesses)
        if (!access.issuer)
          access.issuer = node.op;
    auto demands = mb::discoverDemands(
        cfg, *moduleAllocation.getFuncData(function), membarFilter);
    // Optional demands only come from per-warp mbarrier arrivals, which Intel
    // doesn't have.
    assert(demands.optional.empty() && "unexpected optional demands");
    auto cut = mb::solveMembarCut(cfg, demands.required, actions);
    if (!cut)
      return function.emitError("synchronization demand has no legal cut");
    LLVM_DEBUG(llvm::dbgs() << function.getName() << ": " << cut->sites.count()
                            << " sites, cost " << cut->cost << "\n");
    avoidSharedLoadRanges(cfg, demands.required, *cut);
    for (unsigned site : cut->sites.set_bits()) {
      Operation *op = cfg.nodes[site / actions.size()].op;
      OpBuilder builder(op);
      ttg::BarrierOp::create(builder, op->getLoc(), ttg::AddrSpace::Local);
    }
  }
  return success();
}
} // namespace mlir::intel
