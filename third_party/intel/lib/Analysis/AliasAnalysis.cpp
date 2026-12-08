#include "intel/include/Analysis/AliasAnalysis.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"

#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Utils/Utility.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "intel-alias"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace mlir::triton::intel {

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// True if `type` is a Triton pointer, a Triton tensor descriptor, or a
/// tensor of Triton pointers. Tensor descriptors are included so that the
/// dataflow framework propagates Unknown through descriptors that escape
/// unresolvable control flow (e.g., mismatched `scf.if` branches), keeping
/// the opaque-sentinel path in `getMemOpPointer` sound. Used by both the
/// dataflow seeding (see `AliasDataflow`) and the interface-tracked pointer
/// resolution in `getMemOpPointer`; keeping a single definition ensures
/// op-collection and dataflow seeding agree on what "pointer-like" means.
static bool isPointerLike(Type type) {
  if (isa<tt::PointerType, tt::TensorDescType>(type))
    return true;
  if (auto tensorTy = dyn_cast<RankedTensorType>(type))
    return isa<tt::PointerType>(tensorTy.getElementType());
  return false;
}

/// True iff `op` is one of the "modeled" memory-effect ops with a known
/// pointer-resolution rule: `tt.load/store/atomic_rmw/atomic_cas`, the
/// `tt.descriptor_*` ops and `ttig.descriptor_gather/scatter`.
/// Interface-tracked ops (any `MemoryEffectOpInterface` op with a Read/Write
/// effect, and `tt.call`) are additionally handled via `hasReadOrWriteEffect`
/// + `getMemOpPointer`'s default branch; see the ctor.
static bool isTrackedMemOp(Operation *op) {
  return isa<tt::LoadOp, tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp,
             tt::DescriptorLoadOp, tt::DescriptorStoreOp,
             tt::DescriptorGatherOp, tt::DescriptorScatterOp,
             tt::DescriptorReduceOp, ttgi::DescriptorGatherOp,
             ttgi::DescriptorScatterOp>(op);
}

/// True iff `op` implements `MemoryEffectOpInterface` and has at least one
/// `MemoryEffects::Read` or `MemoryEffects::Write` effect, or is a tt.call (a
/// noinline callee may touch any memory). Used to identify interface-tracked
/// peers alongside the modeled op types.
static bool hasReadOrWriteEffect(Operation *op) {
  if (isa<tt::CallOp>(op))
    return true;
  auto memEffects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffects)
    return false;
  return memEffects.hasEffect<MemoryEffects::Read>() ||
         memEffects.hasEffect<MemoryEffects::Write>();
}

/// True iff `op` declares a Read or Write on global memory (GlobalMemory or
/// the default resource) without naming the value it accesses: impure inline
/// asm, impure extern_elementwise, tt.print. Such an op may access any global
/// memory, whatever pointer `getMemOpPointer` binds it to. The value-less
/// Write of a volatile tt.load only orders it and writes nothing, so it does
/// not count; mayClobber still counts it.
static bool declaresUnboundGlobalAccess(Operation *op) {
  auto memEffects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffects)
    return false;
  SmallVector<MemoryEffects::EffectInstance> effects;
  memEffects.getEffects(effects);
  for (const MemoryEffects::EffectInstance &effect : effects) {
    if (!isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect()))
      continue;
    // Compare with the default resource itself: isa<DefaultResource> also
    // matches every resource that does not override getParent().
    SideEffects::Resource *resource = effect.getResource();
    if (!isa<tt::GlobalMemory>(resource) &&
        resource != SideEffects::DefaultResource::get())
      continue;
    if (effect.getValue())
      continue;
    if (isa<tt::LoadOp>(op) && isa<MemoryEffects::Write>(effect.getEffect()))
      continue;
    return true;
  }
  return false;
}

/// True if `op` or an op nested in it has no effect information or writes a
/// resource other than shared memory and the L2 cache. A copy of
/// `ttgi::mayWriteMemory(op, /*ignoreSharedMemory=*/true)`: that one lives in
/// TritonIntelGPUTransforms, which links this library.
static bool writesGlobalMemory(Operation *op) {
  std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
      getEffectsRecursively(op);
  if (!effects)
    return true;
  return llvm::any_of(*effects, [](const MemoryEffects::EffectInstance &e) {
    if (!isa<MemoryEffects::Write>(e.getEffect()))
      return false;
    return !isa<ttg::SharedMemory, ttgi::L2Cache>(e.getResource());
  });
}

/// Returns the pointer operand for a tracked memory-effect op.
/// For the "modeled" op types (tt.load/store/atomic_rmw/atomic_cas, the
/// tt.descriptor_* ops and ttig.descriptor_gather/scatter), returns
/// the pointer operand directly. For descriptor ops, traces the base pointer
/// through SCF iter_args, yields, `scf.if`, `arith.select`, and unrealized
/// casts via `findMakeTensorDescOp`. When that trace fails
/// (e.g., the descriptor comes from a call, a region with mismatched
/// branches, or any unmodeled producer), returns the descriptor Value
/// itself. A descriptor produced outside the
/// passthrough set (a call result, a mismatched scf.if, a
/// make_tensor_descriptor the trace cannot reach) is Unknown in the lattice
/// (AliasDataflow::visitOperation); a !tt.tensordesc kernel argument is its
/// own Known root (seeded in setToEntryState), distinct from every pointer
/// argument.
///
/// For any other op implementing `MemoryEffectOpInterface` with a Read or
/// Write effect, returns the first pointer-like operand (per
/// `isPointerLike`). Returns a null Value if the op has no pointer-like
/// operand, or if it is a tt.call; the caller (ctor) still tracks such ops
/// so they act as universal MayAlias peers.
///
/// Returns a null Value for ops that are neither modeled nor interface-
/// tracked.
static Value getMemOpPointer(Operation *op) {
  return TypeSwitch<Operation *, Value>(op)
      .Case<tt::LoadOp>([](auto op) { return op.getPtr(); })
      .Case<tt::StoreOp>([](auto op) { return op.getPtr(); })
      .Case<tt::AtomicRMWOp>([](auto op) { return op.getPtr(); })
      .Case<tt::AtomicCASOp>([](auto op) { return op.getPtr(); })
      .Case<tt::DescriptorLoadOp, tt::DescriptorStoreOp, tt::DescriptorGatherOp,
            tt::DescriptorScatterOp, tt::DescriptorReduceOp,
            ttgi::DescriptorGatherOp, ttgi::DescriptorScatterOp>(
          [](auto op) -> Value {
            Value desc = op.getDesc();
            if (std::optional<tt::MakeTensorDescOp> d =
                    tt::intel::findMakeTensorDescOp(desc))
              return d->getBase();
            // Couldn't resolve to a unique MakeTensorDescOp — keep the op
            // alive by returning the descriptor itself as an opaque sentinel.
            return desc;
          })
      .Default([](Operation *op) -> Value {
        // Interface-tracked path: any op with a Read or Write effect. Find
        // the single pointer-like operand; if none, return null (the op is
        // still tracked by the ctor as a universal peer).
        auto memEffects = dyn_cast<MemoryEffectOpInterface>(op);
        if (!memEffects)
          return Value();
        if (!memEffects.hasEffect<MemoryEffects::Read>() &&
            !memEffects.hasEffect<MemoryEffects::Write>())
          return Value();
        auto isPtr = [](Value v) { return isPointerLike(v.getType()); };
        assert(llvm::count_if(op->getOperands(), isPtr) <= 1 &&
               "interface-tracked memory-effect op must have at most one "
               "pointer-like operand");
        auto it = llvm::find_if(op->getOperands(), isPtr);
        return it == op->operand_end() ? Value() : *it;
      });
}

//===----------------------------------------------------------------------===//
// AliasInfo lattice element
//===----------------------------------------------------------------------===//

/// Lattice element tracking the set of "root" SSA values that a pointer may
/// resolve to. Three states:
///   - Bottom (⊥): default-constructed, uninitialized. No information yet.
///   - Known: a concrete, possibly multi-element set of root SSA values.
///   - Unknown (⊤): the pointer has an unresolved/opaque origin and must be
///     assumed to MayAlias any other pointer.
///
/// Lattice order: ⊥ ⊑ Known ⊑ ⊤. `join` is set union for two Known states;
/// joining with ⊤ yields ⊤; ⊥ is the identity under join.
class AliasInfo {
public:
  AliasInfo() = default;
  explicit AliasInfo(Value root) { roots.insert(root); }

  /// Returns the top lattice element (unknown/opaque pointer origin).
  static AliasInfo getUnknown() { return AliasInfo(/*unknown=*/true); }

  void insert(Value v) {
    assert(!unknown && "cannot insert into unknown AliasInfo");
    roots.insert(v);
  }

  const DenseSet<Value> &getRoots() const { return roots; }
  bool isUnknown() const { return unknown; }
  bool isUninitialized() const { return !unknown && roots.empty(); }

  bool operator==(const AliasInfo &other) const {
    return unknown == other.unknown && roots == other.roots;
  }

  /// May-alias join: ⊤ absorbs, ⊥ is identity, otherwise set union.
  static AliasInfo join(const AliasInfo &lhs, const AliasInfo &rhs) {
    if (lhs.unknown || rhs.unknown)
      return getUnknown();
    if (lhs == rhs)
      return lhs;
    AliasInfo ret;
    for (Value v : lhs.roots)
      ret.roots.insert(v);
    for (Value v : rhs.roots)
      ret.roots.insert(v);
    return ret;
  }

  void print(raw_ostream &os) const {
    if (unknown) {
      os << "unknown";
      return;
    }
    os << "roots = {";
    llvm::interleaveComma(roots, os, [&](Value v) { v.print(os); });
    os << "}";
  }

private:
  explicit AliasInfo(bool unknown) : unknown(unknown) {}

  bool unknown = false;
  DenseSet<Value> roots;
};

//===----------------------------------------------------------------------===//
// Alias-pointer dataflow analysis
//===----------------------------------------------------------------------===//

/// Sparse forward dataflow analysis that propagates `AliasInfo` through the
/// pointer-producing op set enumerated in the plan. SCF forwarding (iter_args,
/// yields, while-region plumbing) is handled by the framework via
/// `RegionBranchOpInterface`.
class AliasDataflow : public dataflow::SparseForwardDataFlowAnalysis<
                          dataflow::Lattice<AliasInfo>> {
public:
  using dataflow::SparseForwardDataFlowAnalysis<
      dataflow::Lattice<AliasInfo>>::SparseForwardDataFlowAnalysis;
  using dataflow::SparseForwardDataFlowAnalysis<
      dataflow::Lattice<AliasInfo>>::getLatticeElement;

  /// Seeds the lattice for an entry state. Pointer-typed entry-block function
  /// arguments seed with themselves (known root). Any other pointer-typed
  /// anchor with no defining op in this analysis is seeded as Unknown (⊤).
  /// Non-pointer anchors get Bottom (⊥); they are irrelevant to the alias
  /// question but kept monotone.
  void setToEntryState(dataflow::Lattice<AliasInfo> *lattice) override {
    Value anchor = lattice->getAnchor();
    if (isPointerLike(anchor.getType())) {
      if (isEntryBlockFuncArg(anchor)) {
        propagateIfChanged(lattice, lattice->join(AliasInfo(anchor)));
        return;
      }
      // Pointer-typed anchor with unresolved origin (e.g., a block argument
      // not handled by the framework, or a value outside this analysis's
      // purview). Must be treated as MayAlias anything.
      propagateIfChanged(lattice, lattice->join(AliasInfo::getUnknown()));
      return;
    }
    propagateIfChanged(lattice, lattice->join(AliasInfo()));
  }

  LogicalResult
  visitOperation(Operation *op,
                 ArrayRef<const dataflow::Lattice<AliasInfo> *> operands,
                 ArrayRef<dataflow::Lattice<AliasInfo> *> results) override {
    // Pointer-producing passthrough ops: forward operand 0's AliasInfo to
    // every result.
    if (isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp, tt::BitcastOp,
            tt::ExpandDimsOp, tt::ReshapeOp, tt::TransOp, ttg::ConvertLayoutOp>(
            op)) {
      if (operands.empty()) {
        setAllToEntryStates(results);
        return success();
      }
      const AliasInfo &in = operands[0]->getValue();
      for (auto *result : results)
        propagateIfChanged(result, result->join(in));
      return success();
    }

    // Any other op: pointer-typed results come from an opaque producer
    // (e.g., arith.select between two pointers) and must be treated as
    // Unknown (⊤) — MayAlias anything. Non-pointer results stay at Bottom.
    for (auto *result : results) {
      if (isPointerLike(result->getAnchor().getType()))
        propagateIfChanged(result, result->join(AliasInfo::getUnknown()));
      else
        propagateIfChanged(result, result->join(AliasInfo()));
    }
    return success();
  }

private:
  /// True if `v` is a block argument of the entry block of its parent
  /// FunctionOpInterface.
  static bool isEntryBlockFuncArg(Value v) {
    auto blockArg = dyn_cast<BlockArgument>(v);
    if (!blockArg)
      return false;
    Block *owner = blockArg.getOwner();
    if (!owner)
      return false;
    auto funcOp = dyn_cast_or_null<FunctionOpInterface>(owner->getParentOp());
    if (!funcOp)
      return false;
    Region &body = funcOp.getFunctionBody();
    return !body.empty() && owner == &body.front();
  }
};

//===----------------------------------------------------------------------===//
// AliasAnalysis
//===----------------------------------------------------------------------===//

AliasAnalysis::AliasAnalysis(tt::FuncOp func) {
  // Collect every memory-effect op in program order.
  func.walk([&](Operation *op) {
    bool modeled = isTrackedMemOp(op);
    bool interfaceTracked = !modeled && hasReadOrWriteEffect(op);
    if (!modeled && !interfaceTracked)
      return;
    Value ptr = getMemOpPointer(op);
    // For modeled ops, `getMemOpPointer` is guaranteed non-null: descriptor
    // ops fall back to the descriptor value as an opaque sentinel, and the
    // other four types (load/store/atomic_rmw/atomic_cas) directly return
    // a required operand. For interface-tracked ops, `ptr` may be null:
    // the op has no pointer-like operand.
    assert((!modeled || ptr) && "modeled op returned null pointer");
    memOps.push_back(op);
    memOpPtrs.push_back(ptr); // may be null for interface-tracked ops
    memOpUnboundAccess.push_back(declaresUnboundGlobalAccess(op));
  });

  // Run the dataflow solver.
  std::unique_ptr<DataFlowSolver> solver = createDataFlowSolver();
  AliasDataflow *analysis = solver->load<AliasDataflow>();
  if (failed(solver->initializeAndRun(func))) {
    LDBG("dataflow solver failed; pessimizing every query");
    pessimizeAll = true;
    return;
  }

  // Snapshot AliasInfo for every tracked memory-op pointer.
  auto snapshotRoots = [&](Value ptr) {
    // Interface-tracked ops with no pointer-like operand are tracked with a
    // null ptr and have no roots to record.
    if (!ptr)
      return;
    if (pointerRoots.contains(ptr))
      return;
    const auto *lattice = analysis->getLatticeElement(ptr);
    RootSnapshot snap;
    if (!lattice) {
      // No lattice element computed — conservatively Unknown.
      snap.unknown = true;
    } else {
      const AliasInfo &info = lattice->getValue();
      if (info.isUnknown() || info.isUninitialized()) {
        // Uninitialized (bottom) also treated as Unknown: the solver never
        // resolved this pointer, so its roots are not known.
        snap.unknown = true;
      } else {
        for (Value r : info.getRoots())
          snap.roots.insert(r);
      }
    }
    pointerRoots.try_emplace(ptr, std::move(snap));
  };
  for (Value ptr : memOpPtrs)
    snapshotRoots(ptr);
}

ArrayRef<Operation *>
AliasAnalysis::getAliasingMemOps(Operation *queryOp) const {
  auto [it, inserted] = resultCache.try_emplace(queryOp);
  if (!inserted)
    return it->second;

  SmallVector<Operation *> &peers = it->second;

  // A query op is "tracked" iff it was collected by the ctor into `memOps`:
  // the modeled ops, the interface-tracked ops and tt.call. An untracked op
  // (no effect interface, or created after construction) may still touch
  // memory, so it gets every tracked op unless it has no memory effect.
  bool queryTracked = llvm::is_contained(memOps, queryOp);
  if (!queryTracked) {
    if (isMemoryEffectFree(queryOp))
      return peers;
    peers.reserve(memOps.size());
    peers.append(memOps.begin(), memOps.end());
    LDBG("getAliasingMemOps(" << *queryOp << "): untracked, " << peers.size()
                              << " peer(s)");
    return peers;
  }

  // Any two tracked ops may alias (see the class comment).
  // `queryOp` is in `memOps` here, so `memOps.size() - 1` cannot wrap.
  peers.reserve(memOps.size() - 1);
  for (Operation *op : memOps)
    if (op != queryOp)
      peers.push_back(op);

  LDBG("getAliasingMemOps(" << *queryOp << "): " << peers.size() << " peer(s)");
  return peers;
}

SmallVector<Operation *>
AliasAnalysis::getCacheHintPeersAssumingDistinctArgs(Operation *queryOp) const {
  SmallVector<Operation *> peers;
  auto queryIt = llvm::find(memOps, queryOp);
  // An untracked op gets every tracked op unless it has no memory effect, as
  // in getAliasingMemOps.
  if (queryIt == memOps.end()) {
    if (!isMemoryEffectFree(queryOp))
      peers.append(memOps.begin(), memOps.end());
    return peers;
  }

  if (pessimizeAll) {
    for (Operation *op : memOps)
      if (op != queryOp)
        peers.push_back(op);
    return peers;
  }

  // An op with no pointer, or one whose global access is not bound to an
  // operand, is a peer of every op.
  size_t queryIdx = queryIt - memOps.begin();
  Value qPtr = memOpPtrs[queryIdx];
  bool qUniversal = !qPtr || memOpUnboundAccess[queryIdx];
  for (auto [mPtr, mOp, mUnbound] :
       llvm::zip(memOpPtrs, memOps, memOpUnboundAccess)) {
    if (mOp == queryOp)
      continue;
    if (qUniversal || !mPtr || mUnbound || mayShareRoots(qPtr, mPtr))
      peers.push_back(mOp);
  }

  LDBG("getCacheHintPeersAssumingDistinctArgs("
       << *queryOp << "): " << peers.size() << " peer(s)");
  return peers;
}

bool AliasAnalysis::mayShareRoots(Value a, Value b) const {
  auto itA = pointerRoots.find(a);
  auto itB = pointerRoots.find(b);
  // A pointer with no entry is treated as Unknown (it was never seeded).
  bool aUnknown = itA == pointerRoots.end() || itA->second.unknown;
  bool bUnknown = itB == pointerRoots.end() || itB->second.unknown;
  if (aUnknown || bUnknown)
    return true;
  const DenseSet<Value> &ra = itA->second.roots;
  const DenseSet<Value> &rb = itB->second.roots;
  for (const Value &v : ra)
    if (rb.count(v))
      return true;
  return false;
}

AliasAnalysis::PointerRootsResult
AliasAnalysis::getPointerRoots(Value ptr) const {
  PointerRootsResult result;
  auto it = pointerRoots.find(ptr);
  if (it == pointerRoots.end()) {
    result.kind = PointerRootKind::NotTracked;
    return result;
  }
  if (it->second.unknown) {
    result.kind = PointerRootKind::Unknown;
    return result;
  }
  result.kind = PointerRootKind::Known;
  result.roots.reserve(it->second.roots.size());
  for (Value v : it->second.roots)
    result.roots.push_back(v);
  return result;
}

ArrayRef<Operation *>
AliasAnalysis::getAliasingMemOps(tt::LoadOp loadOp) const {
  return getAliasingMemOps(loadOp.getOperation());
}

ArrayRef<Operation *>
AliasAnalysis::getAliasingMemOps(tt::DescriptorLoadOp loadOp) const {
  return getAliasingMemOps(loadOp.getOperation());
}

bool AliasAnalysis::mayClobber(Operation *op, Value readPtr) {
  // Split barriers: see the header for why they are exempt.
  if (isa<tt::TritonGEN::SplitBarrierArriveOp,
          tt::TritonGEN::SplitBarrierWaitOp>(op))
    return false;
  // global_read makes the reads before the barrier complete before other
  // threads pass it, so it orders them before those threads' later writes.
  if (auto barrier = dyn_cast<ttg::BarrierOp>(op))
    return barrier.hasGlobalRead() || barrier.hasGlobalWrite();
  if (!op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
      isa<MemoryEffectOpInterface>(op))
    return writesGlobalMemory(op);
  // Recurse so that nested split barriers and ttg.barrier follow the policy
  // above rather than counting as ops without effect information.
  for (Region &region : op->getRegions())
    for (Operation &nestedOp : region.getOps())
      if (mayClobber(&nestedOp, readPtr))
        return true;
  return false;
}

} // namespace mlir::triton::intel
