#ifndef TRITON_INTEL_ANALYSIS_ALIASANALYSIS_H
#define TRITON_INTEL_ANALYSIS_ALIASANALYSIS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class Operation;
namespace triton {
class FuncOp;
} // namespace triton
} // namespace mlir

namespace mlir::triton::intel {

/// Function-local pointer provenance, and the cache-hint peer query built on
/// it. Tracks the memory-effect ops of one function:
///   - "Modeled" ops with known pointer resolution:
///     `tt.load/store/atomic_rmw/atomic_cas`, the
///     `tt.descriptor_*` ops and `ttig.descriptor_gather/scatter` (base
///     resolved through `findMakeTensorDescOp`).
///   - Any other op implementing `MemoryEffectOpInterface`, through the
///     Read and Write effects it declares on global memory (GlobalMemory
///     or the default resource). Its pointers are the operands those
///     effects name. An effect that names no operand means the op may
///     access any global memory, so the op is a cache-hint peer of every
///     tracked op. Ops whose effects are all on other resources, such as
///     shared memory, are not tracked.
///
/// Construct once per `tt::FuncOp`, after the last op is created or erased:
/// later ops are not tracked, and an erased op stays in peer lists. A tt.call
/// (a noinline callee survives inlining) is tracked through its pointer-like
/// operands, a descriptor through its base; a call with none is not tracked.
///
/// Internally, the analysis runs MLIR's sparse forward dataflow framework to
/// compute, for every pointer-typed SSA value, either:
///   - a set of "root" SSA values (entry-block pointer arguments) it may
///     resolve to, or
///   - an "unknown" marker, meaning the origin is opaque (e.g., passes
///     through `arith.select`, or any producer not in the passthrough set).
///
/// `getPointerRoots` reports provenance (which arguments a pointer comes
/// from); distinct roots do not imply NoAlias: distinct entry-block pointer
/// arguments can point into one buffer.
/// `getCacheHintPeersAssumingDistinctArgs` is a heuristic for cache hints; see
/// its comment. To move, hoist or sink a read of global memory, use
/// `mayClobberGlobalRead`, which builds no analysis.
///
/// If the dataflow solver fails, getPointerRoots reports every pointer as
/// NotTracked and getCacheHintPeersAssumingDistinctArgs returns every other
/// tracked op.
class AliasAnalysis {
public:
  explicit AliasAnalysis(triton::FuncOp func);

  /// Three-state classification of a pointer's origin. The enum makes
  /// `Unknown` vs `NotTracked` impossible to conflate at the call site.
  enum class PointerRootKind { Known, Unknown, NotTracked };

  /// Root-query result for a pointer.
  struct PointerRootsResult {
    PointerRootKind kind;
    /// Populated only when `kind == Known`.
    llvm::SmallVector<mlir::Value> roots;
  };

  /// Returns the root set for `ptr`, distinguishing Known / Unknown /
  /// NotTracked. `Known` means the dataflow solver resolved the pointer to a
  /// non-empty set of entry-block pointer arguments. `Unknown` means the
  /// solver marked the pointer's origin opaque (e.g., `arith.select` fallback).
  /// `NotTracked` means no tracked op resolves to the pointer, or the dataflow
  /// solver failed. `Unknown` and `NotTracked` are both
  /// conservative: a caller that wants "is this pointer known?" should pattern
  /// match on `kind == Known`.
  /// For a descriptor op whose descriptor resolves to a make_tensor_descriptor,
  /// the roots are recorded on its base pointer; the descriptor value itself
  /// is NotTracked.
  PointerRootsResult getPointerRoots(mlir::Value ptr) const;

  // Cache-hint heuristic (not sound)

  /// Assumes distinct kernel arguments do not overlap; for cache hints only;
  /// never use it to justify moving or removing a memory op (use
  /// mayClobberGlobalRead).
  /// Returns the tracked ops other than `queryOp` that share a pointer root
  /// with it through any pair of their pointers, plus every op with no pointer
  /// and every op with a pointer that has Unknown or NotTracked roots. Returns
  /// every other tracked op when the dataflow solver failed. A `queryOp` not
  /// collected at construction gets every tracked op, unless it has no memory
  /// effect (then nothing). An op that declares a global read or write without
  /// naming an operand (impure inline asm, impure extern_elementwise, tt.print)
  /// is a peer of every op.
  llvm::SmallVector<mlir::Operation *>
  getCacheHintPeersAssumingDistinctArgs(mlir::Operation *queryOp) const;

private:
  /// Root intersection for getCacheHintPeersAssumingDistinctArgs only: true if
  /// either pointer has Unknown roots or the root sets intersect. Not an
  /// aliasing answer.
  bool mayShareRoots(mlir::Value a, mlir::Value b) const;

  /// `true` when dataflow initialization failed: forces
  /// getCacheHintPeersAssumingDistinctArgs to return every other tracked op.
  bool pessimizeAll = false;

  /// Snapshot of the dataflow lattice element for a tracked pointer.
  struct RootSnapshot {
    /// Set of root SSA values this pointer may resolve to. Only meaningful
    /// when `unknown == false`.
    llvm::DenseSet<mlir::Value> roots;
    /// If true, this pointer has opaque/unresolved origin and shares roots
    /// with every pointer.
    bool unknown = false;
  };

  /// Maps a pointer-typed Value to its lattice snapshot.
  llvm::DenseMap<mlir::Value, RootSnapshot> pointerRoots;

  /// The pointers through which each op of `memOps` accesses global memory
  /// (`getMemOpPointers`); empty when the op may access any global memory.
  /// Parallel to `memOps`.
  llvm::SmallVector<llvm::SmallVector<mlir::Value, 1>> memOpPtrs;

  /// Every tracked op in the function, in program order. Parallel to
  /// `memOpPtrs`.
  llvm::SmallVector<mlir::Operation *> memOps;
};

/// Sound: true unless it is proven that moving a read of global memory across
/// `op`, in either direction (nested regions of `op` included), cannot change
/// what the read returns, wherever the read points. Use it to move, hoist,
/// sink or remove reads of global memory. For reads of global memory only: do
/// not use it to move or stage shared-memory reads (it ignores shared-memory
/// writes and barriers that order only shared memory).
///
/// Clobbers: any write to global memory or an unknown resource; any op
/// without effect information (tt.call, triton_gen.barrier, unregistered
/// ops); atomics, whatever their ordering or address; ttg.barrier with
/// global_read or global_write.
///
/// Does not clobber: shared-memory writes; prefetches (ttgi::L2Cache);
/// non-volatile reads (a volatile tt.load declares a write); ttg.barrier none
/// or local; triton_gen split barriers, because only the software pipeliner
/// creates them (SoftwarePipeliner.cpp) and their wait comes before the next
/// iteration's arrive. A new producer of split barriers for user-visible
/// ordering (a Python or Gluon API, another pass) must revisit this.
bool mayClobberGlobalRead(mlir::Operation *op);

} // namespace mlir::triton::intel

#endif // TRITON_INTEL_ANALYSIS_ALIASANALYSIS_H
