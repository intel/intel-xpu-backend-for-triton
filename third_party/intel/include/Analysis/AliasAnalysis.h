#ifndef TRITON_INTEL_ANALYSIS_ALIASANALYSIS_H
#define TRITON_INTEL_ANALYSIS_ALIASANALYSIS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class Operation;
namespace triton {
class FuncOp;
class LoadOp;
class DescriptorLoadOp;
} // namespace triton
} // namespace mlir

namespace mlir::triton::intel {

/// Function-local alias analysis.
///
/// For a given memory-effect op, returns all other memory-effect ops in
/// the same function whose pointer operand may alias the query op's
/// pointer, in program order. Tracks:
///   - "Modeled" ops with known pointer resolution:
///     `tt.load/store/atomic_rmw/atomic_cas`, the
///     `tt.descriptor_*` ops and `ttig.descriptor_gather/scatter` (base
///     resolved through `findMakeTensorDescOp`).
///   - Any other op implementing `MemoryEffectOpInterface` with at
///     least one `MemoryEffects::Read` or `MemoryEffects::Write`
///     effect. For these, the pointer is the first pointer-like
///     operand; if none exists, the op acts as a universal peer
///     (MayAlias with every tracked op).
///
/// Construct once per `tt::FuncOp`; query per memory op. A tt.call (a
/// noinline callee survives inlining) is tracked as a peer of every op.
///
/// Internally, the analysis runs MLIR's sparse forward dataflow framework to
/// compute, for every pointer-typed SSA value, either:
///   - a set of "root" SSA values (entry-block pointer arguments) it may
///     resolve to, or
///   - an "unknown" marker, meaning the origin is opaque (e.g., passes
///     through `arith.select`, or any producer not in the passthrough set).
///
/// Every two tracked pointers MayAlias: distinct entry-block pointer arguments
/// can point into one buffer, and the analysis has no offset or range
/// reasoning to prove two pointers disjoint. `getPointerRoots` reports
/// provenance (which arguments a pointer comes from); distinct roots do not
/// imply NoAlias.
/// `getCacheHintPeersAssumingDistinctArgs` is a separate heuristic for cache
/// hints; see its comment.
///
/// If the dataflow solver fails, getPointerRoots reports every pointer as
/// NotTracked and getCacheHintPeersAssumingDistinctArgs returns every other
/// tracked op.
class AliasAnalysis {
public:
  explicit AliasAnalysis(triton::FuncOp func);

  /// Returns every other tracked op in the same function, in program order:
  /// any two tracked ops may alias (see the class comment). Excludes
  /// `queryOp` itself. Only tracked ops are listed: an op without an effect
  /// interface (triton_gen.barrier, an unregistered op) is in no list. To
  /// move, hoist or sink a read of global memory, use mayClobber.
  /// Tracked ops fall into two categories:
  ///   1. "Modeled" types — `tt.load`, `tt.store`, `tt.atomic_rmw`,
  ///      `tt.atomic_cas`, any `tt.descriptor_*` op, and
  ///      `ttig.descriptor_gather/scatter`.
  ///   2. Any op implementing `MemoryEffectOpInterface` with a
  ///      `MemoryEffects::Read` or `MemoryEffects::Write` effect, and
  ///      `tt.call`.
  /// An op not collected at construction gets every tracked op, unless it has
  /// no memory effect (then nothing). Ops created after construction appear
  /// in no peer list, and results are cached by Operation*: construct the
  /// analysis after the last IR change and never query an erased op.
  /// Callers use `isa<tt::StoreOp>(op)` / `isa<tt::AtomicRMWOp>(op)` /
  /// `isa<tt::DescriptorLoadOp>(op)` etc. to classify peers.
  llvm::ArrayRef<mlir::Operation *>
  getAliasingMemOps(mlir::Operation *queryOp) const;

  /// Convenience overloads for typed ops.
  llvm::ArrayRef<mlir::Operation *>
  getAliasingMemOps(triton::LoadOp loadOp) const;
  llvm::ArrayRef<mlir::Operation *>
  getAliasingMemOps(triton::DescriptorLoadOp loadOp) const;

  /// Sound: true unless it is proven that moving a read of global memory
  /// through `readPtr` across `op`, in either direction (nested regions of
  /// `op` included), cannot change what the read returns. Use it to move,
  /// hoist, sink or remove reads of global memory. Static: it reads `op`'s
  /// effects from the current IR, so ops a pass creates or moves are answered
  /// correctly. For reads of global memory only: do not use it to move or
  /// stage shared-memory reads (it ignores shared-memory writes and barriers
  /// that order only shared memory). `readPtr` is the read's address operand
  /// (a tt.load pointer or a tt.descriptor_load descriptor); it is not used
  /// yet (every two pointers MayAlias, see the class comment). A refinement
  /// that uses it must treat a pointer it has no facts for, and a null
  /// `readPtr` (a read at an unknown address), as aliasing everything. The
  /// pipeliner and LICM pass a null `readPtr` and cache one answer per loop,
  /// so such a refinement helps them only if they go back to per-load queries.
  /// Clobbers: any write to global memory or an unknown resource; any op
  /// without effect information (tt.call, triton_gen.barrier, unregistered
  /// ops); atomics, whatever their ordering or address; ttg.barrier with
  /// global_read or global_write.
  /// Does not clobber: shared-memory writes; prefetches (ttgi::L2Cache);
  /// non-volatile reads (a volatile tt.load declares a write); ttg.barrier
  /// none or local; triton_gen split barriers, because
  /// only the software pipeliner creates them (SoftwarePipeliner.cpp) and
  /// their wait comes before the next iteration's arrive. A new producer of
  /// split barriers for user-visible ordering (a Python or Gluon API, another
  /// pass) must revisit this.
  static bool mayClobber(mlir::Operation *op, mlir::Value readPtr);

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
  /// `NotTracked` means the pointer was never seeded in the solver (it is not
  /// a memory-effect op operand). `Unknown` and `NotTracked` are both
  /// conservative: a caller that wants "is this pointer known?" should pattern
  /// match on `kind == Known`.
  /// For a descriptor op whose descriptor resolves to a make_tensor_descriptor,
  /// the roots are recorded on its base pointer; the descriptor value itself
  /// is NotTracked.
  PointerRootsResult getPointerRoots(mlir::Value ptr) const;

  // Cache-hint heuristic (not sound)

  /// Assumes distinct kernel arguments do not overlap; for cache hints only;
  /// never use it to justify moving or removing a memory op (use mayClobber).
  /// Returns the tracked ops other than `queryOp` that share a pointer root
  /// with it, plus every op with no pointer and every op whose pointer has
  /// Unknown or NotTracked roots. Returns every other tracked op when the
  /// dataflow solver failed.
  /// An op that declares a global read or write without naming an operand
  /// (impure inline asm, impure extern_elementwise, tt.print) is a peer of
  /// every op.
  llvm::SmallVector<mlir::Operation *>
  getCacheHintPeersAssumingDistinctArgs(mlir::Operation *queryOp) const;

private:
  /// Root intersection for getCacheHintPeersAssumingDistinctArgs only: true if
  /// either pointer has Unknown roots or the root sets intersect. Not an
  /// aliasing answer.
  bool mayShareRoots(mlir::Value a, mlir::Value b) const;

  /// `true` when dataflow initialization failed: forces
  /// getCacheHintPeersAssumingDistinctArgs to return every tracked op.
  bool pessimizeAll = false;

  /// Snapshot of the dataflow lattice element for a tracked pointer.
  struct RootSnapshot {
    /// Set of root SSA values this pointer may resolve to. Only meaningful
    /// when `unknown == false`.
    llvm::DenseSet<mlir::Value> roots;
    /// If true, this pointer has opaque/unresolved origin and must be
    /// treated as MayAlias-everything.
    bool unknown = false;
  };

  /// Maps a pointer-typed Value to its lattice snapshot.
  llvm::DenseMap<mlir::Value, RootSnapshot> pointerRoots;

  /// The pointer operand of every tracked memory-effect op in the function.
  /// Parallel to `memOps`.
  llvm::SmallVector<mlir::Value> memOpPtrs;

  /// Every memory-effect op in the function, in program order. Parallel to
  /// `memOpPtrs`.
  llvm::SmallVector<mlir::Operation *> memOps;

  /// Whether each op of `memOps` declares a global access not bound to an
  /// operand (see getCacheHintPeersAssumingDistinctArgs). Parallel to `memOps`.
  llvm::SmallVector<bool> memOpUnboundAccess;

  /// Memoizes peer sets keyed by the query op. Lazily populated.
  mutable llvm::DenseMap<mlir::Operation *,
                         llvm::SmallVector<mlir::Operation *>>
      resultCache;
};

} // namespace mlir::triton::intel

#endif // TRITON_INTEL_ANALYSIS_ALIASANALYSIS_H
