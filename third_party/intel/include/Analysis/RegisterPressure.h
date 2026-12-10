// This file declares the RegisterPressureAnalysis class, which computes
// per-thread register pressure in bytes using liveness information and
// per-thread element distribution from distributed encodings.

#ifndef TRITON_INTEL_ANALYSIS_REGISTER_PRESSURE_H
#define TRITON_INTEL_ANALYSIS_REGISTER_PRESSURE_H

#include "intel/include/Analysis/Liveness.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::triton::gpu::intel {

/// Options controlling register pressure analysis fidelity.
struct RegisterPressureOptions {
  /// If true, exclude rematerializable values (cheap constants and similar
  /// ops) from pressure computation. These can be regenerated cheaply rather
  /// than held in registers.
  bool excludeRematerializable = true;

  /// If true, ensure loop-carried values (iter args in scf.for) are counted
  /// across the entire loop body. The base liveness analysis already handles
  /// this via block live-in, so this option is reserved for potential future
  /// refinements but currently has no effect.
  bool countLoopCarried = true;

  /// If true, charge registers as the backend shares them rather than one
  /// copy per live value:
  /// - an operation costs the larger of what is live into it and what is live
  ///   out of it, not both: a result takes the registers of an operand that
  ///   dies there (a DPAS writes its accumulator in place);
  /// - a view (tt.splat, tt.broadcast, tt.expand_dims) costs its non-view
  ///   root, once per point: IGC reads it through a register region of the
  ///   root (`r53.9<0;1,0>`), not a copy;
  /// - a lane-uniform tensor costs each lane its share of one copy per warp;
  /// - a load in `sunkLoads` costs nothing before the operation it maps to.
  /// Off by default. HoistLayoutConversions' function peak gate sets it;
  /// ReduceVariableLiveness keeps the plain count its gates were tuned on.
  bool modelAllocation = false;

  /// Under `modelAllocation`: in-loop loads ReduceVariableLiveness will sink,
  /// each mapped to the use it sinks to. The caller decides which, since the
  /// sink's condition lives in the transforms library.
  DenseMap<Value, Operation *> sunkLoads;

  /// Under `modelAllocation`: values charged as the value they map to, which
  /// holds the same registers (an identical conversion CSE will merge).
  DenseMap<Value, Value> sameRegisters;
};

/// Analysis that computes per-thread GRF register pressure in bytes.
///
/// This analysis builds on LivenessAnalysis and weights each live value by its
/// per-thread size in bytes. For distributed tensors, the size is computed
/// using the encoding's element distribution. For scalars, the size is the
/// element bitwidth in bytes.
///
/// The unit is **per-lane bytes** ("thread" = one SIMD lane, Triton's usual
/// convention), NOT the per-hardware-thread unit `getGRFBytesPerHardwareThread`
/// returns. Use `getPerLaneGRFBudgetInBytes` to compare against a GRF budget.
class RegisterPressureAnalysis {
private:
  /// `currentlyLiveValues()` per program point; MLIR does not cache it.
  using LiveValuesCache = DenseMap<Operation *, Liveness::ValueSetT>;

  /// Per region-holding ancestor: values live through it, plus its parent's
  /// entry.
  using AncestorLiveThroughCache = DenseMap<Operation *, Liveness::ValueSetT>;

public:
  /// Construct the analysis for the given root operation.
  explicit RegisterPressureAnalysis(Operation *op,
                                    RegisterPressureOptions opts = {});

  /// Returns the per-thread register pressure in bytes at the given operation,
  /// accounting for all live values at that program point.
  ///
  /// For a nested op, also counts once each value live through an enclosing
  /// region-holding op (used after it, or for a loop, read in it).
  ///
  /// At a tt.trans, it and a descriptor load whose only user it is, in its
  /// block, count once: the two results hold the same registers.
  unsigned pressureAt(Operation *op) const;

  /// Returns the peak per-thread register pressure in bytes within the given
  /// block, nested regions included.
  unsigned peakPressure(Block *block) const;

  /// Liveness caches and per-block peaks shared by queries on unchanged IR.
  /// Discard it before mutating the IR, and use it with one analysis only.
  class QueryCache {
  public:
    QueryCache() = default;

  private:
    friend class RegisterPressureAnalysis;
    /// Set on first use; asserts catch reuse with a second analysis.
    const RegisterPressureAnalysis *owner = nullptr;
    LiveValuesCache liveCache;
    AncestorLiveThroughCache ancestorCache;
    DenseMap<Block *, unsigned> blockPeakCache;
  };

  /// Same as `pressureAt(Operation *)`, reusing \p cache.
  unsigned pressureAt(Operation *op, QueryCache &cache) const;

  /// Same as `peakPressure(Block *)`, memoized in \p cache.
  unsigned peakPressure(Block *block, QueryCache &cache) const;

  /// Returns the peak per-thread register pressure in bytes within the given
  /// loop, considering all blocks in the loop body region, nested regions
  /// included.
  unsigned peakPressure(LoopLikeOpInterface loop) const;

  /// Returns the peak per-thread register pressure in bytes over *every* block
  /// nested in \p func: registers are allocated per kernel, so a per-kernel
  /// allocation must cover the maximum over all blocks, not any one block's.
  unsigned peakPressure(FunctionOpInterface func) const;

  /// Same as `peakPressure(FunctionOpInterface)`, reusing \p cache.
  unsigned peakPressure(FunctionOpInterface func, QueryCache &cache) const;

  /// Returns the per-thread register pressure in bytes immediately *above*
  /// \p op: the values live at \p op minus \p op's own results. This is the
  /// pressure an operation inserted at that program point would face -- name
  /// the point by the operation below it.
  ///
  /// Not `pressureAt(op)`: that counts a value at its defining op, so it
  /// charges results that do not exist yet above \p op. Subtracting \p op's
  /// results is exact, not merely conservative -- nothing else live at \p op is
  /// absent immediately above it.
  ///
  /// Not `liveInPressure(op->getBlock())` either: block arguments are
  /// definitions of their block rather than live-ins, so a live block-argument
  /// value contributes nothing there.
  unsigned pressureBefore(Operation *op) const;

  /// True if \p value is live at \p op in the sense `pressureAt` counts it: a
  /// value consumed by, or defined by, \p op counts as live.
  bool isLiveAt(Operation *op, Value value, QueryCache &cache) const;

  /// The pressure at \p op if \p added were live there too and \p removed were
  /// not: what moving a definition across \p op leaves. A null value is
  /// ignored. Without `modelAllocation` this is `pressureAt` plus \p added's
  /// contribution minus \p removed's where they change the live set; with it
  /// the substitution is not additive (a removed root may still be read
  /// through a live view), so it must be asked rather than derived.
  unsigned pressureAtWith(Operation *op, Value added, Value removed,
                          QueryCache &cache) const;

  /// The highest `pressureAtWith` over the operations nested in \p block.
  unsigned peakPressureWith(Block *block, Value added, Value removed,
                            QueryCache &cache) const;

  /// `pressureBefore(op)` with \p added live too.
  unsigned pressureBeforeWith(Operation *op, Value added) const;

  /// Returns the bytes \p value contributes to the figures this analysis
  /// reports: its per-thread size after filtering, or 0 when it is
  /// rematerializable (and `excludeRematerializable` is set) or has no uses.
  ///
  /// The one place the filtering rule lives, so callers adjusting a reported
  /// figure need not re-derive it from the type. Unused values must be
  /// filtered: `currentlyLiveValues` charges a userless block argument at its
  /// block's first operation, which a reordering transform would see as a
  /// phantom change.
  unsigned pressureContribution(Value value) const;

  /// True if an analysis built with \p opts charges \p value at its full
  /// per-thread size: always without `modelAllocation`; with it, only if
  /// \p value is not a view, has no `sameRegisters` entry and is not shared
  /// across uniform lanes. Static so a caller can ask before building one.
  static bool isChargedInFull(Value value, const RegisterPressureOptions &opts);

  /// True if \p op is a view `modelAllocation` charges as its operand's
  /// registers (tt.splat, tt.broadcast, tt.expand_dims).
  static bool isRegisterView(Operation *op);

  /// Returns the per-thread register pressure in bytes from the values live-in
  /// to the given block (i.e. defined outside and used inside). Honors
  /// excludeRematerializable. Returns 0 for a block with no liveness info
  /// (e.g. unreachable).
  unsigned liveInPressure(Block *block) const;

  /// Returns true if `value` is live-in to `block`. Convenience accessor so
  /// consumers need not build their own liveness analysis.
  bool isLiveIn(Block *block, Value value) const;

  /// Returns the per-hardware-thread GRF budget in bytes for the given GRF
  /// mode (one hardware thread executes a whole subgroup/warp of lanes sharing
  /// one register file).
  ///
  /// The budget is the mode's register count times the target's register
  /// width, read from `mod`'s `ttig.grf_register_size` attribute (stamped
  /// from the backend's `properties['grf_register_size']`), or 32 bytes if
  /// the attribute is absent or not 32 or 64.
  ///
  /// Explicit sizes ("128", "160", "192", "256", "512") map to their exact
  /// budget. "default" and "auto" map to the 128-register budget: on BMG, PVC
  /// and DG2 a "default" kernel starts at 128 registers and is rebuilt in a
  /// larger mode only if that build spills; "auto" uses the same budget.
  static unsigned getGRFBytesPerHardwareThread(StringRef grfMode, ModuleOp mod);

  /// Returns `getGRFBytesPerHardwareThread(grfMode, mod) / threads-per-warp`:
  /// the per-lane figure to compare against this analysis's (per-lane)
  /// output. When the module's ttg.threads-per-warp attribute is absent,
  /// getThreadsPerWarp returns 32 as a default, so the budget is divided by 32
  /// (128 bytes/lane at default GRF mode with 32 B registers) rather than the
  /// DPAS-typical 16 (256 bytes/lane).
  static unsigned getPerLaneGRFBudgetInBytes(StringRef grfMode, ModuleOp mod);

  /// Returns the per-thread size in bytes for the given type.
  ///
  /// For RankedTensorType: computes getTotalElemsPerThread * (bitwidth/8).
  /// For scalar int/float types: returns bitwidth/8.
  /// For other types: returns 0.
  static unsigned getPerThreadSizeInBytes(Type type);

  /// Print the peak pressure over all nested blocks, then per block, to the
  /// given stream. The first line is the figure `peakPressure` reports for the
  /// analysis root; it is only a whole-*function* peak when the root is one
  /// function (which is how the `-test-register-pressure` pass builds it).
  void print(raw_ostream &os) const;

private:
  void claimCache(QueryCache &cache) const;

  /// Raw `currentlyLiveValues()` at \p point, memoized in \p cache.
  const Liveness::ValueSetT &getRawLiveValuesAt(Operation *point,
                                                LiveValuesCache &cache) const;

  /// Live-through set of \p ancestor and its enclosing ops up to \p rootOp.
  const Liveness::ValueSetT &
  getLiveThroughAncestorSet(Operation *ancestor, LiveValuesCache &liveCache,
                            AncestorLiveThroughCache &ancestorCache,
                            Operation *rootOp) const;

  /// Region-aware live set at \p op (block-local values plus the parent's
  /// live-through set). `isLiveAt` must test membership in the same two sets.
  Liveness::ValueSetT
  computeLiveValues(Operation *op, LiveValuesCache &liveCache,
                    AncestorLiveThroughCache &ancestorCache) const;

  /// Returns true if the defining op of \p value is rematerializable (cheap to
  /// regenerate on demand, such as constants or simple range ops).
  bool isRematerializable(Value value) const;

  /// The bytes \p values cost at \p point: the sum of their contributions, or
  /// under `modelAllocation` each register root once, sunk loads not yet
  /// loaded at \p point left out.
  unsigned chargeValues(const Liveness::ValueSetT &values,
                        Operation *point) const;

  /// The pressure at \p op of its live set \p live: `chargeValues`, or under
  /// `modelAllocation` the larger of the set without \p op's results and the
  /// set without the operands that die at \p op.
  unsigned chargeAt(Operation *op, const Liveness::ValueSetT &live,
                    QueryCache &cache) const;

  LivenessAnalysis liveness;
  RegisterPressureOptions options;
  /// Memoized `getPerThreadSizeInBytes` per type.
  mutable DenseMap<Type, unsigned> typeSizeCache;
};

} // namespace mlir::triton::gpu::intel

#endif // TRITON_INTEL_ANALYSIS_REGISTER_PRESSURE_H
