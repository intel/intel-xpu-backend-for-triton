#include "intel/include/Analysis/Allocation.h"
#include "intel/include/Analysis/AxisInfoExt.h"
#include "intel/include/Analysis/Range.h"
#include "intel/include/Analysis/StrideInfo.h"
#include "intel/include/Analysis/SymbolicBounds.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/Utils/GetEnv.h"
#include "intel/include/Utils/Utility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Debug.h"
#include <functional>
#include <numeric>
#include <optional>
#include <tuple>

#define DEBUG_TYPE "tritonintelgpu-materialize-block-pointer"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUMATERIALIZEBLOCKPOINTER
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

namespace {

constexpr unsigned baseAlignment = 4;

/// True if `TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS` is explicitly set to a
/// falsy value. When that env var is "0" (e.g. on the CRI simulator to avoid
/// a hang), `LoadStoreOpToLLVM.cpp::isBlockIOCandidate()` rejects non-DPAS
/// 2D block loads/stores and they fall through to the regular gather, which
/// cannot correctly handle the [H,W] register-strides-rows encoding produced
/// by the 1D->2D reshape rewrites.
static bool isBlockIOForAllLayoutsExplicitlyDisabled() {
  auto enableBlockIOForAllLayout =
      tt::tools::isEnvValueBool(mlir::triton::intel_env::getStrEnv(
          "TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS"));
  return enableBlockIOForAllLayout.has_value() &&
         !enableBlockIOForAllLayout.value();
}

/// True if \p op is tagged for row-major 2D block reads.
static bool isRowMajorTagged(Operation *op) {
  auto attr = op->getAttrOfType<StringAttr>(
      ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
  return attr && attr.getValue() ==
                     ttgi::stringifyBlockIOMode(ttgi::BlockIOMode::RowMajor);
}

/// True if \p root may depend on a program id. Looks through loop iter_args
/// (init and yield) and the IV's bounds; any other region value, an op with
/// regions, or running out of budget answers true.
static bool dependsOnProgramId(Value root) {
  SmallVector<Value> work{root};
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (seen.size() > 256)
      return true;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Operation *owner = arg.getOwner()->getParentOp();
      if (isa<tt::FuncOp>(owner))
        continue;
      auto forOp = dyn_cast<scf::ForOp>(owner);
      if (!forOp)
        return true;
      if (arg == forOp.getInductionVar()) {
        work.append({forOp.getLowerBound(), forOp.getStep()});
        continue;
      }
      OpOperand *init = forOp.getTiedLoopInit(arg);
      OpOperand *yielded = forOp.getTiedLoopYieldedValue(arg);
      if (!init || !yielded)
        return true;
      work.append({init->get(), yielded->get()});
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (isa<tt::GetProgramIdOp>(def) || def->getNumRegions() > 0)
      return true;
    llvm::append_range(work, def->getOperands());
  }
  return false;
}

/// Byte distance between the tiles that \p op reads in programs pid and pid+1
/// of each grid axis, at the same iteration. std::nullopt unless the descriptor
/// has one definition with pid-independent strides, and every pid-dependent
/// term of its base and of the indices is a constant multiple of a program id,
/// with a constant stride for the indices.
static std::optional<std::array<int64_t, 3>>
programIdByteSteps(tt::DescriptorLoadOp op,
                   tt::intel::SymbolicBoundsProver &prover) {
  // Which of several definitions a program uses may itself depend on its id.
  std::optional<tt::MakeTensorDescOp> def =
      tt::intel::findMakeTensorDescOp(op.getDesc());
  if (!def)
    return std::nullopt;
  tt::MakeTensorDescOp d = *def;
  // A pid-dependent pitch moves each row of the tile by a different amount.
  if (llvm::any_of(d.getStrides(), dependsOnProgramId))
    return std::nullopt;
  tt::intel::QueryContext ctx{op, op->getParentOfType<scf::ForOp>()};
  int64_t elemBytes =
      llvm::divideCeil(op.getType().getElementTypeBitWidth(), 8);
  std::array<int64_t, 3> elems{0, 0, 0};
  auto accumulate = [&](Value v, int64_t scale) {
    SmallVector<tt::intel::Obligation, 0> obligations;
    tt::intel::AffineForm form = prover.normalize(v, ctx, obligations);
    for (auto [sym, coeff] : form.terms()) {
      if (sym.kind() != tt::intel::SymbolKind::ProgramId) {
        if (dependsOnProgramId(sym.value()))
          return false;
        continue;
      }
      int32_t axis =
          sym.value().getDefiningOp<tt::GetProgramIdOp>().getAxisAsInt();
      int64_t term;
      if (llvm::MulOverflow(coeff, scale, term) ||
          llvm::AddOverflow(elems[axis], term, elems[axis]))
        return false;
    }
    return true;
  };
  Value base = d.getBase();
  for (auto add = base.getDefiningOp<tt::AddPtrOp>(); add;
       add = base.getDefiningOp<tt::AddPtrOp>()) {
    if (!accumulate(add.getOffset(), 1))
      return std::nullopt;
    base = add.getPtr();
  }
  if (dependsOnProgramId(base))
    return std::nullopt;
  for (auto [i, idx] : llvm::enumerate(op.getIndices())) {
    if (!dependsOnProgramId(idx))
      continue;
    std::optional<int64_t> stride =
        tt::intel::getFoldedConstantValue(d.getStrides()[i]);
    if (!stride || !accumulate(idx, *stride))
      return std::nullopt;
  }
  for (int64_t &e : elems)
    if (llvm::MulOverflow(e, elemBytes, e))
      return std::nullopt;
  return elems;
}

/// Issue #8458 (B580): 2D reads by many programs whose tiles are a power of
/// two above 256 KiB apart ran up to 1.42x slower than gathers; smaller and
/// non-power-of-two strides did not. Unknown steps are refused too.
static bool
programIdStepsAllowRelayout(tt::DescriptorLoadOp op,
                            tt::intel::SymbolicBoundsProver &prover) {
  std::optional<std::array<int64_t, 3>> steps = programIdByteSteps(op, prover);
  if (!steps) {
    LDBG("Program-id address step is not a known constant; skip relayout");
    return false;
  }
  for (int64_t step : *steps) {
    uint64_t mag = step < 0 ? 0 - uint64_t(step) : uint64_t(step);
    if (mag > (uint64_t(256) << 10) && llvm::isPowerOf2_64(mag)) {
      LDBG("Program-id address step " << step
                                      << " B is a power of two above 256 KiB; "
                                         "skip relayout");
      return false;
    }
  }
  return true;
}

// Check a descriptor base pointer or pitch against an alignment requirement.
// A constant must be provably divisible. For a runtime value, divisibility 1
// means the alignment is unknown; we trust the target's make_tensor_descriptor
// contract rather than reject the 2D block IO path. This silently miscompiles
// if a caller breaks that contract, so the LDBG traces when we rely on it.
// For values the contract says nothing about - the load/store index - use
// isDescriptorIndexAligned instead, which refuses an unknown divisibility.
static bool isDescriptorAligned(tt::intel::ModuleAxisInfoAnalysis &axisInfo,
                                Value v, unsigned divisor) {
  if (divisor == 1)
    return true;
  if (matchPattern(v, m_Constant()))
    return ttgi::isDivisible(v, divisor);
  const tt::AxisInfo *info = axisInfo.getAxisInfo(v);
  int64_t div = info ? info->getDivisibility(0) : 1;
  if (div == 1) {
    LDBG("Divisibility unknown; trusting the target make_tensor_descriptor "
         "alignment contract for runtime value (divisor="
         << divisor << "): " << v);
    return true;
  }
  return div % divisor == 0;
}

// Batch dimensions contribute to the base both through descriptor indices and
// through layout offsets for dimensions retained in the result.
template <typename OpType>
static bool areDescriptorBatchStridesAligned(
    OpType op, RankedTensorType tensorType,
    const tt::intel::DescriptorDefinitions &defs, unsigned shapeRank,
    tt::intel::ModuleAxisInfoAnalysis &axisInfo, unsigned alignment) {
  unsigned tensorRank = tensorType.getRank();
  unsigned descRank = op.getDesc().getType().getBlockType().getRank();
  unsigned elementWidth =
      getIntOrFloatOrPtrBitWidth(tensorType.getElementType());
  if (shapeRank != descRank || tensorRank > descRank)
    return false;
  if (descRank <= 2)
    return true;
  if (elementWidth % 8 != 0)
    return false;
  unsigned strideDivisor = llvm::divideCeil(alignment * 8, elementWidth);
  for (unsigned d = 0; d + 2 < descRank; ++d) {
    if (d < descRank - tensorRank &&
        tt::intel::isConstant(op.getIndices()[d], 0))
      continue;
    if (!defs.allSatisfy([&](tt::MakeTensorDescOp m) {
          return isDescriptorAligned(axisInfo, m.getStrides()[d],
                                     strideDivisor);
        }))
      return false;
  }
  return true;
}

struct TritonIntelGPUMaterializeBlockPointerPass
    : public triton::gpu::intel::impl::
          TritonIntelGPUMaterializeBlockPointerBase<
              TritonIntelGPUMaterializeBlockPointerPass> {
public:
  using triton::gpu::intel::impl::TritonIntelGPUMaterializeBlockPointerBase<
      TritonIntelGPUMaterializeBlockPointerPass>::
      TritonIntelGPUMaterializeBlockPointerBase;

  /// A dot operand load whose pitch is the runtime stride `stride`, checked
  /// when the kernel runs (see versionOnRuntimePitch).
  struct RuntimePitchLoad {
    Operation *load;
    Value stride;
    unsigned elemBytes;
    /// Bytes of a full tile row, which the pitch must cover.
    int64_t rowBytes;
    unsigned pitchDim;
    ttgi::BlockIOMode mode;
    /// The `tt.flatten` loop to keep from being fused if the load is stamped.
    Operation *flattenLoop;
  };
  using RuntimePitchLoads = SmallVector<RuntimePitchLoad>;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *context = &getContext();

    // Padding propagation does not depend on 2D block I/O and must run even
    // when the gate below closes: the generic masked lowering reads
    // `ttig.desc_padding` and treats its absence as PAD_ZERO, so without this a
    // PAD_NAN descriptor gets a zero fill on a target lacking the capability
    // (#8102).
    mod.walk(
        [&](tt::DescriptorLoadOp op) { propagateDescPadding(op, context); });
    mod.walk(
        [&](tt::DescriptorStoreOp op) { propagateDescPadding(op, context); });

    if (!mod->hasAttr(
            ttgi::TritonIntelGPUDialect::getSupport2DBlockIOAttrName()))
      return;

    tt::intel::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
    tt::intel::ModuleStrideAnalysis strideAnalysis(mod, axisInfoAnalysis);
    // Integer ranges (`tl.assume` included), only computed if a runtime pitch
    // needs them.
    std::unique_ptr<DataFlowSolver> rangeSolver;
    bool rangeSolverFailed = false;
    auto getRangeSolver = [&]() -> const DataFlowSolver * {
      if (!rangeSolver && !rangeSolverFailed) {
        rangeSolver = createDataFlowSolver();
        rangeSolver->load<tt::intel::IntegerRangeAnalysis>(
            mod, getAnalysis<DominanceInfo>());
        if (failed(rangeSolver->initializeAndRun(mod))) {
          rangeSolver.reset();
          rangeSolverFailed = true;
        }
      }
      return rangeSolver.get();
    };
    // Last, once the analyses above are no longer needed.
    RuntimePitchLoads runtimePitchLoads;
    auto versionNests =
        llvm::scope_exit([&] { versionOnRuntimePitch(runtimePitchLoads); });
    mod.walk([&](tt::LoadOp op) {
      visit(op, axisInfoAnalysis, strideAnalysis, runtimePitchLoads,
            getRangeSolver, context);
    });
    SmallVector<tt::StoreOp> storeOps;
    mod.walk([&](tt::StoreOp op) { storeOps.push_back(op); });
    for (auto op : storeOps)
      visit(op, axisInfoAnalysis, strideAnalysis, runtimePitchLoads,
            getRangeSolver, context);
    mod.walk(
        [&](tt::DescriptorLoadOp op) { visit(op, axisInfoAnalysis, context); });
    mod.walk([&](tt::DescriptorStoreOp op) {
      visit(op, axisInfoAnalysis, context);
    });

    // The relayout needs the ttig.block_io tags set above.
    if (!enableDescriptorRelayout) {
      LDBG("enable-descriptor-relayout is off; skip the descriptor relayout");
      return;
    }
    unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    // Built on first use, before any relayout. A function's stride verdicts
    // are taken before its loads are retyped, and only scalars are queried.
    // The guard only calls normalize, which never reads the solver: not run.
    DataFlowSolver solver;
    std::unique_ptr<tt::intel::SymbolicBoundsProver> prover;
    mod.walk([&](tt::FuncOp func) {
      bool funcHasDot = false;
      bool hasTaggedPtrLoad = false;
      SmallVector<tt::DescriptorLoadOp> loads;
      SmallVector<tt::ReduceOp> reduces;
      func.walk([&](Operation *op) {
        if (isa<tt::DotOp, tt::DotScaledOp>(op))
          funcHasDot = true;
        else if (isa<tt::LoadOp>(op))
          hasTaggedPtrLoad |=
              op->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
        else if (auto load = dyn_cast<tt::DescriptorLoadOp>(op))
          loads.push_back(load);
        else if (auto reduce = dyn_cast<tt::ReduceOp>(op))
          reduces.push_back(reduce);
      });
      // A function with a dot is excluded whole, as a conservative policy.
      if (funcHasDot) {
        LDBG("Function " << func.getName()
                         << " has a tt.dot or tt.dot_scaled; skip relayout");
        return;
      }
      if (!satisfiesRelayoutGates(func, loads, reduces, threadsPerWarp))
        return;
      SmallVector<tt::DescriptorLoadOp> candidates(
          llvm::make_filter_range(loads, isRowMajorTagged));
      if (candidates.empty())
        return;
      // The stride guard only sees descriptor loads; RemoveLayoutConversions
      // can move an unanchored tagged pointer load, in either mode, into a
      // relaid-out layout.
      if (hasTaggedPtrLoad) {
        LDBG("Function " << func.getName()
                         << " has a block_io pointer load; skip relayout");
        return;
      }
      if (!prover)
        prover = std::make_unique<tt::intel::SymbolicBoundsProver>(
            solver, getAnalysis<DominanceInfo>(), mod);
      // A refused load keeps ttig.block_io, so RemoveLayoutConversions could
      // move it into an allowed sibling's layout: all candidates or none.
      if (!llvm::all_of(candidates, [&](tt::DescriptorLoadOp load) {
            return programIdStepsAllowRelayout(load, *prover);
          }))
        return;
      for (tt::DescriptorLoadOp load : candidates)
        relayoutDescriptorLoadForBlockIO(load, axisInfoAnalysis);
    });
  }

private:
  // Record the descriptor's out-of-bounds fill mode on `op`, so the LLVM
  // lowering can still read it once the defining MakeTensorDescOp has been
  // converted. Stamps nothing when provenance is untraceable or disagrees --
  // consistentPadding() is nullopt for both, and the lowering handles them.
  template <typename OpType>
  void propagateDescPadding(OpType op, MLIRContext *context) const {
    std::optional<tt::PaddingOption> padding =
        tt::intel::findDescriptorDefinitions(op.getDesc()).consistentPadding();
    if (!padding)
      return;
    op->setAttr(ttgi::TritonIntelGPUDialect::getDescPaddingAttrName(),
                tt::PaddingOptionAttr::get(context, *padding));
  }

  // Visit method for descriptor operations
  void visit(tt::DescriptorLoadOp op,
             tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
             MLIRContext *context) const {
    visitDescriptor(op, op.getResult().getType(), axisInfoAnalysis, context);
  }

  void visit(tt::DescriptorStoreOp op,
             tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
             MLIRContext *context) const {
    visitDescriptor(op, op.getSrc().getType(), axisInfoAnalysis, context);
  }

  // Implementation for descriptor operations
  template <typename OpType>
  void visitDescriptor(OpType op, RankedTensorType tensorType,
                       tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                       MLIRContext *context) const {
    LDBG("Considering descriptor op: " << *op);
    op->removeAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName());

    Value desc = op.getDesc();
    // Find all MakeTensorDescOps that could define this descriptor.
    tt::intel::DescriptorDefinitions defs =
        tt::intel::findDescriptorDefinitions(desc);
    if (defs.empty()) {
      LDBG("Could not find any make tensor desc op for: " << *op);
      return;
    }

    // A 2D block load carries one compile-time fill value, so candidates that
    // disagree cannot take this path. `ttig.desc_padding` is stamped by
    // propagateDescPadding, ahead of this pass' capability gate, not here.
    if (!defs.consistentPadding()) {
      LDBG("Inconsistent padding across candidates");
      return;
    }

    // Take the rank from the shape operands rather than the descriptor type:
    // the stride indexing below subscripts EVERY candidate at rank-1/rank-2,
    // and nothing ties the block-type rank to a candidate's operand count.
    // An identical shape range across candidates plus SameVariadicOperandSize
    // does, making both subscripts in bounds by construction.
    std::optional<Operation::operand_range> shape = defs.consistentShape();
    if (!shape) {
      LDBG("Inconsistent shape across candidates");
      return;
    }
    unsigned rank = shape->size();
    LDBG("Rank: " << rank);
    // rank is unsigned, so rank 0 would wrap rank-1 and rank-2 below.
    if (rank < 2)
      return;

    // Batch offsets are folded into the surface base. Require the contributing
    // strides to preserve its 4-byte alignment independently of row pitch.
    if (!areDescriptorBatchStridesAligned(op, tensorType, defs, rank,
                                          axisInfoAnalysis, baseAlignment)) {
      LDBG("Batch stride is not " << baseAlignment << "-byte aligned: " << *op);
      return;
    }

    if (!satisfies2DBlockReadAlignment(op, axisInfoAnalysis)) {
      LDBG("Alignment checks failed for: " << *op);
      return;
    }

    unsigned elementWidth =
        getIntOrFloatOrPtrBitWidth(tensorType.getElementType());
    LDBG("elementWidth: " << elementWidth);

    // The row_major attribute stamped below requires a unit last stride. The
    // dialect does not guarantee one, and the attribute covers every
    // candidate, so every candidate must have it.
    if (!defs.allSatisfy([&](tt::MakeTensorDescOp d) {
          return tt::intel::isConstant(d.getStrides()[rank - 1], 1);
        })) {
      LDBG("Last stride is not 1 for every candidate: " << *op);
      return;
    }

    // For a row-major descriptor, the penultimate stride is the row pitch.
    // Its byte alignment is target-specific and independent of the base.
    unsigned pitchDivisor = llvm::divideCeil(
        ttgi::get2DBlockIOPitchAlignment(op) * 8, elementWidth);
    if (!defs.allSatisfy([&](tt::MakeTensorDescOp d) {
          return isDescriptorAligned(axisInfoAnalysis, d.getStrides()[rank - 2],
                                     pitchDivisor);
        }))
      return;

    // Every candidate was checked to have a unit last stride above.
    op->setAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName(),
                StringAttr::get(context, "row_major"));
  }

  template <typename OpType, typename = std::enable_if_t<llvm::is_one_of<
                                 OpType, tt::LoadOp, tt::StoreOp>::value>>
  void visit(OpType op, tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
             tt::intel::ModuleStrideAnalysis &strideAnalysis,
             RuntimePitchLoads &runtimePitchLoads,
             llvm::function_ref<const DataFlowSolver *()> getSolver,
             MLIRContext *context) const {
    LDBG("Considering op: " << *op);

    Value ptr = op.getPtr();
    auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType());
    if (!tensorTy)
      return;

    unsigned rank = tensorTy.getRank();

    // For 1D ops, try to detect strided access patterns and reshape
    // to 2D for block IO lowering.
    if constexpr (std::is_same_v<OpType, tt::LoadOp>) {
      if (rank == 1) {
        reshape1DStridedLoad(op, tensorTy, axisInfoAnalysis, context);
        return;
      }
    }
    if constexpr (std::is_same_v<OpType, tt::StoreOp>) {
      if (rank == 1) {
        reshape1DStridedStore(op, tensorTy, axisInfoAnalysis, context);
        return;
      }
    }

    LDBG("Considering tensor of pointer of memory accessing op: " << op);

    // Axis info describes the value layout of the indices tensor.
    //
    // For example, consider an indices tensor of type tensor<8x16xi32> with
    // values:
    //   [[  0,  1,  2, ...,  15],
    //    [ 16, 17, 18, ...,  31],
    //    ...
    //    [112,113,114, ...,127]]
    //
    // In this case, the global memory referenced by the tensor pointer is
    // row-major contiguous.
    //
    // Axis info:
    //   stride:      [16, 1]
    //   contiguity:  [1, 16]
    //
    // The code inspects the last two dimensions to determine which dimension
    // changes the fastest in memory. The remaining outer dimensions are treated
    // as irrelevant batch dimensions.
    //
    // Case 1: The innermost dimension is the fast-changing one.
    //   This corresponds to a row-major contiguous access pattern per 2d slice.
    //   The axis info reflects this with stride [..., 1].
    //
    // Case 2: The second innermost dimension is the fast-changing one.
    //   This corresponds to a column-major contiguous access pattern per 2d
    //   slice. The axis info reflects this with stride [..., 1, X].
    const tt::AxisInfo *axisInfo = axisInfoAnalysis.getAxisInfo(ptr);

    if (rank < 2) {
      LDBG("Rank is < 2, skip block IO attribute");
      return;
    }

    // Determine if LoadOp is row-major or column-major.
    tt::intel::StrideInfo *strideInfo = strideAnalysis.getStrideInfo(ptr);
    // A runtime stride is only taken for a dot operand: elsewhere block IO
    // gains nothing over a coalesced load, while the versioning the runtime
    // pitch needs still duplicates the loop nest.
    // A volatile or .cv load never becomes a 2D block load.
    bool isDotOperand = feedsDotOperand(op.getOperation());
    if constexpr (std::is_same_v<OpType, tt::LoadOp>)
      isDotOperand &= !ttgi::isVolatileOrCVLoad(op);
    // On success, `runtimeStride` is set to the stride whose pitch is only
    // checked when the kernel runs (see versionOnRuntimePitch).
    unsigned pitchAlignment = ttgi::get2DBlockIOPitchAlignment(op);
    // `narrowPitch` is set, and false returned, when only a constant pitch
    // below the lowerings' minimum keeps the load from block IO.
    auto isMajor = [rank, &strideInfo, isDotOperand, ptr, pitchAlignment](
                       RankedTensorType tensorTy, unsigned fastChangeDim,
                       const tt::AxisInfo &axisInfo, Value &runtimeStride,
                       bool &narrowPitch) {
      narrowPitch = false;
      bool isNarrow = false;
      assert((fastChangeDim == rank - 1 || fastChangeDim == rank - 2) &&
             "fastChangeDim is expected to be rank - 1 or rank - 2");
      const unsigned otherDim =
          (fastChangeDim == rank - 1) ? rank - 2 : rank - 1;
      // Limit to full row being contiguous.
      if (axisInfo.getContiguity(fastChangeDim) !=
          tensorTy.getDimSize(fastChangeDim)) {
        LDBG("Found non-contiguous row: "
             << axisInfo.getContiguity(fastChangeDim));
        return false;
      }

      // A constant stride must give a pitch the 2D block lowerings take
      // (ttgi::isBlockPitchSupported), or the load stays a gather while its
      // stamp still steers the layout passes (#9184). A zero stride is a
      // broadcast: the lowerings use a dummy pitch for it. A runtime one
      // (-1) is taken for a dot operand only, and its pitch is checked when
      // the kernel runs.
      int64_t otherDimStride =
          strideInfo ? strideInfo->getStride(otherDim) : -1;
      Type elemTy =
          cast<tt::PointerType>(tensorTy.getElementType()).getPointeeType();
      unsigned elemSizeInBytes = getIntOrFloatOrPtrBitWidth(elemTy) / 8;
      Value checkedStride;
      if (otherDimStride >= 0) {
        if (otherDimStride > 0 &&
            !ttgi::isBlockPitchSupported(otherDimStride * elemSizeInBytes,
                                         /*hasRuntimeStride=*/false, 0,
                                         pitchAlignment)) {
          LDBG("Unsupported constant pitch (" << pitchAlignment
                                              << "-byte alignment): stride "
                                              << otherDimStride);
          if ((otherDimStride * elemSizeInBytes) % pitchAlignment != 0)
            return false;
          isNarrow = true;
        }
      } else if (!isDotOperand) {
        LDBG("Runtime stride for a load that feeds no dot: no block IO");
        return false;
      } else if (hasContiguityHint(ptr)) {
        // A `tl.max_contiguous` hint may cover offsets that wrap (`offs % M`):
        // the per-element pointers stay in the buffer, while the rows of a
        // block tile, derived from its first pointer, would run past it.
        LDBG("Runtime stride with hinted contiguity: no block IO");
        return false;
      } else if (isRuntimeStridePitchSupported(
                     strideInfo, otherDim, elemSizeInBytes,
                     tensorTy.getDimSize(fastChangeDim), pitchAlignment)) {
        // Checked when the kernel runs, alignment included, unless
        // isPitchProvenValid proves it: from the pointer's divisibility (a
        // `tl.multiple_of` hint) and the stride's range (`tl.assume`), or
        // from what the launcher states on the kernel argument.
        LDBG("Runtime stride along dim " << otherDim << " checked at run time");
        checkedStride = strideInfo->getStrideValue(otherDim);
      } else {
        LDBG("Runtime stride along dim " << otherDim << " not supported");
        return false;
      }

      // Full fast-axis contiguity makes each row one group. Divisibility
      // therefore covers every row start, including offsets from outer dims.
      if (axisInfo.getDivisibility(fastChangeDim) % baseAlignment != 0) {
        LDBG("Base is not " << baseAlignment << "-byte aligned: "
                            << axisInfo.getDivisibility(fastChangeDim));
        return false;
      }

      if (isNarrow) {
        narrowPitch = true;
        return false;
      }
      runtimeStride = checkedStride;
      return true;
    };

    // Needed before the mask gate: maskPermitsBlockTile's row-limit bypass
    // checks the mask is bounded along the complementary (pitch) dim.
    Value rowMajorStride, colMajorStride;
    bool narrowRowPitch, narrowColPitch;
    const bool isRowMajor = isMajor(tensorTy, rank - 1 /*fastChangeDim*/,
                                    *axisInfo, rowMajorStride, narrowRowPitch);
    const bool isColMajor = isMajor(tensorTy, rank - 2 /*fastChangeDim*/,
                                    *axisInfo, colMajorStride, narrowColPitch);
    std::optional<unsigned> contiguousDim;
    if (isRowMajor)
      contiguousDim = rank - 1;
    if (isColMajor)
      contiguousDim = rank - 2;

    // A dot operand load that only its narrow constant pitch keeps from block
    // IO stays a gather. Where the gather is fastest issued directly in the
    // dot's encoding, the load is marked as no layout anchor, and the
    // pipeliner stages it; elsewhere it stays an anchor and is staged through
    // shared memory (#9184):
    // - Operand A, on every target: as an anchor, A tiles of dots without
    //   DPAS ran 0.70-0.82x (f16) and 0.91-0.94x (bf16) on BMG, and bf16 A
    //   tiles of DPAS dots 0.96x on CRI.
    // - Operand B of a dot without DPAS in a kernel that can run with 512
    //   GRFs: as an anchor these ran 0.78-0.90x on CRI. With fewer GRFs the
    //   direct gather is slower (up to 1.8x on BMG), and a DPAS operand B is
    //   faster through shared memory on both (1.6-3.3x).
    if constexpr (std::is_same_v<OpType, tt::LoadOp>)
      if (!contiguousDim && (narrowRowPitch || narrowColPitch) &&
          isDotOperand && narrowPitchMarkerApplies(op) &&
          maskPermitsBlockTile(op, axisInfoAnalysis, strideInfo, rank,
                               narrowColPitch ? rank - 2 : rank - 1)) {
        LDBG("Narrow pitch dot operand, no layout anchor: " << *op);
        op->setAttr(
            ttgi::TritonIntelGPUDialect::getNarrowPitchDotOperandAttrName(),
            UnitAttr::get(context));
        return;
      }

    if (!maskPermitsBlockTile(op, axisInfoAnalysis, strideInfo, rank,
                              contiguousDim))
      return;

    // Drop tt.flatten on the loop defining a runtime pitch for a nested load,
    // or fusion moves the stride into an scf.if and loses the pitch (#8687).
    // A volatile or .cv load never becomes a 2D block load, and a row too
    // narrow for a runtime pitch can't take one, so neither load drops it.
    Operation *flattenLoop = nullptr;
    if constexpr (std::is_same_v<OpType, tt::LoadOp>)
      if (contiguousDim && strideInfo && !ttgi::isVolatileOrCVLoad(op))
        if (Value pitch = strideInfo->getStrideValue(
                *contiguousDim == rank - 1 ? rank - 2 : rank - 1)) {
          Type elemTy =
              cast<tt::PointerType>(tensorTy.getElementType()).getPointeeType();
          int64_t rowBytes = tensorTy.getDimSize(*contiguousDim) *
                             getIntOrFloatOrPtrBitWidth(elemTy) / 8;
          auto outer = pitch.getParentRegion()->getParentOfType<scf::ForOp>();
          auto inner = op->template getParentOfType<scf::ForOp>();
          // Same check as LowerTo2DBlockLoad for a runtime pitch.
          if (outer && inner && outer->isProperAncestor(inner) &&
              ttgi::isBlockPitchSupported(std::nullopt,
                                          /*hasRuntimeStride=*/true, rowBytes,
                                          ttgi::get2DBlockIOPitchAlignment(op)))
            flattenLoop = outer;
        }

    // A pitch proven valid at compile time needs no check, and so no
    // fallback copy of a loop nest. Otherwise a load in a loop is stamped by
    // versionOnRuntimePitch, and only if its pitch can be checked before the
    // loop nest; outside any loop, LowerTo2DBlockLoad guards the load.
    Value runtimeStride = isColMajor ? colMajorStride : rowMajorStride;
    if (runtimeStride) {
      Type elemTy =
          cast<tt::PointerType>(tensorTy.getElementType()).getPointeeType();
      unsigned elemBytes = getIntOrFloatOrPtrBitWidth(elemTy) / 8;
      int64_t rowBytes = tensorTy.getDimSize(*contiguousDim) * elemBytes;
      unsigned pitchDim = isColMajor ? rank - 1 : rank - 2;
      ttgi::BlockIOMode mode = isColMajor ? ttgi::BlockIOMode::ColumnMajor
                                          : ttgi::BlockIOMode::RowMajor;
      if (isPitchProvenValid(getSolver, *axisInfo, runtimeStride, elemBytes,
                             rowBytes, pitchDim,
                             ttgi::get2DBlockIOPitchAlignment(op))) {
        LDBG("Runtime pitch proven valid at compile time: " << *op);
        op->setAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName(),
                    StringAttr::get(context, ttgi::stringifyBlockIOMode(mode)));
        op->setAttr(
            ttgi::TritonIntelGPUDialect::getBlockIOCheckedPitchDimAttrName(),
            IntegerAttr::get(IntegerType::get(context, 32), pitchDim));
        if (flattenLoop)
          flattenLoop->removeAttr("tt.flatten");
        return;
      }
      bool inLoop = static_cast<bool>(
          op->template getParentOfType<LoopLikeOpInterface>());
      // The versioning compiles the loop nest twice. The knob trades the
      // block IO of these loads for that compile time.
      if (inLoop && mlir::triton::intel_env::getBoolEnv(
                        "TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING")) {
        LDBG("Runtime pitch versioning disabled: " << *op);
        return;
      }
      // A load in a loop is recorded with its nest (versionOnRuntimePitch).
      if (inLoop) {
        runtimePitchLoads.push_back({op, runtimeStride, elemBytes, rowBytes,
                                     pitchDim, mode, flattenLoop});
        return;
      }
      recordRuntimePitchArgument(runtimeStride, elemBytes, rowBytes,
                                 ttgi::get2DBlockIOPitchAlignment(op));
    }

    const StringRef blockIOAttrName =
        ttgi::TritonIntelGPUDialect::getBlockIOAttrName();
    if (isRowMajor)
      op->setAttr(blockIOAttrName,
                  StringAttr::get(
                      op.getContext(),
                      ttgi::stringifyBlockIOMode(ttgi::BlockIOMode::RowMajor)));
    if (isColMajor)
      op->setAttr(blockIOAttrName,
                  StringAttr::get(op.getContext(),
                                  ttgi::stringifyBlockIOMode(
                                      ttgi::BlockIOMode::ColumnMajor)));
    if (flattenLoop)
      flattenLoop->removeAttr("tt.flatten");
  }

  /// Divisibility cannot rule out a runtime stride of 0 (e.g. from `expand`),
  /// a negative one, one past the 24-bit pitch field or one narrower than the
  /// tile row. So the pitches of the loads in \p loads are checked when the
  /// kernel runs, once, before the loop nest the loads are in: one flag says
  /// whether every pitch the nest uses is valid, and the outermost loop is
  /// versioned on it:
  /// `scf.if (flag) { nest } else { copy of the nest without ttig.block_io on
  /// those loads }`. There is one copy per nest and no check inside a loop.
  /// The copy is a separate nest, so its loads keep the layout they would
  /// have without the attribute.
  ///
  /// A stride defined before the nest takes one scalar check. For a stride
  /// defined in the nest, a loop built before the nest computes its values
  /// ahead of time and checks each one (buildPitchInspector). When it can't
  /// (the nest stores, so the stride's values may change while it runs, or
  /// the stride is defined under an `scf.if`), the load's nest is the
  /// outermost loop inside the loop that defines the stride, as for an
  /// `scf.while` below. A load whose pitch can't be checked before a loop is
  /// left without `ttig.block_io`.
  ///
  /// The values of a stride defined in an `scf.while` can't be computed
  /// ahead of time, so the nest of such a load is the outermost loop inside
  /// that `scf.while` (a grouped GEMM reads each problem's strides in a
  /// `while` over its tiles, around the K loop): the check and the `scf.if`
  /// then sit in the `scf.while` body, before the `scf.for` nest.
  static void versionOnRuntimePitch(ArrayRef<RuntimePitchLoad> loads) {
    // Group the loads by the outermost loop around them, not going past a
    // loop other than an `scf.for` that the stride is defined in.
    llvm::MapVector<Operation *, SmallVector<const RuntimePitchLoad *>> nests;
    for (const RuntimePitchLoad &load : loads) {
      Operation *root = nullptr;
      for (Operation *p = load.load->getParentOp(); p; p = p->getParentOp()) {
        if (!isa<LoopLikeOpInterface>(p))
          continue;
        if (!isa<scf::ForOp>(p) && !isDefinedOutside(p, load.stride))
          break;
        root = p;
      }
      if (!root) {
        LDBG("Runtime pitch can't be checked before a loop: " << *load.load);
        continue;
      }
      nests[root].push_back(&load);
    }
    // Outer nests first: a nest inside a versioned one is left alone, as the
    // copy of the outer nest would hold its stamped loads with no check.
    SmallVector<Operation *> roots;
    for (auto &entry : nests)
      roots.push_back(entry.first);
    auto depth = [](Operation *op) {
      unsigned d = 0;
      for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
        ++d;
      return d;
    };
    llvm::stable_sort(roots, [&](Operation *lhs, Operation *rhs) {
      return depth(lhs) < depth(rhs);
    });

    struct VersionedNest {
      Operation *root;
      Value flag;
      SmallVector<Operation *> loads;
      /// `tt.flatten` loops to drop from the nest (not from its copy).
      SmallVector<Operation *> flattenLoops;
    };
    // Build every flag before versioning any nest: a stride may be the result
    // of another versioned nest, and replacing that nest's uses then updates
    // the check, where a saved stride value would not be.
    SmallVector<VersionedNest> versioned;
    // Loads whose stride is defined in their nest but whose values the
    // inspector can't compute ahead of it, by the outermost loop around the
    // load that the stride is defined outside of.
    llvm::MapVector<Operation *, SmallVector<const RuntimePitchLoad *>>
        fallbacks;
    auto versionNest = [&](Operation *root,
                           ArrayRef<const RuntimePitchLoad *> nestLoads,
                           bool isFallback) {
      // A nest inside a versioned one is left alone, as the copy of the outer
      // nest would hold its stamped loads with no check. A fallback root can
      // also hold a nest versioned before it: that nest's copy would keep the
      // root's stamped loads, and the root's copy would then run them with
      // both checks failed.
      if (llvm::any_of(versioned, [&](const VersionedNest &other) {
            return other.root->isProperAncestor(root) ||
                   root->isProperAncestor(other.root);
          })) {
        LDBG(
            "Nest inside or around a versioned nest, not versioned: " << *root);
        return;
      }
      OpBuilder builder(root);
      Location loc = root->getLoc();
      VersionedNest nest{root, Value(), {}, {}};
      std::optional<bool> nestWrites;
      // The check of each distinct pitch, null if it can't be built.
      llvm::MapVector<std::tuple<Value, unsigned, int64_t>, Value> checks;
      for (const RuntimePitchLoad *load : nestLoads) {
        auto [it, inserted] = checks.try_emplace(
            std::make_tuple(load->stride, load->elemBytes, load->rowBytes));
        if (inserted) {
          Value check;
          if (isDefinedOutside(root, load->stride)) {
            check = ttgi::materializeRuntimePitchCheck(
                builder, loc, load->stride, load->elemBytes, load->rowBytes,
                ttgi::get2DBlockIOPitchAlignment(root));
          } else {
            if (!nestWrites)
              nestWrites = writesMemory(root);
            check = buildPitchInspector(builder, root, load->stride,
                                        load->elemBytes, load->rowBytes,
                                        *nestWrites);
          }
          it->second = check;
          if (check)
            nest.flag = nest.flag ? arith::AndIOp::create(builder, loc,
                                                          nest.flag, check)
                                  : check;
        }
        if (!it->second) {
          Operation *inner = isFallback ? nullptr : innerNest(*load);
          if (inner) {
            LDBG("Runtime pitch checked in the loop that defines it: "
                 << *load->load);
            fallbacks[inner].push_back(load);
          } else {
            LDBG("Runtime pitch can't be checked before the loop nest: "
                 << *load->load);
          }
          continue;
        }
        MLIRContext *ctx = load->load->getContext();
        load->load->setAttr(
            ttgi::TritonIntelGPUDialect::getBlockIOAttrName(),
            StringAttr::get(ctx, ttgi::stringifyBlockIOMode(load->mode)));
        load->load->setAttr(
            ttgi::TritonIntelGPUDialect::getBlockIOCheckedPitchDimAttrName(),
            IntegerAttr::get(IntegerType::get(ctx, 32), load->pitchDim));
        if (load->flattenLoop)
          nest.flattenLoops.push_back(load->flattenLoop);
        nest.loads.push_back(load->load);
      }
      if (!nest.flag)
        return;
      // Record the kernel arguments the nest's pitches are for the launcher
      // (recordRuntimePitchArgument), unless the nest also checks a pitch that
      // is not one: a variant would keep the check of that pitch, and so the
      // copy of the nest, and its compile would buy little. A pitch this nest
      // doesn't check (one loaded in an inner while loop belongs to another
      // nest; one in the outer loop of a nest that stores has no check here)
      // is not seen, so a variant can still keep a check and a copy for it.
      auto isChecked = [](const auto &entry) {
        return entry.second != nullptr;
      };
      if (llvm::all_of(llvm::make_filter_range(checks, isChecked),
                       [](const auto &entry) {
                         return getKernelArgument(std::get<0>(entry.first)) !=
                                nullptr;
                       }))
        for (const auto &entry : checks)
          recordRuntimePitchArgument(
              std::get<0>(entry.first), std::get<1>(entry.first),
              std::get<2>(entry.first), ttgi::get2DBlockIOPitchAlignment(root));
      versioned.push_back(std::move(nest));
    };
    for (Operation *root : roots)
      versionNest(root, nests[root], /*isFallback=*/false);
    // A load the inspector couldn't cover takes, as for a stride defined in
    // an `scf.while`, the outermost loop inside the loop that defines the
    // stride: one scalar check per iteration of that loop, in its body.
    SmallVector<Operation *> fallbackRoots;
    for (auto &entry : fallbacks)
      fallbackRoots.push_back(entry.first);
    llvm::stable_sort(fallbackRoots, [&](Operation *lhs, Operation *rhs) {
      return depth(lhs) < depth(rhs);
    });
    for (Operation *root : fallbackRoots)
      versionNest(root, fallbacks[root], /*isFallback=*/true);

    for (VersionedNest &nest : versioned) {
      Operation *root = nest.root;
      Location loc = root->getLoc();
      OpBuilder builder(root);
      auto ifOp =
          scf::IfOp::create(builder, loc, root->getResultTypes(), nest.flag,
                            /*withElseRegion=*/true);
      if (root->getNumResults())
        builder.setInsertionPointToStart(ifOp.elseBlock());
      else
        builder.setInsertionPoint(ifOp.elseBlock()->getTerminator());
      IRMapping mapping;
      Operation *copy = builder.clone(*root, mapping);
      if (root->getNumResults())
        scf::YieldOp::create(builder, loc, copy->getResults());
      for (Operation *load : nest.loads) {
        Operation *copyLoad = mapping.lookup(load);
        copyLoad->removeAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
        copyLoad->removeAttr(
            ttgi::TritonIntelGPUDialect::getBlockIOCheckedPitchDimAttrName());
      }
      // The copy has no stamped load, so it keeps `tt.flatten` and is fused
      // as on main.
      for (Operation *loop : nest.flattenLoops)
        loop->removeAttr("tt.flatten");
      root->replaceAllUsesWith(ifOp.getResults());
      if (root->getNumResults()) {
        root->moveBefore(ifOp.thenBlock(), ifOp.thenBlock()->end());
        builder.setInsertionPointToEnd(ifOp.thenBlock());
        scf::YieldOp::create(builder, loc, root->getResults());
      } else {
        root->moveBefore(ifOp.thenBlock()->getTerminator());
      }
      LDBG("Versioned on runtime pitch: " << ifOp);
    }
  }

  /// The outermost loop around \p load that its stride is defined outside
  /// of, or null: where the pitch of a stride defined in the load's nest can
  /// be checked when the inspector can't run.
  static Operation *innerNest(const RuntimePitchLoad &load) {
    Operation *inner = nullptr;
    for (Operation *p = load.load->getParentOp(); p; p = p->getParentOp()) {
      if (!isa<LoopLikeOpInterface>(p))
        continue;
      if (!isDefinedOutside(p, load.stride))
        break;
      inner = p;
    }
    return inner;
  }

  /// Whether \p value is defined outside \p root.
  static bool isDefinedOutside(Operation *root, Value value) {
    Operation *def = value.getDefiningOp();
    Block *block =
        def ? def->getBlock() : cast<BlockArgument>(value).getOwner();
    return !root->isAncestor(block->getParentOp());
  }

  /// Whether an op in \p root may write memory: any op with a memory effect
  /// other than a load.
  static bool writesMemory(Operation *root) {
    return root
        ->walk([](Operation *op) {
          return op->getNumRegions() != 0 ||
                         isa<tt::LoadOp, tt::DescriptorLoadOp>(op) ||
                         isMemoryEffectFree(op)
                     ? WalkResult::advance()
                     : WalkResult::interrupt();
        })
        .wasInterrupted();
  }

  /// The inspector for a pitch whose \p stride is defined inside the loop nest
  /// \p root: build, at \p builder (before the nest), a copy of the `scf.for`
  /// loops around the stride's definition that holds only the ops the stride
  /// is computed from, and return an i1 that is true if the pitch is valid
  /// (see ttgi::materializeRuntimePitchCheck) in every iteration.
  ///
  /// Returns null, building nothing, if the values can't be computed ahead of
  /// time: the stride or a loop bound depends on a value carried from one
  /// iteration to the next, on an op with a region, on an op under anything
  /// but `scf.for` loops (an `scf.if`, an `scf.while`), on an op with a side
  /// effect, or on a load if the nest may write memory (\p nestWrites).
  static Value buildPitchInspector(OpBuilder &builder, Operation *root,
                                   Value stride, unsigned elemBytes,
                                   int64_t rowBytes, bool nestWrites) {
    unsigned pitchAlignment = ttgi::get2DBlockIOPitchAlignment(root);
    SmallPtrSet<Operation *, 16> slice;
    SmallPtrSet<Operation *, 4> loops;
    SmallVector<Value> worklist{stride};
    DenseSet<Value> seen;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (isDefinedOutside(root, value) || !seen.insert(value).second)
        continue;
      if (seen.size() > 64)
        return {};
      Operation *def = value.getDefiningOp();
      Operation *parent =
          def ? def->getParentOp()
              : cast<BlockArgument>(value).getOwner()->getParentOp();
      // The loops from the definition up to the nest are copied, so their
      // bounds are needed too.
      for (Operation *p = parent;; p = p->getParentOp()) {
        auto forOp = dyn_cast<scf::ForOp>(p);
        if (!forOp)
          return {};
        if (loops.insert(p).second)
          worklist.append(
              {forOp.getLowerBound(), forOp.getUpperBound(), forOp.getStep()});
        if (p == root)
          break;
      }
      if (!def) {
        if (value != cast<scf::ForOp>(parent).getInductionVar())
          return {};
        continue;
      }
      if (def->getNumRegions() != 0)
        return {};
      auto load = dyn_cast<tt::LoadOp>(def);
      bool isScalarLoad = load && !load.getIsVolatile() &&
                          !isa<RankedTensorType>(load.getType()) && !nestWrites;
      if (!isScalarLoad && !isMemoryEffectFree(def))
        return {};
      slice.insert(def);
      llvm::append_range(worklist, def->getOperands());
    }

    // Every op of the slice dominates the stride, so the loops are the ones
    // around its definition, here outermost first.
    SmallVector<scf::ForOp> chain;
    for (Operation *p =
             stride.getDefiningOp()
                 ? stride.getDefiningOp()->getParentOp()
                 : cast<BlockArgument>(stride).getOwner()->getParentOp();
         ; p = p->getParentOp()) {
      chain.push_back(cast<scf::ForOp>(p));
      if (p == root)
        break;
    }
    std::reverse(chain.begin(), chain.end());

    Location loc = root->getLoc();
    IRMapping mapping;
    std::function<Value(OpBuilder &, unsigned, Value)> buildLoop =
        [&](OpBuilder &b, unsigned level, Value flag) -> Value {
      scf::ForOp orig = chain[level];
      return scf::ForOp::create(
                 b, loc, mapping.lookupOrDefault(orig.getLowerBound()),
                 mapping.lookupOrDefault(orig.getUpperBound()),
                 mapping.lookupOrDefault(orig.getStep()), ValueRange{flag},
                 [&](OpBuilder &body, Location, Value iv, ValueRange args) {
                   mapping.map(orig.getInductionVar(), iv);
                   for (Operation &op : *orig.getBody())
                     if (slice.contains(&op))
                       body.clone(op, mapping);
                   Value valid;
                   if (level + 1 < chain.size()) {
                     valid = buildLoop(body, level + 1, args[0]);
                   } else {
                     Value check = ttgi::materializeRuntimePitchCheck(
                         body, loc, mapping.lookupOrDefault(stride), elemBytes,
                         rowBytes, pitchAlignment);
                     valid = arith::AndIOp::create(body, loc, args[0], check);
                   }
                   scf::YieldOp::create(body, loc, valid);
                 },
                 orig.getUnsignedCmp())
          .getResult(0);
    };
    Value allValid =
        arith::ConstantOp::create(builder, loc, builder.getBoolAttr(true));
    return buildLoop(builder, 0, allValid);
  }

  /// Whether a dot operand load \p op that only its narrow constant pitch
  /// keeps from block IO is marked as no layout anchor (#9184).
  static bool narrowPitchMarkerApplies(Operation *op) {
    // Operand A: on every target, for a dot with or without DPAS.
    if (feedsDotOperandA(op))
      return true;
    // Operand B: only for a dot without DPAS in a kernel that can run with
    // 512 GRFs.
    return ttgi::canRunWith512GRFs(op) && !feedsDpasDot(op);
  }

  /// Whether the result of \p op has the layout of operand A of a dot, or
  /// reaches operand A of a `tt.dot` or `tt.dot_scaled` as in
  /// feedsDotOperand.
  static bool feedsDotOperandA(Operation *op) {
    auto isA = [](Type type) {
      auto tensorTy = dyn_cast<RankedTensorType>(type);
      if (!tensorTy)
        return false;
      auto dotOperand =
          dyn_cast<ttg::DotOperandEncodingAttr>(tensorTy.getEncoding());
      return dotOperand && dotOperand.getOpIdx() == 0;
    };
    if (llvm::any_of(op->getResultTypes(), isA))
      return true;
    SmallVector<Value> worklist(op->getResults());
    SmallPtrSet<Operation *, 8> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        if (isa<tt::DotOp, tt::DotScaledOp>(user)) {
          if (use.getOperandNumber() == 0)
            return true;
          continue;
        }
        if (llvm::any_of(user->getResultTypes(), isA))
          return true;
        if (!isa<ttg::ConvertLayoutOp, tt::FpToFpOp, ttg::Fp4ToFpOp,
                 tt::TransOp>(user) &&
            !user->hasTrait<OpTrait::Elementwise>())
          continue;
        if (visited.insert(user).second)
          llvm::append_range(worklist, user->getResults());
      }
    }
    return false;
  }

  /// Whether a dot that \p op feeds (see feedsDotOperand) is lowered to
  /// DPAS.
  static bool feedsDpasDot(Operation *op) {
    auto isDpas = [](Type type) {
      auto tensorTy = dyn_cast<RankedTensorType>(type);
      if (!tensorTy)
        return false;
      Attribute encoding = tensorTy.getEncoding();
      if (auto dotOperand =
              dyn_cast_or_null<ttg::DotOperandEncodingAttr>(encoding))
        encoding = dotOperand.getParent();
      return isa_and_nonnull<ttgi::DpasEncodingAttr>(encoding);
    };
    if (llvm::any_of(op->getResultTypes(), isDpas))
      return true;
    SmallVector<Value> worklist(op->getResults());
    SmallPtrSet<Operation *, 8> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        if (isa<tt::DotOp, tt::DotScaledOp>(user)) {
          if (use.getOperandNumber() < 2 &&
              llvm::any_of(user->getResultTypes(), isDpas))
            return true;
          continue;
        }
        if (llvm::any_of(user->getResultTypes(), isDpas))
          return true;
        if (!isa<ttg::ConvertLayoutOp, tt::FpToFpOp, ttg::Fp4ToFpOp,
                 tt::TransOp>(user) &&
            !user->hasTrait<OpTrait::Elementwise>())
          continue;
        if (visited.insert(user).second)
          llvm::append_range(worklist, user->getResults());
      }
    }
    return false;
  }

  /// Whether the result of \p op has a dot operand layout, or reaches an A or
  /// B operand of a `tt.dot` or `tt.dot_scaled` through layout converts,
  /// `tt.fp_to_fp`, `ttg.fp4_to_fp` (AccelerateMatmul puts one between an fp4
  /// operand load and the dot when it upcasts the operand), `tt.trans` and
  /// elementwise ops.
  static bool feedsDotOperand(Operation *op) {
    // Already in a dot operand layout.
    if (llvm::any_of(op->getResultTypes(), [](Type type) {
          auto tensorTy = dyn_cast<RankedTensorType>(type);
          return tensorTy &&
                 isa<ttg::DotOperandEncodingAttr>(tensorTy.getEncoding());
        }))
      return true;
    SmallVector<Value> worklist(op->getResults());
    SmallPtrSet<Operation *, 8> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        if (isa<tt::DotOp, tt::DotScaledOp>(user)) {
          if (use.getOperandNumber() < 2)
            return true;
          continue;
        }
        if (!isa<ttg::ConvertLayoutOp, tt::FpToFpOp, ttg::Fp4ToFpOp,
                 tt::TransOp>(user) &&
            !user->hasTrait<OpTrait::Elementwise>())
          continue;
        if (visited.insert(user).second)
          llvm::append_range(worklist, user->getResults());
      }
    }
    return false;
  }

  /// Whether everything materializeRuntimePitchCheck checks at run time holds
  /// for every value of \p stride. Either the launcher states it on the
  /// kernel argument the stride is (isPitchValidAtLaunch), or it follows from
  /// what the kernel says: its alignment (the target's,
  /// `pitchAlignment`), from the pointer's divisibility along \p pitchDim
  /// (`tl.multiple_of`, as main accepts it), and its range, from the integer
  /// range analysis (`tl.assume`): at least the tile row (and 64 bytes), at
  /// most the 24-bit pitch field.
  ///
  /// The range analysis runs on the whole module, so \p getSolver is only
  /// called once the alignment is proven.
  static bool
  isPitchProvenValid(llvm::function_ref<const DataFlowSolver *()> getSolver,
                     const tt::AxisInfo &axisInfo, Value stride,
                     unsigned elemBytes, int64_t rowBytes, unsigned pitchDim,
                     unsigned pitchAlignment) {
    if (isPitchValidAtLaunch(stride, elemBytes, rowBytes, pitchAlignment))
      return true;
    if (axisInfo.getDivisibility(pitchDim) % pitchAlignment != 0)
      return false;
    const DataFlowSolver *solver = getSolver();
    if (!solver)
      return false;
    std::optional<ConstantIntRanges> range =
        tt::intel::collectRange(*solver, stride);
    if (!range)
      return false;
    PitchStrideLimits limits =
        getPitchStrideLimits(elemBytes, rowBytes, pitchAlignment);
    return range->smin().getSExtValue() >= limits.min &&
           range->smax().getSExtValue() <= limits.max;
  }

  /// What a valid pitch asks of the stride, in elements: at least \p min, at
  /// most \p max and a multiple of \p multiple.
  struct PitchStrideLimits {
    int64_t min;
    int64_t max;
    int64_t multiple;
  };

  static PitchStrideLimits getPitchStrideLimits(unsigned elemBytes,
                                                int64_t rowBytes,
                                                unsigned pitchAlignment) {
    int64_t minPitch = std::max(ttgi::kMinBlockPitchBytes, rowBytes);
    int64_t elem = elemBytes;
    int64_t alignment = pitchAlignment;
    int64_t min = llvm::divideCeil(minPitch, elem);
    return {min, ttgi::kMaxBlockPitchBytes / elem,
            alignment / std::gcd(alignment, elem)};
  }

  /// The kernel argument \p stride is, looking through casts that keep the
  /// value of a stride within the limits above (extensions, and an
  /// `index_cast` that does not narrow) and through `tt.annotate` (a hint such
  /// as `tl.multiple_of` on the argument); null if it is anything else, an
  /// argument of another function, or one narrower than 32 bits.
  static BlockArgument getKernelArgument(Value stride) {
    while (Operation *def = stride.getDefiningOp()) {
      if (!isa<tt::AnnotateOp>(def) && !tt::intel::isWideningCast(def))
        return nullptr;
      stride = def->getOperand(0);
    }
    auto arg = dyn_cast<BlockArgument>(stride);
    if (!arg)
      return nullptr;
    // Only an argument of the kernel itself is a launch argument: the
    // arguments of a function it calls are numbered in that function.
    auto func = dyn_cast<tt::FuncOp>(arg.getOwner()->getParentOp());
    if (!func || !func.isPublic() || arg.getOwner() != &func.front())
      return nullptr;
    // The launcher checks the Python integer. An argument of at least 32
    // bits holds every valid stride (at most 2^24) as it is, whatever its
    // signedness; a narrower one may hold another value.
    auto type = dyn_cast<IntegerType>(arg.getType());
    if (!type || type.getWidth() < 32)
      return nullptr;
    return arg;
  }

  /// Whether the launcher states, on the kernel argument \p stride is, a
  /// range and a divisor that make its pitch valid (see
  /// `ttig.launch_min` in the dialect): it checks them on each launch, and
  /// runs this kernel only if they hold.
  static bool isPitchValidAtLaunch(Value stride, unsigned elemBytes,
                                   int64_t rowBytes, unsigned pitchAlignment) {
    BlockArgument arg = getKernelArgument(stride);
    if (!arg)
      return false;
    auto func = cast<tt::FuncOp>(arg.getOwner()->getParentOp());
    auto fact = [&](StringRef name) -> std::optional<int64_t> {
      auto attr = func.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), name);
      return attr ? std::optional<int64_t>(attr.getInt()) : std::nullopt;
    };
    std::optional<int64_t> min =
        fact(ttgi::TritonIntelGPUDialect::getLaunchMinAttrName());
    std::optional<int64_t> max =
        fact(ttgi::TritonIntelGPUDialect::getLaunchMaxAttrName());
    std::optional<int64_t> multiple =
        fact(ttgi::TritonIntelGPUDialect::getLaunchMultipleOfAttrName());
    if (!min || !max || !multiple || *multiple <= 0)
      return false;
    PitchStrideLimits limits =
        getPitchStrideLimits(elemBytes, rowBytes, pitchAlignment);
    return *min >= limits.min && *max <= limits.max && *min <= *max &&
           *multiple % limits.multiple == 0;
  }

  /// Record, on the module, what the kernel argument \p stride is (if it is
  /// one) must satisfy for its pitch to be valid: the launcher reads it
  /// (`ttig.runtime_pitch_args`) and, for a launch whose arguments satisfy
  /// it, compiles and runs a variant of the kernel that states it
  /// (isPitchValidAtLaunch), so with no check of this pitch. The argument of
  /// a load in a loop is recorded only if every pitch its nest checks is a
  /// recorded one. A pitch loaded from memory that the nest's checks don't
  /// see (e.g. in an inner while loop) is still checked in the variant, which
  /// then keeps the fallback copy of the loop nest for it.
  static void recordRuntimePitchArgument(Value stride, unsigned elemBytes,
                                         int64_t rowBytes,
                                         unsigned pitchAlignment) {
    BlockArgument arg = getKernelArgument(stride);
    if (!arg)
      return;
    auto mod = arg.getOwner()->getParentOp()->getParentOfType<ModuleOp>();
    StringRef name = ttgi::TritonIntelGPUDialect::getRuntimePitchArgsAttrName();
    // Flat (argument, min, max, multiple) entries, one per argument.
    SmallVector<int64_t> entries;
    if (auto attr = mod->getAttrOfType<DenseI64ArrayAttr>(name))
      llvm::append_range(entries, attr.asArrayRef());
    PitchStrideLimits limits =
        getPitchStrideLimits(elemBytes, rowBytes, pitchAlignment);
    int64_t argNo = arg.getArgNumber();
    size_t idx = 0;
    for (; idx < entries.size(); idx += 4)
      if (entries[idx] == argNo)
        break;
    if (idx == entries.size()) {
      entries.append({argNo, limits.min, limits.max, limits.multiple});
    } else {
      entries[idx + 1] = std::max(entries[idx + 1], limits.min);
      entries[idx + 2] = std::min(entries[idx + 2], limits.max);
      entries[idx + 3] = std::lcm(entries[idx + 3], limits.multiple);
    }
    mod->setAttr(name, DenseI64ArrayAttr::get(mod.getContext(), entries));
  }

  /// Whether the offsets of \p ptr may be computed through an op that carries
  /// a `tt.contiguity` hint (`tl.max_contiguous`). The analysis takes such a
  /// hint as is, while the hinted offsets may not be contiguous (triton_kernels
  /// hints `offs % M`, which wraps in the last block).
  ///
  /// The walk follows `scf.for` iteration arguments and results, and `scf.if`
  /// results, to the values that reach them. Any other block argument or
  /// region result (an `scf.while` one, say) counts as hinted.
  static bool hasContiguityHint(Value ptr) {
    SmallVector<Value> worklist{ptr};
    SmallPtrSet<Value, 16> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (!isa<RankedTensorType>(value.getType()) ||
          !visited.insert(value).second)
        continue;
      if (auto arg = dyn_cast<BlockArgument>(value)) {
        Operation *parent = arg.getOwner()->getParentOp();
        if (isa<FunctionOpInterface>(parent))
          continue;
        auto forOp = dyn_cast<scf::ForOp>(parent);
        if (!forOp)
          return true;
        if (arg.getArgNumber() < forOp.getNumInductionVars())
          continue;
        unsigned idx = arg.getArgNumber() - forOp.getNumInductionVars();
        worklist.push_back(forOp.getInitArgs()[idx]);
        worklist.push_back(forOp.getYieldedValues()[idx]);
        continue;
      }
      Operation *def = value.getDefiningOp();
      if (def->getDiscardableAttr("tt.contiguity"))
        return true;
      if (def->getNumRegions() != 0) {
        unsigned idx = cast<OpResult>(value).getResultNumber();
        if (auto forOp = dyn_cast<scf::ForOp>(def)) {
          worklist.push_back(forOp.getInitArgs()[idx]);
          worklist.push_back(forOp.getYieldedValues()[idx]);
        } else if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
          worklist.push_back(ifOp.thenYield().getOperand(idx));
          worklist.push_back(ifOp.elseYield().getOperand(idx));
        } else {
          return true;
        }
        continue;
      }
      llvm::append_range(worklist, def->getOperands());
    }
    return false;
  }

  /// Whether the runtime stride along \p dim, as `StrideInfo` names it, can
  /// give a pitch LowerTo2DBlockLoad accepts, i.e. whether a tile row is wide
  /// enough for a runtime pitch.
  ///
  /// The pitch itself (its alignment, and that it is not zero, e.g.
  /// from `expand`, negative, too large or narrower than the tile row) is
  /// proven at compile time (isPitchProvenValid) or checked when the kernel
  /// runs: before the loop nest the load is in (versionOnRuntimePitch), or by
  /// LowerTo2DBlockLoad for a load outside any loop. The prefetch lowering
  /// checks it too, and with an invalid pitch issues each prefetch with a
  /// dummy pitch, out of bounds.
  ///
  /// Only reached for dot operand loads: a store (whose 2D block lowering
  /// needs a constant pitch) has no result to feed a dot.
  static bool isRuntimeStridePitchSupported(tt::intel::StrideInfo *strideInfo,
                                            unsigned dim,
                                            unsigned elemSizeInBytes,
                                            int64_t rowElems,
                                            unsigned pitchAlignment) {
    Value stride = strideInfo ? strideInfo->getStrideValue(dim) : Value();
    if (!stride)
      return false;
    // What materializeRuntimePitchCheck can check.
    auto intTy = dyn_cast<IntegerType>(stride.getType());
    if (!stride.getType().isIndex() && (!intTy || intTy.getWidth() > 64))
      return false;
    return ttgi::isBlockPitchSupported(std::nullopt, /*hasRuntimeStride=*/true,
                                       rowElems * elemSizeInBytes,
                                       pitchAlignment);
  }

  /// A 2D block message carries a single predicate for the whole tile, so
  /// `getBlockIOTileSize` clamps the tile to the mask's constancy along each
  /// tensor dimension. Return false when the mask of \p op cannot support a
  /// tile spanning more than one element in one of the two innermost dims: the
  /// clamp then degenerates the tile to a single row (or rejects it outright in
  /// the lowering), and the load is served better by the predicated-load path
  /// in its coalesced layout.
  ///
  /// Marking such an op block-I/O capable is not merely useless but harmful:
  /// RemoveLayoutConversions de-anchors the load into a dot-operand layout on
  /// the promise of a wide block tile that the clamp then withholds, so the
  /// operand is reassembled from one hardware message per row plus a shuffle
  /// per element.
  ///
  /// A mask whose bound is an opaque runtime scalar — e.g. the per-group token
  /// count in a grouped GEMM, `offs_am < tl.load(offsets_ptr + g)` — has
  /// constancy 1 along the M dim, because the compare visitor can only derive
  /// constancy from the divisibility of both sides.
  ///
  /// For a `tt::LoadOp`, such a mask may still be a
  /// `ttgi::matchBoundaryCheckMask` pattern, whose bounds LowerTo2DBlockLoad
  /// turns into the message's own `base_height`/`base_width` clamps, so permit
  /// block IO here too.
  /// `contiguousDim`/`strideInfo` must match what LowerTo2DBlockLoad later
  /// uses, or stamping `ttig.block_io` here de-anchors the load without it
  /// gaining a real 2D block read. For the same reason the bypass is skipped
  /// when LowerTo2DBlockLoad would reject the row pitch
  /// (`ttgi::isBlockPitchSupported`) or the column bound's granularity
  /// (`ttgi::colLimitIsHWCompatible`). A `tt::StoreOp` is also permitted along
  /// a dim of constancy below 2 where its mask's bound lets
  /// StoreOpToBlockIOConversion clamp the surface instead
  /// (`ttgi::matchStoreBoundaryClamp`); the lowering may still refuse.
  /// Packed-load alignment is also checked after tile selection: a
  /// compensated d64 base or offset X must remain representable in packed
  /// elements.
  template <typename OpType>
  bool maskPermitsBlockTile(OpType op,
                            tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                            tt::intel::StrideInfo *strideInfo, unsigned rank,
                            std::optional<unsigned> contiguousDim) const {
    Value mask = op.getMask();
    if (!mask || matchPattern(mask, m_One()))
      return true;

    if constexpr (std::is_same_v<OpType, tt::LoadOp>) {
      if (rank >= 2 && contiguousDim) {
        auto maskTy = cast<RankedTensorType>(mask.getType());
        unsigned pitchDim = (*contiguousDim == rank - 1) ? rank - 2 : rank - 1;
        bool pitchDimIsBroadcast =
            strideInfo && strideInfo->getStride(pitchDim) == 0;
        if (std::optional<ttgi::BoundaryMaskInfo> boundary =
                ttgi::matchBoundaryCheckMask(mask, op.getOther(),
                                             maskTy.getShape(), *contiguousDim,
                                             pitchDimIsBroadcast, op)) {
          // Skip the bypass if LowerTo2DBlockLoad would reject the pitch.
          unsigned elemBits = getIntOrFloatOrPtrBitWidth(
              cast<tt::PointerType>(
                  cast<RankedTensorType>(op.getPtr().getType())
                      .getElementType())
                  .getPointeeType());
          int64_t stride = strideInfo ? strideInfo->getStride(pitchDim) : -1;
          bool pitchOk = ttgi::isBlockPitchSupported(
              stride >= 0 ? std::optional<int64_t>(stride * elemBits / 8)
                          : std::nullopt,
              strideInfo && strideInfo->getStrideValue(pitchDim),
              maskTy.getDimSize(*contiguousDim) * elemBits / 8,
              ttgi::get2DBlockIOPitchAlignment(op));
          bool colOk = ttgi::colLimitIsHWCompatible(*boundary, axisInfoAnalysis,
                                                    elemBits);
          if (pitchOk && colOk) {
            LDBG("Mask is a boundary-check pattern; permitting block IO for: "
                 << op);
            return true;
          }
          LDBG("Boundary-check mask, but LowerTo2DBlockLoad would reject the "
               << (pitchOk ? "column bound" : "pitch")
               << "; skip the bypass for: " << op);
        }
      }
    }

    const tt::AxisInfo *maskAxisInfo = axisInfoAnalysis.getAxisInfo(mask);
    if (!maskAxisInfo) {
      LDBG("No axis info for mask, skip block IO attribute");
      return false;
    }

    // Mirrors getBlockIOTileSize, which rejects a non-power-of-2 constancy
    // outright and clamps each tile dimension to the constancy along it.
    for (unsigned dim : {rank - 2, rank - 1}) {
      int64_t constancy = maskAxisInfo->getConstancy(dim);
      if constexpr (std::is_same_v<OpType, tt::StoreOp>) {
        if (constancy < 2 && contiguousDim &&
            isStoreSurfaceClamped(op, dim, axisInfoAnalysis, strideInfo, rank,
                                  *contiguousDim)) {
          LDBG("Mask constancy along dim "
               << dim << " is " << constancy
               << ", but the store's surface is clamped along it");
          continue;
        }
      }
      if (constancy < 2 || !llvm::isPowerOf2_64(constancy)) {
        LDBG("Mask constancy along dim " << dim << " is " << constancy
                                         << ", which degenerates the 2D block "
                                            "tile; skip block IO attribute");
        return false;
      }
    }
    return true;
  }

  /// Whether the mask and constant pitch of \p op let
  /// StoreOpToBlockIOConversion clamp its surface along \p dim. The lowering
  /// still checks the tile in the store's final layout, unknown here, and may
  /// refuse.
  static bool
  isStoreSurfaceClamped(tt::StoreOp op, unsigned dim,
                        tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                        tt::intel::StrideInfo *strideInfo, unsigned rank,
                        unsigned contiguousDim) {
    if (rank != 2)
      return false;
    unsigned pitchDim = (contiguousDim == rank - 1) ? rank - 2 : rank - 1;
    int64_t stride = strideInfo ? strideInfo->getStride(pitchDim) : -1;
    unsigned elemBits = getIntOrFloatOrPtrBitWidth(
        cast<RankedTensorType>(op.getValue().getType()).getElementType());
    std::optional<int64_t> pitchBytes;
    if (stride > 0)
      pitchBytes = stride * elemBits / 8;
    if (!ttgi::isBlockPitchSupported(pitchBytes, /*hasRuntimeStride=*/false, 0,
                                     ttgi::get2DBlockIOPitchAlignment(op)))
      return false;
    ttgi::StoreBoundaryClamp clamp = ttgi::matchStoreBoundaryClamp(
        op, contiguousDim, pitchBytes, axisInfoAnalysis);
    return dim == contiguousDim ? clamp.col.has_value() : clamp.row.has_value();
  }

  /// Look through cast wrappers (index_cast, extui, extsi, trunci, etc.)
  /// to find the underlying arithmetic operation.
  /// NOTE: BlockIOUtils.cpp has a stricter twin (`lookThroughCasts` /
  /// `matchBaseAndRange`, widening casts only) used by `matchRowLimitMask`,
  /// whose result feeds a `base_height` clamp. Keep the two in sync.
  static Value lookThroughCasts(Value val) {
    while (Operation *def = val.getDefiningOp()) {
      if (!isa<CastOpInterface>(def) || def->getNumOperands() != 1)
        break;
      val = def->getOperand(0);
    }
    return val;
  }

  /// Check whether val is a unit-stride linear index of length expectedEnd.
  /// Accepts two forms:
  ///   1. tt.make_range(0, N)
  ///   2. arith.addi(tt.splat(scalar_offset), tt.make_range(0, N))
  ///      where scalar_offset is a multiple of W (so rem/div semantics are
  ///      preserved: (offset + i) % W == i % W when offset % W == 0).
  static bool isCanonicalLinearIndex(Value val, int64_t expectedEnd,
                                     int64_t W) {
    val = lookThroughCasts(val);
    // Form 1: bare make_range.
    if (auto makeRange = val.getDefiningOp<tt::MakeRangeOp>())
      return makeRange.getStart() == 0 && makeRange.getEnd() == expectedEnd;
    // Form 2: addi(splat(offset), make_range) or addi(make_range, splat(...)).
    auto addI = val.getDefiningOp<arith::AddIOp>();
    if (!addI)
      return false;
    Value lhs = lookThroughCasts(addI.getLhs());
    Value rhs = lookThroughCasts(addI.getRhs());
    // Try both orderings.
    for (int i = 0; i < 2; ++i) {
      auto makeRange = lhs.getDefiningOp<tt::MakeRangeOp>();
      auto splatOp = rhs.getDefiningOp<tt::SplatOp>();
      if (makeRange && splatOp && makeRange.getStart() == 0 &&
          makeRange.getEnd() == expectedEnd) {
        // The splat offset must be a compile-time multiple of W for
        // rem/div correctness: (offset + i) % W == i % W when offset % W == 0.
        // We check structurally that offset = muli(_, C) where C % W == 0.
        Value scalar = splatOp.getSrc();
        if (auto mulI = scalar.getDefiningOp<arith::MulIOp>()) {
          // Check if either operand is a constant divisible by W.
          for (Value operand : {mulI.getLhs(), mulI.getRhs()}) {
            if (auto cst = getScalarConstantValue(operand))
              if (*cst % W == 0)
                return true;
          }
        }
        return false;
      }
      std::swap(lhs, rhs);
    }
    return false;
  }

  /// Extract a scalar integer constant (not tensor), looking through casts.
  static std::optional<int64_t> getScalarConstantValue(Value val) {
    val = lookThroughCasts(val);
    if (!val)
      return std::nullopt;
    auto constOp = val.getDefiningOp<arith::ConstantOp>();
    if (!constOp)
      return std::nullopt;
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
      return intAttr.getValue().getSExtValue();
    return std::nullopt;
  }

  /// Try to extract a constant integer value from a Value, looking through
  /// casts. Handles both scalar IntegerAttr and splat DenseIntElementsAttr
  /// (tensor constants like `arith.constant dense<32> : tensor<Nxi32>`).
  static std::optional<int64_t> getConstantValue(Value val) {
    // Try scalar constant first.
    if (auto scalar = getScalarConstantValue(val))
      return scalar;
    // Try splat tensor constant (e.g., arith.constant dense<32> :
    // tensor<Nxi32>).
    val = lookThroughCasts(val);
    if (!val)
      return std::nullopt;
    auto constOp = val.getDefiningOp<arith::ConstantOp>();
    if (!constOp)
      return std::nullopt;
    if (auto denseAttr = dyn_cast<DenseIntElementsAttr>(constOp.getValue())) {
      if (denseAttr.isSplat())
        return denseAttr.getSplatValue<APInt>().getSExtValue();
    }
    return std::nullopt;
  }

  /// Information extracted from a 1D strided access pattern:
  ///   offset = (idx % W) + (idx / W) * S
  struct StridedPatternInfo {
    int64_t W;          // Tile width (contiguous elements per row)
    int64_t H;          // Tile height (number of rows)
    int64_t S;          // Row stride in elements (pitch = S * elemBytes)
    unsigned numWarps;  // Number of warps in the module
    unsigned elemBits;  // Element size in bits
    unsigned elemBytes; // Element size in bytes
    Value ptr;          // The AddPtrOp result (original 1D pointer tensor)
  };

  /// Try to match a 1D strided access pattern from a pointer tensor.
  /// The pattern is: offset = (idx % W) + (idx / W) * S
  /// where W is the tile width, H = numElements / W is the tile height,
  /// and S is the row stride.
  ///
  /// \p maxPerWarpHeight is the maximum per-warp tile height allowed
  /// by the HW (8 for stores, 32 for loads).
  std::optional<StridedPatternInfo> matchStridedPattern(
      Operation *op, RankedTensorType ptrTensorTy, unsigned maxPerWarpHeight,
      tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis) const {
    // Trace pointer through tt.addptr to find the offset tensor.
    Value ptr = op->getOperand(0); // ptr is always operand 0 for Load/Store
    auto addPtrOp = ptr.getDefiningOp<tt::AddPtrOp>();
    if (!addPtrOp) {
      LDBG("Pointer not defined by tt.addptr, skip 1D reshape");
      return std::nullopt;
    }
    const tt::AxisInfo *baseInfo =
        axisInfoAnalysis.getAxisInfo(addPtrOp.getPtr());
    if (!baseInfo || baseInfo->getDivisibility(0) % baseAlignment != 0) {
      LDBG("Base is not provably " << baseAlignment << "-byte aligned");
      return std::nullopt;
    }
    Value offset = addPtrOp.getOffset();

    // Pattern-match the offset for:
    //   arith.addi(arith.remui(idx, W), arith.muli(arith.divui(idx, W), S))
    Value offsetUnwrapped = lookThroughCasts(offset);
    auto addIOp = offsetUnwrapped.getDefiningOp<arith::AddIOp>();
    if (!addIOp) {
      LDBG("Offset not defined by arith.addi, skip 1D reshape");
      return std::nullopt;
    }

    // Match (remui, muli) in either order of the addi operands.
    Value lhs = lookThroughCasts(addIOp.getLhs());
    Value rhs = lookThroughCasts(addIOp.getRhs());
    auto remOp = lhs.getDefiningOp<arith::RemUIOp>();
    auto mulOp = rhs.getDefiningOp<arith::MulIOp>();
    if (!remOp || !mulOp) {
      remOp = rhs.getDefiningOp<arith::RemUIOp>();
      mulOp = lhs.getDefiningOp<arith::MulIOp>();
    }
    if (!remOp || !mulOp) {
      LDBG("Could not match remui/muli pattern, skip 1D reshape");
      return std::nullopt;
    }

    // Extract W from remui(idx, W).
    Value remIdx = lookThroughCasts(remOp.getLhs());
    std::optional<int64_t> wVal = getConstantValue(remOp.getRhs());
    if (!wVal || *wVal <= 0) {
      LDBG("Could not extract constant W from remui, skip 1D reshape");
      return std::nullopt;
    }
    int64_t W = *wVal;

    // Match muli(divui(idx, W'), S) in either operand order.
    Value mulLhs = lookThroughCasts(mulOp.getLhs());
    Value mulRhs = lookThroughCasts(mulOp.getRhs());
    auto divOp = mulLhs.getDefiningOp<arith::DivUIOp>();
    std::optional<int64_t> sVal =
        divOp ? getConstantValue(mulRhs) : std::nullopt;
    if (!divOp || !sVal) {
      divOp = mulRhs.getDefiningOp<arith::DivUIOp>();
      sVal = divOp ? getConstantValue(mulLhs) : std::nullopt;
    }
    if (!divOp || !sVal || *sVal <= 0) {
      LDBG("Could not match divui/constant in muli, skip 1D reshape");
      return std::nullopt;
    }
    int64_t S = *sVal;

    // Verify divui uses the same index and same W constant as remui.
    Value divIdx = lookThroughCasts(divOp.getLhs());
    std::optional<int64_t> divWVal = getConstantValue(divOp.getRhs());
    if (!divWVal || *divWVal != W) {
      LDBG("divui W constant (" << (divWVal ? std::to_string(*divWVal) : "?")
                                << ") does not match remui W (" << W
                                << "), skip 1D reshape");
      return std::nullopt;
    }

    // Verify both remui and divui use the same index.
    if (remIdx != divIdx) {
      LDBG("remui and divui use different index values, skip 1D reshape");
      return std::nullopt;
    }

    // Compute H = numElements / W and verify evenly divides.
    // Bail out on dynamic shapes — getDimSize returns ShapedType::kDynamic
    // (-1), which would make subsequent divisibility and H computation
    // invalid.
    if (ShapedType::isDynamic(ptrTensorTy.getDimSize(0))) {
      LDBG("Pointer tensor has dynamic shape, skip 1D reshape");
      return std::nullopt;
    }
    int64_t numElements = ptrTensorTy.getDimSize(0);

    // Verify idx is a canonical unit-stride linear index.
    if (!isCanonicalLinearIndex(remIdx, numElements, W)) {
      LDBG("Index is not a canonical linear index of length "
           << numElements << " with W=" << W);
      return std::nullopt;
    }
    if (numElements % W != 0) {
      LDBG("numElements (" << numElements << ") not divisible by W (" << W
                           << "), skip 1D reshape");
      return std::nullopt;
    }
    int64_t H = numElements / W;

    LDBG("Detected strided pattern: W=" << W << ", H=" << H << ", S=" << S);

    // Validate HW constraints common to both loads and stores.
    Type pointeeTy =
        cast<tt::PointerType>(ptrTensorTy.getElementType()).getPointeeType();
    unsigned elemBits = getIntOrFloatOrPtrBitWidth(pointeeTy);
    unsigned elemBytes = elemBits / 8;

    // Minimum pitch is 64 bytes.
    if (S * elemBytes < 64) {
      LDBG("Pitch " << S * elemBytes << " bytes < 64, skip 1D reshape");
      return std::nullopt;
    }

    unsigned pitchAlignment = ttgi::get2DBlockIOPitchAlignment(op);
    if ((S * elemBytes) % pitchAlignment != 0) {
      LDBG("Pitch " << S * elemBytes << " bytes not " << pitchAlignment
                    << "-byte aligned, skip 1D reshape");
      return std::nullopt;
    }

    // Surface pitch is encoded in 24 bits in the 2D block IO message
    // descriptor.
    constexpr int64_t maxPitchBytes = int64_t(1) << 24;
    if (S * elemBytes > maxPitchBytes) {
      LDBG("Pitch " << S * elemBytes
                    << " bytes exceeds 24-bit HW limit, skip 1D reshape");
      return std::nullopt;
    }

    // Tile width must satisfy HW limits per element size.
    if (!ttgi::check2DBlockAddressPayloadRestriction(elemBits, W)) {
      LDBG("Tile width " << W << " invalid for " << elemBits
                         << "-bit elements, skip 1D reshape");
      return std::nullopt;
    }

    // Per-warp tile height must be in [1, maxPerWarpHeight].
    unsigned numWarps = ttg::lookupNumWarps(op);
    if (H % numWarps != 0 ||
        static_cast<unsigned>(H / numWarps) > maxPerWarpHeight) {
      LDBG("Per-warp height " << H / numWarps << " exceeds max "
                              << maxPerWarpHeight << ", skip 1D reshape");
      return std::nullopt;
    }

    return StridedPatternInfo{W, H, S, numWarps, elemBits, elemBytes, ptr};
  }

  /// Copy discardable attributes from \p src to \p dst, skipping block IO
  /// attributes that are set explicitly by the caller.
  static void copyNonBlockIOAttrs(Operation *src, Operation *dst) {
    for (NamedAttribute attr : src->getDiscardableAttrs()) {
      StringRef name = attr.getName().getValue();
      if (name == ttgi::TritonIntelGPUDialect::getBlockIOAttrName() ||
          name == ttgi::TritonIntelGPUDialect::getBlockIOStrideAttrName())
        continue;
      dst->setDiscardableAttr(attr.getName(), attr.getValue());
    }
  }

  /// Set the standard block IO attributes (row_major + stride) on an op.
  static void setBlockIOAttrs(Operation *op, MLIRContext *ctx, int64_t stride) {
    assert(stride > 0 && "stride must be positive");
    op->setAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName(),
                StringAttr::get(ctx, "row_major"));
    op->setAttr(ttgi::TritonIntelGPUDialect::getBlockIOStrideAttrName(),
                IntegerAttr::get(IntegerType::get(ctx, 64), stride));
  }

  /// Build the 2D blocked encoding that matches 2D block I/O hardware
  /// delivery: lane k owns column k, registers stack rows.  When W > tpw each
  /// thread owns W/tpw consecutive columns.  Shared by the load and store 1D
  /// reshape paths — both need the tensor laid out exactly the way the hardware
  /// message reads/writes it.
  static ttg::BlockedEncodingAttr
  buildHWDelivery2DEncoding(MLIRContext *ctx, unsigned perWarpH, unsigned W,
                            unsigned threadsPerWarp, unsigned numWarps) {
    return ttg::BlockedEncodingAttr::get(
        ctx,
        /*sizePerThread=*/{perWarpH, W / threadsPerWarp},
        /*threadsPerWarp=*/{1, threadsPerWarp},
        /*warpsPerCTA=*/{numWarps, 1},
        /*order=*/{1, 0},
        ttg::CGAEncodingAttr::fromSplitParams(
            ctx, /*CTAsPerCGA=*/SmallVector<unsigned>(2, 1),
            /*CTASplitNum=*/SmallVector<unsigned>(2, 1),
            /*CTAOrder=*/{0, 1}));
  }

  /// Build the "consumer encoding" — the natural 2D reshape of a 1D blocked
  /// encoding. For sizePerThread=[spt], threadsPerWarp=[tpw],
  /// warpsPerCTA=[wpc], order=[0], the natural reshape to [H, W] with
  /// order=[1,0] distributes elements column-first.  This is the layout on the
  /// pipeline side of the ConvertLayoutOp: the load converts *from* HW delivery
  /// *to* it, the store converts *from* it *to* HW delivery.
  ///
  /// Returns std::nullopt if \p oneDTy does not carry a 1D blocked encoding
  /// with order=[0], or if encoding inference fails for the [H, W] shape.
  static std::optional<Attribute>
  derive2DConsumerEncoding(MLIRContext *ctx, RankedTensorType oneDTy,
                           int64_t W) {
    auto origEnc = dyn_cast<ttg::BlockedEncodingAttr>(oneDTy.getEncoding());
    if (!origEnc || origEnc.getSizePerThread().size() != 1 ||
        origEnc.getOrder().size() != 1 || origEnc.getOrder()[0] != 0) {
      LDBG("Expected 1D blocked encoding with order=[0], skip 1D reshape");
      return std::nullopt;
    }
    int64_t blockSize = oneDTy.getShape()[0];
    SmallVector<int64_t> srcShape = {blockSize};
    SmallVector<int64_t> dstShape = {blockSize / W, W};
    auto *interface =
        cast<tt::DialectInferLayoutInterface>(&origEnc.getDialect());
    Attribute dstEnc;
    if (failed(interface->inferReshapeOpEncoding(srcShape, origEnc, dstShape,
                                                 dstEnc,
                                                 /*loc=*/std::nullopt)))
      return std::nullopt;
    return dstEnc;
  }

  /// Detect 1D tensor-of-pointers StoreOp with strided access pattern
  /// and reshape to 2D store with block IO attributes.
  ///
  /// Inductor often flattens a 2D row-major tile into a 1D index:
  ///
  ///   offset = (idx % W) + (idx / W) * S
  ///
  /// where W is the tile width, H = numElements / W is the tile height,
  /// and S is the row stride in elements (S >= W when the tile is a slice
  /// of a wider allocation).
  ///
  /// Example — 3x4 tile (H=3, W=4) inside a buffer with stride S=6:
  ///
  ///   Memory layout (. = padding):
  ///   addr:  0  1  2  3  .  .  6  7  8  9  .  . 12 13 14 15  .  .
  ///          [── row 0 ──]     [── row 1 ──]    [── row 2 ──]
  ///
  ///   idx | col = idx%4 | row = idx/4 | offset = col + row*6
  ///   ----+-------------+-------------+----------------------
  ///    0  |      0      |      0      |   0
  ///    1  |      1      |      0      |   1
  ///    2  |      2      |      0      |   2
  ///    3  |      3      |      0      |   3
  ///    4  |      0      |      1      |   6
  ///    ...
  ///   11  |      3      |      2      |  15
  ///
  /// Without this pass the compiler sees 12 independent pointer
  /// computations and emits 12 scalar scatter writes.  This method
  /// recovers W, H, and S from the arithmetic, reshapes the store from
  /// [12] to [3, 4], and annotates it so that StoreOpToBlockIOConversion
  /// emits a single LSC2DBlockWrite(base, width=4, height=3, pitch=6).
  void
  reshape1DStridedStore(tt::StoreOp op, RankedTensorType ptrTensorTy,
                        tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                        MLIRContext *ctx) const {
    LDBG("Attempting 1D strided store reshape for: " << *op);

    if (isBlockIOForAllLayoutsExplicitlyDisabled()) {
      LDBG("TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0 disables non-DPAS 2D "
           "block stores; skip 1D->2D store reshape");
      return;
    }

    // Reject masked stores — we only handle unmasked or provably all-true.
    if (Value mask = op.getMask()) {
      if (!matchPattern(mask, m_One())) {
        LDBG("Store has non-trivial mask, skip 1D reshape");
        return;
      }
    }

    // MAX_TILE_HEIGHT_STORE = 8
    std::optional<StridedPatternInfo> info = matchStridedPattern(
        op, ptrTensorTy, /*maxPerWarpHeight=*/8, axisInfoAnalysis);
    if (!info)
      return;

    // Create reshaped tensors: [N] -> [H, W].
    Location loc = op.getLoc();
    OpBuilder builder(op);
    SmallVector<int64_t> newShape = {info->H, info->W};

    unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    unsigned numWarps = info->numWarps;
    unsigned perWarpH = static_cast<unsigned>(info->H / numWarps);
    unsigned W = static_cast<unsigned>(info->W);

    // threadsPerWarp=[1,tpw] on a dimension of size W < tpw is replicated, and
    // the reshape lowering rejects it as an "expensive view" (make_llir
    // failure).  W not a multiple of tpw would make the encoding cover fewer
    // than W columns in the lane mapping, which is not the hardware delivery
    // order.
    if (W < threadsPerWarp || W % threadsPerWarp != 0) {
      LDBG("W=" << W << " is not a positive multiple of threadsPerWarp="
                << threadsPerWarp << ", skip 1D store reshape");
      return;
    }

    // Each warp must own at least one row; with fewer rows than warps the HW
    // delivery encoding cannot be constructed (sizePerThread[0] would be 0).
    if (perWarpH == 0) {
      LDBG("H=" << info->H << " < numWarps=" << numWarps
                << " (perWarpH=0), cannot construct HW delivery encoding, "
                << "skip 1D store reshape");
      return;
    }

    // Reshape pointer and value to [H, W] with their natural 2D encodings
    auto ptrReshape = tt::ReshapeOp::create(builder, loc, newShape, info->ptr);
    auto valReshape =
        tt::ReshapeOp::create(builder, loc, newShape, op.getValue());

    // Build HW delivery encoding and convert both ptr and val into it.
    auto storeEnc =
        buildHWDelivery2DEncoding(ctx, perWarpH, W, threadsPerWarp, numWarps);
    auto storePtrTy =
        RankedTensorType::get(newShape, ptrTensorTy.getElementType(), storeEnc);
    Value storePtr =
        ttg::ConvertLayoutOp::create(builder, loc, storePtrTy, ptrReshape);
    auto valTy = cast<RankedTensorType>(op.getValue().getType());
    auto storeValTy =
        RankedTensorType::get(newShape, valTy.getElementType(), storeEnc);
    Value storeVal =
        ttg::ConvertLayoutOp::create(builder, loc, storeValTy, valReshape);

    // Create the new 2D store.
    auto newStore =
        tt::StoreOp::create(builder, loc, storePtr, storeVal, /*mask=*/Value(),
                            op.getCachePolicyAttr(), op.getIgnoreCta());

    setBlockIOAttrs(newStore, ctx, info->S);
    copyNonBlockIOAttrs(op, newStore);

    LDBG("Created 2D block store with layout conversion: " << *newStore);

    op.erase();
  }

  /// Detect 1D tensor-of-pointers LoadOp with strided access pattern
  /// and reshape to 2D load with block IO attributes.
  ///
  /// Similar to reshape1DStridedStore, but for loads. Since 2D block loads
  /// deliver data in a specific layout (lane k = column k, registers stack
  /// rows), we construct an explicit "load encoding" matching this HW
  /// delivery, perform the load, then insert a ConvertLayoutOp to the
  /// natural "consumer encoding" that the rest of the pipeline expects.
  void reshape1DStridedLoad(tt::LoadOp op, RankedTensorType ptrTensorTy,
                            tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                            MLIRContext *ctx) const {
    LDBG("Attempting 1D strided load reshape for: " << *op);

    if (isBlockIOForAllLayoutsExplicitlyDisabled()) {
      LDBG("TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0 disables non-DPAS 2D "
           "block loads; skip 1D->2D load reshape");
      return;
    }

    // For loads, we allow masks (the load path handles them).
    // However, the strided pattern matcher needs the ptr, not mask.

    // MAX_TILE_HEIGHT_LOAD = 32
    std::optional<StridedPatternInfo> info = matchStridedPattern(
        op, ptrTensorTy, /*maxPerWarpHeight=*/32, axisInfoAnalysis);
    if (!info)
      return;

    Location loc = op.getLoc();
    OpBuilder builder(op);
    SmallVector<int64_t> newShape = {info->H, info->W};

    unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    unsigned numWarps = info->numWarps;
    unsigned perWarpH = static_cast<unsigned>(info->H / numWarps);
    unsigned W = static_cast<unsigned>(info->W);

    // The 2D block load HW delivers tile_width contiguous columns per row
    // into the first tile_width lanes of the subgroup.  When W < tpw, the
    // remaining lanes' delivery pattern does not match a plain row/col
    // layout, and constructing a BlockedEncoding with threadsPerWarp=[1,tpw]
    // would create a replicated layout that the reshape lowering rejects
    // as an "expensive view" (make_llir failure).  Likewise, when W is not
    // a multiple of tpw the HW delivery encoding covers fewer than W columns
    // in the lane mapping, which would mismatch the consumer encoding derived
    // from the 1D layout.  Bail out in both cases.
    if (W < threadsPerWarp || W % threadsPerWarp != 0) {
      LDBG("W=" << W << " is not a positive multiple of threadsPerWarp="
                << threadsPerWarp << ", not supported for 1D load reshape");
      return;
    }

    // Each warp must own at least one row; with fewer rows than warps the HW
    // delivery encoding cannot be constructed (sizePerThread[0] would be 0).
    if (perWarpH == 0) {
      LDBG("H=" << info->H << " < numWarps=" << numWarps
                << " (perWarpH=0), cannot construct HW delivery encoding, "
                << "skip 1D load reshape");
      return;
    }

    // Construct "load encoding" matching HW delivery:
    // lane k = column k, registers stack rows.
    auto loadEnc =
        buildHWDelivery2DEncoding(ctx, perWarpH, W, threadsPerWarp, numWarps);

    // Construct "consumer encoding" — the natural 2D reshape of the original
    // 1D encoding, i.e. what the rest of the pipeline expects.
    std::optional<Attribute> consumerEnc =
        derive2DConsumerEncoding(ctx, ptrTensorTy, info->W);
    if (!consumerEnc)
      return;

    // Reshape pointer to [H, W] with its natural 2D encoding, then convert it
    // into the load encoding, mirroring reshape1DStridedStore.  A plain relabel
    // (allow_reorder + efficient_layout) would be incorrect: that reshape
    // lowers to a no-op, so the registers would still hold the pointers laid
    // out per the 1D source encoding while the type claims HW delivery order.
    auto ptrReshape = tt::ReshapeOp::create(builder, loc, newShape, info->ptr);
    auto loadPtrTy =
        RankedTensorType::get(newShape, ptrTensorTy.getElementType(), loadEnc);
    Value loadPtr =
        ttg::ConvertLayoutOp::create(builder, loc, loadPtrTy, ptrReshape);

    // Reshape mask if present, same treatment as the pointer.
    Value mask2d;
    if (Value mask = op.getMask()) {
      auto maskTy = cast<RankedTensorType>(mask.getType());
      auto maskReshape = tt::ReshapeOp::create(builder, loc, newShape, mask);
      auto loadMaskTy =
          RankedTensorType::get(newShape, maskTy.getElementType(), loadEnc);
      mask2d =
          ttg::ConvertLayoutOp::create(builder, loc, loadMaskTy, maskReshape);
    }

    // Create 2D load with load encoding.
    Type pointeeTy =
        cast<tt::PointerType>(ptrTensorTy.getElementType()).getPointeeType();
    auto loadResultTy = RankedTensorType::get(newShape, pointeeTy, loadEnc);

    // Reshape `other` if present, same treatment as the pointer and the mask.
    // Its type is verifier-locked to getPointeeType(ptr), so its 2D form is
    // exactly the new load result type.  The block-IO lowering indexes
    // otherElems[registerIdx] alongside maskElems[registerIdx], so it must
    // carry the load encoding rather than the 1D source encoding.
    Value other2d;
    if (Value other = op.getOther()) {
      auto otherReshape = tt::ReshapeOp::create(builder, loc, newShape, other);
      other2d = ttg::ConvertLayoutOp::create(builder, loc, loadResultTy,
                                             otherReshape);
    }

    auto newLoad =
        tt::LoadOp::create(builder, loc, loadResultTy, loadPtr, mask2d, other2d,
                           op.getCachePolicyAttr(), op.getIsVolatile());

    // Set block IO attributes.
    setBlockIOAttrs(newLoad, ctx, info->S);
    copyNonBlockIOAttrs(op, newLoad);

    // ConvertLayoutOp: load encoding -> consumer encoding.
    auto consumerResultTy =
        RankedTensorType::get(newShape, pointeeTy, *consumerEnc);
    auto converted =
        ttg::ConvertLayoutOp::create(builder, loc, consumerResultTy, newLoad);

    // Reshape back to 1D with original result type.  Deliberately *not* marked
    // `efficient_layout`: that flag means "a pass computed this destination
    // layout, do not undo the choice", but `origResultTy` is simply the
    // encoding the original 1D load already had — nothing was computed here to
    // protect. The flag would also be inert on a reshape without
    // `allow_reorder`, whose result encoding the verifier pins to the relabel
    // of its operand anyway. What keeps the 2D block load's HW-delivery
    // encoding intact is `isExpensiveLoadOrStore` anchoring the load, not this
    // reshape.
    auto origResultTy = cast<RankedTensorType>(op.getType());
    auto reshapeBack =
        tt::ReshapeOp::create(builder, loc, origResultTy, converted,
                              /*efficientLayout=*/false);

    LDBG("Created 2D block load with layout conversion: " << *newLoad);

    // Replace and erase.
    op.replaceAllUsesWith(reshapeBack.getResult());
    op.erase();
  }

  template <typename OpType,
            typename = std::enable_if_t<llvm::is_one_of<
                OpType, tt::DescriptorLoadOp, tt::DescriptorStoreOp>::value>>
  bool satisfies2DBlockReadAlignment(
      OpType op, tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis) const {
    Value desc = op.getDesc();

    // Find all MakeTensorDescOps that could define this descriptor.
    tt::intel::DescriptorDefinitions defs =
        tt::intel::findDescriptorDefinitions(desc);
    if (defs.empty())
      return false;

    std::optional<Operation::operand_range> shape = defs.consistentShape();
    if (!shape) {
      LDBG("Inconsistent shape across descriptor candidates");
      return false;
    }

    unsigned rank = shape->size();
    // rank is unsigned, so rank 0 would wrap rank-1 below.
    if (rank < 2)
      return false;

    // A descriptor is only stamped row major if its last stride is one, which
    // visitDescriptor checks separately.
    unsigned strideOneDimVal = rank - 1;

    // Take the element width from the descriptor the op actually consumes, not
    // from a candidate: the tracer follows a one-input unrealized cast without
    // comparing its input and result types, so a candidate's type can differ.
    tt::TensorDescType descType = cast<tt::TensorDescType>(desc.getType());
    RankedTensorType tensorType = descType.getBlockType();
    unsigned elementWidth =
        getIntOrFloatOrPtrBitWidth(tensorType.getElementType());
    LDBG("strideOneDim: " << strideOneDimVal);

    // CRI accepts a 4-byte base. On targets requiring 64 bytes, lowering
    // rounds the base down and adjusts the surface width and X coordinate.
    if (!defs.allSatisfy([&](tt::MakeTensorDescOp d) {
          return isDescriptorAligned(axisInfoAnalysis, d.getBase(),
                                     baseAlignment);
        })) {
      LDBG("Base is not " << baseAlignment << "-byte aligned");
      return false;
    }

    // Analyze the shape of the stride one dimension to ensure it satisfies HW
    // constraints.
    Value baseWidth = tt::intel::getFinalValue((*shape)[strideOneDimVal]);
    unsigned divisor = llvm::divideCeil(32u, elementWidth);
    if (!ttgi::isDivisible(baseWidth, divisor)) {
      LLVM_DEBUG({
        llvm::dbgs() << "baseWidth does not satisfies HW constraint: ";
        baseWidth.printAsOperand(llvm::dbgs(), {});
        llvm::dbgs() << "\ndivisor: " << divisor << "\n";
      });
      return false;
    }
    LDBG("baseWidth: " << baseWidth);

    // Analyze the load/store-time index in the stride-one dimension to ensure
    // it satisfies HW constraints.
    Value offset = op.getIndices()[strideOneDimVal];
    if (!ttgi::isDescriptorIndexAligned(axisInfoAnalysis, offset, divisor)) {
      LLVM_DEBUG({
        llvm::dbgs() << "descriptor index does not satisfy HW constraints: ";
        offset.printAsOperand(llvm::dbgs(), {});
        llvm::dbgs() << "\ndivisor: " << divisor << "\n";
      });
      return false;
    }
    LDBG("offset: " << offset);

    return true;
  }

  struct DescLoadUses {
    bool understood = true;
    SmallVector<tt::ReduceOp, 2> reduces;
  };

  /// Follow the users of \p op through layout converts, tt.fp_to_fp and
  /// elementwise ops, recording each tt.reduce. Any other user is not
  /// understood: RemoveLayoutConversions can rematerialize even an anchored
  /// load into a shape op's layout (isExpensiveLoadRematCandidate), and a store
  /// keeps its own layout, so an SLM convert would stay in front of it.
  static DescLoadUses analyzeDescLoadUses(tt::DescriptorLoadOp op) {
    DescLoadUses uses;
    SmallVector<Value> worklist{op.getResult()};
    SmallPtrSet<Operation *, 8> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      for (Operation *user : value.getUsers()) {
        if (auto reduce = dyn_cast<tt::ReduceOp>(user)) {
          uses.reduces.push_back(reduce);
          continue;
        }
        if (!isa<ttg::ConvertLayoutOp, tt::FpToFpOp>(user) &&
            !user->hasTrait<OpTrait::Elementwise>()) {
          uses.understood = false;
          return uses;
        }
        if (visited.insert(user).second)
          llvm::append_range(worklist, user->getResults());
      }
    }
    return uses;
  }

  /// True if every value computed from the results of \p root, or inside the
  /// combine region of \p root or of a later reduction, has an f32 or i32
  /// element type. The walk follows layout converts, elementwise ops
  /// (tt.fp_to_fp included), tt.expand_dims, tt.broadcast, tt.splat, further
  /// reductions, and values carried by scf.for and scf.if. A store ends a
  /// path. Any other user is not understood and makes the answer false.
  static bool isReduceConeF32OrI32(tt::ReduceOp root) {
    auto isF32OrI32 = [](Value v) {
      Type elemTy = getElementTypeOrSelf(v.getType());
      return elemTy.isF32() || elemTy.isInteger(32);
    };
    SmallVector<Value> worklist;
    // Queue a reduction's results. Return false if its combine region computes
    // another type, which the result types would not show.
    auto visitReduce = [&](tt::ReduceOp reduce) {
      llvm::append_range(worklist, reduce.getResults());
      return !reduce.getCombineOp()
                  .walk([&](Operation *op) {
                    return llvm::all_of(op->getResults(), isF32OrI32)
                               ? WalkResult::advance()
                               : WalkResult::interrupt();
                  })
                  .wasInterrupted();
    };
    if (!visitReduce(root))
      return false;

    DenseSet<Value> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (!visited.insert(value).second)
        continue;
      if (!isF32OrI32(value))
        return false;
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        if (auto yield = dyn_cast<scf::YieldOp>(user)) {
          // The value reaches the parent's result and, in a loop, the next
          // iteration's iter_arg.
          Operation *parent = yield->getParentOp();
          unsigned idx = use.getOperandNumber();
          if (auto forOp = dyn_cast<scf::ForOp>(parent))
            worklist.push_back(forOp.getRegionIterArgs()[idx]);
          else if (!isa<scf::IfOp>(parent))
            return false;
          worklist.push_back(parent->getResult(idx));
          continue;
        }
        if (auto forOp = dyn_cast<scf::ForOp>(user)) {
          // Only an init value is carried; a bound or the step is not followed.
          BlockArgument iterArg = forOp.getTiedLoopRegionIterArg(&use);
          if (!iterArg)
            return false;
          worklist.push_back(iterArg);
          worklist.push_back(forOp.getTiedLoopResult(&use));
          continue;
        }
        if (auto reduce = dyn_cast<tt::ReduceOp>(user)) {
          if (!visitReduce(reduce))
            return false;
          continue;
        }
        // A store ends the path: the operand it takes from the cone was
        // checked when it was popped.
        if (isa<tt::StoreOp, tt::DescriptorStoreOp>(user))
          continue;
        if (!isa<ttg::ConvertLayoutOp, tt::ExpandDimsOp, tt::BroadcastOp,
                 tt::SplatOp>(user) &&
            !user->hasTrait<OpTrait::Elementwise>())
          return false;
        llvm::append_range(worklist, user->getResults());
      }
    }
    return true;
  }

  /// The relayout's correctness gates, over all of \p func: all eligible loads
  /// of the function are relaid out, or none. A refused load keeps
  /// ttig.block_io without an anchor, so RemoveLayoutConversions could move it
  /// into an anchored sibling's layout, making it a 2D read after all. The
  /// caller refuses functions with a tagged pointer tt.load.
  static bool satisfiesRelayoutGates(tt::FuncOp func,
                                     ArrayRef<tt::DescriptorLoadOp> loads,
                                     ArrayRef<tt::ReduceOp> reduces,
                                     unsigned threadsPerWarp) {
    for (tt::DescriptorLoadOp load : loads) {
      if (!load->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName()))
        continue;
      // G3: once relaid out, a NaN-padded descriptor one element wide read 0.0
      // instead of NaN at 16 lanes, for a reason not yet known. So at any lane
      // count only zero padding, which an absent attribute also means, is
      // allowed.
      auto padding = load->getAttrOfType<tt::PaddingOptionAttr>(
          ttgi::TritonIntelGPUDialect::getDescPaddingAttrName());
      if (padding && padding.getValue() != tt::PaddingOption::PAD_ZERO) {
        LDBG("G3: " << *load << " is not zero padded; skip relayout of "
                    << func.getName());
        return false;
      }
    }

    // G2: with 16 lanes, IGC turns the scalar fptrunc of uniform sub-group
    // reduce results into a vector fptrunc that writes registers out of bounds,
    // and int8 results come out wrong too, so only f32 and i32 values may
    // follow a reduction. Every reduction is checked, since
    // RemoveLayoutConversions can move any of them into the new layout.
    if (threadsPerWarp != 16)
      return true;
    for (tt::ReduceOp reduce : reduces) {
      if (!isReduceConeF32OrI32(reduce)) {
        LDBG("G2: 16 lanes and a value from "
             << *reduce << " is not f32 or i32; skip relayout of "
             << func.getName());
        return false;
      }
    }
    return true;
  }

  struct ReductionPathSLM {
    bool off;
    bool on;
  };

  /// Whether the reductions of a load in \p currentTy (as isWarpSynchronous
  /// decides), and the conversion of each result to its tt.store, need shared
  /// memory now (off) and with the candidate encoding (on). RLC carries the
  /// candidate up to the store's value operand, so the on side sizes that
  /// convert on two temporary ops, erased before returning. nullopt when the
  /// path is not that shape.
  static std::optional<ReductionPathSLM>
  predictReductionPathSLM(ArrayRef<tt::ReduceOp> reduces,
                          RankedTensorType currentTy, Attribute candidateEnc) {
    auto fail = [](StringRef why) -> std::optional<ReductionPathSLM> {
      LDBG("Reduction-path SLM: nullopt (" << why << ")");
      return std::nullopt;
    };
    auto isSplatOrConstant = [](Value v) {
      Operation *def = v.getDefiningOp();
      return def && isa<tt::SplatOp, arith::ConstantOp>(def);
    };
    ReductionPathSLM slm{false, false};
    for (tt::ReduceOp reduce : reduces) {
      if (reduce.getNumOperands() != 1)
        return fail("variadic reduce");
      auto srcTy = cast<RankedTensorType>(reduce.getOperands()[0].getType());
      if (srcTy.getEncoding() != currentTy.getEncoding())
        return fail("reduce operand is not in the load's encoding");
      unsigned axis = reduce.getAxis();
      slm.off |= ttg::getWarpsPerCTA(currentTy.getEncoding(),
                                     srcTy.getShape())[axis] != 1;
      slm.on |= ttg::getWarpsPerCTA(candidateEnc, srcTy.getShape())[axis] != 1;

      Value v = reduce.getResult()[0];
      auto resultTy = dyn_cast<RankedTensorType>(v.getType());
      if (!resultTy)
        return fail("scalar reduce result");
      ttg::ConvertLayoutOp cvt;
      tt::StoreOp store;
      while (!store) {
        if (!v.hasOneUse())
          return fail("result value without a single use");
        OpOperand &use = *v.getUses().begin();
        Operation *user = use.getOwner();
        if (auto st = dyn_cast<tt::StoreOp>(user)) {
          if (&use != &st.getValueMutable())
            return fail("result reaches a store's pointer or mask");
          store = st;
        } else if (auto c = dyn_cast<ttg::ConvertLayoutOp>(user)) {
          if (cvt)
            return fail("more than one convert");
          cvt = c;
          v = c.getResult();
        } else if (user->hasTrait<OpTrait::Elementwise>() &&
                   user->getNumResults() == 1) {
          for (Value operand : user->getOperands())
            if (operand != v && isa<RankedTensorType>(operand.getType()) &&
                !isSplatOrConstant(operand))
              return fail("elementwise op with another tensor operand");
          v = user->getResult(0);
        } else {
          return fail("result reaches an op other than a store");
        }
      }
      if (cvt)
        slm.off |= tt::intel::allocationAnalysisScratchSizeFn(cvt) > 0;

      // Size the convert RLC would create, the way getValueAsImpl builds it.
      auto storedTy = cast<RankedTensorType>(v.getType());
      if (storedTy.getShape() != resultTy.getShape())
        return fail("stored value is not shaped like the reduce result");
      auto onTy = storedTy.cloneWithEncoding(ttg::SliceEncodingAttr::get(
          v.getContext(), axis,
          cast<ttg::DistributedEncodingTrait>(candidateEnc)));
      OpBuilder builder(v.getContext());
      builder.setInsertionPointAfterValue(v);
      auto t1 = ttg::ConvertLayoutOp::create(builder, v.getLoc(), onTy, v);
      auto t2 = ttg::ConvertLayoutOp::create(builder, v.getLoc(), storedTy, t1);
      slm.on |= tt::intel::allocationAnalysisScratchSizeFn(t2) > 0;
      t2.erase();
      t1.erase();
    }
    LDBG("Reduction-path SLM off=" << slm.off << " on=" << slm.on);
    return slm;
  }

  /// Issue #8458: give the row-major descriptor load \p op, whose blocked
  /// layout does not lower to 2D block reads, a layout that does. The result is
  /// converted back to the old type, and ttig.block_io_anchor makes
  /// RemoveLayoutConversions carry the new layout to the users. The caller
  /// checks the option, and skips every function with a dot or that fails
  /// satisfiesRelayoutGates.
  void relayoutDescriptorLoadForBlockIO(
      tt::DescriptorLoadOp op,
      tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis) const {
    LDBG("Considering descriptor load for relayout: " << *op);

    if (isBlockIOForAllLayoutsExplicitlyDisabled()) {
      LDBG("TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0 disables non-DPAS 2D "
           "block loads; skip relayout");
      return;
    }

    if (!isRowMajorTagged(op)) {
      LDBG("Not tagged ttig.block_io = row_major; skip relayout");
      return;
    }

    RankedTensorType currentTy = op.getType();
    if (currentTy.getRank() != 2) {
      LDBG("Rank " << currentTy.getRank() << " is not 2; skip relayout");
      return;
    }

    auto currentEnc =
        dyn_cast<ttg::BlockedEncodingAttr>(currentTy.getEncoding());
    if (!currentEnc) {
      LDBG("Result encoding is not blocked; skip relayout");
      return;
    }

    unsigned elemSizeInBits = currentTy.getElementTypeBitWidth();
    bool oneMatrixPerLoadForBT =
        op->hasAttr(ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());
    if (ttgi::validate2DBlockLoadTile(
            currentEnc.toLinearLayout(currentTy.getShape()),
            /*memContiguousDim=*/1, elemSizeInBits, currentTy,
            oneMatrixPerLoadForBT)) {
      LDBG("Current layout already lowers to 2D block reads; skip relayout");
      return;
    }

    DescLoadUses uses = analyzeDescLoadUses(op);
    if (!uses.understood) {
      LDBG("A transitive user is not understood; skip relayout");
      return;
    }

    auto reduceAxes = llvm::map_range(
        uses.reduces, [](tt::ReduceOp reduce) { return reduce.getAxis(); });
    if (!llvm::all_equal(reduceAxes)) {
      LDBG("Reduces along more than one axis; skip relayout");
      return;
    }
    std::optional<unsigned> reducedDim;
    if (!uses.reduces.empty())
      reducedDim = uses.reduces.front().getAxis();

    // isExpensiveLoadOrStore does not anchor a smaller load, so
    // RemoveLayoutConversions would undo the relayout.
    unsigned numWarps = ttg::lookupNumWarps(op);
    unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    if (currentTy.getNumElements() < int64_t(numWarps) * threadsPerWarp) {
      LDBG(currentTy.getNumElements()
           << " elements < " << numWarps * threadsPerWarp
           << " threads; skip relayout");
      return;
    }

    std::optional<ttg::BlockedEncodingAttr> candidateEnc =
        ttgi::pickBlockIOLoadEncoding(currentTy, numWarps, threadsPerWarp,
                                      reducedDim);
    if (!candidateEnc) {
      LDBG("No 2D block layout for " << currentTy << "; skip relayout");
      return;
    }
    RankedTensorType candidateTy = currentTy.cloneWithEncoding(*candidateEnc);

    if (!ttgi::isDescriptorLoadLowerableTo2DBlock(op, candidateTy,
                                                  axisInfoAnalysis)) {
      LDBG("Candidate " << candidateTy
                        << " does not lower to a 2D block load; skip relayout");
      return;
    }

    // The current layout is a gather, which estimateLoadHWCost counts per lane;
    // one gather message serves the sub-group, like one 2D block message.
    unsigned currentCost = llvm::divideCeil(
        ttgi::estimateLoadHWCost(currentTy, op), threadsPerWarp);
    unsigned candidateCost = ttgi::estimateLoadHWCost(candidateTy, op);
    if (candidateCost >= currentCost) {
      LDBG("Candidate cost " << candidateCost << " >= current cost "
                             << currentCost << "; skip relayout");
      return;
    }
    // A reduction path that needs no shared memory now is usually cheaper than
    // a 2D read that would add some to it (B580: up to 1.45x slower).
    std::optional<ReductionPathSLM> slm =
        predictReductionPathSLM(uses.reduces, currentTy, *candidateEnc);
    if (slm && !slm->off && slm->on) {
      LDBG("Reduction path needs no shared memory now but would with the "
           "candidate; skip relayout");
      return;
    }

    // Retype in place, so the load keeps all of its attributes.
    op.getResult().setType(candidateTy);
    op->setAttr(ttgi::TritonIntelGPUDialect::getBlockIOAnchorAttrName(),
                UnitAttr::get(op.getContext()));
    OpBuilder builder(op.getContext());
    builder.setInsertionPointAfter(op);
    auto cvt = ttg::ConvertLayoutOp::create(builder, op.getLoc(), currentTy,
                                            op.getResult());
    op.getResult().replaceAllUsesExcept(cvt.getResult(), cvt);
    LDBG("Relaid out (cost " << currentCost << " -> " << candidateCost
                             << "): " << *op);
  }
};

} // anonymous namespace
