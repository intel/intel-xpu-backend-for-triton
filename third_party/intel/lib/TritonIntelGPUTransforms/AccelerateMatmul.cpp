// clang-format off
// copied-from: lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp
// copied-from-sha256: 60ca5f06db386c45dfd46e1447d9ff92bc5c376183c92ac21f9125f85d00fee2
// clang-format on
#include "Dialect/TritonIntelGPU/IR/Attributes.h"
#include "Dialect/TritonIntelGPU/Transforms/DecomposeScaledBlocked.h"
#include "Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "intel/include/Analysis/DPAS.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"

#include "Dialect/TritonIntelGPU/IR/LinearLayoutConversions.h"
#include "intel/include/Utils/GetEnv.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <optional>
#include <utility>

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUACCELERATEMATMUL
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"

} // namespace mlir::triton::gpu::intel

namespace {

#define DEBUG_TYPE "tritonintelgpu-accelerate-matmul"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X << "\n")

// FIXME: Remove once IGC can split large 2D block loads.
static void setAttrOnBOperand(Operation *op, StringRef attrName,
                              Attribute attr) {
  Operation *defOp;
  llvm::TypeSwitch<Operation *>(op).Case<tt::DotOp, tt::DotScaledOp>(
      [&](auto op) { defOp = op.getB().getDefiningOp(); });
  while (auto convOp = dyn_cast_or_null<ttg::ConvertLayoutOp>(defOp))
    defOp = convOp.getSrc().getDefiningOp();
  if (auto transOp = dyn_cast_or_null<tt::TransOp>(defOp))
    defOp = transOp.getOperand().getDefiningOp();
  if (auto loadOp = dyn_cast_or_null<tt::LoadOp>(defOp))
    loadOp->setAttr(attrName, attr);
  if (auto descLoadOp = dyn_cast_or_null<tt::DescriptorLoadOp>(defOp))
    descLoadOp->setAttr(attrName, attr);
}

/// \p supportsFP8 is whether the DPAS instruction the dot lowers to takes fp8
/// operands as they are (DPASCapability::supportsFP8).
unsigned getOpsPerChannel(Type elemType, bool supportsFP8) {
  assert((elemType.isIntOrFloat() || isa<tt::PackedFloat4E2M1Type>(elemType)) &&
         "unsupported type for DpasEncodingAttr");

  unsigned dpasElemBitWidths = getIntOrFloatOrPtrBitWidth(elemType);
  if (!supportsFP8 && llvm::isa<Float8E5M2Type, Float8E4M3FNType>(elemType))
    dpasElemBitWidths *= 2; // We are upcasting FP8 to FP16.

  return ttgi::DpasEncodingAttr::DPASCapability::opsChanBitWidths /
         dpasElemBitWidths;
}

/// The dots in the backward slice of \p operand. With \p acrossIterations, the
/// slice goes on through the iter_args of the enclosing scf.for.
SetVector<Operation *> getChainedDotOps(Value operand,
                                        bool acrossIterations = true) {
  Region *region = operand.getParentRegion();
  BackwardSliceOptions options;
  options.filter = [region](Operation *op) {
    return op->getParentRegion() == region;
  };
  SetVector<Operation *> slice;
  if (getBackwardSlice(operand, &slice, options).failed()) {
    LDBG("getBackwardSlice failed for operand: " << operand);
    return {};
  }
  // A value carried by the enclosing scf.for comes from the previous
  // iteration's yield: follow it, so that a dot fed by an earlier iteration's
  // dot (a software-pipelined attention loop) is still seen as chained.
  if (auto forOp = dyn_cast_or_null<scf::ForOp>(region->getParentOp());
      forOp && acrossIterations) {
    options.inclusive = true;
    DenseSet<Value> followed;
    // Iter_args yielded as another iter_arg, carried one more iteration back.
    SmallVector<Value> carried;
    for (bool changed = true; changed;) {
      changed = false;
      // The slice leaves out the op that defines `operand`: scan its operands
      // too.
      SmallVector<Value> uses{operand};
      if (Operation *def = operand.getDefiningOp())
        llvm::append_range(uses, def->getOperands());
      llvm::append_range(uses, carried);
      for (Operation *op : slice)
        llvm::append_range(uses, op->getOperands());
      for (Value v : uses) {
        auto arg = dyn_cast<BlockArgument>(v);
        if (!arg || arg.getOwner() != forOp.getBody())
          continue;
        OpOperand *yielded = forOp.getTiedLoopYieldedValue(arg);
        if (!yielded || !followed.insert(arg).second)
          continue;
        if (isa<BlockArgument>(yielded->get()))
          carried.push_back(yielded->get());
        else if (getBackwardSlice(yielded->get(), &slice, options).failed())
          return {};
        changed = true;
      }
    }
  }
  SetVector<Operation *> dotOps;
  for (Operation *op : slice) {
    if (isa<tt::DotOp, tt::DotScaledOp>(op)) {
      dotOps.insert(op);
    }
  }
  return dotOps;
}

/// The ops in the region of \p dotOp that use its result, as by
/// getForwardSlice. Through the values the enclosing scf.for yields, the slice
/// goes on into the next iteration, as getChainedDotOps does backwards.
SetVector<Operation *> getChainedForwardSlice(Operation *dotOp) {
  Region *region = dotOp->getParentRegion();
  ForwardSliceOptions options;
  options.filter = [region](Operation *op) {
    return op->getParentRegion() == region;
  };
  SetVector<Operation *> slice;
  getForwardSlice(dotOp, &slice, options);
  auto forOp = dyn_cast<scf::ForOp>(dotOp->getParentOp());
  if (!forOp)
    return slice;
  Operation *yield = forOp.getBody()->getTerminator();
  DenseSet<Value> followed;
  for (bool changed = true; changed && slice.contains(yield);) {
    changed = false;
    for (OpOperand &yielded : yield->getOpOperands()) {
      // The slice reaches a yielded value that is the dot's result, a result
      // of an op in the slice, or an iter_arg the slice was continued from.
      Operation *def = yielded.get().getDefiningOp();
      bool reached = def ? def == dotOp || slice.contains(def)
                         : followed.contains(yielded.get());
      BlockArgument arg = forOp.getRegionIterArg(yielded.getOperandNumber());
      if (!reached || !followed.insert(arg).second)
        continue;
      getForwardSlice(arg, &slice, options);
      changed = true;
    }
  }
  return slice;
}

std::pair<Value, Value> getDotOperands(Operation *dotOp) {
  return llvm::TypeSwitch<Operation *, std::pair<Value, Value>>(dotOp)
      .Case<tt::DotOp, tt::DotScaledOp>(
          [](auto op) { return std::make_pair(op.getA(), op.getB()); })
      .Default([](Operation *) { return std::pair<Value, Value>{}; });
}

enum class ChainedDotKind {
  // Chained dots are classified per-dot to bias warp placement:
  // - ChainedAlongA: prioritize M warps to reduce A-path convert_layout costs.
  // - ChainedAlongB: prioritize N warps to reduce B-path convert_layout costs.
  // - ChainedMixedAB: dot participates on both A/B chains; use default tiling.
  NoChained,
  ChainedAlongA,
  ChainedAlongB,
  ChainedMixedAB,
};

bool mergeChainedDotFlags(ChainedDotKind chainedDotKind, bool &chainedDotA,
                          bool &chainedDotB) {
  switch (chainedDotKind) {
  case ChainedDotKind::ChainedMixedAB:
    return true;
  case ChainedDotKind::ChainedAlongA:
    chainedDotA = true;
    break;
  case ChainedDotKind::ChainedAlongB:
    chainedDotB = true;
    break;
  case ChainedDotKind::NoChained:
    break;
  }
  return false;
}

static unsigned clampToPowerOfTwo(unsigned value) {
  // DPAS layout construction expects power-of-two warp counts per dimension.
  return value == 0 ? 1 : llvm::bit_floor(value);
}

/// The chained-dot kinds computed so far. A loop-carried chain can be a cycle,
/// and the dots of a cycle get the same kind, as each merges the others'. As in
/// Tarjan's algorithm, a dot whose chains reach a dot still being classified
/// waits on `stack` until the first dot of its cycle is complete, and then gets
/// that dot's kind.
struct ChainedDotKindMap {
  llvm::DenseMap<Operation *, ChainedDotKind> kinds;
  SmallVector<Operation *> stack;
  // The position of each dot of `stack`.
  llvm::DenseMap<Operation *, unsigned> index;
  // The lowest position in `stack` the dot being classified has reached.
  unsigned low = 0;
};

ChainedDotKind computeChainedDotKindFromSlices(Operation *dotOp,
                                               ChainedDotKindMap &cache);

ChainedDotKind computeChainedDotKind(Operation *dotOp,
                                     ChainedDotKindMap &cache);

void setChainedDotKindAttr(Operation *op, ChainedDotKind kind) {
  op->setAttr(ttgi::TritonIntelGPUDialect::getChainedDotKindAttrName(),
              IntegerAttr::get(IntegerType::get(op->getContext(), 32),
                               static_cast<int32_t>(kind)));
}

std::optional<ChainedDotKind> getChainedDotKindAttr(Operation *op) {
  auto kindAttr = dyn_cast_or_null<IntegerAttr>(
      op->getAttr(ttgi::TritonIntelGPUDialect::getChainedDotKindAttrName()));
  if (!kindAttr)
    return std::nullopt;
  int64_t raw = kindAttr.getInt();
  if (raw < static_cast<int64_t>(ChainedDotKind::NoChained) ||
      raw > static_cast<int64_t>(ChainedDotKind::ChainedMixedAB))
    return std::nullopt;
  return static_cast<ChainedDotKind>(raw);
}

ChainedDotKind computeChainedDotKind(Operation *dotOp,
                                     ChainedDotKindMap &cache) {
  if (!dotOp || !isa<tt::DotOp, tt::DotScaledOp>(dotOp))
    return ChainedDotKind::NoChained;
  if (auto it = cache.kinds.find(dotOp); it != cache.kinds.end())
    return it->second;
  // A dot of a cycle the walk is in: its kind is not complete yet, and reading
  // NoChained ends the recursion.
  if (auto it = cache.index.find(dotOp); it != cache.index.end()) {
    cache.low = std::min(cache.low, it->second);
    return ChainedDotKind::NoChained;
  }

  unsigned index = cache.stack.size();
  cache.index[dotOp] = index;
  cache.stack.push_back(dotOp);
  unsigned outerLow = std::exchange(cache.low, index);
  ChainedDotKind dotChainedType = computeChainedDotKindFromSlices(dotOp, cache);
  unsigned low = std::exchange(cache.low, std::min(outerLow, cache.low));
  if (low == index) {
    // The first dot of its cycle: its kind is complete, and is the kind of the
    // dots waiting for it.
    for (Operation *op : llvm::drop_begin(cache.stack, index)) {
      cache.kinds[op] = dotChainedType;
      cache.index.erase(op);
    }
    cache.stack.truncate(index);
  }
  return dotChainedType;
}

ChainedDotKind computeChainedDotKindFromSlices(Operation *dotOp,
                                               ChainedDotKindMap &cache) {
  auto [operandA, operandB] = getDotOperands(dotOp);

  auto chainedDotOpsA = getChainedDotOps(operandA);
  bool chainedDotA = !chainedDotOpsA.empty();
  // Chains along B are followed within an iteration only: for a state carried
  // as a B operand, warps on N trade shared-memory exchanges for spills, which
  // does not pay in every kernel.
  auto chainedDotOpsB = getChainedDotOps(operandB, /*acrossIterations=*/false);
  bool chainedDotB = !chainedDotOpsB.empty();
  if (!(chainedDotA && chainedDotB)) {
    // Not mixed yet: merge chained kinds from backward-slice DotOps.
    // A loop-carried chain can be a cycle: see ChainedDotKindMap.
    auto updateChainedDotFlags = [&](auto &chainedDotOps) {
      for (Operation *op : chainedDotOps) {
        if (mergeChainedDotFlags(computeChainedDotKind(op, cache), chainedDotA,
                                 chainedDotB))
          return true;
      }
      return false;
    };

    if (updateChainedDotFlags(chainedDotOpsA) ||
        updateChainedDotFlags(chainedDotOpsB))
      return ChainedDotKind::ChainedMixedAB;

    for (Operation *forwardOp : getChainedForwardSlice(dotOp)) {
      if (!isa<tt::DotOp, tt::DotScaledOp>(forwardOp))
        continue;

      auto [forwardOperandA, forwardOperandB] = getDotOperands(forwardOp);
      auto forwardChainedDotOpsA = getChainedDotOps(forwardOperandA);
      chainedDotA |= forwardChainedDotOpsA.contains(dotOp);
      auto forwardChainedDotOpsB =
          getChainedDotOps(forwardOperandB, /*acrossIterations=*/false);
      chainedDotB |= forwardChainedDotOpsB.contains(dotOp);
      if (chainedDotA && chainedDotB)
        break;
    }
  }

  if (chainedDotA && chainedDotB)
    return ChainedDotKind::ChainedMixedAB;
  if (chainedDotA)
    return ChainedDotKind::ChainedAlongA;
  if (chainedDotB)
    return ChainedDotKind::ChainedAlongB;
  return ChainedDotKind::NoChained;
}

void annotateChainedDotKinds(ModuleOp mod) {
  ChainedDotKindMap chainedDotKinds;
  mod.walk([&](Operation *op) {
    if (!isa<tt::DotOp, tt::DotScaledOp>(op))
      return;
    setChainedDotKindAttr(op, computeChainedDotKind(op, chainedDotKinds));
  });
}

// Also removes the marks of emulated mixed dots (see markEmulatedMixedFp4Dots).
void clearChainedDotKindAttrs(ModuleOp mod) {
  StringRef attrName = ttgi::TritonIntelGPUDialect::getChainedDotKindAttrName();
  StringRef emulatedName =
      ttgi::TritonIntelGPUDialect::getEmulatedMixedFp4AttrName();
  mod.walk([&](Operation *op) {
    if (!isa<tt::DotOp, tt::DotScaledOp>(op))
      return;
    op->removeAttr(attrName);
    op->removeAttr(emulatedName);
  });
}

/// GRF entries per hardware thread the kernel can end up with.
static unsigned getMaxGRFEntries(ModuleOp mod, StringRef grfMode,
                                 unsigned numWarps) {
  unsigned entries = 0;
  if (!grfMode.getAsInteger(10, entries))
    return entries;
  // "default" and "auto" can escalate up to ttig.max_grf_mode, but a larger
  // mode cannot launch more than 32 warps.
  if (numWarps > 32)
    return 128;
  if (auto maxGRFMode = mod->getAttrOfType<StringAttr>(
          ttgi::TritonIntelGPUDialect::getMaxGRFModeAttrName()))
    if (!maxGRFMode.getValue().getAsInteger(10, entries))
      return entries;
  return 256;
}

// Whether \p v is loaded from a tensor of pointers, through layout
// conversions and transposes.
static bool isLoadedFromPointers(Value v) {
  while (true) {
    if (auto cvt = v.getDefiningOp<ttg::ConvertLayoutOp>())
      v = cvt.getSrc();
    else if (auto trans = v.getDefiningOp<tt::TransOp>())
      v = trans.getSrc();
    else
      break;
  }
  auto load = v.getDefiningOp<tt::LoadOp>();
  return load && isa<RankedTensorType>(load.getPtr().getType());
}

// Whether the 16-bit A operand and the accumulator of a warp of an emulated
// mixed dot (see isEmulatedMixedFp4ScaledDot) leave enough registers for the
// decode of B, which needs temporaries while both stay in registers. On BMG
// the emulated dot is faster than the decomposed one when they take at most
// three quarters of the registers and the accumulator at most a quarter, and
// no faster or slower otherwise (the decode spills in the K loop).
// \p rows, \p cols: the rows and columns of the result that a warp holds (see
// getEmulatedMixedFp4WarpTile).
static bool emulatedMixedFp4FitsRegisters(tt::DotScaledOp op, ModuleOp mod,
                                          int64_t rows, int64_t cols,
                                          unsigned grfEntries) {
  int64_t k = op.getA().getType().getShape()[1];
  // The bytes of a register: 4 for each lane of the sub-group.
  int64_t grfRegBytes = ttg::TritonGPUDialect::getThreadsPerWarp(mod) * 4;
  int64_t aRegs = llvm::divideCeil(rows * k * 2, grfRegBytes);
  int64_t cRegs = llvm::divideCeil(rows * cols * 4, grfRegBytes);
  return 4 * (aRegs + cRegs) <= 3 * int64_t(grfEntries) &&
         4 * cRegs <= int64_t(grfEntries);
}

// Whether the decode of B of an emulated mixed dot (see
// isEmulatedMixedFp4ScaledDot) is reused enough. Every warp along M loads and
// decodes all of its B columns, and a decoded B operand is reused only for the
// rows of its warp, while the decomposition loads and decodes B once per
// work-group and shares it through shared memory. With B loaded from a tensor
// descriptor this costs less than the emulation gains. With a load of B
// from a tensor of pointers the emulated dot is up to 1.4x slower on BMG unless
// each decoded B operand feeds at least 4 DPAS along M.
// \p rows: the rows of the result that a warp holds.
static bool emulatedMixedFp4ReusesDecode(
    tt::DotScaledOp op, int64_t rows,
    const ttgi::DpasEncodingAttr::DPASCapability &cap) {
  return !isLoadedFromPointers(op.getB()) ||
         rows >= 4 * int64_t(cap.repeatCount);
}

// The rows and columns of the result of \p op that a warp of the DPAS layout
// with \p warps per tile holds. Rounded up, so that an estimate from them is
// never below the registers taken, and at least a DPAS tile: a warp that the
// shape does not fill (more warps than tiles along a dimension) still holds a
// whole one.
static std::pair<int64_t, int64_t>
getEmulatedMixedFp4WarpTile(tt::DotScaledOp op, ArrayRef<unsigned> warps,
                            const ttgi::DpasEncodingAttr::DPASCapability &cap) {
  ArrayRef<int64_t> shape = op.getType().getShape();
  return {
      std::max<int64_t>(llvm::divideCeil(shape[0], warps[0]), cap.repeatCount),
      std::max<int64_t>(llvm::divideCeil(shape[1], warps[1]),
                        cap.executionSize)};
}

/// Whether a tt.dot with result shape `retShape` and reduction size `k` fits
/// DPAS: every dimension a power of 2, N >= executionSize, and K a multiple
/// of the native K.
static bool isDPASDotShape(ArrayRef<int64_t> retShape, int64_t k,
                           const ttgi::DpasEncodingAttr::DPASCapability &cap,
                           unsigned opsPerChan) {
  bool resultShapeSupported = llvm::all_of(retShape, [](int64_t dimension) {
    return dimension > 0 && llvm::isPowerOf2_64(dimension);
  });
  bool kLayoutSupported = k > 0 && llvm::isPowerOf2_64(k);
  const int64_t nativeK = static_cast<int64_t>(cap.systolicDepth) *
                          static_cast<int64_t>(opsPerChan);
  bool kInstructionSupported = k >= nativeK && k % nativeK == 0;
  bool nSupported = retShape.back() >= static_cast<int64_t>(cap.executionSize);
  return resultShapeSupported && kLayoutSupported && kInstructionSupported &&
         nSupported;
}

/// Whether the scales of \p op are what the block scaled DPAS takes: E8M0
/// (stored as i8 or f8E8M0FNU), one per 32 elements along K. The SPIR-V
/// extension it lowers to has no other scale format, and the lowering passes
/// each scale byte to it as an E8M0 exponent, so other scales (e.g. the E4M3
/// ones of NVFP4, one per 16 elements) must be decomposed instead (#8881).
static bool hasBlockScaleDPASScales(tt::DotScaledOp op) {
  auto isE8M0 = [](TypedValue<RankedTensorType> scale) {
    if (!scale)
      return true;
    Type elemTy = scale.getType().getElementType();
    return elemTy.isInteger(8) || isa<Float8E8M0FNUType>(elemTy);
  };
  return isE8M0(op.getAScale()) && isE8M0(op.getBScale()) &&
         op.deduceScaleFactor() == 32;
}

// Whether \p op, an mxfp4 x mxfp4 `tt.dot_scaled` on a target without
// block-scaled DPAS, is lowered with bf16 DPAS that decode the packed fp4
// operands themselves (see the DPAS lowering of tt.dot_scaled on Xe2). The
// packed operands then take the int8 DPAS operand layouts, so they are loaded
// as they are and never take a decoded bf16 copy through registers or shared
// memory; otherwise the dot is decomposed into an upcast and a bf16 tt.dot.
static bool isEmulatedFp4ScaledDot(tt::DotScaledOp op, ModuleOp mod) {
  if (tt::intel_env::getBoolEnv("TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS"))
    return false;
  // A target with bf8 DPAS lowers its DPAS as Xe3P, which does not emulate.
  if (mod->hasAttr(
          ttgi::TritonIntelGPUDialect::getSupportDPASWithBF8AttrName()))
    return false;
  if (op.getAElemType() != tt::ScaleDotElemType::E2M1 ||
      op.getBElemType() != tt::ScaleDotElemType::E2M1 || !op.getLhsKPack() ||
      !op.getRhsKPack())
    return false;
  RankedTensorType retTy = op.getType();
  if (retTy.getRank() != 2 || !retTy.getElementType().isF32())
    return false;
  if (ttg::TritonGPUDialect::getThreadsPerWarp(mod) != 16)
    return false;
  std::optional<ttgi::DpasEncodingAttr::DPASCapability> dpasCap =
      ttgi::DpasEncodingAttr::getDPASCapability(mod);
  if (!dpasCap || dpasCap->executionSize != 16 || dpasCap->systolicDepth != 8 ||
      dpasCap->repeatCount != 8)
    return false;
  // One emulated instruction is an int8-shaped M=8 x N=16 x K=64 (fp4) tile.
  int64_t m = retTy.getShape()[0], n = retTy.getShape()[1];
  int64_t kBytes = op.getA().getType().getShape()[1];
  if (m < 8 || n < 16 || kBytes % 32 != 0)
    return false;
  // The scales are mx ones, e8m0 with one byte per 32 fp4 values along K:
  // hasBlockScaleDPASScales checks that before this is called.
  return true;
}

// Whether \p op, a bf16 or fp16 x mxfp4 `tt.dot_scaled` on a target without
// block-scaled DPAS, is a candidate for the emulation with bf16 or fp16 DPAS
// whose B operand the DPAS lowering decodes from the packed fp4 bytes, one DPAS
// at a time (see the DPAS lowering of tt.dot_scaled on Xe2);
// markEmulatedMixedFp4Dots decides which candidates are emulated. The packed
// operand takes the layout of the 16-bit B operand with its pairs of K values
// merged into bytes, so it is loaded as it is, in the K order of the other
// operand; otherwise the dot is decomposed into an upcast and a tt.dot. An
// mxfp4 x bf16 or fp16 dot is not emulated (see markEmulatedMixedFp4Dots).
static bool isEmulatedMixedFp4ScaledDot(tt::DotScaledOp op, ModuleOp mod) {
  if (tt::intel_env::getBoolEnv("TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS"))
    return false;
  // A target with bf8 DPAS lowers its DPAS as Xe3P, which does not emulate.
  if (mod->hasAttr(
          ttgi::TritonIntelGPUDialect::getSupportDPASWithBF8AttrName()))
    return false;
  if (!llvm::is_contained(
          {tt::ScaleDotElemType::BF16, tt::ScaleDotElemType::FP16},
          op.getAElemType()) ||
      op.getBElemType() != tt::ScaleDotElemType::E2M1 || !op.getRhsKPack() ||
      op.getAScale())
    return false;
  RankedTensorType retTy = op.getType();
  if (retTy.getRank() != 2 || !retTy.getElementType().isF32())
    return false;
  if (ttg::TritonGPUDialect::getThreadsPerWarp(mod) != 16)
    return false;
  std::optional<ttgi::DpasEncodingAttr::DPASCapability> dpasCap =
      ttgi::DpasEncodingAttr::getDPASCapability(mod);
  if (!dpasCap || dpasCap->executionSize != 16 || dpasCap->systolicDepth != 8 ||
      dpasCap->repeatCount != 8)
    return false;
  // One DPAS is M=8 x N=16 x K=16, and a scale covers 32 values along K.
  int64_t m = retTy.getShape()[0], n = retTy.getShape()[1];
  int64_t k = op.getA().getType().getShape()[1];
  if (m < 8 || n < 16 || k % 32 != 0)
    return false;
  // The scales are mx ones, e8m0 with one byte per 32 fp4 values along K.
  // Unlike for isEmulatedFp4ScaledDot this is checked here:
  // transposeDotScaledOps and markEmulatedMixedFp4Dots call this without
  // checking the scales first.
  return hasBlockScaleDPASScales(op);
}

// The layout of a scale of an emulated mxfp4 dot (see isEmulatedFp4ScaledDot)
// that gives every thread the scales of the bytes it holds of the packed
// operand of type \p operandTy: the operand layout with the K coordinate (in
// bytes) divided by 16, the 16 bytes of one scale block. Lanes and warps that
// only move within a block hold the same scales; registers that do are
// dropped, so the scale of an operand register is the scale register whose
// index is the operand register index without the bits of the dropped
// registers (the DPAS lowering computes the same). A scale is
// [non-K, K / 32] for both operands.
static tt::LinearLayout
getEmulatedFp4ScaleLayout(RankedTensorType operandTy, unsigned opIdx,
                          ArrayRef<int64_t> scaleShape) {
  tt::LinearLayout operandLayout = ttg::toLinearLayout(operandTy);
  unsigned kDim = opIdx == 0 ? 1 : 0;
  StringAttr kRegister = StringAttr::get(operandTy.getContext(), "register");
  tt::LinearLayout::BasesT bases;
  for (const auto &[inDim, inDimBases] : operandLayout.getBases()) {
    std::vector<std::vector<int32_t>> newBases;
    for (const std::vector<int32_t> &basis : inDimBases) {
      std::vector<int32_t> newBasis = {basis[1 - kDim], basis[kDim] >> 4};
      if (inDim == kRegister && newBasis[0] == 0 && newBasis[1] == 0)
        continue;
      newBases.push_back(std::move(newBasis));
    }
    bases[inDim] = std::move(newBases);
  }
  SmallVector<StringAttr> outDims =
      tt::standardOutDimNames(operandTy.getContext(), 2);
  return tt::LinearLayout(std::move(bases),
                          {{outDims[0], int32_t(scaleShape[0])},
                           {outDims[1], int32_t(scaleShape[1])}},
                          /*requireSurjective=*/true);
}

template <typename OpTy, typename = std::enable_if_t<llvm::is_one_of<
                             OpTy, tt::DotOp, tt::DotScaledOp>::value>>
class BlockedToDPAS : public OpRewritePattern<OpTy> {
  using TensorValue = TypedValue<RankedTensorType>;

public:
  BlockedToDPAS(MLIRContext *context, int benefit, StringRef grfMode,
                bool emulateScaledFp4 = false)
      : OpRewritePattern<OpTy>(context, benefit), grfMode(grfMode),
        emulateScaledFp4(emulateScaledFp4) {}

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = op.getType();
    if (!oldRetType.getEncoding() ||
        isa<ttgi::DpasEncodingAttr>(oldRetType.getEncoding()))
      return failure();
    if constexpr (std::is_same_v<OpTy, tt::DotScaledOp>) {
      if (!hasBlockScaleDPASScales(op))
        return rewriter.notifyMatchFailure(
            op, "scales are not E8M0 with one scale per 32 elements");
    }

    auto funcOp = op->template getParentOfType<FunctionOpInterface>();
    ModuleOp mod = funcOp->template getParentOfType<ModuleOp>();
    if constexpr (std::is_same_v<OpTy, tt::DotScaledOp>) {
      if (emulateScaledFp4 && !isEmulatedFp4ScaledDot(op, mod) &&
          !op->hasAttr(
              ttgi::TritonIntelGPUDialect::getEmulatedMixedFp4AttrName()))
        return rewriter.notifyMatchFailure(
            op, "dot_scaled is neither an emulated mxfp4 x mxfp4 nor an "
                "emulated bf16/fp16 x mxfp4 dot");
    }
    // Decided by markEmulatedMixedFp4Dots, with the warps chosen below.
    bool emulatedMixed = false;
    if constexpr (std::is_same_v<OpTy, tt::DotScaledOp>)
      emulatedMixed =
          emulateScaledFp4 &&
          op->hasAttr(
              ttgi::TritonIntelGPUDialect::getEmulatedMixedFp4AttrName());

    auto dpasAnalysis = ttgi::DPASAnalysisFactory::createDPASAnalysis(mod);

    // Ensure function-wide DPAS applicability.
    if (ttgi::DPASAnalysisFactory::canUseDPAS(funcOp, dpasAnalysis) !=
        ttgi::DPASAnalysisResult::True)
      return failure();

    // Ensure operation-level DPAS applicability. An emulated mixed dot does not
    // take a mixed DPAS, but one of its 16-bit type.
    if (!emulatedMixed &&
        ttgi::DPASAnalysisFactory::canUseDPAS(op, dpasAnalysis) !=
            ttgi::DPASAnalysisResult::True)
      return failure();

    // Get DPAS capability from module.
    std::optional<ttgi::DpasEncodingAttr::DPASCapability> dpasCap =
        ttgi::DpasEncodingAttr::getDPASCapability(mod);
    if (!dpasCap.has_value())
      return failure();
    // This pattern only handles tt.dot_scaled on targets with block scale
    // DPAS, which takes fp8 operands as they are even where the non-scaled
    // DPAS does not (#8986).
    if constexpr (std::is_same_v<OpTy, tt::DotScaledOp>) {
      if (!dpasCap->supportsFP8) {
        // emplace destroys the current value before it constructs the new one.
        unsigned executionSize = dpasCap->executionSize;
        dpasCap.emplace(executionSize, /*dpasSupportsFP8=*/true);
      }
    }

    // Create a DPAS encoding for the requested number of warps.
    ArrayRef<int64_t> retShape = oldRetType.getShape();
    unsigned numWarps = ttg::lookupNumWarps(funcOp);

    TensorValue a = op.getA();
    TensorValue b = op.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());

    Type elemType = oldAType.getElementType();
    unsigned opsPerChan = getOpsPerChannel(elemType, dpasCap->supportsFP8);

    // Verify shape for DPAS dot. Does not apply to tt::DotScaledOp.
    if constexpr (std::is_same_v<OpTy, tt::DotOp>) {
      if (!isDPASDotShape(retShape, oldAType.getShape().back(), *dpasCap,
                          opsPerChan))
        return rewriter.notifyMatchFailure(
            op, "dot shape is not eligible for DPAS");
    }

    unsigned grfEntries = getMaxGRFEntries(mod, grfMode, numWarps);
    SmallVector<unsigned> warpsPerTile =
        getWarpsPerTile(op, *dpasCap, retShape, numWarps, grfEntries);
    unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(mod);

    size_t rank = retShape.size();
    SmallVector<unsigned> repCluster = ttgi::calculateRepCluster(
        *dpasCap, opsPerChan, retShape, threadsPerWarp,
        getIntOrFloatOrPtrBitWidth(oldAType.getElementType()),
        isa<Float8E5M2Type, Float8E4M3FNType>(oldAType.getElementType()),
        oldAType.getShape(), oldBType.getShape(), warpsPerTile);

    unsigned repeatCount = std::min(
        dpasCap->repeatCount, static_cast<unsigned>(retShape[rank - 2] /*M*/));
    unsigned numElemsPerRowForA =
        opsPerChan == 1
            ? dpasCap->systolicDepth
            : dpasCap->systolicDepth * 2; // A is packed to i16 or i32.
    unsigned minM = mlir::ceil<unsigned>(threadsPerWarp, numElemsPerRowForA);
    repeatCount = std::max(repeatCount, minM);

    ttgi::DPASEngineTypeVariant dpasType =
        ttgi::DPASAnalysisFactory::getDPASType(op, dpasAnalysis);

    auto dpasEnc = ttgi::DpasEncodingAttr::get(
        oldRetType.getContext(), repeatCount, dpasCap->systolicDepth,
        dpasCap->executionSize, opsPerChan, warpsPerTile, repCluster,
        threadsPerWarp,
        std::holds_alternative<ttgi::DPASEngineTypeXe3P>(dpasType) &&
                std::get<ttgi::DPASEngineTypeXe3P>(dpasType) ==
                    ttgi::DPASEngineTypeXe3P::FP32_FP32_FP4_FP4
            ? std::make_optional(2)
            : std::nullopt);

    RankedTensorType newRetType = oldRetType.cloneWithEncoding(dpasEnc);

    // Operand A is packed to i16 for scalar types < 16 bits.
    // Operand B is packed to i32.
    auto newAEncoding = ttg::DotOperandEncodingAttr::get(
        oldAType.getContext(), 0, newRetType.getEncoding(),
        opsPerChan == 1 ? opsPerChan : opsPerChan / 2);
    auto newBEncoding = ttg::DotOperandEncodingAttr::get(
        oldBType.getContext(), 1, newRetType.getEncoding(), opsPerChan);

    RankedTensorType newAType = oldAType.cloneWithEncoding(newAEncoding);
    RankedTensorType newBType = oldBType.cloneWithEncoding(newBEncoding);
    if (emulatedMixed) {
      std::optional<tt::LinearLayout> packedLayout =
          ttgi::getEmulatedMixedFp4OperandLayout(oldBType.getShape(),
                                                 newBEncoding);
      if (!packedLayout)
        return rewriter.notifyMatchFailure(
            op, "the fp4 operand cannot take the 16-bit operand layout");
      newBType = oldBType.cloneWithEncoding(ttg::LinearEncodingAttr::get(
          oldBType.getContext(), std::move(*packedLayout)));
    }

    // Convert the accumulator and the operands, after the last match failure.
    TensorValue oldAcc = op.getC();
    auto newAcc = ttg::ConvertLayoutOp::create(rewriter, oldAcc.getLoc(),
                                               newRetType, oldAcc);
    a = ttg::ConvertLayoutOp::create(rewriter, a.getLoc(), newAType, a);
    b = ttg::ConvertLayoutOp::create(rewriter, b.getLoc(), newBType, b);

    Value res = nullptr;
    if constexpr (std::is_same<OpTy, tt::DotScaledOp>::value) {
      MLIRContext *ctx = rewriter.getContext();
      auto convertScale = [&](TensorValue scale, unsigned opIdx,
                              RankedTensorType operandTy) -> TensorValue {
        if (!scale)
          return scale;
        ArrayRef<int64_t> shape = scale.getType().getShape();
        tt::LinearLayout layout =
            emulateScaledFp4
                ? getEmulatedFp4ScaleLayout(operandTy, opIdx, shape)
                : BlockScaledDPAStoLinearLayout(shape, dpasEnc, opIdx + 3);
        RankedTensorType newType = scale.getType().cloneWithEncoding(
            ttg::LinearEncodingAttr::get(ctx, layout));
        return ttg::ConvertLayoutOp::create(rewriter, scale.getLoc(), newType,
                                            scale);
      };
      TensorValue scaleA = convertScale(op.getAScale(), 0, newAType);
      TensorValue scaleB = convertScale(op.getBScale(), 1, newBType);
      auto newOp = tt::DotScaledOp::create(
          rewriter, op.getLoc(), newRetType, a, b, newAcc, scaleA, scaleB,
          op.getAElemType(), op.getBElemType(), op.getFastMath());
      res = newOp.getResult();
    } else if constexpr (std::is_same<OpTy, tt::DotOp>::value) {
      auto newOp =
          tt::DotOp::create(rewriter, op.getLoc(), newRetType, a, b, newAcc,
                            op.getInputPrecision(), op.getMaxNumImpreciseAcc());
      res = newOp.getResult();
    }
    assert(res && "Expecting a valid value");

    rewriter.replaceOpWithNewOp<ttg::ConvertLayoutOp>(op, oldRetType, res);

    return success();
  }

private:
  std::string grfMode;
  // Whether tt.dot_scaled ops are only converted when they are emulated
  // mxfp4 dots (targets without block-scaled DPAS).
  bool emulateScaledFp4;

  /// True if B plus the accumulator of the dot do not fit in \p grfEntries.
  static bool exceedsRegistersWhenDuplicated(
      Operation *dotOp, ArrayRef<int64_t> shape,
      const ttgi::DpasEncodingAttr::DPASCapability &dpasCap,
      unsigned grfEntries) {
    Value operandB = getDotOperands(dotOp).second;
    auto bType = dyn_cast<RankedTensorType>(operandB.getType());
    auto cType = dyn_cast<RankedTensorType>(dotOp->getResult(0).getType());
    if (!bType || !cType)
      return false;
    unsigned rank = shape.size();
    int64_t m = shape[rank - 2], n = shape[rank - 1];
    int64_t k = bType.getShape()[rank - 2];
    int64_t bBytes =
        k * n * getIntOrFloatOrPtrBitWidth(bType.getElementType()) / 8;
    int64_t accBytes = m * n * cType.getElementTypeBitWidth() / 8;
    // A GRF entry holds one 32-bit value per lane of the DPAS sub-group.
    int64_t grfBytes = int64_t(grfEntries) * dpasCap.executionSize * 4;
    return bBytes + accBytes > grfBytes;
  }

  /// Dots whose A operand is computed from this dot.
  static SmallVector<Operation *> getConsumersAlongA(Operation *dotOp) {
    SmallVector<Operation *> consumers;
    for (Operation *op : getChainedForwardSlice(dotOp))
      if (isa<tt::DotOp, tt::DotScaledOp>(op) &&
          getChainedDotOps(getDotOperands(op).first).contains(dotOp))
        consumers.push_back(op);
    return consumers;
  }

  /// Whether the warps should go along N instead of being duplicated along M.
  /// A producer moves only together with an oversized consumer.
  static bool
  shouldDistributeAlongN(Operation *dotOp, ArrayRef<int64_t> shape,
                         const ttgi::DpasEncodingAttr::DPASCapability &dpasCap,
                         unsigned grfEntries) {
    if (!exceedsRegistersWhenDuplicated(dotOp, shape, dpasCap, grfEntries))
      return false;
    if (!getChainedDotOps(getDotOperands(dotOp).first).empty())
      return true;
    return llvm::any_of(getConsumersAlongA(dotOp), [&](Operation *consumer) {
      auto type = cast<RankedTensorType>(consumer->getResult(0).getType());
      return exceedsRegistersWhenDuplicated(consumer, type.getShape(), dpasCap,
                                            grfEntries);
    });
  }

  SmallVector<unsigned>
  getWarpsPerTile(Operation *dotOp,
                  const ttgi::DpasEncodingAttr::DPASCapability &dpasCap,
                  const ArrayRef<int64_t> shape, unsigned numWarps,
                  unsigned grfEntries) const {
    auto filter = [&dotOp](Operation *op) {
      return op->getParentRegion() == dotOp->getParentRegion();
    };

    SetVector<Operation *> slices = getSlice(dotOp, {filter});
    for (Operation *op : slices) {
      if (isa<tt::DotOp, tt::DotScaledOp>(op) && (op != dotOp)) {
        if (auto forOp = op->getParentOfType<scf::ForOp>()) {
          // FIXME: Remove once IGC can split large 2D block loads.
          MLIRContext *ctx = forOp->getContext();
          StringRef attrName =
              ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName();
          setAttrOnBOperand(dotOp, attrName, UnitAttr::get(ctx));
          setAttrOnBOperand(op, attrName, UnitAttr::get(ctx));
        }
      }
    }

    ChainedDotKind chainedDotKind = ChainedDotKind::NoChained;
    if (auto kind = getChainedDotKindAttr(dotOp)) {
      chainedDotKind = *kind;
    }

    return distributeWarps(dotOp, chainedDotKind, dpasCap, shape, numWarps,
                           grfEntries);
  }

public:
  /// The warps per tile of the DPAS layout of \p dotOp, a dot of chained kind
  /// \p chainedDotKind (see getWarpsPerTile, which also marks the B operands of
  /// chained dots in a loop).
  static SmallVector<unsigned>
  distributeWarps(Operation *dotOp, ChainedDotKind chainedDotKind,
                  const ttgi::DpasEncodingAttr::DPASCapability &dpasCap,
                  ArrayRef<int64_t> shape, unsigned numWarps,
                  unsigned grfEntries) {
    if (chainedDotKind == ChainedDotKind::ChainedAlongA ||
        chainedDotKind == ChainedDotKind::ChainedAlongB) {
      unsigned rank = shape.size();
      assert((rank == 2 || rank == 3) && "expecting a 2D or 3D dot operation");
      SmallVector<unsigned> ret(rank, 1);
      unsigned maxNumWarpsAlongM = clampToPowerOfTwo(
          mlir::ceil<unsigned>(shape[rank - 2], dpasCap.repeatCount));
      unsigned maxNumWarpsAlongN = clampToPowerOfTwo(
          mlir::ceil<unsigned>(shape[rank - 1], dpasCap.executionSize));

      // Distribute \p warps over the batch dimension (if any) and return the
      // number of warps left to distribute over the M and N dimensions.
      auto assignBatchWarps = [&](unsigned warps) {
        if (rank == 2)
          return warps;
        unsigned batch = static_cast<unsigned>(std::max<int64_t>(shape[0], 1));
        ret[0] = std::min(clampToPowerOfTwo(batch), warps);
        return mlir::ceil<unsigned>(warps, ret[0]);
      };

      // When the chain runs through operand A, N is the K dimension of the
      // consumer dot, so distributing warps along N forces the intermediate
      // result to be exchanged between warps through shared memory on every
      // iteration of the enclosing loop. If M cannot hold more than one warp
      // (e.g. M == 1 for attention decode) there is nothing to trade: keep the
      // warps on the batch and M dimensions, because duplicating the
      // computation is cheaper than that exchange.
      //
      // The mirrored case (a chain through operand B, whose M is the K
      // dimension of the consumer dot) has the same defect but is deliberately
      // left alone: there the degenerate dimension is N, and a chain with a
      // narrow N can still have a large M. Moving the warps onto N would
      // duplicate all but one of them and forfeit that M parallelism to save a
      // per-iteration exchange -- measured 1.6x to 7.6x slower for N == 16,
      // M == 128, growing with the warp count. Trading the exchange against the
      // parallelism it costs needs a cost model rather than this guard.
      //
      // Duplicating along M only pays off while the copy fits in registers.
      if (chainedDotKind == ChainedDotKind::ChainedAlongA &&
          maxNumWarpsAlongM == 1) {
        if (shouldDistributeAlongN(dotOp, shape, dpasCap, grfEntries)) {
          ret[rank - 1] = assignBatchWarps(numWarps);
          return ret;
        }
        ret[rank - 2] = assignBatchWarps(numWarps);
        return ret;
      }

      if (chainedDotKind == ChainedDotKind::ChainedAlongA) {
        ret[rank - 2] = std::min(maxNumWarpsAlongM, numWarps);
        ret[rank - 1] = std::min(maxNumWarpsAlongN,
                                 mlir::ceil<unsigned>(numWarps, ret[rank - 2]));
      } else {
        ret[rank - 1] = std::min(maxNumWarpsAlongN, numWarps);
        ret[rank - 2] = std::min(maxNumWarpsAlongM,
                                 mlir::ceil<unsigned>(numWarps, ret[rank - 1]));
      }

      unsigned numWarpsUsed = ret[rank - 1] * ret[rank - 2];
      if (numWarpsUsed < numWarps) {
        unsigned remainingWarps =
            assignBatchWarps(mlir::ceil<unsigned>(numWarps, numWarpsUsed));

        // Put remaining parallelism on the non-chained dot dimension.
        if (chainedDotKind == ChainedDotKind::ChainedAlongA) {
          ret[rank - 1] *= remainingWarps;
        } else {
          ret[rank - 2] *= remainingWarps;
        }
      }

      return ret;
    }

    SmallVector<unsigned> ret = ttgi::calculateWarpsPerTile(
        dpasCap.repeatCount, dpasCap.executionSize, shape, numWarps);
    return ret;
  }
};

class UpcastScaledBlocked : public OpRewritePattern<tt::DotScaledOp> {

public:
  using OpRewritePattern<tt::DotScaledOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::DotScaledOp scaledDotOp,
                                PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = scaledDotOp.getType();
    if (!oldRetType.getEncoding() ||
        isa<ttgi::DpasEncodingAttr>(oldRetType.getEncoding()))
      return failure();
    // The upcast only prepares the operands for the block scaled DPAS, so with
    // scales it cannot take, leave the tt.dot_scaled to the decomposition.
    // Without this check the rebuilt tt.dot_scaled keeps the same scales,
    // BlockedToDPAS rejects it, and it is upcast again, forever.
    if (!hasBlockScaleDPASScales(scaledDotOp))
      return rewriter.notifyMatchFailure(
          scaledDotOp, "scales are not E8M0 with one scale per 32 elements");

    tt::ScaleDotElemType precA;
    tt::ScaleDotElemType precB;
    if (!(scaledDotOp.getRhsKPack() && scaledDotOp.getLhsKPack())) {
      // BDPAS only supports the fp4 which is packed along K for the A and B
      // matrices. Upcast A and B to unpack the FP4 which is packed on non-k
      // dim. FP16 is chosen here because:
      // 1. It can represent all FP4 values exactly (without rounding)
      // 2. Sufficient range for the FP4.
      // 3. The Fp4ToFp only supports upcast to fp16/bf16 for now.
      precA = precB = tt::ScaleDotElemType::FP16;
    } else {
      // Upcast A and B for mixed types.
      std::optional<std::tuple<tt::ScaleDotElemType, tt::ScaleDotElemType>>
          computeType = getComputeType(scaledDotOp.getAElemType(),
                                       scaledDotOp.getBElemType(), rewriter);
      if (!computeType)
        return failure();
      precA = std::get<0>(*computeType);
      precB = std::get<1>(*computeType);
    }

    TypedValue<RankedTensorType> A =
        upcastMatrix(rewriter, scaledDotOp, 0, precA);
    TypedValue<RankedTensorType> B =
        upcastMatrix(rewriter, scaledDotOp, 1, precB);
    auto newDot = tt::DotScaledOp::create(
        rewriter, scaledDotOp.getLoc(), scaledDotOp->getResultTypes(), A, B,
        scaledDotOp.getC(), scaledDotOp.getAScale(), scaledDotOp.getBScale(),
        precA, precB, scaledDotOp.getFastMath(), scaledDotOp.getLhsKPack(),
        scaledDotOp.getRhsKPack());
    if (auto chainedDotKind = getChainedDotKindAttr(scaledDotOp))
      setChainedDotKindAttr(newDot, *chainedDotKind);

    rewriter.replaceOp(scaledDotOp, newDot);
    return success();
  }

private:
  static std::optional<unsigned>
  getScaleDotElemTypeBitWidth(tt::ScaleDotElemType type) {
    switch (type) {
    case tt::ScaleDotElemType::E2M1:
      return 4;
    case tt::ScaleDotElemType::E4M3:
    case tt::ScaleDotElemType::E5M2:
      return 8;
    case tt::ScaleDotElemType::BF16:
    case tt::ScaleDotElemType::FP16:
      return 16;
    default:
      // For other unsupported float types.
      return std::nullopt;
    }
  };

  // Retrieve the precision type of matrix A and B supported by bdpas for mixed
  // tt.dot_scaled operations.
  std::optional<std::tuple<tt::ScaleDotElemType, tt::ScaleDotElemType>>
  getComputeType(tt::ScaleDotElemType aType, tt::ScaleDotElemType bType,
                 PatternRewriter &rewriter) const {
    if (aType == bType) // Skip dot_scaled when it is not mixed precision.
      return std::nullopt;
    std::optional<unsigned> aBitWidth = getScaleDotElemTypeBitWidth(aType);
    std::optional<unsigned> bBitWidth = getScaleDotElemTypeBitWidth(bType);
    if (!aBitWidth || !bBitWidth) // unsupported type.
      return std::nullopt;
    unsigned minBitWidth = std::min(*aBitWidth, *bBitWidth);
    unsigned maxBitWidth = std::max(*aBitWidth, *bBitWidth);
    if (minBitWidth < maxBitWidth) {
      // align to the larger bit width type.
      if (minBitWidth == 4) {
        // There is limitation in Fp4ToFpOp that it only supports to upcast to
        // fp16/bf16.
        if (aType == tt::ScaleDotElemType::FP16 ||
            bType == tt::ScaleDotElemType::FP16)
          return std::make_tuple(tt::ScaleDotElemType::FP16,
                                 tt::ScaleDotElemType::FP16);
        else
          return std::make_tuple(tt::ScaleDotElemType::BF16,
                                 tt::ScaleDotElemType::BF16);
      }

      if (aBitWidth > bBitWidth) {
        return std::make_tuple(aType, aType);
      } else {
        return std::make_tuple(bType, bType);
      }
    } else {
      // align to the type with larger range.
      assert(minBitWidth != 4 &&
             "invalid packed dot_scaled with different fp4");

      if (minBitWidth == 8) {
        // BDPAS support mixed fp8 natively.
        return std::nullopt;
      }

      if (minBitWidth == 16) {
        return std::make_tuple(tt::ScaleDotElemType::BF16,
                               tt::ScaleDotElemType::BF16);
      }
    }
    return std::nullopt;
  }

  // Upcast the matrix A or B of the tt.dot_scaled.
  TypedValue<RankedTensorType>
  upcastMatrix(PatternRewriter &rewriter, tt::DotScaledOp scaledDotOp,
               int opIdx, tt::ScaleDotElemType computeType) const {
    TypedValue<RankedTensorType> v =
        opIdx == 0 ? scaledDotOp.getA() : scaledDotOp.getB();
    bool isFp4 =
        tt::ScaleDotElemType::E2M1 ==
        (opIdx == 0 ? scaledDotOp.getAElemType() : scaledDotOp.getBElemType());

    Location loc = v.getLoc();
    int64_t rank = v.getType().getRank();
    int64_t kDim = opIdx == 0 ? rank - 1 : rank - 2;

    // Upcast value to computeType (fp16/bf16)
    if (isFp4) {
      bool kPack =
          opIdx == 0 ? scaledDotOp.getLhsKPack() : scaledDotOp.getRhsKPack();
      int64_t packDim = kPack ? kDim : (opIdx == 0 ? rank - 2 : rank - 1);
      v = ttg::Fp4ToFpOp::create(rewriter, loc, v,
                                 getScalarType(rewriter, computeType), packDim);
    } else {
      RankedTensorType vType =
          v.getType().clone(getScalarType(rewriter, computeType));
      tt::FpToFpOp op =
          tt::FpToFpOp::create(rewriter, loc, vType, v, tt::RoundingModeAttr{});
      v = cast<TypedValue<RankedTensorType>>(op.getResult());
    }
    return v;
  }

  FloatType getScalarType(PatternRewriter &rewriter,
                          tt::ScaleDotElemType computeType) const {
    mlir::MLIRContext *ctx = rewriter.getContext();
    switch (computeType) {
    case tt::ScaleDotElemType::BF16:
      return rewriter.getBF16Type();
    case tt::ScaleDotElemType::FP16:
      return rewriter.getF16Type();
    case tt::ScaleDotElemType::E5M2:
      return mlir::Float8E5M2Type::get(ctx);
    case tt::ScaleDotElemType::E4M3:
      return mlir::Float8E4M3FNType::get(ctx);
    case tt::ScaleDotElemType::E2M1:
      return mlir::Float4E2M1FNType::get(ctx);
    default:
      assert(false && "unsupported precision type");
    }
    return {};
  }
};

} // namespace

static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                            Type promotedType) {
  auto tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                .cloneWith(std::nullopt, promotedType);
  Type elemType = tensorPromotedType.getElementType();

  return llvm::TypeSwitch<Type, Value>(elemType)
      .Case<FloatType>([&](auto) {
        return tt::FpToFpOp::create(builder, loc, tensorPromotedType, operand,
                                    tt::RoundingModeAttr{});
      })
      .Case<IntegerType>([&](auto) {
        unsigned tgtBitWidth = elemType.getIntOrFloatBitWidth(),
                 valBitWidth = cast<RankedTensorType>(operand.getType())
                                   .getElementTypeBitWidth();
        Operation *castOp =
            (valBitWidth <= tgtBitWidth)
                ? arith::ExtSIOp::create(builder, loc, tensorPromotedType,
                                         operand)
                : arith::TruncIOp::create(builder, loc, tensorPromotedType,
                                          operand);
        return castOp->getResult(0);
      });
}

// Replaces \p dotOp, which has a bf16 accumulator, with a dot that accumulates
// in fp32 followed by a single RTNE rounding of the result to bf16.
static tt::DotOp accumulateInF32(tt::DotOp dotOp) {
  OpBuilder builder(dotOp);
  Location loc = dotOp.getLoc();
  RankedTensorType DType = dotOp.getD().getType();
  RankedTensorType f32Type = DType.clone(builder.getF32Type());
  auto acc = tt::FpToFpOp::create(builder, loc, f32Type, dotOp.getC(),
                                  tt::RoundingModeAttr{});
  auto f32Dot = tt::DotOp::create(builder, loc, f32Type, dotOp.getA(),
                                  dotOp.getB(), acc, dotOp.getInputPrecision(),
                                  dotOp.getMaxNumImpreciseAcc());
  auto result = tt::FpToFpOp::create(
      builder, loc, DType, f32Dot.getD(),
      tt::RoundingModeAttr::get(builder.getContext(), tt::RoundingMode::RTNE));
  dotOp.replaceAllUsesWith(result.getResult());
  dotOp.erase();
  return f32Dot;
}

// Returns how many threads hold each element of \p dotOperand on average: its
// elements per thread over an even split of the tensor across the CTA.
static double getDotOperandReplication(Value dotOperand) {
  auto type = cast<RankedTensorType>(dotOperand.getType());
  auto mod = dotOperand.getParentRegion()->getParentOfType<ModuleOp>();
  int64_t numThreads =
      int64_t(ttg::lookupNumWarps(dotOperand.getParentRegion())) *
      ttg::TritonGPUDialect::getThreadsPerWarp(mod);
  return double(ttg::getTotalElemsPerThread(type)) * numThreads /
         double(product(type.getShape()));
}

// Promotes \p operand like promoteOperand. When \p operand is an fp8 layout
// conversion into a dot operand layout, which replicates each element across
// threads, the fp8 values can be decoded before the conversion instead, once
// per element rather than once per copy. They are decoded only to a 16-bit
// type (fp16 for an fp32 promotion, which is exact for fp8), and a wider
// promotion is finished in the dot operand layout, where it is a single cheap
// instruction: moving 32-bit values through the layout conversion costs more
// registers than it saves. The decode is only moved while it takes several
// instructions: with native fp8 conversion, fp8 -> fp16 is a single builtin,
// as cheap as the casts of other types (e.g. int8, fp16), which stay in the
// dot operand layout, while fp8 -> bf16 is still emulated. An fp16 decode of
// an operand with little replication keeps the cast in the dot operand layout
// too.
// The decode is placed right after the source, so it runs once and is hoisted
// with it (e.g. out of a loop), at the cost of keeping the decoded 16-bit
// value live from there; the new conversion is placed at the builder's
// insertion point (the dot), so the replicated value is created where it is
// used.
static Value promoteOperandBeforeLayoutConversion(OpBuilder &builder,
                                                  Location loc, Value operand,
                                                  Type promotedType) {
  Type elemType = getElementTypeOrSelf(operand);
  bool isFP8 =
      isa<FloatType>(elemType) && elemType.getIntOrFloatBitWidth() == 8;
  auto cvtOp = operand.getDefiningOp<ttg::ConvertLayoutOp>();
  if (!isFP8 || !cvtOp ||
      isa<ttg::DotOperandEncodingAttr>(cvtOp.getSrc().getType().getEncoding()))
    return promoteOperand(builder, loc, operand, promotedType);

  // fp8 -> bf16 is always emulated, so it is moved for any replication. An
  // fp16 decode can be cheap (a shift for e5m2, a builtin with native fp8
  // conversion): on BMG, moving it paid off only for operands replicated at
  // least 16 times.
  constexpr double minReplication = 16;
  Type decodedType = promotedType.getIntOrFloatBitWidth() > 16
                         ? builder.getF16Type()
                         : promotedType;
  if (!decodedType.isBF16()) {
    auto mod = operand.getParentRegion()->getParentOfType<ModuleOp>();
    if (mod->hasAttr(
            ttgi::TritonIntelGPUDialect::getSupportF8ConversionAttrName()) ||
        getDotOperandReplication(operand) < minReplication)
      return promoteOperand(builder, loc, operand, promotedType);
  }

  Value decodedSrc;
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointAfterValue(cvtOp.getSrc());
    decodedSrc = promoteOperand(builder, loc, cvtOp.getSrc(), decodedType);
  }
  auto decodedTy = cast<RankedTensorType>(operand.getType())
                       .cloneWith(std::nullopt, decodedType);
  Value decoded = ttg::ConvertLayoutOp::create(builder, cvtOp.getLoc(),
                                               decodedTy, decodedSrc);
  if (decodedType == promotedType)
    return decoded;
  return promoteOperand(builder, loc, decoded, promotedType);
}

// promote operands of dot op if the existing combination is not natively
// supported.
static void decomposeMixedModeDotOp(ModuleOp mod) {
  mod.walk([](tt::DotOp dotOp) -> void {
    auto D = dotOp.getD();
    OpBuilder builder(dotOp);
    Type AElType = dotOp.getA().getType().getElementType();
    auto dpasLayout =
        dyn_cast<ttgi::DpasEncodingAttr>(D.getType().getEncoding());

    Type promoteType;
    if (dpasLayout) {
      // FP8 is not always natively supported by the DPAS instruction.
      // Promote it when needed.
      bool isNativeFP8 = isa<Float8E5M2Type, Float8E4M3FNType>(AElType);
      auto mod = dotOp->getParentOfType<ModuleOp>();
      bool supportsFP8 = mod->hasAttr(
          ttgi::TritonIntelGPUDialect::getSupportDPASWithBF8AttrName());
      if (supportsFP8 || !isNativeFP8)
        return;
      // Extend to fp16, which is exact for fp8. DPAS has a bf16 accumulator
      // only for bf16 operands, so a dot with a bf16 accumulator accumulates
      // in fp32 and rounds the result to bf16 once.
      if (D.getType().getElementType().isBF16()) {
        dotOp = accumulateInF32(dotOp);
        builder.setInsertionPoint(dotOp);
      }
      promoteType = builder.getF16Type();
    } else {
      // FMA case.
      Type DElType = D.getType().getElementType();
      if (DElType.isBF16()) {
        // FMA rounds the accumulator after every multiply-add, and IGC lowers
        // a bf16 multiply-add to a `mad` with a bf16 destination, which rounds
        // toward zero. Accumulate in fp32 and round the result once instead,
        // as bf16 DPAS does per instruction. This covers bf16 and fp8 dots
        // that cannot use DPAS (e.g. fp8 without fp8 DPAS).
        // fp16 accumulators are intentionally left as is: an fp16 multiply-add
        // rounds to nearest.
        dotOp = accumulateInF32(dotOp);
        DElType = builder.getF32Type();
      }
      if (AElType == DElType)
        return;
      promoteType = DElType;
      builder.setInsertionPoint(dotOp);
    }

    Location loc = dotOp.getLoc();
    auto promote =
        dpasLayout ? promoteOperand : promoteOperandBeforeLayoutConversion;
    Value oldA = dotOp.getA(), oldB = dotOp.getB();
    dotOp.setOperand(0, promote(builder, loc, oldA, promoteType));
    dotOp.setOperand(1, promote(builder, loc, oldB, promoteType));
    // Drop layout conversions that the promotion left unused.
    if (auto cvtOp = oldA.getDefiningOp<ttg::ConvertLayoutOp>();
        cvtOp && cvtOp->use_empty())
      cvtOp->erase();
    if (oldB != oldA)
      if (auto cvtOp = oldB.getDefiningOp<ttg::ConvertLayoutOp>();
          cvtOp && cvtOp->use_empty())
        cvtOp->erase();
  });
}

static void updateValueType(Value v, Attribute encoding,
                            ArrayRef<int64_t> shape) {
  auto tensorType = cast<RankedTensorType>(v.getType());
  auto newType =
      RankedTensorType::get(shape, tensorType.getElementType(), encoding);
  v.setType(newType);
}

static std::optional<tt::TransOp>
updateUsers(Value result, const SetVector<Operation *> &slice) {
  if (llvm::any_of(result.getUsers(),
                   [&](Operation *user) { return slice.count(user) == 0; })) {
    OpBuilder builder(result.getContext());
    builder.setInsertionPointAfterValue(result);
    auto transOp =
        tt::TransOp::create(builder, result.getLoc(), result, ArrayRef({1, 0}));
    result.replaceUsesWithIf(transOp.getResult(), [&](OpOperand &operand) {
      return operand.getOwner() != transOp.getOperation() &&
             slice.count(operand.getOwner()) == 0;
    });
    return transOp;
  }
  return std::nullopt;
}

// TODO: Sync the transpose in the IR, this is done to avoid generating convert
// layout when we have a transpose right after a dot as mma layout cannot be
// propagated through transpose op. Once we have layouts that can represent
// transposed MMA we can remove this transformation.
static void sinkTransposeOp(tt::TransOp input) {
  SmallVector<tt::TransOp> queue = {input};
  while (!queue.empty()) {
    tt::TransOp transOp = queue.back();
    Value currentValue = transOp.getResult();
    queue.pop_back();
    mlir::ForwardSliceOptions options;
    options.filter = [](Operation *op) {
      if (op->hasTrait<OpTrait::Elementwise>() && op->getNumOperands() == 1)
        return true;
      if (isa<scf::YieldOp>(op))
        return isa<scf::ForOp>(op->getParentOp());
      return isa<ttg::ConvertLayoutOp>(op);
    };
    SetVector<Operation *> slice;
    mlir::getForwardSlice(currentValue, &slice, options);
    for (Operation *op : slice) {
      if (op->hasTrait<OpTrait::Elementwise>()) {
        // Update users of transpose op.
        if (op->getOperand(0) == transOp.getResult())
          op->setOperand(0, transOp.getOperand());
        // Update the type of the result.
        for (Value result : op->getResults()) {
          auto srcType = cast<RankedTensorType>(op->getOperand(0).getType());
          updateValueType(result, srcType.getEncoding(), srcType.getShape());
          updateUsers(result, slice);
        }
        continue;
      }
      if (auto cvtOp = dyn_cast<ttg::ConvertLayoutOp>(op)) {
        // Update users of transpose op.
        if (op->getOperand(0) == transOp.getResult())
          op->setOperand(0, transOp.getOperand());
        auto resultEncoding = cvtOp.getType().getEncoding();
        auto newDstEncoding = ttgi::inferSrcEncoding(transOp, resultEncoding);
        assert(newDstEncoding && "Expecting valid result encoding");
        auto srcType = cast<RankedTensorType>(cvtOp.getOperand().getType());
        updateValueType(cvtOp.getResult(), newDstEncoding, srcType.getShape());
        updateUsers(cvtOp.getResult(), slice);
        continue;
      }
      assert(isa<scf::YieldOp>(op) &&
             "Transpose forward slice should contain "
             "only elementwise, convert layout and yield ops.");
      auto forOp = cast<scf::ForOp>(op->getParentOp());
      for (OpOperand &operand : op->getOpOperands()) {
        Operation *def = operand.get().getDefiningOp();
        if (def && (slice.count(def)) || def == transOp.getOperation()) {
          if (def == transOp.getOperation())
            operand.set(transOp.getOperand());
          Type newType = operand.get().getType();
          forOp.getResult(operand.getOperandNumber()).setType(newType);
          std::optional<tt::TransOp> retTrans =
              updateUsers(forOp.getResult(operand.getOperandNumber()), slice);
          // Recursively try to propagate the new transpose inserted.
          if (retTrans.has_value())
            queue.push_back(retTrans.value());
          forOp.getRegionIterArg(operand.getOperandNumber()).setType(newType);
          std::optional<tt::TransOp> argTrans = updateUsers(
              forOp.getRegionIterArg(operand.getOperandNumber()), slice);
          if (argTrans.has_value())
            queue.push_back(argTrans.value());
          OpBuilder builder(forOp);
          OpOperand &init = forOp.getInitsMutable()[operand.getOperandNumber()];
          auto initTranspose = tt::TransOp::create(
              builder, forOp.getLoc(), init.get(), ArrayRef({1, 0}));
          init.set(initTranspose);
        }
      }
    }
  }
}

static tt::TransOp transposeDotScaledOp(tt::DotScaledOp dotOp) {
  OpBuilder builder(dotOp);
  Value lhs = dotOp.getA();
  std::array<int, 2> transOrder = {1, 0};
  auto lhsTransposed =
      tt::TransOp::create(builder, lhs.getLoc(), lhs, transOrder);
  Value rhs = dotOp.getB();
  auto rhsTransposed =
      tt::TransOp::create(builder, rhs.getLoc(), rhs, transOrder);
  Value c = dotOp.getC();
  auto cTransposed = tt::TransOp::create(builder, c.getLoc(), c, transOrder);
  auto result = tt::DotScaledOp::create(
      builder, dotOp.getLoc(), cTransposed.getType(), rhsTransposed,
      lhsTransposed, cTransposed, dotOp.getBScale(), dotOp.getAScale(),
      dotOp.getBElemType(), dotOp.getAElemType(), dotOp.getFastMath(),
      /*lhs_k_pack=*/dotOp.getRhsKPack(),
      /*rhs_k_pack=*/dotOp.getLhsKPack());
  auto transOp =
      tt::TransOp::create(builder, result.getLoc(), result, transOrder);
  dotOp.replaceAllUsesWith(transOp.getOperation());
  dotOp.erase();
  return transOp;
}

// Whether \p dotOp, an emulated mixed dot candidate (see
// isEmulatedMixedFp4ScaledDot), is emulated: it fits its registers (see
// emulatedMixedFp4FitsRegisters) and reuses its decoded B operands (see
// emulatedMixedFp4ReusesDecode) with the warps BlockedToDPAS chooses for its
// chained-dot kind in the current IR.
static bool emulatedMixedFp4Fits(tt::DotScaledOp dotOp, ModuleOp m,
                                 StringRef grfMode,
                                 ChainedDotKindMap &chainedDotKinds) {
  std::optional<ttgi::DpasEncodingAttr::DPASCapability> dpasCap =
      ttgi::DpasEncodingAttr::getDPASCapability(m);
  auto funcOp = dotOp->getParentOfType<FunctionOpInterface>();
  if (!dpasCap || !funcOp)
    return false;
  unsigned numWarps = ttg::lookupNumWarps(funcOp);
  unsigned grfEntries = getMaxGRFEntries(m, grfMode, numWarps);
  SmallVector<unsigned> warps = BlockedToDPAS<tt::DotScaledOp>::distributeWarps(
      dotOp, computeChainedDotKind(dotOp, chainedDotKinds), *dpasCap,
      dotOp.getType().getShape(), numWarps, grfEntries);
  auto [rows, cols] = getEmulatedMixedFp4WarpTile(dotOp, warps, *dpasCap);
  return emulatedMixedFp4FitsRegisters(dotOp, m, rows, cols, grfEntries) &&
         emulatedMixedFp4ReusesDecode(dotOp, rows, *dpasCap);
}

static bool hasScaleOnBOnly(tt::DotScaledOp dotOp) {
  // The rewrite uses rank-2 transposes; batched dots are decomposed as-is.
  return dotOp.getType().getRank() == 2 && !dotOp.getAScale() &&
         dotOp.getBScale();
}

// Transposes \p dotOps, so that the decomposition has their scale on A.
static void transposeDotScaledOps(ArrayRef<tt::DotScaledOp> dotOps) {
  SmallVector<tt::TransOp> transposes;
  for (tt::DotScaledOp dotOp : dotOps)
    transposes.push_back(transposeDotScaledOp(dotOp));
  for (tt::TransOp transpose : transposes)
    sinkTransposeOp(transpose);
}

// Transposes the dots with a scale on B only, so that the decomposition has it
// on A, except the candidates for emulation (bf16 or fp16 x mxfp4, see
// isEmulatedMixedFp4ScaledDot), which take their mxfp4 operand as B. A dot that
// is not emulated keeps the orientation of the decomposition. An mxfp4 x bf16
// or fp16 dot is not emulated: transposing it makes the 2D block loads of both
// operands transposed ones, which costs more than the emulation gains.
//
// Whether a candidate is emulated depends on its warps, which depend on its
// chained-dot kind, which transposing other dots can change (a dot feeding A of
// a transposed dot then feeds B), and so can foldTransposeIntoProducers. So the
// other dots are transposed first (here), then the candidates in a region that
// the fold rewrites (transposeFoldedEmulationCandidates), then the transposes
// are folded, and then markEmulatedMixedFp4Dots transposes the candidates that
// do not fit, until every remaining candidate fits in the IR BlockedToDPAS
// sees, and marks those for BlockedToDPAS (see getEmulatedMixedFp4AttrName).
static void transposeDotScaledOps(ModuleOp m) {
  SmallVector<tt::DotScaledOp> toTranspose;
  m.walk([&](tt::DotScaledOp dotOp) {
    if (hasScaleOnBOnly(dotOp) && !isEmulatedMixedFp4ScaledDot(dotOp, m))
      toTranspose.push_back(dotOp);
  });
  transposeDotScaledOps(toTranspose);
}

static void markEmulatedMixedFp4Dots(ModuleOp m, StringRef grfMode) {
  SmallVector<tt::DotScaledOp> toTranspose;
  SmallVector<tt::DotScaledOp> emulated;
  while (true) {
    transposeDotScaledOps(toTranspose);
    // A transposed candidate has its scale on A, so it is not a candidate
    // anymore and the loop ends.
    toTranspose.clear();
    emulated.clear();
    ChainedDotKindMap chainedDotKinds;
    m.walk([&](tt::DotScaledOp dotOp) {
      if (dotOp.getType().getRank() != 2 ||
          !isEmulatedMixedFp4ScaledDot(dotOp, m))
        return;
      if (emulatedMixedFp4Fits(dotOp, m, grfMode, chainedDotKinds))
        emulated.push_back(dotOp);
      else if (hasScaleOnBOnly(dotOp))
        toTranspose.push_back(dotOp);
      // A candidate without scales that does not fit is decomposed as it is,
      // as without the emulation.
    });
    if (toTranspose.empty())
      break;
  }
  for (tt::DotScaledOp dotOp : emulated)
    dotOp->setAttr(ttgi::TritonIntelGPUDialect::getEmulatedMixedFp4AttrName(),
                   UnitAttr::get(m.getContext()));
}

// Fold a tt.trans of a computed tile into its producers:
//
//   %s  = tt.dot %a, %b, %c
//   %p  = f(%s, broadcast(expand_dims(%x, 1)), ...)
//   %pT = tt.trans %p {order = [1, 0]} -> [truncf] -> cvt -> tt.dot %pT (as A)
// becomes
//   %sT = tt.dot trans(%b), trans(%a), trans(%c)
//   %pT = f(%sT, broadcast(expand_dims(%x, 0)), ...)
//
// The tt.trans gives the A operand of the consuming dot a layout with the
// warps along dim 1, while DPAS A needs them along dim 0, so the operand goes
// through shared memory. Computing the tile transposed keeps it in registers.
//
// The rewritten region is the backward slice of all such transposes in one
// function or loop body. Its ops are rank-2 elementwise ops, broadcast,
// convert_layout and tt.dot, all in that block, and none of its values may be
// used outside it. It ends at leaves that are cheap to transpose: splats and
// splat constants, expand_dims of a rank-1 value (the axis swaps), tt.trans
// (it cancels), descriptor loads (when RemoveLayoutConversions later gives each
// use its own load, LowerTo2DBlockLoad folds trans(load) into a transposed 2D
// block load; otherwise the transpose stays), select conditions (one tt.trans
// of the mask) and values defined outside the block (transposed once there).
// Every new value takes the type tt.trans infers for the old one, so the types
// seen by the users of the transposes do not change.
namespace {

constexpr std::array<int32_t, 2> transposeOrder = {1, 0};

bool isTranspose2D(tt::TransOp trans) {
  return trans.getOrder() == ArrayRef<int32_t>(transposeOrder);
}

RankedTensorType getTransposedType(RankedTensorType type) {
  ArrayRef<int64_t> shape = type.getShape();
  Attribute encoding = type.getEncoding();
  Attribute transEncoding;
  if (encoding &&
      failed(cast<tt::DialectInferLayoutInterface>(&encoding.getDialect())
                 ->inferTransOpEncoding(encoding, shape, transposeOrder,
                                        transEncoding, std::nullopt)))
    return {};
  return RankedTensorType::get({shape[1], shape[0]}, type.getElementType(),
                               transEncoding);
}

// The value a dot operand is converted from: dot operands are a
// convert_layout to #dot_op at this point of the pipeline.
Value getDotOperandSource(Value operand,
                          SmallVectorImpl<Operation *> *cvts = nullptr) {
  while (auto cvt = operand.getDefiningOp<ttg::ConvertLayoutOp>()) {
    if (cvts)
      cvts->push_back(cvt);
    operand = cvt.getSrc();
  }
  return operand;
}

// The tt.dot that the single-use chain from `trans` reaches as operand A, or
// null.
tt::DotOp getDotFedAsA(tt::TransOp trans) {
  Value value = trans.getResult();
  while (value.hasOneUse()) {
    Operation *user = *value.getUsers().begin();
    if (auto dot = dyn_cast<tt::DotOp>(user))
      return dot.getA() == value ? dot : tt::DotOp();
    if (!isa<arith::TruncFOp, tt::FpToFpOp, ttg::ConvertLayoutOp>(user))
      return {};
    value = user->getResult(0);
  }
  return {};
}

// The shape check of BlockedToDPAS for `dot` with result shape `shape`.
bool fitsDPASShape(tt::DotOp dot, ArrayRef<int64_t> shape,
                   const ttgi::DpasEncodingAttr::DPASCapability &dpasCap) {
  RankedTensorType aType = dot.getA().getType();
  return isDPASDotShape(
      shape, aType.getShape().back(), dpasCap,
      getOpsPerChannel(aType.getElementType(), dpasCap.supportsFP8));
}

bool isFreeLeaf(Operation *def) {
  if (auto cst = dyn_cast<arith::ConstantOp>(def))
    return isa<SplatElementsAttr>(cst.getValue());
  if (auto expandDims = dyn_cast<tt::ExpandDimsOp>(def))
    return expandDims.getSrc().getType().getRank() == 1;
  if (auto trans = dyn_cast<tt::TransOp>(def))
    return isTranspose2D(trans);
  return isa<tt::SplatOp, tt::DescriptorLoadOp>(def);
}

// A select's i1 condition is transposed once as a whole, as in
// tl.trans(mask). Pulling its compares into the region would build the mask in
// the dot layout, which keeps more values live across the dots. It is decided
// per value, so a mask with other uses is still a leaf.
bool isSelectCondition(Value value) {
  return llvm::any_of(value.getUsers(), [&](Operation *user) {
    auto select = dyn_cast<arith::SelectOp>(user);
    return select && select.getCondition() == value;
  });
}

bool isInterior(Operation *op) {
  if (op->getNumResults() != 1)
    return false;
  // A dot that has no DPAS layout yet; transposeDot rebuilds its operand
  // encodings on a blocked parent.
  if (auto dot = dyn_cast<tt::DotOp>(op))
    return llvm::all_of(ValueRange{dot.getA(), dot.getB()}, [](Value v) {
      auto encoding = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
          cast<RankedTensorType>(v.getType()).getEncoding());
      return encoding && isa<ttg::BlockedEncodingAttr>(encoding.getParent());
    });
  if (isa<tt::BroadcastOp, ttg::ConvertLayoutOp>(op))
    return true;
  return op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op);
}

// Bounds the compile time of the walks; not a cost model.
constexpr unsigned maxRegionOps = 256;

// A value the region transposes as a whole instead of walking into it.
bool isLeaf(Value value, Operation *def, Block *block) {
  return isFreeLeaf(def) || def->getBlock() != block ||
         isSelectCondition(value);
}

// Whether the backward slice of `root`, walked with collectRegion's leaf and
// interior rules, has a dot. It is decided per transpose: one without a dot is
// not a root even when another transpose of its block is.
bool sliceHasDot(tt::TransOp root) {
  Block *block = root->getBlock();
  SmallVector<Value> worklist = {root.getSrc()};
  DenseSet<Operation *> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    Operation *def = value.getDefiningOp();
    if (!def || isLeaf(value, def, block) || !isInterior(def) ||
        !visited.insert(def).second)
      continue;
    if (isa<tt::DotOp>(def))
      return true;
    if (visited.size() > maxRegionOps)
      return false;
    llvm::append_range(worklist, def->getOperands());
  }
  return false;
}

struct TransposeRegion {
  SmallVector<tt::TransOp> roots;
  // Interior ops, in program order.
  SmallVector<Operation *> ops;
  SetVector<Value> leaves;
  // The convert_layout ops between a dot of the region and its A and B
  // sources; they are replaced along with the dot.
  SmallVector<Operation *> operandCvts;
};

// \p candidates: if set, a tt.dot_scaled with a scale on B only (a candidate
// for emulation, see transposeFoldedEmulationCandidates) is a leaf instead of
// rejecting the region, and is added to it.
std::optional<TransposeRegion>
collectRegion(ArrayRef<tt::TransOp> roots,
              const ttgi::DpasEncodingAttr::DPASCapability &dpasCap,
              SmallVectorImpl<tt::DotScaledOp> *candidates = nullptr) {
  Block *block = roots.front()->getBlock();
  TransposeRegion region;
  region.roots.assign(roots.begin(), roots.end());
  SetVector<Operation *> ops;
  SmallVector<Value> worklist;
  for (tt::TransOp root : roots) {
    // The rewrite gives the users of a root the transposed source, so the
    // root's type must be the one getTransposedType builds.
    auto srcType = dyn_cast<RankedTensorType>(root.getSrc().getType());
    if (!srcType || srcType.getRank() != 2 ||
        root.getType() != getTransposedType(srcType))
      return std::nullopt;
    worklist.push_back(root.getSrc());
  }

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    auto type = dyn_cast<RankedTensorType>(value.getType());
    // Scalar operands of elementwise ops stay as they are.
    if (!type)
      continue;
    if (type.getRank() != 2 || !getTransposedType(type))
      return std::nullopt;
    Operation *def = value.getDefiningOp();
    // Block arguments, e.g. loop-carried values, are not handled.
    if (!def)
      return std::nullopt;
    if (isLeaf(value, def, block)) {
      region.leaves.insert(value);
      continue;
    }
    if (!isInterior(def)) {
      auto scaledDot = dyn_cast<tt::DotScaledOp>(def);
      if (!candidates || !scaledDot || !hasScaleOnBOnly(scaledDot))
        return std::nullopt;
      if (region.leaves.insert(value))
        candidates->push_back(scaledDot);
      continue;
    }
    if (!ops.insert(def))
      continue;
    if (ops.size() > maxRegionOps)
      return std::nullopt;
    if (auto dot = dyn_cast<tt::DotOp>(def)) {
      worklist.push_back(getDotOperandSource(dot.getA(), &region.operandCvts));
      worklist.push_back(getDotOperandSource(dot.getB(), &region.operandCvts));
      worklist.push_back(dot.getC());
      continue;
    }
    llvm::append_range(worklist, def->getOperands());
  }

  // The flipped dot swaps M and N. A dot whose shape fits DPAS only unflipped,
  // e.g. M < executionSize <= N, would fall back to FMA.
  for (Operation *op : ops) {
    auto dot = dyn_cast<tt::DotOp>(op);
    if (!dot)
      continue;
    ArrayRef<int64_t> shape = dot.getType().getShape();
    if (fitsDPASShape(dot, shape, dpasCap) &&
        !fitsDPASShape(dot, {shape[1], shape[0]}, dpasCap))
      return std::nullopt;
  }

  // A tt.trans leaf of an interior value, e.g. a root reached from another
  // root, would be mapped to that old value, which the rewrite erases.
  for (Value leaf : region.leaves)
    if (auto trans = leaf.getDefiningOp<tt::TransOp>();
        trans && ops.contains(trans.getSrc().getDefiningOp()))
      return std::nullopt;

  // A dot operand convert defined outside the block, e.g. before the loop, is
  // a leaf when another op of the region uses it, and the rewrite would erase
  // it with the dot.
  for (Value leaf : region.leaves)
    if (llvm::is_contained(region.operandCvts, leaf.getDefiningOp()))
      return std::nullopt;

  // Every value of the region must be used only inside it, by a root, or by
  // a dot operand convert of the region; otherwise it would be needed in both
  // orientations.
  DenseSet<Operation *> allowedUsers(ops.begin(), ops.end());
  for (tt::TransOp root : roots)
    allowedUsers.insert(root);
  allowedUsers.insert(region.operandCvts.begin(), region.operandCvts.end());
  for (Operation *op : ops)
    for (Operation *user : op->getUsers())
      if (!allowedUsers.contains(user))
        return std::nullopt;
  for (Operation *cvt : region.operandCvts)
    for (Operation *user : cvt->getUsers())
      if (!allowedUsers.contains(user))
        return std::nullopt;

  region.ops.assign(ops.begin(), ops.end());
  llvm::sort(region.ops,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  return region;
}

Value transposeLeaf(OpBuilder &builder, Value leaf) {
  auto newType = getTransposedType(cast<RankedTensorType>(leaf.getType()));
  Operation *def = leaf.getDefiningOp();
  Location loc = leaf.getLoc();
  if (auto trans = dyn_cast<tt::TransOp>(def);
      trans && isTranspose2D(trans) && trans.getSrc().getType() == newType)
    return trans.getSrc();
  if (auto splat = dyn_cast<tt::SplatOp>(def))
    return tt::SplatOp::create(builder, loc, newType, splat.getSrc());
  if (auto expandDims = dyn_cast<tt::ExpandDimsOp>(def)) {
    // The source becomes a slice of the transposed parent along the other
    // axis.
    int32_t newAxis = 1 - static_cast<int32_t>(expandDims.getAxis());
    Value src = expandDims.getSrc();
    Operation *cvt = nullptr;
    if (auto parent = dyn_cast_or_null<ttg::DistributedEncodingTrait>(
            newType.getEncoding())) {
      auto srcType = cast<RankedTensorType>(src.getType());
      auto sliceEncoding =
          ttg::SliceEncodingAttr::get(builder.getContext(), newAxis, parent);
      if (srcType.getEncoding() != sliceEncoding) {
        cvt = ttg::ConvertLayoutOp::create(
            builder, loc, srcType.cloneWithEncoding(sliceEncoding), src);
        src = cvt->getResult(0);
      }
    }
    auto newExpandDims = tt::ExpandDimsOp::create(builder, loc, src, newAxis);
    if (newExpandDims.getType() == newType)
      return newExpandDims;
    newExpandDims.erase();
    if (cvt)
      cvt->erase();
  }
  // An i1 tile is transposed as i32, the form tl.trans(mask.to(tl.int32))
  // takes: a direct i1 transpose lets the layout passes rebuild the mask's
  // producers in the dot layout.
  auto leafType = cast<RankedTensorType>(leaf.getType());
  if (leafType.getElementType().isInteger(1) &&
      !matchPattern(leaf, m_Constant())) {
    Value ext = arith::ExtUIOp::create(
        builder, loc, leafType.clone(builder.getI32Type()), leaf);
    auto trans = tt::TransOp::create(builder, loc, ext, transposeOrder);
    Value zero = arith::ConstantOp::create(
        builder, loc, builder.getZeroAttr(trans.getType()));
    return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, trans,
                                 zero);
  }
  // Splat constants fold; other values get a real transpose.
  return builder.createOrFold<tt::TransOp>(loc, leaf, transposeOrder);
}

// The per-dimension AxisInfo hints copied from an op of the region describe
// the old axes; the rebuilt op has them swapped.
void swapAxisHints(Operation *op) {
  for (StringRef name : {"tt.contiguity", "tt.divisibility", "tt.constancy"}) {
    auto hint =
        dyn_cast_or_null<DenseIntElementsAttr>(op->getDiscardableAttr(name));
    if (!hint || hint.getNumElements() != 2)
      continue;
    SmallVector<APInt> values = llvm::to_vector(hint.getValues<APInt>());
    std::swap(values[0], values[1]);
    op->setDiscardableAttr(name,
                           DenseIntElementsAttr::get(hint.getType(), values));
  }
}

// trans(dot(a, b, c)) = dot(trans(b), trans(a), trans(c)).
Value transposeDot(OpBuilder &builder, tt::DotOp dot, IRMapping &mapping,
                   RankedTensorType newType) {
  auto convertOperand = [&](Value oldOperand, unsigned opIdx) -> Value {
    auto oldEncoding = cast<ttg::DotOperandEncodingAttr>(
        cast<RankedTensorType>(oldOperand.getType()).getEncoding());
    Value src = mapping.lookup(getDotOperandSource(oldOperand));
    auto encoding = ttg::DotOperandEncodingAttr::get(
        builder.getContext(), opIdx, newType.getEncoding(),
        oldEncoding.getKWidth());
    return ttg::ConvertLayoutOp::create(
        builder, dot.getLoc(),
        cast<RankedTensorType>(src.getType()).cloneWithEncoding(encoding), src);
  };
  Value a = convertOperand(dot.getB(), 0);
  Value b = convertOperand(dot.getA(), 1);
  auto newDot = tt::DotOp::create(
      builder, dot.getLoc(), newType, a, b, mapping.lookup(dot.getC()),
      dot.getInputPrecision(), dot.getMaxNumImpreciseAcc());
  newDot->setDiscardableAttrs(dot->getDiscardableAttrDictionary());
  swapAxisHints(newDot);
  return newDot;
}

void rewriteRegion(TransposeRegion &region) {
  assert(llvm::none_of(region.leaves,
                       [&](Value leaf) {
                         return llvm::is_contained(region.ops,
                                                   leaf.getDefiningOp());
                       }) &&
         "a value of the region is both a leaf and interior");
  OpBuilder builder(region.roots.front());
  IRMapping mapping;
  for (Value leaf : region.leaves) {
    builder.setInsertionPointAfterValue(leaf);
    mapping.map(leaf, transposeLeaf(builder, leaf));
  }
  for (Operation *op : region.ops) {
    builder.setInsertionPoint(op);
    auto newType =
        getTransposedType(cast<RankedTensorType>(op->getResult(0).getType()));
    Value newValue;
    if (auto dot = dyn_cast<tt::DotOp>(op)) {
      newValue = transposeDot(builder, dot, mapping, newType);
    } else if (auto broadcast = dyn_cast<tt::BroadcastOp>(op)) {
      newValue = tt::BroadcastOp::create(builder, broadcast.getLoc(), newType,
                                         mapping.lookup(broadcast.getSrc()));
    } else {
      // Same op on the transposed operands, in the same operand order.
      Operation *clone = builder.clone(*op, mapping);
      clone->getResult(0).setType(newType);
      swapAxisHints(clone);
      newValue = clone->getResult(0);
    }
    mapping.map(op->getResult(0), newValue);
  }
  for (tt::TransOp root : region.roots) {
    root.replaceAllUsesWith(mapping.lookup(root.getSrc()));
    root.erase();
  }
  SetVector<Operation *> dead(region.ops.begin(), region.ops.end());
  dead.insert(region.operandCvts.begin(), region.operandCvts.end());
  assert(llvm::all_of(dead,
                      [&](Operation *op) {
                        return llvm::all_of(op->getUsers(),
                                            [&](Operation *user) {
                                              return dead.contains(user);
                                            });
                      }) &&
         "an op of the region is still used outside it");
  for (Operation *op : dead)
    op->dropAllUses();
  for (Operation *op : dead)
    op->erase();
}

// Calls \p fn with the transposes of each block that
// foldTransposeIntoProducers folds together, if their region is accepted.
void forEachFoldRoots(
    ModuleOp mod,
    function_ref<void(ArrayRef<tt::TransOp>,
                      const ttgi::DpasEncodingAttr::DPASCapability &)>
        fn) {
  // A descriptor load leaf is cheap only as a column-major 2D block load.
  if (!mod->hasAttr(ttgi::TritonIntelGPUDialect::getSupport2DBlockIOAttrName()))
    return;
  std::optional<ttgi::DpasEncodingAttr::DPASCapability> dpasCap =
      ttgi::DpasEncodingAttr::getDPASCapability(mod);
  if (!dpasCap)
    return;
  auto dpasAnalysis = ttgi::DPASAnalysisFactory::createDPASAnalysis(mod);
  mod.walk([&](tt::FuncOp func) {
    // The premise, DPAS A wanting the warps along dim 0, holds only where
    // BlockedToDPAS applies: its function-wide check here, its shape check
    // on the dot a transpose feeds below and on the region's dots in
    // collectRegion.
    if (ttgi::DPASAnalysisFactory::canUseDPAS(
            cast<FunctionOpInterface>(func.getOperation()), dpasAnalysis) !=
        ttgi::DPASAnalysisResult::True)
      return;
    llvm::MapVector<Block *, SmallVector<tt::TransOp>> rootsPerBlock;
    func.walk([&](tt::TransOp trans) {
      // In another body, e.g. of an scf.if, the computed tiles of the
      // enclosing block would become leaves, each with its own transpose that
      // runs whether or not the body does.
      if (!isTranspose2D(trans) ||
          !isa<tt::FuncOp, scf::ForOp>(trans->getParentOp()))
        return;
      tt::DotOp dot = getDotFedAsA(trans);
      if (dot && fitsDPASShape(dot, dot.getType().getShape(), *dpasCap) &&
          sliceHasDot(trans))
        rootsPerBlock[trans->getBlock()].push_back(trans);
    });
    for (auto &[block, roots] : rootsPerBlock)
      fn(roots, *dpasCap);
  });
}

void foldTransposeIntoProducers(ModuleOp mod) {
  forEachFoldRoots(
      mod, [&](ArrayRef<tt::TransOp> roots,
               const ttgi::DpasEncodingAttr::DPASCapability &dpasCap) {
        std::optional<TransposeRegion> region = collectRegion(roots, dpasCap);
        if (!region) {
          LDBG("fold-trans: region rejected in block of " << *roots.front());
          return;
        }
        LDBG("fold-trans: rewriting " << region->ops.size() << " ops for "
                                      << region->roots.size() << " transposes");
        rewriteRegion(*region);
      });
}

// A candidate for emulation (see isEmulatedMixedFp4ScaledDot) is not
// transposed, so inside a region that foldTransposeIntoProducers would rewrite
// it stops the fold, which a transposed dot does not: its transpose is a leaf.
// Transposes those candidates, so that the region is folded as without the
// emulation; they are decomposed.
void transposeFoldedEmulationCandidates(ModuleOp mod) {
  // Transposing a candidate can bring another one into a region. A transposed
  // candidate has its scale on A, so it is not collected again and the loop
  // ends.
  while (true) {
    SmallVector<tt::DotScaledOp> candidates;
    forEachFoldRoots(
        mod, [&](ArrayRef<tt::TransOp> roots,
                 const ttgi::DpasEncodingAttr::DPASCapability &dpasCap) {
          SmallVector<tt::DotScaledOp> inRegion;
          if (collectRegion(roots, dpasCap, &inRegion))
            llvm::append_range(candidates, inRegion);
        });
    if (candidates.empty())
      return;
    transposeDotScaledOps(candidates);
  }
}

} // namespace

class TritonIntelGPUAccelerateMatmulPass
    : public ttgi::impl::TritonIntelGPUAccelerateMatmulBase<
          TritonIntelGPUAccelerateMatmulPass> {
public:
  using ttgi::impl::TritonIntelGPUAccelerateMatmulBase<
      TritonIntelGPUAccelerateMatmulPass>::TritonIntelGPUAccelerateMatmulBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    // Transpose the dot scale operations that have a scale on the RHS, except
    // the candidates for emulation (see transposeDotScaledOps).
    bool supportBlockScaleDPAS = mod->hasAttr(
        ttgi::TritonIntelGPUDialect::getSupportBlockScaleDPASAttrName());
    if (!supportBlockScaleDPAS)
      transposeDotScaledOps(mod);

    // Before the chained-dot analysis and the DPAS layout choice, so that the
    // warps are chosen for the rewritten dots.
    if (foldTrans) {
      if (!supportBlockScaleDPAS)
        transposeFoldedEmulationCandidates(mod);
      foldTransposeIntoProducers(mod);
    }

    // After the fold, which can change the chained-dot kinds and so the warps
    // of the emulated mixed dots.
    if (!supportBlockScaleDPAS)
      markEmulatedMixedFp4Dots(mod, grfMode);

    annotateChainedDotKinds(mod);

    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    constexpr int benefitDefault = 1;
    patterns.add<BlockedToDPAS<tt::DotOp>>(context, benefitDefault + 1,
                                           grfMode);
    if (supportBlockScaleDPAS) {
      patterns.add<BlockedToDPAS<tt::DotScaledOp>>(context, benefitDefault + 1,
                                                   grfMode);
      patterns.add<UpcastScaledBlocked>(context, benefitDefault + 1);
    } else {
      patterns.add<BlockedToDPAS<tt::DotScaledOp>>(
          context, benefitDefault + 1, grfMode, /*emulateScaledFp4=*/true);
    }
    ttgi::populateDecomposeScaledBlockedPatterns(patterns, benefitDefault);
    if (applyPatternsGreedily(mod, std::move(patterns)).failed())
      signalPassFailure();

    // The chained-dot kinds and the emulated mixed marks are temporary analysis
    // metadata and should not leak.
    clearChainedDotKindAttrs(mod);

    decomposeMixedModeDotOp(mod);
  }
};
