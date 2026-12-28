#include "intel/include/Analysis/AxisInfoExt.h"
#include "intel/include/Analysis/StrideInfo.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/Utils/GetEnv.h"
#include "intel/include/Utils/Utility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <limits>
#include <numeric>
#include <optional>

#define DEBUG_TYPE "tritonintelgpu-lower-to-2d-block-load"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;
using LinearLayout = mlir::triton::LinearLayout;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPULOWERTO2DBLOCKLOAD
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

namespace {

/// Check whether a load is eligible for 2D block IO lowering.
static bool isBlockIOEligible(tt::LoadOp op) {
  auto tensorTy =
      dyn_cast<RankedTensorType>(tt::getPointeeType(op.getPtr().getType()));
  if (!tensorTy)
    return false;

  return ttgi::isBlockIOEligible(op, tensorTy);
}

/// Get the stride (in elements) for a given dimension from stride analysis.
/// Returns -1 if unknown, 0 if zero stride.
static int64_t getStride(tt::intel::ModuleStrideAnalysis &strideAnalysis,
                         Value ptr, unsigned dim) {
  tt::intel::StrideInfo *info = strideAnalysis.getStrideInfo(ptr);
  if (info) {
    const auto &stride = info->getStride();
    if (dim < stride.size())
      return stride[dim];
  }
  return -1;
}

/// Zero splat for tensorTy, used as the default `other` for a masked load
/// when the user did not pass one.
static Value createZeroSplat(OpBuilder &builder, Location loc,
                             RankedTensorType tensorTy) {
  Type elemType = tensorTy.getElementType();
  // Packed fp4 has no scalar constants and e8m0 cannot represent 0: splat
  // zero bits as i8 and bitcast, like upstream's descriptor zero padding.
  if (isa<tt::PackedFloat4E2M1Type, Float8E8M0FNUType>(elemType)) {
    auto bitsTy = tensorTy.clone(builder.getI8Type());
    Value zeroBits = createZeroSplat(builder, loc, bitsTy);
    return tt::BitcastOp::create(builder, loc, tensorTy, zeroBits);
  }
  Attribute zeroAttr;
  if (isa<FloatType>(elemType))
    zeroAttr = builder.getFloatAttr(elemType, 0.0);
  else if (isa<IntegerType>(elemType))
    zeroAttr = builder.getIntegerAttr(elemType, 0);
  else
    llvm_unreachable("unsupported element type for zero splat");
  Value zeroVal =
      arith::ConstantOp::create(builder, loc, cast<TypedAttr>(zeroAttr));
  return tt::SplatOp::create(builder, loc, tensorTy, zeroVal);
}

/// Axis info of the mask forwarded for a boundary-check load: the AND of its
/// leftover conjuncts \p extraPreds, each as `materializeExtraPred` rebuilds
/// it (broadcast to \p maskTy from its unbroadcast source). The LLVM lowering
/// sizes its tile with this mask's axis info, so this pass has to as well.
/// Only the constancy is used for tile sizing: a broadcast dim is constant
/// across its whole extent, and an AND is constant where both operands are
/// (the gcd, as in the axis analysis). Returns std::nullopt if a conjunct has
/// no axis info.
static std::optional<tt::AxisInfo>
getExtraPredsAxisInfo(ArrayRef<Value> extraPreds, RankedTensorType maskTy,
                      tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  unsigned rank = maskTy.getRank();
  SmallVector<int64_t> constancy(maskTy.getShape());
  for (Value pred : extraPreds) {
    Value src = pred;
    if (src.getType() != maskTy)
      while (auto bcast = src.getDefiningOp<tt::BroadcastOp>())
        src = bcast.getSrc();
    // Every conjunct, peeled or not, is a ranked tensor of the mask's rank.
    auto srcTy = cast<RankedTensorType>(src.getType());
    tt::AxisInfo *info = axisInfoAnalysis.getAxisInfo(src);
    if (!info)
      return std::nullopt;
    for (unsigned d = 0; d < rank; ++d) {
      int64_t c = (srcTy.getDimSize(d) == 1) ? maskTy.getDimSize(d)
                                             : info->getConstancy(d);
      constancy[d] = std::gcd(constancy[d], c);
    }
  }
  SmallVector<int64_t> ones(rank, 1);
  return tt::AxisInfo(ones, ones, constancy);
}

struct TritonIntelGPULowerTo2DBlockLoadPass
    : public ttgi::impl::TritonIntelGPULowerTo2DBlockLoadBase<
          TritonIntelGPULowerTo2DBlockLoadPass> {
public:
  using ttgi::impl::TritonIntelGPULowerTo2DBlockLoadBase<
      TritonIntelGPULowerTo2DBlockLoadPass>::
      TritonIntelGPULowerTo2DBlockLoadBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    hasFailed = false;
    bool has2DBlockIO = mod->hasAttr(
        ttgi::TritonIntelGPUDialect::getSupport2DBlockIOAttrName());
    // A tt.descriptor_load that cannot become a 2D block load (every one,
    // without 2D block IO) is lowered to a tt.load, unless the env var leaves
    // it to DescriptorLoadOpConversion.
    bool lowerToLoad = !mlir::triton::intel_env::getBoolEnv(
        "TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD");
    SmallVector<tt::DescriptorLoadOp> descLoadOps;
    mod.walk([&](tt::DescriptorLoadOp op) { descLoadOps.push_back(op); });
    for (tt::DescriptorLoadOp op : descLoadOps)
      if (!isDescriptorLoadRowMajor(op)) {
        op.emitOpError("does not support block_io = \"column_major\"");
        return signalPassFailure();
      }
    if (!has2DBlockIO && !lowerToLoad)
      return;

    // FIXME: Remove once IGC can split large 2D block loads.
    // Read the env var once and materialize it as an attribute on the ops
    // so downstream passes only need to check the attribute.
    std::optional<bool> envOneMatrixPerLoad =
        tt::tools::isEnvValueBool(mlir::triton::intel_env::getStrEnv(
            "TRITON_INTEL_ONE_MATRIX_PER_LOAD_BT"));
    if (has2DBlockIO && envOneMatrixPerLoad.has_value()) {
      StringRef attrName =
          ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName();
      mod.walk([&](Operation *op) {
        if (!isa<tt::LoadOp, tt::DescriptorLoadOp>(op))
          return;
        if (*envOneMatrixPerLoad)
          op->setAttr(attrName, UnitAttr::get(mod.getContext()));
        else
          op->removeAttr(attrName);
      });
    }

    DominanceInfo domInfo(mod);
    if (!has2DBlockIO) {
      for (auto op : descLoadOps)
        hasFailed |= failed(lowerDescriptorLoadToLoad(op, domInfo));
    } else {
      tt::intel::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
      tt::intel::ModuleStrideAnalysis strideAnalysis(mod, axisInfoAnalysis);
      for (auto op : descLoadOps) {
        if (convertDescriptorLoadOp(op, axisInfoAnalysis) || !lowerToLoad)
          continue;
        hasFailed |= failed(lowerDescriptorLoadToLoad(op, domInfo));
      }

      SmallVector<tt::LoadOp> loadOps;
      mod.walk([&](tt::LoadOp op) { loadOps.push_back(op); });
      for (auto op : loadOps)
        convertLoadOp(op, strideAnalysis, axisInfoAnalysis);
    }
    if (hasFailed)
      return signalPassFailure();

    // After this pass every load is a 2D block load or a tt.load.
    if (lowerToLoad)
      mod.walk([&](tt::DescriptorLoadOp op) {
        op.emitError("tt.descriptor_load was not lowered");
        signalPassFailure();
      });
  }

private:
  /// Set once a load has been diagnosed, so it is not reported as unlowered.
  bool hasFailed = false;

  static bool isDescriptorLoadRowMajor(tt::DescriptorLoadOp op) {
    auto attr = op->getAttrOfType<StringAttr>(
        ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
    return !attr || ttgi::symbolizeBlockIOMode(attr.getValue()) !=
                        ttgi::BlockIOMode::ColumnMajor;
  }

  /// Convert a tt.descriptor_load to ttig.2d_block_load. Returns false if the
  /// load needs another lowering.
  bool
  convertDescriptorLoadOp(tt::DescriptorLoadOp op,
                          tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis) {
    // A tt.trans of the inner two dims folds into a transposed 2D block load.
    tt::TransOp trans = op->hasOneUse()
                            ? dyn_cast<tt::TransOp>(*op->getUsers().begin())
                            : tt::TransOp();
    if (trans && (!ttgi::isInnerDimsTranspose(trans.getOrder()) ||
                  !ttgi::isDescriptorLoadLowerableTo2DBlock(
                      op, trans.getType(), axisInfoAnalysis,
                      /*transposed=*/true)))
      trans = nullptr;
    auto tensorTy =
        trans ? trans.getType() : cast<RankedTensorType>(op.getType());
    if (!trans && !ttgi::isDescriptorLoadLowerableTo2DBlock(op, tensorTy,
                                                            axisInfoAnalysis))
      return false;

    unsigned rank = tensorTy.getRank();
    unsigned elemSizeInBits =
        getIntOrFloatOrPtrBitWidth(tensorTy.getElementType());

    // Find all MakeTensorDescOps that could define this descriptor.
    Value desc = op.getDesc();
    tt::intel::DescriptorDefinitions defs =
        tt::intel::findDescriptorDefinitions(desc);
    std::optional<tt::PaddingOption> padding = defs.consistentPadding();
    assert(padding && "isDescriptorLoadLowerableTo2DBlock checks padding");

    auto descType = cast<tt::TensorDescType>(desc.getType());
    unsigned descRank = descType.getBlockType().getRank();
    assert(descRank >= rank && "descriptor rank must be >= result tensor rank");

    bool oneMatrixPerLoadForBT =
        op->hasAttr(ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());

    // A misaligned pitch is an error whatever the layout, so this check is not
    // part of isDescriptorLoadLowerableTo2DBlock.
    int64_t elemBytesConst = elemSizeInBits / 8;
    unsigned pitchAlignment = ttgi::get2DBlockIOPitchAlignment(op);
    for (tt::MakeTensorDescOp d : defs) {
      std::optional<int64_t> stride = tt::intel::getFoldedConstantValue(
          d->getOperand(/*pitch stride*/ 1 + descRank + (descRank - 2)));
      if (stride && (*stride * elemBytesConst) % pitchAlignment != 0) {
        op->emitOpError("descriptor pitch of ")
            << *stride * elemBytesConst << " bytes is not a multiple of "
            << pitchAlignment << " bytes";
        hasFailed = true;
        return true;
      }
    }

    OpBuilder builder(op);
    Location loc = op.getLoc();
    Type i32Ty = builder.getI32Type();

    auto memLayout =
        trans ? ttgi::BlockIOMode::ColumnMajor : ttgi::BlockIOMode::RowMajor;

    // Extract all surface parameters from the runtime descriptor value.
    // This correctly handles loop-carried descriptors where fields change
    // per iteration. Struct layout: { shapes[rank], strides[rank], base_ptr }.
    Type i64Ty = builder.getI64Type();
    Type ptrType =
        tt::PointerType::get(descType.getBlockType().getElementType());
    SmallVector<Value> shapes(descRank);
    SmallVector<Value> strides(descRank);
    for (unsigned d = 0; d < descRank; ++d) {
      shapes[d] = ttgi::ExtractDescOp::create(builder, loc, i64Ty, desc,
                                              builder.getI32IntegerAttr(d));
      strides[d] = ttgi::ExtractDescOp::create(
          builder, loc, i64Ty, desc, builder.getI32IntegerAttr(descRank + d));
    }
    Value basePtr = ttgi::ExtractDescOp::create(
        builder, loc, ptrType, desc, builder.getI32IntegerAttr(2 * descRank));
    SmallVector<Value> indices(op.getIndices().begin(), op.getIndices().end());
    assert(indices.size() == descRank &&
           "descriptor index count must match descriptor rank");

    // Fold batch indices into base_ptr. This handles both rank-reducing loads
    // (descRank > rank: leading descriptor dims are dropped) and same-rank
    // loads with rank > 2 (batch dims before the inner-2 dims).
    unsigned numBatchDims = descRank - 2;
    for (unsigned d = 0; d < numBatchDims; ++d) {
      Value batchOffset = arith::MulIOp::create(
          builder, loc,
          arith::ExtSIOp::create(builder, loc, builder.getI64Type(),
                                 indices[d]),
          strides[d]);
      basePtr = tt::AddPtrOp::create(builder, loc, basePtr.getType(), basePtr,
                                     batchOffset);
    }

    // Helper to truncate to i32 only if needed.
    auto toI32 = [&](Value v) -> Value {
      if (v.getType().getIntOrFloatBitWidth() > 32)
        return arith::TruncIOp::create(builder, loc, i32Ty, v);
      return v;
    };

    // Surface width = inner dimension size * element bytes.
    // Surface height = second-to-last dimension size.
    // Pitch = stride of the second-to-last dimension * element bytes.
    // (In a tensor descriptor, the last stride is always 1.)
    Value elemBytes =
        arith::ConstantIntOp::create(builder, loc, elemSizeInBits / 8, 32);
    Value baseWidth = arith::MulIOp::create(
        builder, loc, toI32(shapes[descRank - 1]), elemBytes);
    Value baseHeight = toI32(shapes[descRank - 2]);
    Value basePitch = arith::MulIOp::create(
        builder, loc, toI32(strides[descRank - 2]), elemBytes);

    // Inner-2 indices: X = inner dim (descRank-1), Y = second-to-last.
    Value offsetX = indices[descRank - 1];
    Value offsetY = indices[descRank - 2];

    // The batch *indices* were folded into base_ptr above, but the result
    // layout also walks the batch dimensions during LLVM lowering and needs
    // their real strides, which are not derivable from the 2D surface params.
    // Result dim d is descriptor dim d + (descRank - rank).
    SmallVector<Value> batchStrides;
    for (unsigned d = 0; d + 2 < rank; ++d)
      batchStrides.push_back(strides[d + (descRank - rank)]);

    // Batch indices folded into base_ptr re-base the 2D surface, so they
    // escape the hardware's clamp; the lowering needs each index and its
    // declared extent to predicate the load. For that check only -- never for
    // addressing, since base_ptr already carries the offsets.
    SmallVector<Value> batchOffsets, batchShapes;
    for (unsigned d = 0; d < numBatchDims; ++d) {
      batchOffsets.push_back(indices[d]);
      batchShapes.push_back(toI32(shapes[d]));
    }

    // Determine padding mode from the descriptor.
    bool padNan = *padding == tt::PaddingOption::PAD_NAN;
    UnitAttr padNanAttr = padNan ? builder.getUnitAttr() : UnitAttr();

    auto blockLoadOp = ttgi::Subgroup2DBlockLoadOp::create(
        builder, loc, tensorTy, basePtr, baseWidth, baseHeight, basePitch,
        offsetX, offsetY, batchStrides, batchOffsets, batchShapes, padNanAttr,
        ttgi::BlockIOModeAttr::get(builder.getContext(), memLayout));

    // Propagate one_matrix_per_load attribute if present.
    if (oneMatrixPerLoadForBT)
      blockLoadOp->setAttr(
          ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName(),
          builder.getUnitAttr());

    if (trans) {
      trans.replaceAllUsesWith(blockLoadOp.getResult());
      trans.erase();
    } else {
      op.replaceAllUsesWith(blockLoadOp.getResult());
    }
    op.erase();
    LDBG("Converted descriptor load to ttig.2d_block_load: " << *blockLoadOp);
    return true;
  }

  /// Lower a tt.descriptor_load that cannot use a 2D block load to a masked
  /// tt.load of a tensor of pointers, so it takes the regular LoadOp lowering.
  LogicalResult lowerDescriptorLoadToLoad(tt::DescriptorLoadOp op,
                                          DominanceInfo &domInfo) {
    auto resultTy = cast<RankedTensorType>(op.getType());
    auto encoding = dyn_cast_if_present<ttg::DistributedEncodingTrait>(
        resultTy.getEncoding());
    if (!encoding)
      return op.emitOpError("requires a distributed result encoding");

    Value desc = op.getDesc();
    auto descType = cast<tt::TensorDescType>(desc.getType());
    unsigned descRank = descType.getBlockType().getRank();
    unsigned rank = resultTy.getRank();
    if (op.getIndices().size() != descRank)
      return op.emitOpError("expects one index per descriptor dimension");
    unsigned numDroppedDims = descRank - rank;

    tt::intel::DescriptorDefinitions defs =
        tt::intel::findDescriptorDefinitions(desc);
    FailureOr<tt::PaddingOption> padding = resolvePadding(op, defs);
    if (failed(padding))
      return failure();

    OpBuilder builder(op);
    Location loc = op.getLoc();
    Type i64Ty = builder.getI64Type();
    Type i1Ty = builder.getI1Type();

    // Use the operands of the MakeTensorDescOps defining `desc`, so AxisInfo
    // sees them, when they are the values `desc` was built with: always for a
    // direct definition or a constant shared by every definition. Through
    // control flow, an operand shared by every definition must dominate where
    // `desc` is defined and be defined outside every loop around the load,
    // since a loop-carried descriptor may come from an earlier iteration.
    // Otherwise read the field from the descriptor.
    auto directDef = desc.getDefiningOp<tt::MakeTensorDescOp>();
    Operation *descDefPoint = desc.getDefiningOp()
                                  ? desc.getDefiningOp()
                                  : desc.getParentBlock()->getParentOp();
    auto definedInEnclosingLoop = [&](Value v) {
      Operation *def = v.getDefiningOp() ? v.getDefiningOp()
                                         : v.getParentBlock()->getParentOp();
      for (auto loop = op->getParentOfType<LoopLikeOpInterface>(); loop;
           loop = loop->getParentOfType<LoopLikeOpInterface>())
        if (loop->isAncestor(def))
          return true;
      return false;
    };
    // `fieldIdx` indexes the descriptor struct {shapes, strides, base}.
    auto getField = [&](unsigned operandIdx, unsigned fieldIdx,
                        Type extractTy) -> Value {
      if (directDef)
        return directDef->getOperand(operandIdx);
      if (!defs.empty()) {
        Value common;
        bool sameValue = true;
        std::optional<int64_t> cst;
        bool sameCst = true;
        Type operandTy;
        for (tt::MakeTensorDescOp d : defs) {
          Value v = d->getOperand(operandIdx);
          operandTy = v.getType();
          sameValue = sameValue && (!common || common == v);
          common = v;
          std::optional<int64_t> c = tt::intel::getFoldedConstantValue(v);
          sameCst = sameCst && c && (!cst || *cst == *c);
          cst = c;
        }
        if (sameValue && domInfo.properlyDominates(common, descDefPoint) &&
            !definedInEnclosingLoop(common))
          return common;
        if (sameCst && !isa<tt::PointerType>(extractTy))
          return arith::ConstantIntOp::create(
              builder, loc, *cst, operandTy.getIntOrFloatBitWidth());
      }
      return ttgi::ExtractDescOp::create(builder, loc, extractTy, desc,
                                         builder.getI32IntegerAttr(fieldIdx));
    };
    // Strided offsets are computed in i64 so they cannot wrap (a unit-stride
    // dim uses i32 `index + range`, see below). Bounds are compared in i32:
    // shapes and indices are i32, and an `index + range` that wraps is
    // negative, so it is still out of bounds.
    Type i32Ty = builder.getI32Type();
    Type elemTy = resultTy.getElementType();
    // The pointers keep the address space of the descriptor's base.
    std::optional<tt::PtrAddrSpace> defAddrSpace;
    for (tt::MakeTensorDescOp d : defs) {
      tt::PtrAddrSpace as =
          cast<tt::PointerType>(d.getBase().getType()).getAddressSpace();
      if (defAddrSpace && *defAddrSpace != as)
        return op.emitOpError("the operations defining this descriptor "
                              "disagree on the address space of its base");
      defAddrSpace = as;
    }
    tt::PtrAddrSpace addrSpace =
        defAddrSpace.value_or(tt::PtrAddrSpace::Global);
    Value base =
        getField(0, 2 * descRank, tt::PointerType::get(elemTy, addrSpace));
    SmallVector<Value> shapes, strides;
    for (unsigned d = 0; d < descRank; ++d) {
      Value shapeField = getField(1 + d, d, i64Ty);
      shapes.push_back(
          shapeField.getType() == i32Ty
              ? shapeField
              : arith::TruncIOp::create(builder, loc, i32Ty, shapeField));
      strides.push_back(getField(1 + descRank + d, descRank + d, i64Ty));
    }
    OperandRange indices = op.getIndices();

    auto inBounds = [&](Value index, Value shape) -> Value {
      Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
      Value lower = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::sge, index, zero);
      Value upper = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::slt, index, shape);
      return arith::AndIOp::create(builder, loc, lower, upper);
    };
    auto andMask = [&](Value lhs, Value rhs) -> Value {
      return lhs ? arith::AndIOp::create(builder, loc, lhs, rhs) : rhs;
    };

    // A unit-stride dim addresses `index + range` directly, like a plain
    // tl.load: in i32 it can only wrap past INT_MAX, which is out of bounds and
    // masked off. Every other index is folded into the scalar base, so the
    // per-element offsets are only the in-tile ranges, whose constant parts
    // LLVM can then split off. Dropped (unit) dims of a rank-reducing load
    // predicate the whole tile.
    auto isUnitStride = [&](unsigned d) {
      return d >= numDroppedDims &&
             tt::intel::getFoldedConstantValue(strides[d]) == 1;
    };
    Value scalarPred;
    for (unsigned d = 0; d < descRank; ++d) {
      if (isUnitStride(d))
        continue;
      Value offset = arith::MulIOp::create(
          builder, loc, arith::ExtSIOp::create(builder, loc, i64Ty, indices[d]),
          strides[d]);
      base = tt::AddPtrOp::create(builder, loc, base.getType(), base, offset);
      if (d < numDroppedDims)
        scalarPred = andMask(scalarPred, inBounds(indices[d], shapes[d]));
    }

    // Bools are bytes in memory, as for tl.load.
    Type memElemTy = elemTy.isInteger(1) ? builder.getI8Type() : elemTy;
    Type ptrTy = tt::PointerType::get(memElemTy, addrSpace);
    if (memElemTy != elemTy)
      base = tt::BitcastOp::create(builder, loc, ptrTy, base);

    ArrayRef<int64_t> shape = resultTy.getShape();
    auto ptrTensorTy = RankedTensorType::get(shape, ptrTy, encoding);
    auto maskTy = RankedTensorType::get(shape, i1Ty, encoding);
    Value ptr = tt::SplatOp::create(builder, loc, ptrTensorTy, base);
    Value mask;
    for (unsigned dim = 0; dim < rank; ++dim) {
      unsigned descDim = dim + numDroppedDims;
      Value index = indices[descDim];
      Value dimShape = shapes[descDim];

      // 1D range `[0, shape[dim])`, sliced so expanding it back to full rank
      // yields `encoding`.
      Attribute enc1D = encoding;
      for (int j = rank - 1; j >= 0; --j)
        if (static_cast<unsigned>(j) != dim)
          enc1D = ttg::SliceEncodingAttr::get(
              builder.getContext(), j,
              cast<ttg::DistributedEncodingTrait>(enc1D));
      auto rangeTy =
          RankedTensorType::get({shape[dim]}, builder.getI32Type(), enc1D);
      Value range =
          tt::MakeRangeOp::create(builder, loc, rangeTy, 0, shape[dim]);
      for (unsigned j = 0; j < rank; ++j)
        if (j != dim)
          range = tt::ExpandDimsOp::create(builder, loc, range, j);
      auto expandedTy = cast<RankedTensorType>(range.getType());
      auto expandedI64Ty = expandedTy.clone(i64Ty);
      Value offsets;
      auto getOffsets = [&]() {
        if (!offsets)
          offsets = arith::AddIOp::create(
              builder, loc,
              tt::SplatOp::create(builder, loc, expandedTy, index), range);
        return offsets;
      };

      // Splat the stride into the expanded shape, not the 1D row, to keep its
      // divisibility.
      Value scaled =
          isUnitStride(descDim)
              ? getOffsets()
              : arith::MulIOp::create(
                    builder, loc,
                    arith::ExtSIOp::create(builder, loc, expandedI64Ty, range),
                    tt::SplatOp::create(builder, loc, expandedI64Ty,
                                        strides[descDim]));
      ptr = tt::AddPtrOp::create(
          builder, loc, ptrTensorTy, ptr,
          tt::BroadcastOp::create(
              builder, loc,
              ptrTensorTy.clone(
                  cast<RankedTensorType>(scaled.getType()).getElementType()),
              scaled));

      // A tile whose shape and index are block multiples is entirely in or out
      // of bounds, so one check is exact and keeps the mask uniform.
      int64_t blockSize = shape[dim];
      if (defs.allSatisfy([&](tt::MakeTensorDescOp d) {
            return ttgi::isDivisible(d.getShape()[descDim], blockSize);
          }) &&
          ttgi::isDivisible(op.getIndices()[descDim], blockSize)) {
        scalarPred = andMask(scalarPred, inBounds(index, dimShape));
        continue;
      }

      Value zero = tt::SplatOp::create(
          builder, loc, expandedTy,
          arith::ConstantIntOp::create(builder, loc, 0, 32));
      Value lower = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::sge, getOffsets(), zero);
      Value upper = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::slt, getOffsets(),
          tt::SplatOp::create(builder, loc, expandedTy, dimShape));
      Value dimMask = arith::AndIOp::create(builder, loc, lower, upper);
      mask =
          andMask(mask, tt::BroadcastOp::create(builder, loc, maskTy, dimMask));
    }
    if (scalarPred)
      mask =
          andMask(mask, tt::SplatOp::create(builder, loc, maskTy, scalarPred));

    // Like the other descriptor paths, types without a NaN (e2m1) and e8m0 pad
    // with zero bits.
    auto memTy = resultTy.clone(memElemTy);
    auto floatTy = dyn_cast<FloatType>(memElemTy);
    Value other;
    if (*padding == tt::PaddingOption::PAD_NAN && floatTy &&
        !isa<Float8E8M0FNUType>(floatTy) &&
        APFloat::semanticsHasNaN(floatTy.getFloatSemantics())) {
      other = arith::ConstantOp::create(
          builder, loc,
          SplatElementsAttr::get(
              memTy,
              builder.getFloatAttr(
                  floatTy, APFloat::getNaN(floatTy.getFloatSemantics()))));
    } else {
      other = createZeroSplat(builder, loc, memTy);
    }

    // The mask is never dropped, so these loads take the predicated path, which
    // measured favorable for always-masked descriptor loads (#7090).
    auto load = tt::LoadOp::create(builder, loc, ptr, mask, other,
                                   op.getCachePolicyAttr());
    Value result = load.getResult();
    if (memElemTy != elemTy)
      result =
          arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, result,
                                createZeroSplat(builder, loc, memTy));

    op.replaceAllUsesWith(result);
    op.erase();
    LDBG("Lowered descriptor load to tt.load: " << *load);
    return success();
  }

  /// The out-of-bounds fill: the defining ops must agree, and so must a stamped
  /// `ttig.desc_padding`. With no traceable definition, the attribute or
  /// PAD_ZERO, the default of `tt.make_tensor_descriptor`.
  static FailureOr<tt::PaddingOption>
  resolvePadding(tt::DescriptorLoadOp op,
                 const tt::intel::DescriptorDefinitions &defs) {
    std::optional<tt::PaddingOption> traced = defs.consistentPadding();
    auto attr = op->getAttrOfType<tt::PaddingOptionAttr>(
        ttgi::TritonIntelGPUDialect::getDescPaddingAttrName());
    if (!defs.empty() && !traced)
      return op.emitError(
          "descriptor padding is divergent: the operations defining this "
          "descriptor disagree, so there is no single out-of-bounds fill "
          "value; such a descriptor must be expanded to pointers by the "
          "'triton-intel-rewrite-tensor-descriptor-to-pointer' pass, which "
          "encodes the padding mode as a runtime value");
    if (attr && traced && attr.getValue() != *traced)
      return op.emitError("'ttig.desc_padding' disagrees with the padding of "
                          "the operations defining this descriptor");
    if (!attr && traced)
      return op.emitError(
          "'ttig.desc_padding' is missing but the operations defining this "
          "descriptor agree on a padding mode: the attribute is stamped by "
          "the 'tritonintelgpu-materialize-block-pointer' pass whenever they "
          "do, so add it to this operation (or run that pass) instead of "
          "relying on the lowering to re-derive it");
    return attr ? attr.getValue() : tt::PaddingOption::PAD_ZERO;
  }

  /// Convert a tt.load to ttig.2d_block_load_from_ptr.
  void convertLoadOp(tt::LoadOp op,
                     tt::intel::ModuleStrideAnalysis &strideAnalysis,
                     tt::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis) {
    // Keep loads that must read memory afresh. A 2D block load drops the
    // volatile flag and the cache policy, and the L1 write-back check in
    // ConvertTritonGPUToLLVM counts these loads.
    if (ttgi::isVolatileOrCVLoad(op) || !isBlockIOEligible(op))
      return;

    auto tensorTy =
        cast<RankedTensorType>(tt::getPointeeType(op.getPtr().getType()));
    unsigned rank = tensorTy.getRank();
    unsigned elemSizeInBits =
        getIntOrFloatOrPtrBitWidth(tensorTy.getElementType());

    bool memoryRowMajor = ttgi::isMemoryRowMajor(op);
    unsigned contiguousDim = memoryRowMajor ? rank - 1 : rank - 2;

    bool oneMatrixPerLoadForBT =
        op->hasAttr(ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());

    // A boundary-check mask can become `base_height` / `base_width` instead
    // of per-element masking (hardware zero-fill). Decided up front so
    // tile-size computation below sizes the tile with only the conjuncts the
    // bounds leave over, or treats the load as unmasked when there are none.
    std::optional<ttgi::BoundaryMaskInfo> boundaryMask;
    if (op.getMask() && rank >= 2) {
      unsigned pitchTensorDim =
          (contiguousDim == rank - 1) ? rank - 2 : rank - 1;
      bool pitchDimIsBroadcast =
          getStride(strideAnalysis, op.getPtr(), pitchTensorDim) == 0;
      if (auto m = ttgi::matchBoundaryCheckMask(
              op.getMask(), op.getOther(), tensorTy.getShape(), contiguousDim,
              pitchDimIsBroadcast, op)) {
        // A column bound only reaches the hardware when its granularity is
        // provable; without that, keep the whole mask rather than a half
        // match, so the load stays on the path its `ttig.block_io` stamp was
        // decided on.
        if (ttgi::colLimitIsHWCompatible(*m, axisInfoAnalysis, elemSizeInBits))
          boundaryMask = m;
        else
          LDBG("Column bound granularity not provable for load: " << *op);
      }
    }

    // Retrieve mask axis info to validate tile constraints consistently
    // with the downstream LLVM lowering, which sizes its tile with the axis
    // info of the mask it receives. For a boundary-check mask that is the AND
    // of its leftover uniform conjuncts (`extraPreds`, forwarded below), or no
    // mask info when there are none, since the bounds become
    // base_height/base_width.
    std::optional<tt::AxisInfo> extraPredsAxisInfo;
    if (boundaryMask && !boundaryMask->extraPreds.empty()) {
      extraPredsAxisInfo = getExtraPredsAxisInfo(
          boundaryMask->extraPreds,
          cast<RankedTensorType>(op.getMask().getType()), axisInfoAnalysis);
      if (!extraPredsAxisInfo) {
        // A conjunct the analysis did not reach: no tile can be proven uniform
        // along it, so keep the whole mask.
        LDBG("No axis info for a leftover mask conjunct: " << *op);
        boundaryMask = std::nullopt;
      }
    }
    tt::AxisInfo *maskAxisInfo = nullptr;
    if (boundaryMask)
      maskAxisInfo = extraPredsAxisInfo ? &*extraPredsAxisInfo : nullptr;
    else if (op.getMask())
      maskAxisInfo = axisInfoAnalysis.getAxisInfo(op.getMask());

    // Whether this load was annotated by the 1D→2D reshape in
    // MaterializeBlockPointer. Used for pitch and base-height computation
    // below.
    bool has1DReshapeStride =
        op->hasAttr(ttgi::TritonIntelGPUDialect::getBlockIOStrideAttrName());

    // Validate tile computation and get the actual row/col dims from the
    // encoding. These may differ from the conventional rank-2/rank-1 for
    // rank > 2 tensors.
    unsigned rowDim, colDim;
    int tileWidth = -1;
    int tileHeight = -1;
    int numPackedVals = -1;
    bool isTranspose = false;

    Attribute encoding = tensorTy.getEncoding();
    LinearLayout llEncoding =
        cast<ttg::DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorTy.getShape());
    if (!ttgi::validate2DBlockLoadTile(llEncoding, contiguousDim,
                                       elemSizeInBits, tensorTy,
                                       oneMatrixPerLoadForBT, maskAxisInfo)) {
      LDBG("Tile validation failed for load: " << *op);
      return;
    }
    unsigned maxRowGrowthHeight =
        ttgi::getBlockIOLoadMaxRowGrowthHeight(op, tensorTy);
    auto sizeInfo = ttgi::getBlockIOLoadTileSize(
        llEncoding, contiguousDim, elemSizeInBits, maskAxisInfo,
        oneMatrixPerLoadForBT, /*innerRowDimOnly=*/false, maxRowGrowthHeight);
    rowDim = sizeInfo.rowDim;
    colDim = sizeInfo.colDim;
    tileWidth = sizeInfo.tileWidth;
    tileHeight = sizeInfo.tileHeight;
    isTranspose = sizeInfo.transpose;
    numPackedVals = sizeInfo.numElemPerPackedVal;

    // For the 2D block load surface, the pitch dimension is always the
    // non-contiguous memory direction. For transposed loads, rowDim is the
    // memory-contiguous dim and colDim is non-contiguous, so pitch uses colDim.
    unsigned pitchDim = isTranspose ? colDim : rowDim;

    // matchBoundaryCheckMask assumed the surface dims are the conventional
    // rank-2/rank-1 ones, but for rank > 2 the tile's actual dims (above) can
    // land on a batch dim instead (e.g. a layout with no register packing).
    // base_height/base_width only clamp the tile's own dims, so a mismatch
    // here would silently apply a bound to the wrong dimension; fall back to
    // the per-element masked path, redoing tile selection with the mask's real
    // axis info now that it is no longer absorbed into the surface.
    bool boundOnWrongDim =
        boundaryMask &&
        ((boundaryMask->rowBound && boundaryMask->boundedDim != pitchDim) ||
         (boundaryMask->colBound &&
          (isTranspose ? rowDim : colDim) != contiguousDim));
    // A rank > 2 row bound with a forwarded predicate puts the tile's rows on
    // the bounded dim, and a short one there costs more than the masked
    // path's one-row messages: in a loop, 2-row tiles ran at 0.60x-0.79x of
    // the masked path on BMG and CRI, 4-row tiles at 0.92x and up.
    constexpr int kMinRowBoundTileHeight = 4;
    bool rowBoundTileTooShort = !boundOnWrongDim && boundaryMask &&
                                boundaryMask->rowBound &&
                                !boundaryMask->extraPreds.empty() && rank > 2 &&
                                tileHeight < kMinRowBoundTileHeight;
    if (boundOnWrongDim || rowBoundTileTooShort) {
      LDBG("Boundary-check mask bounds dims "
           << boundaryMask->boundedDim << "/" << contiguousDim
           << (boundOnWrongDim ? " but the tile's surface dims differ"
                               : " with a tile too short for its row bound")
           << "; falling back to masked load: " << *op);
      boundaryMask = std::nullopt;
      maskAxisInfo = axisInfoAnalysis.getAxisInfo(op.getMask());
      if (!ttgi::validate2DBlockLoadTile(llEncoding, contiguousDim,
                                         elemSizeInBits, tensorTy,
                                         oneMatrixPerLoadForBT, maskAxisInfo)) {
        LDBG("Tile validation failed for load (boundary-mask fallback): "
             << *op);
        return;
      }
      sizeInfo = ttgi::getBlockIOLoadTileSize(
          llEncoding, contiguousDim, elemSizeInBits, maskAxisInfo,
          oneMatrixPerLoadForBT, /*innerRowDimOnly=*/false, maxRowGrowthHeight);
      rowDim = sizeInfo.rowDim;
      colDim = sizeInfo.colDim;
      tileWidth = sizeInfo.tileWidth;
      tileHeight = sizeInfo.tileHeight;
      isTranspose = sizeInfo.transpose;
      numPackedVals = sizeInfo.numElemPerPackedVal;
      pitchDim = isTranspose ? colDim : rowDim;
    }

    // Compensation moves the surface base remainder into packed-element X.
    // Check the final tile, after any row-limit fallback.
    tt::AxisInfo *ptrInfo = axisInfoAnalysis.getAxisInfo(op.getPtr());
    if (ttgi::needs2DBlockIOAlignmentCompensation(op) &&
        elemSizeInBits * numPackedVals > 32) {
      unsigned packedBytes = elemSizeInBits * numPackedVals / 8;
      // This covers every contiguous group base, including other rows/batches.
      if (!ptrInfo || ptrInfo->getDivisibility(contiguousDim) % packedBytes) {
        LDBG("Compensated pointer base is not aligned to packed elements: "
             << *op);
        return;
      }
    }

    // The column clamp shifts the surface origin by its width shortfall.
    // That shift becomes X and must be representable in packed elements.
    if (boundaryMask && boundaryMask->colBound && numPackedVals > 1 &&
        (!ttgi::isProvablyMultipleOf(boundaryMask->colBound, numPackedVals,
                                     axisInfoAnalysis) ||
         !ttgi::isProvablyMultipleOf(boundaryMask->colBase, numPackedVals,
                                     axisInfoAnalysis))) {
      LDBG("Column clamp is not aligned to packed elements: " << *op);
      return;
    }

    // Compute pitch from stride analysis or the 1D->2D reshape attribute.
    // For the HW surface: width is along memory-contiguous direction, height
    // is along non-contiguous. For transposed loads, rowDim is the contiguous
    // dim and colDim is non-contiguous, so we swap which dim provides
    // width/height.
    unsigned surfaceWidthDim = isTranspose ? rowDim : colDim;
    unsigned surfaceHeightDim = isTranspose ? colDim : rowDim;
    // Pitch is either a compile-time constant or a runtime stride, never
    // both.
    int64_t pitch = -1;
    Value runtimeStride;
    // Whether MaterializeBlockPointer checked the runtime pitch already.
    bool pitchChecked = false;
    bool isBroadcast = false;
    if (has1DReshapeStride) {
      auto strideAttr = op->getAttrOfType<IntegerAttr>(
          ttgi::TritonIntelGPUDialect::getBlockIOStrideAttrName());
      int64_t stride = strideAttr.getInt();
      isBroadcast = (stride == 0);
      pitch = stride * elemSizeInBits / 8;
    } else {
      // stride=0 along rowDim means every row is the same: treat it as a
      // broadcast and load height=1 with a dummy pitch.
      int64_t rowStride = getStride(strideAnalysis, op.getPtr(), rowDim);
      isBroadcast = (rowStride == 0);
    }

    int64_t perWarpWidth;
    if (has1DReshapeStride)
      perWarpWidth = tensorTy.getDimSize(surfaceWidthDim);
    else
      perWarpWidth = tileWidth * numPackedVals;
    int64_t baseWidthBytes = perWarpWidth * elemSizeInBits / 8;

    if (!has1DReshapeStride) {
      if (isBroadcast) {
        // For broadcast (height=1) loads, pitch is a dummy value (no row
        // advancement), but the HW still enforces pitch >= base_width.
        // Downstream lowering widens base_width by up to 63 bytes for 64-byte
        // pointer alignment compensation. Account for that here so the
        // constraint is never violated at runtime.
        int64_t fullRowBytes =
            tensorTy.getDimSize(surfaceWidthDim) * elemSizeInBits / 8;
        int64_t maxAdjustedWidth = fullRowBytes + ttgi::kMaxBlockBaseAlignBytes;
        // A multiple of 16 bytes meets every target's pitch alignment.
        pitch = llvm::alignTo(
            std::max(ttgi::kMinBlockPitchBytes, maxAdjustedWidth), int64_t(16));
      } else {
        int64_t pitchStride = getStride(strideAnalysis, op.getPtr(), pitchDim);
        if (pitchStride < 0) {
          // No constant stride: use the runtime stride that StrideAnalysis
          // recovered. Divisibility cannot rule out a stride of 0 (from
          // `expand`), a negative one, one past 24 bits or one narrower than
          // the tile row, so the pitch is checked when the kernel runs. For a
          // load in a loop, MaterializeBlockPointer checks it before the loop
          // nest, versions the nest on it, and records the dim it checked. A
          // load in a loop without that record, or whose tile takes its pitch
          // from another dim (a rank > 2 tile with its rows on a batch dim),
          // is left as it is: a check here would put the fallback load inside
          // the loop. A load outside any loop is checked here.
          Value lda = ttgi::getRuntimeStrideValue(strideAnalysis, op.getPtr(),
                                                  pitchDim);
          if (!lda) {
            LDBG("No runtime stride source for load: " << *op);
            return;
          }
          auto checkedDim = op->getAttrOfType<IntegerAttr>(
              ttgi::TritonIntelGPUDialect::getBlockIOCheckedPitchDimAttrName());
          pitchChecked = checkedDim && checkedDim.getInt() == pitchDim;
          if (!pitchChecked &&
              (checkedDim || op->getParentOfType<LoopLikeOpInterface>())) {
            LDBG("Runtime pitch along dim "
                 << pitchDim
                 << " was not checked before the loop nest: " << *op);
            return;
          }
          // What materializePitchBytes and materializeRuntimePitchCheck take.
          auto intTy = dyn_cast<IntegerType>(lda.getType());
          if (!lda.getType().isIndex() && (!intTy || intTy.getWidth() > 64)) {
            LDBG("Unsupported lda type: " << lda.getType());
            return;
          }
          runtimeStride = lda;
        } else {
          pitch = pitchStride * elemSizeInBits / 8;
        }
      }
    }

    // A runtime pitch can't be range-checked here: it is checked when the
    // kernel runs, through `pitchOk` below or before the loop nest by
    // MaterializeBlockPointer (or proven valid there).
    if (!ttgi::isBlockPitchSupported(
            runtimeStride ? std::nullopt : std::optional<int64_t>(pitch),
            /*hasRuntimeStride=*/runtimeStride != nullptr,
            tensorTy.getDimSize(surfaceWidthDim) * elemSizeInBits / 8,
            ttgi::get2DBlockIOPitchAlignment(op))) {
      LDBG("Unsupported pitch for load: " << *op);
      return;
    }

    // For broadcast loads, the LLVM lowering's row replication
    // requires tileWidth >= threadsPerWarp or tileWidth * 2 == threadsPerWarp.
    // Reject unsupported configurations.
    if (isBroadcast && tileHeight > 1 && tileWidth > 0) {
      unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(
          op->getParentOfType<ModuleOp>());
      if (tileWidth < (int)threadsPerWarp &&
          (unsigned)tileWidth * 2 != threadsPerWarp) {
        LDBG("Broadcast load tile width " << tileWidth
                                          << " incompatible with "
                                             "threadsPerWarp "
                                          << threadsPerWarp << " for: " << *op);
        return;
      }
    }

    OpBuilder builder(op);
    Location loc = op.getLoc();

    // For a runtime pitch: its value, and, unless MaterializeBlockPointer
    // checked it before the loop nest, whether it meets the hardware rules
    // when the kernel runs.
    Value pitchValue, pitchOk;
    if (runtimeStride) {
      pitchValue = ttgi::materializePitchBytes(builder, loc, runtimeStride,
                                               elemSizeInBits / 8);
      if (!pitchChecked)
        pitchOk = ttgi::materializeRuntimePitchCheck(
            builder, loc, runtimeStride, elemSizeInBits / 8,
            tensorTy.getDimSize(surfaceWidthDim) * elemSizeInBits / 8,
            ttgi::get2DBlockIOPitchAlignment(op));
    }

    // Compute constant surface parameters.
    // For broadcast loads, height is always 1.
    // For non-broadcast, use the per-warp height from getBlockIOTileSize.
    int64_t baseHeightRows =
        isBroadcast
            ? 1
            : (has1DReshapeStride ? tensorTy.getDimSize(surfaceHeightDim)
                                  : tileHeight);

    auto memLayout = memoryRowMajor ? ttgi::BlockIOMode::RowMajor
                                    : ttgi::BlockIOMode::ColumnMajor;

    // Pitch is a single i32 operand: the runtime value when we have one, an
    // arith.constant otherwise (the lowering and asserts treat both the
    // same).
    Value pitchOperand =
        pitchValue
            ? pitchValue
            : arith::ConstantOp::create(
                  builder, loc,
                  builder.getI32IntegerAttr(static_cast<int32_t>(pitch)));
    Value mask = op.getMask();
    Value other = op.getOther();
    Value heightOperand, widthOperand;
    if (boundaryMask) {
      // Drop the absorbed bounds: base_height/base_width replace them. Keep
      // the uniform conjuncts, ANDed, as the mask operand for the LLVM
      // lowering to AND into its per-message select.
      auto maskTy = cast<RankedTensorType>(op.getMask().getType());
      mask = Value();
      for (Value pred : boundaryMask->extraPreds) {
        pred = ttgi::materializeExtraPred(builder, loc, pred, maskTy);
        mask = mask ? arith::AndIOp::create(builder, loc, mask, pred) : pred;
      }
      other = mask ? createZeroSplat(builder, loc, tensorTy) : Value();
      if (boundaryMask->rowBound)
        // Relative to the tile's first row and may be <= 0; the LLVM lowering
        // adjusts per message and never forwards a non-positive base_height.
        heightOperand = ttgi::computeRowLimitHeight(
            builder, loc, cast<Value>(boundaryMask->rowBound),
            boundaryMask->rowBase,
            tensorTy.getShape()[boundaryMask->boundedDim]);
      if (boundaryMask->colBound)
        // Relative to the tile's first column, as base_height is to its first
        // row, and clamped to the tile. May be under the 64-byte minimum (or
        // zero); the LLVM lowering moves the surface origin left until it is
        // not.
        widthOperand = ttgi::computeColLimitWidth(
            builder, loc, cast<Value>(boundaryMask->colBound),
            boundaryMask->colBase, tensorTy.getShape()[contiguousDim],
            elemSizeInBits / 8);
    } else {
      // If mask is present but other is absent, create a zero splat as the
      // default padding value (the verifier requires 'other' when 'mask' is
      // set).
      if (mask && !other)
        other = createZeroSplat(builder, loc, tensorTy);
    }

    // Whatever the mask did not absorb keeps the per-tile surface: a height of
    // the tile's own rows and a width of its own bytes.
    if (!heightOperand)
      heightOperand = arith::ConstantOp::create(
          builder, loc,
          builder.getI32IntegerAttr(static_cast<int32_t>(baseHeightRows)));
    if (!widthOperand)
      widthOperand = arith::ConstantOp::create(
          builder, loc,
          builder.getI32IntegerAttr(static_cast<int32_t>(baseWidthBytes)));

    // With a runtime pitch not checked before a loop nest (a load outside any
    // loop), take the 2D block load only when the pitch is valid and keep the
    // original load, without `ttig.block_io`, otherwise.
    scf::IfOp pitchIf;
    if (pitchOk) {
      pitchIf = scf::IfOp::create(builder, loc, TypeRange{op.getType()},
                                  pitchOk, /*withElseRegion=*/true);
      builder.setInsertionPointToStart(pitchIf.elseBlock());
      Operation *fallback = builder.clone(*op);
      fallback->removeAttr(ttgi::TritonIntelGPUDialect::getBlockIOAttrName());
      scf::YieldOp::create(builder, loc, fallback->getResult(0));
      builder.setInsertionPointToStart(pitchIf.thenBlock());
    }

    auto blockPtrLoadOp = ttgi::Subgroup2DBlockLoadFromPtrOp::create(
        builder, loc, op.getType(), op.getPtr(), pitchOperand, heightOperand,
        widthOperand, mask, other,
        ttgi::BlockIOModeAttr::get(builder.getContext(), memLayout));

    // Propagate attributes if present.
    if (oneMatrixPerLoadForBT)
      blockPtrLoadOp->setAttr(
          ttgi::TritonIntelGPUDialect::getOneMatrixPerLoadAttrName(),
          builder.getUnitAttr());
    if (auto attr = op->getAttr(
            ttgi::TritonIntelGPUDialect::getBlockIOStrideAttrName()))
      blockPtrLoadOp->setAttr(
          ttgi::TritonIntelGPUDialect::getBlockIOStrideAttrName(), attr);
    if (boundaryMask && boundaryMask->rowBound)
      blockPtrLoadOp->setAttr(
          ttgi::TritonIntelGPUDialect::getBlockIORuntimeRowLimitAttrName(),
          builder.getUnitAttr());
    if (boundaryMask && boundaryMask->colBound)
      blockPtrLoadOp->setAttr(
          ttgi::TritonIntelGPUDialect::getBlockIORuntimeColLimitAttrName(),
          builder.getUnitAttr());

    Value result = blockPtrLoadOp.getResult();
    if (pitchIf) {
      scf::YieldOp::create(builder, loc, result);
      result = pitchIf.getResult(0);
    }
    op.replaceAllUsesWith(result);
    op.erase();
    LDBG("Converted load to ttig.2d_block_load_from_ptr: " << *blockPtrLoadOp);
  }
};

} // namespace
