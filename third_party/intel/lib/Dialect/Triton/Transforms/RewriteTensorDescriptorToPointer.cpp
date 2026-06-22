// clang-format off
// copied-from: lib/Dialect/Triton/Transforms/RewriteTensorDescriptorToPointer.cpp
// copied-from-sha256: 4f86ed9c7888b2e5a943bd2532777f21d09b1ecb4e80119695af9ec6960989be
// clang-format on
#include "intel/include/Analysis/AxisInfoExt.h"
#include "intel/include/Analysis/StrideInfo.h"
#include "intel/include/Dialect/Triton/Transforms/Passes.h"
#include "intel/include/Utils/GetEnv.h"
#include "intel/include/Utils/Utility.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/ArithTypeConversion.h"
#include "triton/Dialect/Triton/Transforms/FunctionTypeConversion.h"
#include "triton/Tools/Sys/GetEnv.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <iterator>

namespace mlir::triton::intel {

#define GEN_PASS_DEF_TRITONREWRITETENSORDESCRIPTORTOPOINTER
#include "intel/include/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

bool hasATensorDescriptorType(mlir::TypeRange types) {
  return llvm::any_of(types, [](mlir::Type t) {
    return llvm::isa<mlir::triton::TensorDescType>(t);
  });
}

using namespace mlir;

/**
 * @brief Filter out operand segment sizes from the list of attributes since
 * this attribute is operation specific and shouldn't be set arbitrarily.
 */
mlir::SmallVector<NamedAttribute>
filterSegmentSizes(mlir::ArrayRef<NamedAttribute> attrs) {
  mlir::SmallVector<NamedAttribute> ret;
  llvm::copy_if(attrs, std::back_inserter(ret), [](const NamedAttribute &attr) {
    auto attrName = attr.getName().getValue();
    return attrName != "operandSegmentSizes";
  });
  return ret;
}

struct Descriptor {
  Value base;
  ValueRange shape;
  ValueRange strides;
  Value paddingOption;
  Value roundF32ToTF32;
};

Descriptor unpackDescriptor(TensorDescType type, ValueRange pack) {
  int rank = type.getBlockType().getRank();
  assert(pack.size() == 1 + 2 * static_cast<size_t>(rank) + 2 &&
         "Expected tensor descriptors to consist of a pointer, "
         "followed by 'rank' shape values and 'rank' stride values, "
         "followed by padding and TF32 rounding option values.");

  Descriptor res;
  res.base = pack[0];
  res.shape = pack.slice(1, rank);
  res.strides = pack.slice(1 + rank, rank);
  res.paddingOption = pack[1 + 2 * rank];
  res.roundF32ToTF32 = pack[2 + 2 * rank];
  return res;
}

Value expandOffsets(OpBuilder &builder, Location loc,
                    ArrayRef<int64_t> blockShape, Value offsets, unsigned dim) {
  Value expandedResult = offsets;
  for (size_t j = 0; j < blockShape.size(); ++j) {
    if (j == dim) {
      continue;
    }
    expandedResult =
        triton::ExpandDimsOp::create(builder, loc, expandedResult, j);
  }

  return expandedResult;
}

Value getExpandedOffsetWithRange(OpBuilder &builder, const Location &loc,
                                 ArrayRef<std::int64_t> blockShape,
                                 Value offset, unsigned dim) {
  // Add range
  auto indexI32RowType =
      RankedTensorType::get({blockShape[dim]}, builder.getI32Type());
  auto indexRowType =
      RankedTensorType::get({blockShape[dim]}, builder.getI64Type());
  Value splatOffset =
      triton::SplatOp::create(builder, loc, indexRowType, offset);
  Value range = triton::MakeRangeOp::create(builder, loc, indexI32RowType, 0,
                                            blockShape[dim]);
  Value i64Range = arith::ExtSIOp::create(builder, loc, indexRowType, range);

  Value offsets = arith::AddIOp::create(builder, loc, splatOffset, i64Range);
  return expandOffsets(builder, loc, blockShape, offsets, dim);
}

Value generatePtrFromOffsetRanges(OpBuilder &builder, Location loc,
                                  ArrayRef<int64_t> blockShape,
                                  Descriptor &desc, ValueRange offsets) {
  assert(blockShape.size() == desc.shape.size());
  assert(blockShape.size() == offsets.size());
  auto indexTensorType =
      RankedTensorType::get(blockShape, builder.getI64Type());
  auto ptrType = cast<triton::PointerType>(desc.base.getType());
  auto ptrTensorType = RankedTensorType::get(blockShape, ptrType);

  // Generate offsets per dimension
  Value ptr = triton::SplatOp::create(builder, loc, ptrTensorType, desc.base);
  for (unsigned i = 0; i < blockShape.size(); ++i) {
    // We must splat strides into the expanded shape not a row for retaining
    // the divisibility information given by strides
    Value splatStride = triton::SplatOp::create(
        builder, loc, offsets[i].getType(), desc.strides[i]);
    Value offsetWithStride =
        arith::MulIOp::create(builder, loc, offsets[i], splatStride);
    Value broadcasted = triton::BroadcastOp::create(
        builder, loc, indexTensorType, offsetWithStride);

    // Add to the pointer
    ptr =
        triton::AddPtrOp::create(builder, loc, ptrTensorType, ptr, broadcasted);
  }

  return ptr;
}

Value generatePtr(OpBuilder &builder, const Location &loc,
                  ArrayRef<std::int64_t> blockShape, Descriptor &desc,
                  ValueRange offsets) {
  assert(blockShape.size() == desc.shape.size());
  assert(blockShape.size() == offsets.size());
  SmallVector<Value> offsetRanges;
  for (unsigned i = 0; i < blockShape.size(); ++i) {
    auto offsetWithRange =
        getExpandedOffsetWithRange(builder, loc, blockShape, offsets[i], i);
    offsetRanges.push_back(offsetWithRange);
  }

  return generatePtrFromOffsetRanges(builder, loc, blockShape, desc,
                                     offsetRanges);
}

Value generateMaskFromOffsetRanges(OpBuilder &builder, const Location &loc,
                                   ArrayRef<std::int64_t> blockShape,
                                   Descriptor &desc, ValueRange offsetRanges) {
  assert(blockShape.size() == desc.shape.size());
  assert(blockShape.size() == offsetRanges.size());

  // Generate mask per dimension
  auto maskTensorType = RankedTensorType::get(blockShape, builder.getI1Type());
  Value mask;
  for (std::size_t i = 0; i < blockShape.size(); ++i) {
    auto offsetWithRange = offsetRanges[i];

    // Compare with lower bound
    Value lowerBound = mlir::arith::ConstantIntOp::create(
        builder, loc, builder.getI64Type(), 0);
    Value splatLowerBound = triton::SplatOp::create(
        builder, loc, offsetWithRange.getType(), lowerBound);
    Value cmpLower =
        arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sge,
                              offsetWithRange, splatLowerBound);

    // Compare with upper bound
    Value splatUpperBound = triton::SplatOp::create(
        builder, loc, offsetWithRange.getType(), desc.shape[i]);
    Value cmpUpper =
        arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt,
                              offsetWithRange, splatUpperBound);

    // And and broadcast
    Value andResult = arith::AndIOp::create(builder, loc, cmpLower, cmpUpper);
    Value broadcasted =
        triton::BroadcastOp::create(builder, loc, maskTensorType, andResult);

    // And up all results
    if (!mask) {
      mask = broadcasted;
    } else {
      mask = arith::AndIOp::create(builder, loc, mask, broadcasted);
    }
  }

  return mask;
}

Value generateMask(OpBuilder &builder, const Location &loc,
                   ArrayRef<std::int64_t> blockShape, Descriptor &desc,
                   ValueRange offsets) {
  assert(blockShape.size() == desc.shape.size());
  assert(blockShape.size() == offsets.size());
  SmallVector<Value> offsetRanges;
  for (unsigned i = 0; i < blockShape.size(); ++i) {
    auto offsetWithRange =
        getExpandedOffsetWithRange(builder, loc, blockShape, offsets[i], i);
    offsetRanges.push_back(offsetWithRange);
  }

  return generateMaskFromOffsetRanges(builder, loc, blockShape, desc,
                                      offsetRanges);
}

Value generateOther(OpBuilder &builder, Location loc, Type scalarTy,
                    ArrayRef<int64_t> blockShape,
                    Value paddingOption = nullptr) {
  auto blockTy = RankedTensorType::get(blockShape, scalarTy);
  if (isa<triton::PackedFloat4E2M1Type, Float8E8M0FNUType>(scalarTy)) {
    // Descriptor zero padding fills the encoded bytes with zero bits.
    auto bitsTy = blockTy.clone(builder.getI8Type());
    auto zero =
        arith::ConstantOp::create(builder, loc, builder.getZeroAttr(bitsTy));
    return triton::BitcastOp::create(builder, loc, blockTy, zero);
  }
  if (paddingOption && mlir::isa<FloatType>(scalarTy)) {
    auto floatTy = mlir::cast<FloatType>(scalarTy);
    auto nan = llvm::APFloat::getNaN(floatTy.getFloatSemantics());
    auto nanValue = arith::ConstantOp::create(
        builder, loc,
        SplatElementsAttr::get(blockTy, builder.getFloatAttr(floatTy, nan)));
    auto zeroValue = arith::ConstantOp::create(
        builder, loc,
        SplatElementsAttr::get(blockTy, builder.getZeroAttr(floatTy)));
    return mlir::arith::SelectOp::create(builder, loc, paddingOption, nanValue,
                                         zeroValue);
  } else {
    auto attr = builder.getZeroAttr(blockTy);
    return arith::ConstantOp::create(builder, loc, attr);
  }
}

Value generateOther(OpBuilder &builder, Location loc, TensorDescType descTy,
                    Value paddingOption = nullptr) {
  auto blockTy = descTy.getSignlessBlockType();
  return generateOther(builder, loc, blockTy.getElementType(),
                       blockTy.getShape(), paddingOption);
}

Type getI32TypeLike(OpBuilder &builder, Type ty) {
  if (auto shapedTy = dyn_cast<ShapedType>(ty))
    return shapedTy.clone(builder.getI32Type());
  return builder.getI32Type();
}

Value getI32ConstLike(OpBuilder &builder, Location loc, Type likeType,
                      int32_t value) {
  auto i32Ty = getI32TypeLike(builder, likeType);
  if (auto shapedTy = dyn_cast<ShapedType>(i32Ty)) {
    auto attr =
        DenseElementsAttr::get(shapedTy, builder.getI32IntegerAttr(value));
    return arith::ConstantOp::create(builder, loc, shapedTy, attr);
  }
  return arith::ConstantOp::create(builder, loc, i32Ty,
                                   builder.getI32IntegerAttr(value));
}

Value roundF32ToTF32(OpBuilder &builder, Location loc, Value value) {
  auto valueTy = value.getType();
  auto i32Ty = getI32TypeLike(builder, valueTy);
  auto bits = triton::BitcastOp::create(builder, loc, i32Ty, value);

  auto expMask = getI32ConstLike(builder, loc, i32Ty, 0x7F800000);
  auto exp = arith::AndIOp::create(builder, loc, bits, expMask);
  auto isSpecial = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                         exp, expMask);

  auto shift = getI32ConstLike(builder, loc, i32Ty, 13);
  auto lsb = arith::AndIOp::create(
      builder, loc, arith::ShRUIOp::create(builder, loc, bits, shift),
      getI32ConstLike(builder, loc, i32Ty, 1));
  auto roundBias = arith::AddIOp::create(
      builder, loc, lsb, getI32ConstLike(builder, loc, i32Ty, 0x00000FFF));
  auto rounded = arith::AndIOp::create(
      builder, loc, arith::AddIOp::create(builder, loc, bits, roundBias),
      getI32ConstLike(builder, loc, i32Ty, 0xFFFFE000));
  auto outBits =
      arith::SelectOp::create(builder, loc, isSpecial, bits, rounded);
  return triton::BitcastOp::create(builder, loc, valueTy, outBits);
}

SmallVector<mlir::Value> castToI64(OpBuilder &builder,
                                   mlir::ValueRange values) {
  auto i64Type = builder.getI64Type();
  return llvm::map_to_vector(values, [&](mlir::Value v) {
    return builder.createOrFold<arith::ExtSIOp>(v.getLoc(), i64Type, v);
  });
}

SmallVector<mlir::Value> castUnsignedToI64(OpBuilder &builder,
                                           mlir::ValueRange values) {
  auto i64Type = builder.getI64Type();
  return llvm::map_to_vector(values, [&](mlir::Value v) {
    return builder.createOrFold<arith::ExtUIOp>(v.getLoc(), i64Type, v);
  });
}

/// Extract the scalar base offset from x_offsets that form a contiguous range.
/// Assumes contiguity has already been verified (e.g. via StrideInfo).
///
/// Walks the SSA def chain of xOffsets looking for the pattern:
///   arith.addi(tt.splat(scalar), arith.extsi(tt.make_range(start, end)))
/// or subsets thereof (e.g. just tt.make_range, or with nested extsi/addi).
/// Returns the i32 scalar base offset Value, or nullopt if the pattern is
/// not recognized.
///
/// Example: given the following IR:
///   %range = tt.make_range {start = 0, end = 16} : tensor<16xi32>
///   %splat = tt.splat %arg1 : i32 -> tensor<16xi32>
///   %x     = arith.addi %range, %splat : tensor<16xi32>
///
/// The walk proceeds bottom-up from %x:
///   1. arith.addi — one side is tt.splat(%arg1), accumulate dynamicBase=%arg1,
///      recurse on %range.
///   2. tt.make_range {start=0} — terminal. start=0, so return dynamicBase
///      as-is: %arg1.
///
/// The returned Value (%arg1) is used as the x-index in:
///   tt.descriptor_load %desc[%arg1, %y] -> tensor<16x...>
static std::optional<Value> extractBaseOffset(Value xOffsets) {
  auto tensorTy = dyn_cast<RankedTensorType>(xOffsets.getType());
  if (!tensorTy || tensorTy.getRank() != 1)
    return std::nullopt;

  // Track accumulated dynamic base offset from splat-adds.
  Value dynamicBase = nullptr;

  // Walk through the def chain.
  Value current = xOffsets;
  while (true) {
    Operation *defOp = current.getDefiningOp();
    if (!defOp)
      return std::nullopt;

    // Strip arith.extsi wrappers.
    if (auto extsi = dyn_cast<arith::ExtSIOp>(defOp)) {
      current = extsi.getIn();
      continue;
    }

    // Strip arith.addi — if one side is tt.splat(scalar), accumulate it.
    if (auto addi = dyn_cast<arith::AddIOp>(defOp)) {
      Value lhs = addi.getLhs();
      Value rhs = addi.getRhs();

      // Check if rhs is a splat of a scalar.
      auto rhsSplat = rhs.getDefiningOp<triton::SplatOp>();
      auto lhsSplat = lhs.getDefiningOp<triton::SplatOp>();

      auto splatOp = rhsSplat ? rhsSplat : lhsSplat;
      Value splatSide = splatOp ? splatOp.getSrc() : nullptr;
      Value otherSide = rhsSplat ? lhs : (lhsSplat ? rhs : nullptr);

      if (splatSide) {
        // Accumulate scalar from splat and recurse on the other side.
        if (dynamicBase) {
          if (dynamicBase.getType() != splatSide.getType())
            return std::nullopt;
          // Both dynamicBase and splatSide are operands of defOp, so
          // inserting before defOp guarantees both are defined.
          OpBuilder builder(defOp);
          dynamicBase = arith::AddIOp::create(builder, defOp->getLoc(),
                                              dynamicBase, splatSide);
        } else {
          dynamicBase = splatSide;
        }
        current = otherSide;
        continue;
      }

      // Neither side is a splat — cannot analyze further.
      return std::nullopt;
    }

    // Look for tt.make_range at the root.
    if (auto makeRange = dyn_cast<triton::MakeRangeOp>(defOp)) {
      int64_t start = makeRange.getStartAttr().getInt();

      // Build the final baseOffset combining constant start and dynamic base.
      // The result must be an i32 scalar (DescriptorLoadOp index type).
      OpBuilder builder(makeRange);
      Location loc = makeRange.getLoc();

      // Cast an integer Value to i32 for use as a DescriptorLoadOp index.
      // Inputs are typically i32 (from make_range/splat) or i64 (after extsi).
      // Uses ExtSI for narrow types, TruncI for wider — truncation is safe
      // here since row indices fit in i32.
      auto castToI32 = [&](Value val) -> Value {
        unsigned srcWidth = cast<IntegerType>(val.getType()).getWidth();
        IntegerType i32Ty = builder.getI32Type();
        if (srcWidth == 32)
          return val;
        if (srcWidth < 32)
          return arith::ExtSIOp::create(builder, loc, i32Ty, val);
        return arith::TruncIOp::create(builder, loc, i32Ty, val);
      };

      Value baseOffset;
      if (dynamicBase) {
        builder.setInsertionPointAfterValue(dynamicBase);
        baseOffset = castToI32(dynamicBase);
        if (start != 0) {
          Value startVal = arith::ConstantOp::create(
              builder, loc, builder.getI32IntegerAttr(start));
          baseOffset =
              arith::AddIOp::create(builder, loc, baseOffset, startVal);
        }
      } else {
        baseOffset = arith::ConstantOp::create(
            builder, loc, builder.getI32IntegerAttr(start));
      }

      return baseOffset;
    }

    // Unknown op — cannot analyze.
    return std::nullopt;
  }
}

/// A contiguous sub-range within compile-time-constant x_offsets.
struct ContiguousRange {
  int64_t start;        // First row index in the surface
  int64_t count;        // Number of consecutive rows
  int64_t resultOffset; // Starting row index in the gather result
};

/// Analyze compile-time-constant x_offsets for contiguous sub-ranges.
/// Returns nullopt if offsets are not all constants.
///
/// Example: [0,1,2,3, 8,9,10,11] →
///   [{start=0, count=4, resultOffset=0}, {start=8, count=4, resultOffset=4}]
static std::optional<SmallVector<ContiguousRange>>
analyzeConstantOffsetRanges(Value xOffsets) {
  auto defOp = xOffsets.getDefiningOp<arith::ConstantOp>();
  if (!defOp)
    return std::nullopt;

  auto denseAttr = dyn_cast<DenseIntElementsAttr>(defOp.getValue());
  if (!denseAttr)
    return std::nullopt;

  SmallVector<int64_t> values;
  for (const APInt &val : denseAttr.getValues<APInt>())
    values.push_back(val.getSExtValue());

  if (values.empty())
    return std::nullopt;

  // Group consecutive values into sub-ranges.
  SmallVector<ContiguousRange> ranges;
  int64_t rangeStart = values[0];
  int64_t resultOffset = 0;
  int64_t count = 1;

  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] == values[i - 1] + 1) {
      ++count;
    } else {
      ranges.push_back({rangeStart, count, resultOffset});
      resultOffset += count;
      rangeStart = values[i];
      count = 1;
    }
  }
  ranges.push_back({rangeStart, count, resultOffset});

  return ranges;
}

/// Shared validation/setup data for contiguous gather/scatter rewrites.
struct ContiguousSetupInfo {
  Value baseOffset;                    ///< i32 scalar base for descriptor index
  int64_t numRows, rowWidth;           ///< Tensor shape [numRows, rowWidth]
  Type elemTy;                         ///< Tensor element type
  triton::MakeTensorDescOp makeDescOp; ///< Original descriptor definition
};

/// Validate and extract setup information for a contiguous gather or scatter.
/// Checks:
///   1. x_offsets have unit stride (contiguous)
///   2. Base offset can be extracted from x_offsets
///   3. Tensor is rank 2
///   4. Descriptor originates from a MakeTensorDescOp
/// Returns nullopt on failure.
static std::optional<ContiguousSetupInfo>
validateContiguousSetup(Value xOffsets, RankedTensorType tensorTy, Value desc,
                        intel::ModuleStrideAnalysis *strideAnalysis) {
  // 1. Check contiguity via StrideInfo.
  StrideInfo *si = strideAnalysis->getStrideInfo(xOffsets);
  if (!si || si->getStride(0) != 1)
    return std::nullopt;

  // 2. Extract base offset for descriptor index.
  std::optional<Value> baseOffset = extractBaseOffset(xOffsets);
  if (!baseOffset)
    return std::nullopt;

  // 3. Tensor must be rank 2.
  if (tensorTy.getRank() != 2)
    return std::nullopt;

  int64_t numRows = tensorTy.getShape()[0];
  int64_t rowWidth = tensorTy.getShape()[1];
  Type elemTy = tensorTy.getElementType();

  // 4. Find the MakeTensorDescOp that defines the descriptor.
  auto makeDescOp = desc.getDefiningOp<triton::MakeTensorDescOp>();
  if (!makeDescOp)
    return std::nullopt;

  return ContiguousSetupInfo{*baseOffset, numRows, rowWidth, elemTy,
                             makeDescOp};
}

/// Shared validation/setup data for multi-range gather/scatter rewrites.
struct MultiRangeSetupInfo {
  SmallVector<ContiguousRange> ranges; ///< Contiguous sub-ranges
  int64_t rangeCount, rowWidth; ///< Per-slice shape [rangeCount, rowWidth]
  Type elemTy;                  ///< Tensor element type
  triton::MakeTensorDescOp makeDescOp; ///< Original descriptor definition
  RankedTensorType sliceTy;            ///< Per-slice tensor type
  triton::TensorDescType sliceDescTy;  ///< Per-slice descriptor type
};

/// Validate and extract setup information for a multi-range gather or scatter.
/// Checks:
///   1. x_offsets are compile-time constant and decompose into sub-ranges
///   2. More than 1 sub-range (single range defers to contiguous pattern)
///   3. At most kMaxSubRanges (4) sub-ranges
///   4. All sub-ranges have equal count
///   5. Tensor is rank 2
///   6. Descriptor originates from a MakeTensorDescOp
/// Computes slice types for per-range loads/stores.
/// Returns nullopt on failure.
static std::optional<MultiRangeSetupInfo>
validateMultiRangeSetup(Value xOffsets, RankedTensorType tensorTy, Value desc) {
  // 1. Try to extract constant offset sub-ranges.
  std::optional<SmallVector<ContiguousRange>> rangesOpt =
      analyzeConstantOffsetRanges(xOffsets);
  if (!rangesOpt)
    return std::nullopt;

  SmallVector<ContiguousRange> ranges = std::move(*rangesOpt);

  // 2. Single range is handled by the contiguous pattern (higher benefit).
  if (ranges.size() <= 1)
    return std::nullopt;

  // 3. Cap sub-range count to avoid excessive code generation.
  constexpr size_t kMaxSubRanges = 4;
  if (ranges.size() > kMaxSubRanges)
    return std::nullopt;

  // 4. All sub-ranges must have equal count (tt.join requires
  // SameTypeOperands).
  int64_t rangeCount = ranges[0].count;
  for (const auto &range : ranges) {
    if (range.count != rangeCount)
      return std::nullopt;
  }

  // 5. Tensor must be rank 2.
  if (tensorTy.getRank() != 2)
    return std::nullopt;

  int64_t rowWidth = tensorTy.getShape()[1];
  Type elemTy = tensorTy.getElementType();

  // 6. Find the MakeTensorDescOp.
  auto makeDescOp = desc.getDefiningOp<triton::MakeTensorDescOp>();
  if (!makeDescOp)
    return std::nullopt;

  // 7. Compute per-range slice types.
  auto sliceTy = RankedTensorType::get({rangeCount, rowWidth}, elemTy);
  auto sliceDescTy = triton::TensorDescType::get(sliceTy.getShape(), elemTy,
                                                 mlir::Attribute{});

  return MultiRangeSetupInfo{std::move(ranges), rangeCount, rowWidth,   elemTy,
                             makeDescOp,        sliceTy,    sliceDescTy};
}

/// Rewrite contiguous DescriptorGatherOps to DescriptorLoadOps.
/// When x_offsets form a contiguous range [base, base+N-1], the gather can
/// be replaced with a single 2D block load which is significantly more
/// efficient than scattered scalar loads.
///
/// Example — single contiguous range:
///   %desc = tt.make_tensor_desc %ptr, [%H, %W], [%s0, %s1]
///              : !tt.tensordesc<1x64xbf16>
///   %range = tt.make_range {start = 0, end = 16} : tensor<16xi32>
///   %off = tt.splat %base : (i32) -> tensor<16xi32>
///   %x = arith.addi %range, %off : tensor<16xi32>
///   %v = tt.descriptor_gather %desc[%x, %y]
///          : (!tt.tensordesc<1x64xbf16>, tensor<16xi32>, i32)
///            -> tensor<16x64xbf16>
/// Becomes:
///   %new_desc = tt.make_tensor_desc %ptr, [%H, %W], [%s0, %s1]
///                  : !tt.tensordesc<16x64xbf16>
///   %v = tt.descriptor_load %new_desc[%base, %y]
///          : !tt.tensordesc<16x64xbf16> -> tensor<16x64xbf16>
struct RewriteContiguousGather
    : public OpRewritePattern<triton::DescriptorGatherOp> {
  RewriteContiguousGather(MLIRContext *context,
                          intel::ModuleStrideAnalysis *strideAnalysis,
                          PatternBenefit benefit = 2)
      : OpRewritePattern(context, benefit), strideAnalysis(strideAnalysis) {}

  LogicalResult matchAndRewrite(triton::DescriptorGatherOp gatherOp,
                                PatternRewriter &rewriter) const override {
    auto resultTy = cast<RankedTensorType>(gatherOp.getResult().getType());
    std::optional<ContiguousSetupInfo> setup = validateContiguousSetup(
        gatherOp.getXOffsets(), resultTy, gatherOp.getDesc(), strideAnalysis);
    if (!setup)
      return failure();

    // Create a new MakeTensorDescOp with block shape [N, W].
    Location loc = gatherOp.getLoc();
    auto newBlockTy =
        RankedTensorType::get({setup->numRows, setup->rowWidth}, setup->elemTy);
    auto newDescTy = triton::TensorDescType::get(
        newBlockTy.getShape(), newBlockTy.getElementType(), mlir::Attribute{});
    auto newMakeDesc = triton::MakeTensorDescOp::create(
        rewriter, loc, newDescTy, setup->makeDescOp.getBase(),
        setup->makeDescOp.getShape(), setup->makeDescOp.getStrides(),
        setup->makeDescOp.getPadding());

    // Create tt.descriptor_load with offsets [baseOffset, yOffset].
    SmallVector<Value> indices = {setup->baseOffset, gatherOp.getYOffset()};
    auto descLoadOp = triton::DescriptorLoadOp::create(
        rewriter, loc, resultTy, newMakeDesc, indices,
        /*cachePolicy=*/Attribute());

    // TF32 rounding for f32 types is handled by RewriteLoadPattern
    // when it converts the DescriptorLoadOp in the subsequent phase.
    rewriter.replaceOp(gatherOp, descLoadOp.getResult());
    return success();
  }

private:
  intel::ModuleStrideAnalysis *strideAnalysis;
};

/// Rewrite DescriptorGatherOps with compile-time-constant x_offsets that form
/// multiple contiguous sub-ranges into one descriptor_load per sub-range,
/// concatenated along the row dimension.
///
/// Example — constant offsets [0,1,2,3, 8,9,10,11] on tensor<1x64xbf16>:
///   %x = arith.constant dense<[0, 1, 2, 3, 8, 9, 10, 11]> : tensor<8xi32>
///   %v = tt.descriptor_gather %desc[%x, %y]
///          : (!tt.tensordesc<1x64xbf16>, tensor<8xi32>, i32)
///            -> tensor<8x64xbf16>
/// Becomes (2 block loads + concatenation):
///   %d0 = tt.make_tensor_desc ... : !tt.tensordesc<4x64xbf16>
///   %v0 = tt.descriptor_load %d0[%c0, %y] : ... -> tensor<4x64xbf16>
///   %d1 = tt.make_tensor_desc ... : !tt.tensordesc<4x64xbf16>
///   %v1 = tt.descriptor_load %d1[%c8, %y] : ... -> tensor<4x64xbf16>
///   %j  = tt.join %v0, %v1 : tensor<4x64xbf16> -> tensor<4x64x2xbf16>
///   %t  = tt.trans %j {order = array<i32: 2, 0, 1>}
///          : tensor<4x64x2xbf16> -> tensor<2x4x64xbf16>
///   %v  = tt.reshape %t : tensor<2x4x64xbf16> -> tensor<8x64xbf16>
///
/// Constraint: all sub-ranges must have equal size (tt.join requires
/// SameTypeOperands). Falls back if sub-ranges differ in count.
struct RewriteMultiRangeGather
    : public OpRewritePattern<triton::DescriptorGatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::DescriptorGatherOp gatherOp,
                                PatternRewriter &rewriter) const override {
    auto resultTy = cast<RankedTensorType>(gatherOp.getResult().getType());
    std::optional<MultiRangeSetupInfo> setup = validateMultiRangeSetup(
        gatherOp.getXOffsets(), resultTy, gatherOp.getDesc());
    if (!setup)
      return failure();

    // Emit one descriptor_load per sub-range.
    Location loc = gatherOp.getLoc();
    SmallVector<Value> loads;
    for (const auto &range : setup->ranges) {
      auto desc = triton::MakeTensorDescOp::create(
          rewriter, loc, setup->sliceDescTy, setup->makeDescOp.getBase(),
          setup->makeDescOp.getShape(), setup->makeDescOp.getStrides(),
          setup->makeDescOp.getPadding());
      Value startOffset = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(range.start));
      SmallVector<Value> indices = {startOffset, gatherOp.getYOffset()};
      auto load = triton::DescriptorLoadOp::create(
          rewriter, loc, setup->sliceTy, desc, indices,
          /*cachePolicy=*/Attribute());
      loads.push_back(load.getResult());
    }

    // Concatenate along the row dimension using a balanced reduction tree.
    // tt.join requires SameTypeOperands, so we can only combine tensors of
    // equal shape. A balanced tree ensures each pair has the same type.
    // Requires the number of ranges to be a power of 2.
    if (loads.size() & (loads.size() - 1))
      return rewriter.notifyMatchFailure(
          gatherOp, "number of sub-ranges is not a power of 2");

    // Row-wise concatenation of two [R, W] tensors is expressed as
    // join -> trans -> reshape: the join yields [R, W, 2], transposing with
    // order [2, 0, 1] yields [2, R, W] so the operands end up in row order,
    // and the reshape flattens the leading dimensions into [2 * R, W].
    SmallVector<int32_t, 3> transOrder{2, 0, 1};
    SmallVector<Value> current = std::move(loads);
    int64_t currentRows = setup->rangeCount;
    while (current.size() > 1) {
      SmallVector<Value> next;
      int64_t nextRows = currentRows * 2;
      auto catTy =
          RankedTensorType::get({nextRows, setup->rowWidth}, setup->elemTy);
      for (size_t i = 0; i < current.size(); i += 2) {
        Value joined =
            triton::JoinOp::create(rewriter, loc, current[i], current[i + 1]);
        Value transposed =
            triton::TransOp::create(rewriter, loc, joined, transOrder);
        next.push_back(triton::ReshapeOp::create(rewriter, loc, catTy,
                                                 transposed,
                                                 /*efficientLayout=*/false));
      }
      current = std::move(next);
      currentRows = nextRows;
    }

    rewriter.replaceOp(gatherOp, current[0]);
    return success();
  }
};

/// Rewrite contiguous DescriptorScatterOps to DescriptorStoreOps.
/// When x_offsets form a contiguous range [base, base+N-1], the scatter can
/// be replaced with a single 2D block store which is significantly more
/// efficient than scattered scalar stores.
struct RewriteContiguousScatter
    : public OpRewritePattern<triton::DescriptorScatterOp> {
  RewriteContiguousScatter(MLIRContext *context,
                           intel::ModuleStrideAnalysis *strideAnalysis,
                           PatternBenefit benefit = 2)
      : OpRewritePattern(context, benefit), strideAnalysis(strideAnalysis) {}

  LogicalResult matchAndRewrite(triton::DescriptorScatterOp scatterOp,
                                PatternRewriter &rewriter) const override {
    auto srcTy = cast<RankedTensorType>(scatterOp.getSrc().getType());
    std::optional<ContiguousSetupInfo> setup = validateContiguousSetup(
        scatterOp.getXOffsets(), srcTy, scatterOp.getDesc(), strideAnalysis);
    if (!setup)
      return failure();

    // Create a new MakeTensorDescOp with block shape [N, W].
    Location loc = scatterOp.getLoc();
    auto newBlockTy =
        RankedTensorType::get({setup->numRows, setup->rowWidth}, setup->elemTy);
    auto newDescTy = triton::TensorDescType::get(
        newBlockTy.getShape(), newBlockTy.getElementType(), mlir::Attribute{});
    auto newMakeDesc = triton::MakeTensorDescOp::create(
        rewriter, loc, newDescTy, setup->makeDescOp.getBase(),
        setup->makeDescOp.getShape(), setup->makeDescOp.getStrides(),
        setup->makeDescOp.getPadding());

    // Create tt.descriptor_store with offsets [baseOffset, yOffset].
    SmallVector<Value> indices = {setup->baseOffset, scatterOp.getYOffset()};
    triton::DescriptorStoreOp::create(rewriter, loc, newMakeDesc,
                                      scatterOp.getSrc(), indices);

    rewriter.eraseOp(scatterOp);
    return success();
  }

private:
  intel::ModuleStrideAnalysis *strideAnalysis;
};

/// Rewrite DescriptorScatterOps with compile-time-constant x_offsets that form
/// multiple contiguous sub-ranges into one descriptor_store per sub-range.
/// Each sub-range's rows are extracted from the source tensor using tt.gather.
///
/// Constraint: all sub-ranges must have equal size. Falls back if sub-ranges
/// differ in count.
struct RewriteMultiRangeScatter
    : public OpRewritePattern<triton::DescriptorScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::DescriptorScatterOp scatterOp,
                                PatternRewriter &rewriter) const override {
    auto srcTy = cast<RankedTensorType>(scatterOp.getSrc().getType());
    std::optional<MultiRangeSetupInfo> setup = validateMultiRangeSetup(
        scatterOp.getXOffsets(), srcTy, scatterOp.getDesc());
    if (!setup)
      return failure();

    // For each sub-range: extract rows via tt.gather, store with
    // descriptor_store.
    Location loc = scatterOp.getLoc();
    auto idxTy = RankedTensorType::get({setup->rangeCount, setup->rowWidth},
                                       rewriter.getI32Type());

    for (const auto &range : setup->ranges) {
      // Build index tensor for tt.gather with axis=0.
      // indices[r][c] = resultOffset + r (uniform across columns).
      SmallVector<int32_t> idxValues(setup->rangeCount * setup->rowWidth);
      for (int64_t r = 0; r < setup->rangeCount; ++r)
        for (int64_t c = 0; c < setup->rowWidth; ++c)
          idxValues[r * setup->rowWidth + c] = range.resultOffset + r;
      auto idxAttr = DenseIntElementsAttr::get(idxTy, idxValues);
      Value indices = arith::ConstantOp::create(rewriter, loc, idxTy, idxAttr);

      // Extract the slice from the source tensor.
      Value slice = triton::GatherOp::create(rewriter, loc, setup->sliceTy,
                                             scatterOp.getSrc(), indices,
                                             /*axis=*/0);

      // Create descriptor and store the slice.
      auto desc = triton::MakeTensorDescOp::create(
          rewriter, loc, setup->sliceDescTy, setup->makeDescOp.getBase(),
          setup->makeDescOp.getShape(), setup->makeDescOp.getStrides(),
          setup->makeDescOp.getPadding());
      Value startOffset = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(range.start));
      SmallVector<Value> storeIndices = {startOffset, scatterOp.getYOffset()};
      triton::DescriptorStoreOp::create(rewriter, loc, desc, slice,
                                        storeIndices);
    }

    rewriter.eraseOp(scatterOp);
    return success();
  }
};

struct RewriteMakeTensorDesc : OpConversionPattern<triton::MakeTensorDescOp> {
  using OpConversionPattern<triton::MakeTensorDescOp>::OpConversionPattern;

  llvm::LogicalResult
  matchAndRewrite(triton::MakeTensorDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<mlir::Value> ptrShapeStridesPaddingOption;
    llvm::append_values(ptrShapeStridesPaddingOption, adaptor.getBase());
    llvm::append_range(ptrShapeStridesPaddingOption,
                       castUnsignedToI64(rewriter, adaptor.getShape()));
    llvm::append_range(ptrShapeStridesPaddingOption, adaptor.getStrides());
    auto paddingOption = mlir::arith::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI1Type(),
        rewriter.getBoolAttr(adaptor.getPadding() ==
                             triton::PaddingOption::PAD_NAN));
    llvm::append_values(ptrShapeStridesPaddingOption, paddingOption);
    auto roundF32ToTF32 = mlir::arith::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI1Type(),
        rewriter.getBoolAttr(false));
    llvm::append_values(ptrShapeStridesPaddingOption, roundF32ToTF32);
    rewriter.replaceOpWithMultiple(op, {ptrShapeStridesPaddingOption});
    return mlir::success();
  }
};

struct RewriteLoadPattern : OpConversionPattern<triton::DescriptorLoadOp> {
  using OpConversionPattern<triton::DescriptorLoadOp>::OpConversionPattern;

  llvm::LogicalResult
  matchAndRewrite(triton::DescriptorLoadOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    const auto blockShape = op.getDesc().getType().getBlockType().getShape();
    auto descTy = op.getDesc().getType();
    auto desc = unpackDescriptor(descTy, adaptor.getDesc());
    auto offsets = castToI64(rewriter, op.getIndices());
    auto other = generateOther(rewriter, loc, descTy, desc.paddingOption);
    auto newLoad = triton::LoadOp::create(
        rewriter, loc, generatePtr(rewriter, loc, blockShape, desc, offsets),
        generateMask(rewriter, loc, blockShape, desc, offsets), other,
        op.getCachePolicyAttr());
    newLoad->setAttrs(filterSegmentSizes(op->getAttrs()));

    Value result = newLoad.getResult();
    if (descTy.getBlockType().getElementType().isF32()) {

      auto ifOp = scf::IfOp::create(rewriter, loc, result.getType(),
                                    desc.roundF32ToTF32, /*withElse=*/true);
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(ifOp.thenBlock());
      auto rounded = roundF32ToTF32(rewriter, loc, result);
      scf::YieldOp::create(rewriter, loc, rounded);

      rewriter.setInsertionPointToStart(ifOp.elseBlock());
      scf::YieldOp::create(rewriter, loc, result);
      result = ifOp.getResult(0);
    }

    rewriter.replaceOp(op, result);
    return llvm::success();
  }
};

struct RewriteStorePattern : OpConversionPattern<triton::DescriptorStoreOp> {
  using OpConversionPattern<triton::DescriptorStoreOp>::OpConversionPattern;

  llvm::LogicalResult
  matchAndRewrite(triton::DescriptorStoreOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto descTy = op.getDesc().getType();
    const auto blockShape = descTy.getBlockType().getShape();
    auto desc = unpackDescriptor(descTy, adaptor.getDesc());
    auto offsets = castToI64(rewriter, op.getIndices());

    auto newStore = rewriter.replaceOpWithNewOp<triton::StoreOp>(
        op, generatePtr(rewriter, loc, blockShape, desc, offsets), op.getSrc(),
        generateMask(rewriter, loc, blockShape, desc, offsets));
    newStore->setAttrs(filterSegmentSizes(op->getAttrs()));

    return llvm::success();
  }
};

std::pair<Value, Value>
generateGatherScatterPtrMask(OpBuilder &builder, Location loc,
                             ArrayRef<int64_t> blockShape, Descriptor &desc,
                             Value xOffsets, Value yOffset) {
  Value xOffsetRange =
      expandOffsets(builder, loc, blockShape, xOffsets, /*dim=*/0);
  yOffset = castToI64(builder, {yOffset})[0];
  auto xOffsetI64Ty = RankedTensorType::get(
      cast<RankedTensorType>(xOffsetRange.getType()).getShape(),
      yOffset.getType());
  xOffsetRange =
      arith::ExtSIOp::create(builder, loc, xOffsetI64Ty, xOffsetRange);
  auto yOffsetRange =
      getExpandedOffsetWithRange(builder, loc, blockShape, yOffset, /*dim=*/1);
  auto ptr = generatePtrFromOffsetRanges(builder, loc, blockShape, desc,
                                         {xOffsetRange, yOffsetRange});
  auto mask = generateMaskFromOffsetRanges(builder, loc, blockShape, desc,
                                           {xOffsetRange, yOffsetRange});
  return {ptr, mask};
}

struct RewriteGatherPattern : OpConversionPattern<triton::DescriptorGatherOp> {
  using OpConversionPattern<triton::DescriptorGatherOp>::OpConversionPattern;

  llvm::LogicalResult
  matchAndRewrite(triton::DescriptorGatherOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto descTy = op.getDesc().getType();
    const auto blockShape = op.getResult().getType().getShape();
    auto desc = unpackDescriptor(descTy, adaptor.getDesc());
    auto [ptr, mask] = generateGatherScatterPtrMask(
        rewriter, loc, blockShape, desc, op.getXOffsets(), op.getYOffset());
    auto other = generateOther(rewriter, loc,
                               descTy.getSignlessBlockType().getElementType(),
                               blockShape, desc.paddingOption);
    auto newLoad = triton::LoadOp::create(rewriter, loc, ptr, mask, other);
    newLoad->setAttrs(filterSegmentSizes(op->getAttrs()));

    Value result = newLoad.getResult();
    if (descTy.getSignlessBlockType().getElementType().isF32()) {
      auto rounded = roundF32ToTF32(rewriter, loc, result);
      result = arith::SelectOp::create(rewriter, loc, desc.roundF32ToTF32,
                                       rounded, result);
    }

    rewriter.replaceOp(op, result);
    return llvm::success();
  }
};

struct RewriteScatterPattern
    : OpConversionPattern<triton::DescriptorScatterOp> {
  using OpConversionPattern<triton::DescriptorScatterOp>::OpConversionPattern;

  llvm::LogicalResult
  matchAndRewrite(triton::DescriptorScatterOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto descTy = op.getDesc().getType();
    const auto blockShape = op.getSrc().getType().getShape();
    auto desc = unpackDescriptor(descTy, adaptor.getDesc());
    auto [ptr, mask] = generateGatherScatterPtrMask(
        rewriter, loc, blockShape, desc, op.getXOffsets(), op.getYOffset());
    auto newStore = rewriter.replaceOpWithNewOp<triton::StoreOp>(
        op, ptr, op.getSrc(), mask);
    newStore->setAttrs(filterSegmentSizes(op->getAttrs()));

    return llvm::success();
  }
};

std::optional<RMWOp> translateReduceKind(DescriptorReduceKind kind,
                                         TensorDescType ty) {
  auto scalarTy = ty.getBlockType().getElementType();
  switch (kind) {
  case DescriptorReduceKind::ADD:
    return scalarTy.isInteger() ? RMWOp::ADD : RMWOp::FADD;
  case DescriptorReduceKind::MIN:
    if (scalarTy.isUnsignedInteger()) {
      return RMWOp::UMIN;
    } else if (scalarTy.isSignedInteger()) {
      return RMWOp::MIN;
    }
    return {};
  case DescriptorReduceKind::MAX:
    if (scalarTy.isUnsignedInteger()) {
      return RMWOp::UMAX;
    } else if (scalarTy.isSignedInteger()) {
      return RMWOp::MAX;
    }
    return {};
  case DescriptorReduceKind::AND:
    return RMWOp::AND;
  case DescriptorReduceKind::OR:
    return RMWOp::OR;
  case DescriptorReduceKind::XOR:
    return RMWOp::XOR;
  default:
    break;
  }
  return {};
}

struct RewriteReducePattern : OpConversionPattern<triton::DescriptorReduceOp> {
  using OpConversionPattern<triton::DescriptorReduceOp>::OpConversionPattern;

  llvm::LogicalResult
  matchAndRewrite(triton::DescriptorReduceOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto descTy = op.getDesc().getType();
    const auto blockShape = descTy.getBlockType().getShape();
    auto desc = unpackDescriptor(descTy, adaptor.getDesc());
    auto offsets = castToI64(rewriter, op.getIndices());
    auto rmwOp = translateReduceKind(op.getKind(), descTy);
    if (!rmwOp) {
      std::string msgstring;
      llvm::raw_string_ostream msg(msgstring);
      msg << "Cannot fallback on descriptor atomic op, unsupported for type "
          << descTy.getBlockType().getElementType();
      return op->emitError(msgstring);
    }

    triton::AtomicRMWOp::create(
        rewriter, loc, descTy.getSignlessBlockType(), *rmwOp,
        generatePtr(rewriter, loc, blockShape, desc, offsets), op.getSrc(),
        generateMask(rewriter, loc, blockShape, desc, offsets),
        MemSemantic::RELEASE, MemSyncScope::GPU);
    op.erase();
    return success();
  }
};

/// Check if a descriptor-typed function argument only feeds DescriptorLoadOp
/// or DescriptorStoreOp (directly or through loops; without alias checks,
/// scf.if yields and arith.select are allowed without tracing their results,
/// letting the later candidate filter handle merged uses), and does NOT feed
/// DescriptorGatherOp, DescriptorScatterOp, or DescriptorReduceOp.
/// With `requireSameDesc`, every collected load must read `descArg` itself:
/// an scf.for slot must hold it on entry and on the back-edge, and an scf.if
/// yield or arith.select bails out.
/// With `sameRoundDescs` (keyed f32 descriptors with `tt.round_f32_to_tf32`,
/// no runtime flags), merges are allowed when every descriptor reaching them
/// is also in `sameRoundDescs`.
static bool descArgFeedsOnlyLoadStore(
    Value descArg, SmallVectorImpl<triton::DescriptorLoadOp> &loads,
    bool requireSameDesc,
    const SmallPtrSetImpl<Value> *sameRoundDescs = nullptr) {
  SmallVector<Value, 8> worklist;
  SmallPtrSet<Value, 8> visited;
  SmallVector<std::pair<scf::ForOp, unsigned>, 4> tracedForSlots;
  SmallVector<std::pair<scf::IfOp, unsigned>, 4> tracedIfSlots;
  SmallVector<arith::SelectOp, 4> tracedSelects;
  worklist.push_back(descArg);

  bool checkAliases = requireSameDesc || sameRoundDescs != nullptr;
  auto isAllowed = [&](Value v) {
    return visited.contains(v) ||
           (sameRoundDescs && sameRoundDescs->contains(v));
  };

  bool hasLoadOrStore = false;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;

    for (OpOperand &use : cur.getUses()) {
      Operation *user = use.getOwner();
      if (isa<triton::DescriptorLoadOp, triton::DescriptorStoreOp>(user)) {
        if (auto load = dyn_cast<triton::DescriptorLoadOp>(user))
          loads.push_back(load);
        hasLoadOrStore = true;
        continue;
      }
      if (isa<triton::DescriptorGatherOp, triton::DescriptorScatterOp,
              triton::DescriptorReduceOp>(user))
        return false;
      // Trace through loops and conditionals.
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        unsigned argIdx =
            use.getOperandNumber() - forOp.getNumControlOperands();
        tracedForSlots.push_back({forOp, argIdx});
        worklist.push_back(forOp.getRegionIterArg(argIdx));
        worklist.push_back(forOp.getResult(argIdx));
        continue;
      }
      if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
        if (auto forOp = dyn_cast<scf::ForOp>(yieldOp->getParentOp())) {
          unsigned argIdx = use.getOperandNumber();
          if (!checkAliases) {
            worklist.push_back(forOp.getResult(argIdx));
            continue;
          }
          tracedForSlots.push_back({forOp, argIdx});
          worklist.push_back(forOp.getRegionIterArg(argIdx));
          worklist.push_back(forOp.getResult(argIdx));
          continue;
        }
        if (!checkAliases)
          continue;
        if (sameRoundDescs) {
          if (auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp())) {
            unsigned resIdx = use.getOperandNumber();
            tracedIfSlots.push_back({ifOp, resIdx});
            worklist.push_back(ifOp.getResult(resIdx));
            continue;
          }
        }
        return false;
      }
      // The inliner's canonicalizer turns a trivial scf.if into arith.select,
      // so treat it like an scf.if yield.
      if (auto selectOp = dyn_cast<arith::SelectOp>(user)) {
        if (!checkAliases)
          continue;
        if (sameRoundDescs) {
          tracedSelects.push_back(selectOp);
          worklist.push_back(selectOp.getResult());
          continue;
        }
        return false;
      }
      // Unknown op — bail out conservatively.
      return false;
    }
  }
  if (checkAliases) {
    for (auto [forOp, argIdx] : tracedForSlots) {
      if (!isAllowed(forOp.getInitArgs()[argIdx]) ||
          !isAllowed(forOp.getYieldedValues()[argIdx]))
        return false;
    }
    for (auto [ifOp, resIdx] : tracedIfSlots) {
      if (!ifOp.elseBlock())
        return false;
      Value thenV = ifOp.thenYield().getOperand(resIdx);
      Value elseV = ifOp.elseYield().getOperand(resIdx);
      if (!isAllowed(thenV) || !isAllowed(elseV))
        return false;
    }
    for (arith::SelectOp selectOp : tracedSelects) {
      if (!isAllowed(selectOp.getTrueValue()) ||
          !isAllowed(selectOp.getFalseValue()))
        return false;
    }
  }
  return hasLoadOrStore;
}

/// Pre-pass: For public FuncOps with TensorDescType-typed arguments that feed
/// only DescriptorLoad/Store, expand the function signature and insert a
/// synthetic MakeTensorDescOp. This makes the descriptor traceable by
/// findDescriptorDefinitions() and enables the 2D block I/O fast path for
/// host-side tensor descriptors.
static void synthesizeDescriptorsFromFuncArgs(Operation *moduleOp) {
  moduleOp->walk([](triton::FuncOp funcOp) {
    if (!funcOp.isPublic())
      return;

    Block &entryBlock = funcOp.getBody().front();
    auto funcType = funcOp.getFunctionType();
    unsigned numArgs = funcType.getNumInputs();

    // Collect descriptor arg indices (process in reverse to keep indices
    // valid).
    SmallVector<unsigned> descArgIndices;
    for (unsigned i = 0; i < numArgs; ++i) {
      if (isa<triton::TensorDescType>(funcType.getInput(i)))
        descArgIndices.push_back(i);
    }
    if (descArgIndices.empty())
      return;

    // Save original non-descriptor arg attrs keyed by Value (auto-tracks
    // position through expansions). After all expansions, we restore them.
    SmallVector<std::pair<Value, DictionaryAttr>> savedArgAttrs;
    if (ArrayAttr allAttrs = funcOp.getAllArgAttrs()) {
      for (unsigned i = 0; i < numArgs; ++i) {
        if (isa<triton::TensorDescType>(funcType.getInput(i)))
          continue; // descriptor args will be replaced
        if (auto dictAttr = dyn_cast_or_null<DictionaryAttr>(allAttrs[i]))
          if (!dictAttr.empty())
            savedArgAttrs.push_back({entryBlock.getArgument(i), dictAttr});
      }
    }

    // Pending (Value, divisibility) pairs for descriptor stride/ptr attrs.
    SmallVector<std::pair<Value, unsigned>> pendingAttrs;

    // Collect keyed f32 descriptor arguments with tt.round_f32_to_tf32=1 so
    // merges between two such descriptors can keep native loads.
    SmallPtrSet<Value, 4> keyedRoundDescs;
    for (unsigned i : descArgIndices) {
      auto descTy = cast<triton::TensorDescType>(funcType.getInput(i));
      auto blockTy = descTy.getSignlessBlockType();
      if (!blockTy.getElementType().isF32())
        continue;
      DictionaryAttr attrs = funcOp.getArgAttrDict(i);
      if (!attrs)
        continue;
      auto rAttr =
          dyn_cast_or_null<IntegerAttr>(attrs.get("tt.round_f32_to_tf32"));
      if (!rAttr || !rAttr.getValue().getZExtValue())
        continue;
      unsigned r = blockTy.getRank();
      bool allShapeDiv = true;
      for (unsigned d = 0; d < r; ++d) {
        if (!isa_and_nonnull<IntegerAttr>(
                attrs.get("tt.shape." + std::to_string(d) + ".divisibility"))) {
          allShapeDiv = false;
          break;
        }
      }
      if (allShapeDiv)
        keyedRoundDescs.insert(entryBlock.getArgument(i));
    }
    SmallPtrSet<Operation *, 8> roundedLoads;

    for (unsigned idx : llvm::reverse(descArgIndices)) {
      auto descType = cast<triton::TensorDescType>(funcType.getInput(idx));
      auto blockType = descType.getSignlessBlockType();
      unsigned rank = blockType.getRank();
      Type elemType = blockType.getElementType();
      Value descArg = entryBlock.getArgument(idx);

      // Read attributes from the descriptor arg at its original position
      // (idx), before the arg_attrs array is updated by expansion.
      DictionaryAttr descArgAttrs = funcOp.getArgAttrDict(idx);
      auto getIntAttr = [&](StringRef name) -> IntegerAttr {
        return descArgAttrs
                   ? dyn_cast_or_null<IntegerAttr>(descArgAttrs.get(name))
                   : IntegerAttr();
      };

      // Collect shape divisibility from specialization.
      SmallVector<std::pair<unsigned, unsigned>> shapeDivAttrs;
      for (unsigned d = 0; d < rank; ++d)
        if (auto attr =
                getIntAttr("tt.shape." + std::to_string(d) + ".divisibility"))
          shapeDivAttrs.push_back({d, attr.getValue().getZExtValue()});

      // The backend's specialization key always sets every dimension's
      // tt.shape.<d>.divisibility. Without a key (out-of-tree core without a
      // specialization hook, or an explicit unspecialized ASTSource) padding
      // and rounding are only known at run time unless pinned by an attribute.
      bool keyed = shapeDivAttrs.size() == rank;

      // Padding from tt.padding (set by the specialization system for
      // NaN-padded host descriptors).
      IntegerAttr padAttr = getIntAttr("tt.padding");
      auto paddingOpt = padAttr && padAttr.getValue().getZExtValue() != 0
                            ? triton::PaddingOption::PAD_NAN
                            : triton::PaddingOption::PAD_ZERO;

      // TF32 rounding from tt.round_f32_to_tf32 (set by the specialization
      // system, like tt.padding above). When the attribute is present,
      // rounding is a compile-time constant; otherwise, for an unkeyed
      // descriptor, `needRound` branches on the runtime flag.
      IntegerAttr roundAttr = getIntAttr("tt.round_f32_to_tf32");
      bool roundF32 =
          elemType.isF32() && roundAttr && roundAttr.getValue().getZExtValue();

      // Without a key, the runtime flags decide what is not pinned by an
      // attribute. The pointer lowering zero-fills E8M0 whatever the padding
      // flag (generateOther), so NaN padding does not apply to it.
      auto floatTy = dyn_cast<FloatType>(elemType);
      bool nanCapable =
          floatTy && !isa<Float8E8M0FNUType>(floatTy) &&
          llvm::APFloat::semanticsHasNaN(floatTy.getFloatSemantics());
      bool needPad = !keyed && !padAttr && nanCapable;
      bool needRound = !keyed && !roundAttr && elemType.isF32();

      // Runtime-flag ops must only attach to loads of this exact argument; for
      // compile-time TF32 rounding without runtime flags, merges with other
      // keyed rounding descriptors can stay native.
      SmallVector<triton::DescriptorLoadOp> loads;
      const SmallPtrSetImpl<Value> *sameRound =
          (roundF32 && !needPad && !needRound) ? &keyedRoundDescs : nullptr;
      if (!descArgFeedsOnlyLoadStore(descArg, loads, needPad || needRound,
                                     sameRound))
        continue;

      // The frontend (tensor_descriptor_type._flatten_ir_types) places i32
      // shape and i64 stride args immediately after the descriptor arg.
      unsigned frontendShapeStart = idx + 1;
      unsigned frontendStrideStart = idx + 1 + rank;
      if (frontendStrideStart + rank > numArgs)
        continue;

      bool typesMatch = true;
      for (unsigned d = 0; d < rank; ++d) {
        if (!funcType.getInput(frontendShapeStart + d).isInteger(32) ||
            !funcType.getInput(frontendStrideStart + d).isInteger(64)) {
          typesMatch = false;
          break;
        }
      }
      if (!typesMatch)
        continue;

      // Capture frontend shape/stride block args before modifications.
      SmallVector<Value> shapeArgs, strideArgs;
      for (unsigned d = 0; d < rank; ++d)
        shapeArgs.push_back(entryBlock.getArgument(frontendShapeStart + d));
      for (unsigned d = 0; d < rank; ++d)
        strideArgs.push_back(entryBlock.getArgument(frontendStrideStart + d));

      // Expand: replace !tt.tensordesc<...> with (ptr, i64×2*rank, i1, i1).
      MLIRContext *ctx = funcOp.getContext();
      Location loc = descArg.getLoc();
      Type ptrType = triton::PointerType::get(elemType);
      Type i64Type = IntegerType::get(ctx, 64);
      Type i1Type = IntegerType::get(ctx, 1);

      SmallVector<Type> expandedTypes;
      expandedTypes.push_back(ptrType);
      expandedTypes.insert(expandedTypes.end(), 2 * rank, i64Type);
      expandedTypes.push_back(i1Type);
      expandedTypes.push_back(i1Type);

      // Insert expanded args at the descriptor's position.
      for (unsigned i = 0; i < expandedTypes.size(); ++i)
        entryBlock.insertArgument(idx + i, expandedTypes[i], loc);

      // The old descriptor arg shifted by expandedTypes.size().
      unsigned oldDescIdx = idx + expandedTypes.size();
      Value oldDescArg = entryBlock.getArgument(oldDescIdx);

      // Insert synthetic MakeTensorDescOp at function entry.
      OpBuilder builder(ctx);
      builder.setInsertionPointToStart(&entryBlock);

      Value basePtr = entryBlock.getArgument(idx);

      // The last-dim stride must be a constant 1 (host TensorDescriptor
      // enforces strides[-1] == 1). MaterializeBlockPointer asserts this.
      Value c1 = arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                           builder.getI64IntegerAttr(1));
      strideArgs.back() = c1;

      auto syntheticDesc = triton::MakeTensorDescOp::create(
          builder, loc, descType, basePtr, ValueRange(shapeArgs),
          ValueRange(strideArgs),
          triton::PaddingOptionAttr::get(ctx, paddingOpt));

      // Replace all uses of the old descriptor arg and erase it.
      if (keyed && roundF32)
        keyedRoundDescs.insert(syntheticDesc);
      keyedRoundDescs.erase(oldDescArg);
      oldDescArg.replaceAllUsesWith(syntheticDesc);
      entryBlock.eraseArgument(oldDescIdx);

      // MakeTensorDescOp has no TF32 flag, round the loaded values instead.
      if (roundF32) {
        for (triton::DescriptorLoadOp load : loads) {
          if (!roundedLoads.insert(load).second)
            continue;
          Value x = load.getResult();
          SmallVector<OpOperand *> uses(llvm::make_pointer_range(x.getUses()));
          builder.setInsertionPointAfter(load);
          Value rounded = roundF32ToTF32(builder, load.getLoc(), x);
          for (OpOperand *use : uses)
            use->set(rounded);
        }
      }

      // Honour the runtime flags the launcher passes (the decomposed
      // descriptor ABI) with a uniform scf.if per load, giving the pointer
      // lowering's results: NaN out of bounds only when the padding flag is
      // set, TF32 rounding only when the rounding flag is set.
      if (needPad || needRound) {
        Descriptor rt = unpackDescriptor(
            descType, entryBlock.getArguments().slice(idx, 3 + 2 * rank));
        for (triton::DescriptorLoadOp load : loads) {
          Value x = load.getResult();
          auto resTy = cast<RankedTensorType>(x.getType());
          SmallVector<OpOperand *> uses(llvm::make_pointer_range(x.getUses()));
          Location lloc = load.getLoc();
          Value result = x;
          builder.setInsertionPointAfter(load);
          if (needPad) {
            auto ifOp =
                scf::IfOp::create(builder, lloc, resTy, rt.paddingOption,
                                  /*withElseRegion=*/true);
            OpBuilder tb(ifOp.thenBlock(), ifOp.thenBlock()->begin());
            SmallVector<Value> offsets = castToI64(tb, load.getIndices());
            Value inBounds =
                generateMask(tb, lloc, blockType.getShape(), rt, offsets);
            // A rank-reducing load drops leading unit dims of the block.
            if (resTy.getShape() != blockType.getShape())
              inBounds = triton::ReshapeOp::create(tb, lloc, resTy.getShape(),
                                                   inBounds);
            Value nan = arith::ConstantOp::create(
                tb, lloc,
                SplatElementsAttr::get(
                    resTy, tb.getFloatAttr(floatTy,
                                           llvm::APFloat::getNaN(
                                               floatTy.getFloatSemantics()))));
            Value filled =
                arith::SelectOp::create(tb, lloc, inBounds, result, nan);
            scf::YieldOp::create(tb, lloc, filled);
            OpBuilder eb(ifOp.elseBlock(), ifOp.elseBlock()->begin());
            scf::YieldOp::create(eb, lloc, result);
            result = ifOp.getResult(0);
            builder.setInsertionPointAfter(ifOp);
          }
          if (needRound) {
            auto ifOp =
                scf::IfOp::create(builder, lloc, resTy, rt.roundF32ToTF32,
                                  /*withElseRegion=*/true);
            OpBuilder tb(ifOp.thenBlock(), ifOp.thenBlock()->begin());
            scf::YieldOp::create(tb, lloc, roundF32ToTF32(tb, lloc, result));
            OpBuilder eb(ifOp.elseBlock(), ifOp.elseBlock()->begin());
            scf::YieldOp::create(eb, lloc, result);
            result = ifOp.getResult(0);
          }
          for (OpOperand *use : uses)
            use->set(result);
        }
      }

      // Update the function type.
      funcOp.setType(FunctionType::get(ctx, entryBlock.getArgumentTypes(),
                                       funcType.getResults()));

      // Set tt.divisibility based on host TensorDescriptor guarantees:
      //   base: always 16-byte aligned
      //   non-last strides: stride * elem_bytes % 16 == 0
      unsigned elemBytes = getIntOrFloatOrPtrBitWidth(elemType) / 8;
      unsigned strideDivisibility = 16 / std::max(1u, elemBytes);

      pendingAttrs.push_back({basePtr, 16});
      // Frontend stride args: only add BlockArgument strides (not constants).
      for (unsigned d = 0; d < rank - 1; ++d)
        if (isa<BlockArgument>(strideArgs[d]))
          pendingAttrs.push_back({strideArgs[d], strideDivisibility});

      // Shape divisibility from specialization.
      for (auto &[d, div] : shapeDivAttrs) {
        if (isa<BlockArgument>(shapeArgs[d]))
          pendingAttrs.push_back({shapeArgs[d], div});
      }

      // Refresh for next iteration.
      funcType = funcOp.getFunctionType();
      numArgs = funcType.getNumInputs();
    }

    // Rebuild arg attrs from scratch: clear, restore saved non-descriptor
    // attrs at their auto-tracked positions, then apply descriptor attrs.
    if (!descArgIndices.empty()) {
      unsigned finalNumArgs = funcOp.getFunctionType().getNumInputs();
      funcOp.setAllArgAttrs(SmallVector<Attribute>(finalNumArgs));

      // Restore original non-descriptor arg attrs at their new positions.
      for (auto &[val, dictAttr] : savedArgAttrs) {
        unsigned argNum = cast<BlockArgument>(val).getArgNumber();
        funcOp.setArgAttrs(argNum, dictAttr);
      }

      // Apply descriptor-specific attrs.
      for (auto &[val, divisibility] : pendingAttrs) {
        unsigned argNum = cast<BlockArgument>(val).getArgNumber();
        funcOp.setArgAttr(
            argNum, "tt.divisibility",
            IntegerAttr::get(IntegerType::get(funcOp.getContext(), 32),
                             divisibility));
      }
    }
  });
}

// One of the gather admission checks (all are listed at the DescriptorGatherOp
// case below): column offset 0, elements of at least 8 bits (so no i1), and a
// row access proven 16-byte aligned.
// Power-of-two divisors, not floors, keep non-power-of-two hints from
// overclaiming.
static bool isAlignedNativeGather(triton::DescriptorGatherOp op,
                                  intel::ModuleAxisInfoAnalysis &axisInfo) {
  if (!matchPattern(op.getYOffset(), m_Zero()))
    return false;
  Type elemTy = getElementTypeOrSelf(op.getType());
  if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() < 8)
    return false;
  AxisInfo *info = axisInfo.getAxisInfo(op.getDesc());
  if (!info || info->getRank() < 2)
    return false;
  constexpr int64_t kAlignBytes = 16;
  auto pow2Divisor = [](int64_t v) { return v & -v; };
  int64_t elemBytes = elemTy.getIntOrFloatBitWidth() / 8;
  return pow2Divisor(info->getDivisibility(1)) >= kAlignBytes &&
         pow2Divisor(info->getContiguity(1)) * elemBytes >= kAlignBytes;
}

// The two classes where IGC was shown to schedule the native lowering better
// than the pointer expansion (B580), within their measured ranges: f16/bf16
// tiles used only as tt.dot A operands, whose loads reach SLM unconverted, up
// to 8 KiB per warp on 2 or 4 warps; and f8E4M3FN tiles used only by
// tt.fp_to_fp at 2-4 KiB per warp on 4 warps.
static bool isMeasuredNativeGatherClass(triton::DescriptorGatherOp op,
                                        int numWarps) {
  auto type = cast<RankedTensorType>(op.getType());
  Type elemTy = type.getElementType();
  int64_t bytesPerWarp = type.getNumElements() *
                         elemTy.getIntOrFloatBitWidth() / 8 /
                         std::max(numWarps, 1);
  Value result = op.getResult();
  if (elemTy.isF16() || elemTy.isBF16())
    return (numWarps == 2 || numWarps == 4) && bytesPerWarp <= 8192 &&
           !result.use_empty() &&
           llvm::all_of(result.getUses(), [](OpOperand &use) {
             return isa<triton::DotOp>(use.getOwner()) &&
                    use.getOperandNumber() == 0;
           });
  return isa<Float8E4M3FNType>(elemTy) && numWarps == 4 &&
         bytesPerWarp >= 2048 && bytesPerWarp <= 4096 && !result.use_empty() &&
         llvm::all_of(result.getUsers(), [](Operation *user) {
           return isa<triton::FpToFpOp>(user);
         });
}

// Scatter admission, width and alignment: 16- or 32-bit elements (the
// block-write widths) and a row access at column y proven 16-byte aligned.
// The contiguity term of that proof also implies a unit last stride.
static bool isAlignedNativeScatter(triton::DescriptorScatterOp op,
                                   intel::ModuleAxisInfoAnalysis &axisInfo) {
  unsigned bits =
      getIntOrFloatOrPtrBitWidth(op.getSrc().getType().getElementType());
  if (bits != 16 && bits != 32)
    return false;
  return axisInfo.isDescriptorRow16ByteAligned(op.getDesc(), op.getYOffset(),
                                               bits);
}

// Scatter admission, source: a tt.dot result reached only through element
// casts and scf.for results, so it likely gets a DPAS layout. A wrong guess
// costs only speed.
static bool isDotFedScatterSource(Value src) {
  while (Operation *def = src.getDefiningOp()) {
    if (isa<triton::DotOp>(def))
      return true;
    if (auto forOp = dyn_cast<scf::ForOp>(def))
      src = forOp.getYieldedValues()[cast<OpResult>(src).getResultNumber()];
    else if (isa<arith::TruncFOp, arith::ExtFOp, triton::FpToFpOp,
                 triton::BitcastOp, arith::BitcastOp, arith::TruncIOp,
                 arith::ExtSIOp, arith::ExtUIOp, arith::SIToFPOp,
                 arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp>(def))
      src = def->getOperand(0);
    else
      return false;
  }
  return false;
}

static llvm::SmallSetVector<triton::MakeTensorDescOp, 4>
collectCandidateMakeTensorDescOps(Operation *op, int numWarps,
                                  bool nativeGatherClasses) {
  const bool keepNativeGathers = !mlir::triton::intel_env::getBoolEnv(
      "TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_GATHER");
  const bool keepNativeScatters = !mlir::triton::intel_env::getBoolEnv(
      "TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_SCATTER");
  // Built on the IR as it is now (after the greedy pre-rewrites), and only if
  // a gather or a scatter may stay native.
  std::optional<intel::ModuleAxisInfoAnalysis> axisInfo;
  auto mayStayNative = [&](Operation *access) {
    return (keepNativeGathers && isa<triton::DescriptorGatherOp>(access)) ||
           (keepNativeScatters && isa<triton::DescriptorScatterOp>(access));
  };
  if (op->walk([&](Operation *access) {
          return mayStayNative(access) ? WalkResult::interrupt()
                                       : WalkResult::advance();
        }).wasInterrupted())
    axisInfo.emplace(cast<ModuleOp>(op));
  llvm::SmallSetVector<triton::MakeTensorDescOp, 4> candidateMakeTensorDescOps;
  llvm::SmallSetVector<triton::MakeTensorDescOp, 4> unhandledMakeTensorDescOps;
  SmallVector<llvm::SmallSetVector<triton::MakeTensorDescOp, 4>> descGroups;
  op->walk([&](Operation *op) {
    TypeSwitch<Operation *>(op)
        .Case<triton::DescriptorLoadOp>([&](triton::DescriptorLoadOp op) {
          triton::intel::DescriptorDefinitions defs =
              triton::intel::findDescriptorDefinitions(op.getDesc());
          // Candidates that disagree on `padding` leave the descriptor-native
          // path with no compile-time fill value (#8102): the load would
          // silently get PAD_ZERO even on the branch that asked for PAD_NAN.
          // The pointer expansion carries padding as a runtime i1 and selects
          // the fill per branch, so route those descriptors to it. An empty
          // trace is NOT divergence -- it is already a non-candidate via
          // allSatisfy, so it must not be evicted here.
          bool divergentPadding = !defs.empty() && !defs.consistentPadding();
          for (triton::MakeTensorDescOp d : defs) {
            candidateMakeTensorDescOps.insert(d);
            if (divergentPadding)
              unhandledMakeTensorDescOps.insert(d);
          }
        })
        .Case<triton::DescriptorStoreOp>([&](triton::DescriptorStoreOp op) {
          // Stores carry no padding, so there is nothing to diverge on.
          for (triton::MakeTensorDescOp d :
               triton::intel::findDescriptorDefinitions(op.getDesc()))
            candidateMakeTensorDescOps.insert(d);
        })
        .Case<triton::DescriptorGatherOp>([&](triton::DescriptorGatherOp op) {
          // A gather stays native (lowered as ttig.descriptor_gather) only
          // where that lowering matches the pointer expansion: zero padding,
          // a unit last stride, isAlignedNativeGather and
          // isMeasuredNativeGatherClass.
          triton::intel::DescriptorDefinitions defs =
              triton::intel::findDescriptorDefinitions(op.getDesc());
          bool keepNative =
              keepNativeGathers &&
              defs.consistentPadding() == triton::PaddingOption::PAD_ZERO &&
              defs.allSatisfy([](triton::MakeTensorDescOp d) {
                return matchPattern(d.getStrides().back(), m_One());
              }) &&
              isAlignedNativeGather(op, *axisInfo) &&
              (!nativeGatherClasses ||
               isMeasuredNativeGatherClass(op, numWarps));
          for (triton::MakeTensorDescOp d : defs)
            (keepNative ? candidateMakeTensorDescOps
                        : unhandledMakeTensorDescOps)
                .insert(d);
        })
        .Case<triton::DescriptorScatterOp>([&](triton::DescriptorScatterOp op) {
          // With native scatter enabled, a dot-fed, aligned scatter
          // (isDotFedScatterSource, isAlignedNativeScatter) is a candidate to
          // stay native (lowered as ttig.descriptor_scatter). The lowering
          // takes its block-write arm only where supportsSubGroupBlockIO
          // allows it; at SIMD32 on 32-byte GRF targets it stores per lane.
          bool keepNative = keepNativeScatters &&
                            isDotFedScatterSource(op.getSrc()) &&
                            isAlignedNativeScatter(op, *axisInfo);
          for (triton::MakeTensorDescOp d :
               triton::intel::findDescriptorDefinitions(op.getDesc()))
            (keepNative ? candidateMakeTensorDescOps
                        : unhandledMakeTensorDescOps)
                .insert(d);
        })
        .Case<triton::DescriptorReduceOp>([&](triton::DescriptorReduceOp op) {
          for (triton::MakeTensorDescOp d :
               triton::intel::findDescriptorDefinitions(op.getDesc()))
            unhandledMakeTensorDescOps.insert(d);
        })
        .Case<triton::CallOp, triton::ReturnOp>([&](auto op) {
          // A descriptor in a function signature is unconditionally illegal
          // (see the `FuncOp` legality below), so a descriptor crossing a
          // call boundary always expands and the maker has to follow. Only
          // operands need this: a call *result* already traces to nothing.
          for (Value v : op->getOperands())
            if (isa<triton::TensorDescType>(v.getType()))
              for (triton::MakeTensorDescOp d :
                   triton::intel::findDescriptorDefinitions(v))
                unhandledMakeTensorDescOps.insert(d);
        })
        .Default([](auto) {});

    // Legality is decided per op over all of its descriptor-typed operands
    // and results, so their producers form one group that must be converted
    // together. A region op additionally converts as a unit with its region
    // terminators, so what they pass back joins the group.
    llvm::SmallSetVector<triton::MakeTensorDescOp, 4> group;
    bool hasUntraceable = false;
    auto addDefs = [&](Value v) {
      if (!isa<triton::TensorDescType>(v.getType()))
        return;
      triton::intel::DescriptorDefinitions defs =
          triton::intel::findDescriptorDefinitions(v);
      if (defs.empty()) {
        hasUntraceable = true;
        return;
      }
      for (triton::MakeTensorDescOp d : defs)
        group.insert(d);
    };
    for (Value operand : op->getOperands())
      addDefs(operand);
    for (Value result : op->getResults())
      addDefs(result);
    // The op's own results collapse to an empty trace as soon as one incoming
    // edge is untraceable, which hides the makers on the other edges: they are
    // then seen only at their own terminator, stay native, and leave that
    // terminator at the pre-expansion arity. Reach the edges directly (#8256).
    if (isa<RegionBranchOpInterface>(op))
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (Value v : block.getTerminator()->getOperands())
            addDefs(v);
    // An untraceable descriptor contributes no producer, so the closure below
    // has nothing to spread from -- yet it already makes this op illegal
    // (`tracesToCandidates` is false for an empty trace), leaving the op
    // converted around producers that stay unconverted. Mirror the predicate:
    // evict the group outright (#8170).
    if (hasUntraceable)
      unhandledMakeTensorDescOps.insert(group.begin(), group.end());
    if (group.size() > 1)
      descGroups.push_back(std::move(group));
    return WalkResult::advance();
  });

  // With `buildMaterializations = false` legality cannot be mixed within a
  // group: one producer leaving the descriptor path (evicted, or never a
  // candidate) drags every traced producer that shares an op -- or that op's
  // region terminators -- with it. Close the evicted set over the groups.
  auto isEvicted = [&](triton::MakeTensorDescOp d) {
    return unhandledMakeTensorDescOps.contains(d) ||
           !candidateMakeTensorDescOps.contains(d);
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (const llvm::SmallSetVector<triton::MakeTensorDescOp, 4> &group :
         descGroups) {
      if (!llvm::any_of(group, isEvicted))
        continue;
      for (triton::MakeTensorDescOp d : group)
        changed |= unhandledMakeTensorDescOps.insert(d);
    }
  }
  for (triton::MakeTensorDescOp maker : unhandledMakeTensorDescOps)
    candidateMakeTensorDescOps.remove(maker);
  return candidateMakeTensorDescOps;
}

static bool splitDirectDescriptorUses(
    Operation *op,
    const llvm::SmallSetVector<triton::MakeTensorDescOp, 4> &candidates) {
  SmallVector<std::pair<triton::MakeTensorDescOp, SmallVector<OpOperand *>>>
      splits;
  // Snapshot original makers and operand uses before inserting any clones.
  op->walk([&](triton::MakeTensorDescOp maker) {
    if (candidates.contains(maker))
      return;

    SmallVector<OpOperand *> directUses;
    bool hasOtherUses = false;
    for (OpOperand &use : maker.getResult().getUses()) {
      bool isDirectUse =
          TypeSwitch<Operation *, bool>(use.getOwner())
              .Case<triton::DescriptorLoadOp, triton::DescriptorStoreOp>(
                  [&](auto access) { return &use == &access.getDescMutable(); })
              .Default([](Operation *) { return false; });
      if (isDirectUse)
        directUses.push_back(&use);
      else
        hasOtherUses = true;
    }
    if (!directUses.empty() && hasOtherUses)
      splits.emplace_back(maker, std::move(directUses));
  });

  IRRewriter rewriter(op->getContext());
  for (auto &[maker, directUses] : splits) {
    // A clone feeding only direct accesses is a candidate with one
    // maker/padding, no untraceable sibling or structural multi-producer group.
    // The original retains all fallback connections.
    rewriter.setInsertionPointAfter(maker);
    auto nativeMaker = cast<triton::MakeTensorDescOp>(rewriter.clone(*maker));
    for (OpOperand *use : directUses)
      rewriter.modifyOpInPlace(use->getOwner(),
                               [&] { use->set(nativeMaker.getResult()); });
  }
  return !splits.empty();
}

/**
 * @brief This implements the pass for converting triton tensor descriptor
 * loads/stores into indexed loads/stores.
 *
 * The key idea is that each tensor descriptor can be broken down into multiple
 * values. Suppose we have a tensor pointer with rank r, we can cast that tensor
 * descriptor value to and from 1+2r values: a tensor pointer value and two i32
 * value for each dimension representing the dynamic shape and strides.
 *
 * As in normal conversion patterns, individual operations can be converted
 * using casted tensor descriptors and offsets and casting the results back to
 * tensor pointers.
 *
 * We have special handling for TMA loads/stores and the make tensor descriptor
 * op.
 *
 * @note Why use the conversion pattern rewriter? In most cases the defining
 * operation of a tensor descriptor will be a make tensor descriptor op.
 * However, this isn't always true - for example, if the tensor descriptor is a
 * function argument or is in a conditional statement, we need better tracking
 * of the pointer, shape, and strides.
 */
class TritonRewriteTensorDescriptorToPointerPass
    : public triton::intel::impl::TritonRewriteTensorDescriptorToPointerBase<
          TritonRewriteTensorDescriptorToPointerPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    Operation *op = getOperation();

    // Pre-pass: Synthesize MakeTensorDescOps for host-side tensor descriptor
    // function arguments. This enables the 2D block I/O fast path by making
    // descriptors traceable via findDescriptorDefinitions().
    synthesizeDescriptorsFromFuncArgs(op);

    // Pre-pass: Rewrite contiguous DescriptorGatherOps/DescriptorScatterOps to
    // DescriptorLoadOps/DescriptorStoreOps. When x_offsets are provably
    // contiguous, replace the gather/scatter with a single 2D block load/store.
    // For constant offsets with multiple contiguous sub-ranges, emit one
    // load/store per sub-range (concatenating loads along the row dimension,
    // extracting store slices with tt.gather).
    // Enabled by default. Set
    // TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_SCATTER_REWRITE=1 to disable.
    if (!mlir::triton::intel_env::getBoolEnv(
            "TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_SCATTER_REWRITE")) {
      auto moduleOp = cast<ModuleOp>(op);
      intel::ModuleAxisInfoAnalysis axisInfoAnalysis(moduleOp);
      intel::ModuleStrideAnalysis strideAnalysis(moduleOp, axisInfoAnalysis);

      MLIRContext *ctx = op->getContext();
      RewritePatternSet patterns(ctx);
      patterns.add<RewriteContiguousGather>(ctx, &strideAnalysis,
                                            /*benefit=*/2);
      patterns.add<RewriteContiguousScatter>(ctx, &strideAnalysis,
                                             /*benefit=*/2);
      patterns.add<RewriteMultiRangeGather>(ctx, /*benefit=*/1);
      patterns.add<RewriteMultiRangeScatter>(ctx, /*benefit=*/1);
      // Failure here means no patterns matched (e.g. no gathers/scatters, or
      // only non-contiguous offsets). This is expected — unmatched ops fall
      // through to the pointer-based conversion below.
      (void)applyPatternsGreedily(op, std::move(patterns));
    }
#if 0

    auto rewriteGather =
        tools::getBoolEnv("TRITON_INTEL_ENABLE_DESCRIPTOR_GATHER_REWRITE");

    llvm::SmallSetVector<triton::MakeTensorDescOp, 4>
        candidateMakeTensorDescOps;
    llvm::SmallSetVector<triton::MakeTensorDescOp, 4>
        unhandledMakeTensorDescOps;
    op->walk([&](Operation *op) {
      TypeSwitch<Operation *>(op)
          .Case<triton::DescriptorLoadOp, triton::DescriptorStoreOp>(
              [&](auto op) {
                for (auto d :
                     triton::intel::findDescriptorDefinitions(op.getDesc()))
                  candidateMakeTensorDescOps.insert(d);
              })
          .Case<triton::DescriptorScatterOp, triton::DescriptorReduceOp>(
              [&](auto op) {
                for (auto d :
                     triton::intel::findDescriptorDefinitions(op.getDesc()))
                  unhandledMakeTensorDescOps.insert(d);
              })
          .Case<triton::DescriptorGatherOp>([&](auto op) {
            for (auto d :
                 triton::intel::findDescriptorDefinitions(op.getDesc())) {
              if (rewriteGather) {
                unhandledMakeTensorDescOps.insert(d);
              } else {
                candidateMakeTensorDescOps.insert(d);
              }
            }
          })
          .Default([](auto) {});
      return WalkResult::advance();
    });
    for (auto op : unhandledMakeTensorDescOps)
      candidateMakeTensorDescOps.remove(op);
#endif

    // Split after the greedy pre-rewrites: they replace gathers/scatters with
    // new direct descriptor loads/stores, which the split must see.
    llvm::SmallSetVector<triton::MakeTensorDescOp, 4>
        candidateMakeTensorDescOps = collectCandidateMakeTensorDescOps(
            op, numWarps, nativeGatherClasses);
    if (splitDirectDescriptorUses(op, candidateMakeTensorDescOps))
      candidateMakeTensorDescOps =
          collectCandidateMakeTensorDescOps(op, numWarps, nativeGatherClasses);

    mlir::ConversionTarget target(getContext());
    target.addDynamicallyLegalDialect<mlir::arith::ArithDialect,
                                      mlir::scf::SCFDialect,
                                      mlir::triton::TritonDialect>(
        [&](mlir::Operation *op) {
          if (!hasATensorDescriptorType(op->getOperandTypes()) &&
              !hasATensorDescriptorType(op->getResultTypes()))
            return true;

          // Check if all tensor descriptor values in the op trace back to
          // candidate MakeTensorDescOps.
          auto allDescValuesAreCandidate = [&](Operation *op) {
            auto tracesToCandidates = [&](Value v) {
              // allSatisfy is false for an empty trace, which is what we want:
              // an untraceable descriptor is not a candidate.
              return triton::intel::findDescriptorDefinitions(v).allSatisfy(
                  [&](triton::MakeTensorDescOp d) {
                    return candidateMakeTensorDescOps.contains(d);
                  });
            };
            for (Value operand : op->getOperands())
              if (isa<triton::TensorDescType>(operand.getType()) &&
                  !tracesToCandidates(operand))
                return false;
            // Results matter too: an op that only *produces* a non-candidate
            // descriptor (an scf.if yielding one, a tt.call returning one)
            // would otherwise stay legal while
            // populateSCFStructuralTypeConversions /
            // populateFunctionTypeConversions rewrite its yield/callee 1->N,
            // leaving a signature that no longer matches its own body. Upstream
            // marks an op illegal on operands OR results; this restores that
            // invariant while keeping the candidate carve-out. See #8166.
            for (Value result : op->getResults())
              if (isa<triton::TensorDescType>(result.getType()) &&
                  !tracesToCandidates(result))
                return false;
            return true;
          };

          return TypeSwitch<Operation *, bool>(op)
              .Case<triton::MakeTensorDescOp>([&](auto op) {
                return candidateMakeTensorDescOps.contains(op);
              })
              .Case<triton::DescriptorGatherOp>(
                  [&](auto op) { return !rewriteGather; })
              .Default([&](auto *op) { return allDescValuesAreCandidate(op); });
        });
    // Unconditional: a signature descriptor expands whether or not its maker
    // is a candidate, which is why `tt.call` / `tt.return` operands evict.
    target.addDynamicallyLegalOp<triton::FuncOp>([](triton::FuncOp funcOp) {
      return !hasATensorDescriptorType(funcOp.getFunctionType().getInputs()) &&
             !hasATensorDescriptorType(funcOp.getFunctionType().getResults());
    });

    mlir::TypeConverter converter;

    converter.addConversion([](mlir::Type t) {
      // Most types don't require any conversion
      return t;
    });
    converter.addConversion([](mlir::triton::TensorDescType t,
                               llvm::SmallVectorImpl<mlir::Type> &out) {
      // We convert a tensor descriptor into an pointer, and a shape and stride
      // for each dimension, and padding option. i.e., we create 1+2*rank+1
      // values. Note that tensor descriptors may be signed/unsigned integers
      // whereas pointers should always be signless.
      auto tensorType = t.getSignlessBlockType();
      out.push_back(triton::getPointerType(tensorType.getElementType()));
      out.insert(out.end(), 2 * tensorType.getRank(),
                 mlir::IntegerType::get(t.getContext(), 64));
      out.push_back(mlir::IntegerType::get(t.getContext(), 1));
      out.push_back(mlir::IntegerType::get(t.getContext(), 1));
      return mlir::success();
    });

    FuncArgRenamer renamer(".");
    renamer.addRenamer([](mlir::triton::TensorDescType type,
                          llvm::SmallVectorImpl<std::string> &out_suffix) {
      auto tensorType = type.getSignlessBlockType();
      int dims = tensorType.getRank();
      out_suffix.push_back("");
      for (int i = 0; i < dims; i++) {
        out_suffix.push_back("shape." + std::to_string(i));
      }
      for (int i = 0; i < dims; i++) {
        out_suffix.push_back("stride." + std::to_string(i));
      }
      out_suffix.push_back("padding");
      out_suffix.push_back("roundF32ToTF32");
      return success();
    });

    mlir::RewritePatternSet patterns(op->getContext());

    // Populate conversion patterns to handle loops, function calls, and arith
    // ops.
    triton::populateFunctionTypeConversions(converter, renamer, patterns);
    mlir::scf::populateSCFStructuralTypeConversions(converter, patterns);
    triton::populateArithTypeConversions(converter, patterns);

    patterns.add<RewriteMakeTensorDesc, RewriteLoadPattern, RewriteStorePattern,
                 /*RewriteGatherPattern,*/ RewriteScatterPattern,
                 RewriteReducePattern>(converter, &getContext());
    if (rewriteGather) {
      patterns.add<RewriteGatherPattern>(converter, &getContext());
    }

    ConversionConfig config;
    config.buildMaterializations = false;

    if (mlir::failed(mlir::applyPartialConversion(
            op, target, std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::triton::intel
