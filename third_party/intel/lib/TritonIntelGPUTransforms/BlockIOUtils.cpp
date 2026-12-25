#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "intel/include/Analysis/AxisInfoExt.h"
#include "intel/include/Analysis/StrideInfo.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/Utils/GetEnv.h"
#include "intel/include/Utils/Utility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "triton/Analysis/Signedness.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>
#include <optional>

#define DEBUG_TYPE "tritonintelgpu-block-io-utils"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::triton::gpu::intel {

Value getRuntimeStrideValue(triton::intel::ModuleStrideAnalysis &strideAnalysis,
                            Value ptr, unsigned dim) {
  if (triton::intel::StrideInfo *info = strideAnalysis.getStrideInfo(ptr))
    return info->getStrideValue(dim);
  return {};
}

bool isBlockPitchSupported(std::optional<int64_t> constPitchBytes,
                           bool hasRuntimeStride, int64_t fullRowBytes,
                           unsigned pitchAlignment) {
  if (constPitchBytes)
    return *constPitchBytes >= kMinBlockPitchBytes &&
           *constPitchBytes % pitchAlignment == 0 &&
           *constPitchBytes <= kMaxBlockPitchBytes;
  return hasRuntimeStride && fullRowBytes >= kMinBlockPitchBytes;
}

// Check a descriptor's load/store-time index in the stride-one dimension.
// Unlike isDescriptorAligned (base pointer / pitch), an unknown divisibility
// must refuse here: make_tensor_descriptor makes no alignment promise about the
// indices, so there is no contract to fall back on. isDivisible alone was
// once unsound because triton::intel::getFinalValue resolved an scf.for
// iteration argument to its init operand without looking at the yielded update,
// so an index initialized to zero and advanced by an odd step was proved from
// the zero and an odd offsetX reached the 2D block message (issue #7990).
// getFinalValue now stops at such an argument, and the dataflow analysis -
// which trusts tt.divisibility hints - must still agree; being a conjunction it
// can only refuse more. isDivisible is kept rather than replaced because
// it also refuses forms the analysis would admit (an arith.shli, for one), so
// dropping it would widen the gate; it is not kept for soundness.
bool isDescriptorIndexAligned(triton::intel::ModuleAxisInfoAnalysis &axisInfo,
                              Value v, unsigned divisor) {
  // Note for future callers: an unknown divisibility is reported as 1, so
  // calling this with divisor == 1 degrades it to a no-op. That is the correct
  // answer at that divisor - everything is 1-aligned - but it is not a check.
  const AxisInfo *info = axisInfo.getAxisInfo(v);
  int64_t div = info ? info->getDivisibility(0) : 1;
  if (div % divisor != 0) {
    LDBG("Index " << v << " has divisibility " << div << ", need " << divisor);
    return false;
  }
  return isDivisible(triton::intel::getFinalValue(v), divisor);
}

/// Check the descriptor base and non-surface index/stride contributions.
/// Retained dimensions can also contribute layout offsets; leading descriptor
/// dimensions absent from resultTy still contribute through their indices.
/// Column X and row pitch are checked separately.
static bool isDescriptorBaseAlignedToPacking(
    triton::MakeTensorDescOp desc, ValueRange indices,
    RankedTensorType resultTy, unsigned packedVals, unsigned rowDim,
    unsigned colDim, triton::intel::ModuleAxisInfoAnalysis &axisInfo) {
  unsigned descRank = desc.getStrides().size();
  unsigned rank = resultTy.getRank();
  unsigned elemBits = resultTy.getElementTypeBitWidth();
  if (!packedVals || elemBits < 8 || elemBits % 8 || descRank < 2 || rank < 2 ||
      rank > descRank || indices.size() != descRank || rowDim >= descRank ||
      colDim >= descRank || rowDim == colDim)
    return false;

  unsigned packedBytes = elemBits / 8 * packedVals;
  const AxisInfo *baseInfo = axisInfo.getAxisInfo(desc.getBase());
  // Pointer divisibility is in bytes; this checks the original base.
  if (!baseInfo || baseInfo->getDivisibility(0) % packedBytes)
    return false;
  for (unsigned dim = 0; dim < descRank; ++dim) {
    if (dim == rowDim || dim == colDim)
      continue;
    // Batch indices are folded into the base before compensation.
    // isDescriptorIndexAligned checks these integer strides/indices,
    // not the pointer itself: proving either factor a packedVals
    // multiple makes index * stride * elementBytes packed-aligned.
    bool strideAligned =
        isDescriptorIndexAligned(axisInfo, desc.getStrides()[dim], packedVals);
    // Retained dimensions may also move the base by a layout offset.
    bool retained = dim >= descRank - rank;
    if (!strideAligned &&
        ((retained && resultTy.getDimSize(dim - (descRank - rank)) > 1) ||
         !isDescriptorIndexAligned(axisInfo, indices[dim], packedVals)))
      return false;
  }
  return true;
}

PackedDescriptorStoreAlignmentAnalysis::PackedDescriptorStoreAlignmentAnalysis(
    ModuleOp module, triton::intel::ModuleAxisInfoAnalysis &axisInfo) {
  module.walk([&](triton::DescriptorStoreOp op) {
    auto tensorType = cast<RankedTensorType>(op.getSrc().getType());
    unsigned elemBits = tensorType.getElementTypeBitWidth();
    unsigned descRank = op.getIndices().size();
    if (tensorType.getRank() != 2 || descRank < 2 || elemBits < 8 ||
        elemBits > 64 || 64 % elemBits)
      return;
    auto defs = triton::intel::findDescriptorDefinitions(op.getDesc());
    if (defs.allSatisfy([&](triton::MakeTensorDescOp desc) {
          return isDescriptorBaseAlignedToPacking(
              desc, op.getIndices(), tensorType, 64 / elemBits, descRank - 2,
              descRank - 1, axisInfo);
        }))
      alignedStores.insert(op);
  });
}

bool PackedDescriptorStoreAlignmentAnalysis::isAligned(
    triton::DescriptorStoreOp op) const {
  return alignedStores.contains(op);
}

Value materializePitchBytes(OpBuilder &builder, Location loc, Value stride,
                            unsigned elemSizeInBytes) {
  Type i32Ty = builder.getI32Type();
  Value strideI32 = stride;
  if (stride.getType().isIndex()) {
    strideI32 = arith::IndexCastOp::create(builder, loc, i32Ty, stride);
  } else if (auto intTy = dyn_cast<IntegerType>(stride.getType())) {
    if (intTy.getWidth() < 32)
      strideI32 = arith::ExtSIOp::create(builder, loc, i32Ty, stride);
    else if (intTy.getWidth() > 32)
      strideI32 = arith::TruncIOp::create(builder, loc, i32Ty, stride);
  } else {
    return {};
  }
  Value elemSizeV = arith::ConstantOp::create(
      builder, loc, builder.getI32IntegerAttr(elemSizeInBytes));
  return arith::MulIOp::create(builder, loc, strideI32, elemSizeV);
}

Value materializeRuntimePitchCheck(OpBuilder &builder, Location loc,
                                   Value stride, unsigned elemSizeInBytes,
                                   int64_t fullRowBytes,
                                   unsigned pitchAlignment) {
  assert(llvm::isPowerOf2_32(pitchAlignment) &&
         "pitch alignment must be a power of 2");
  Type i64Ty = builder.getI64Type();
  Value strideI64 = stride;
  if (stride.getType().isIndex()) {
    strideI64 = arith::IndexCastOp::create(builder, loc, i64Ty, stride);
  } else if (auto intTy = dyn_cast<IntegerType>(stride.getType())) {
    if (intTy.getWidth() < 64)
      strideI64 = arith::ExtSIOp::create(builder, loc, i64Ty, stride);
    else if (intTy.getWidth() > 64)
      return {};
  } else {
    return {};
  }
  auto cst = [&](int64_t v) {
    return arith::ConstantOp::create(builder, loc,
                                     builder.getI64IntegerAttr(v));
  };
  Value pitch =
      arith::MulIOp::create(builder, loc, strideI64, cst(elemSizeInBytes));
  // The lowering puts each message's surface origin at the tile's first
  // column, so the widest `base_width` is the whole tile row, and the pitch
  // must cover it. Aligning the base down to 64 bytes then adds up to
  // `kMaxBlockBaseAlignBytes` to the width, not to the pitch. No slack is
  // asked for that: the pitch only steps from one row to the next, so the
  // rows are read at the same addresses (a contiguous matrix one tile wide
  // has no slack to give, and its hinted loads are block-loaded on main).
  Value geMin =
      arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sge, pitch,
                            cst(std::max(kMinBlockPitchBytes, fullRowBytes)));
  Value leMax = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sle,
                                      pitch, cst(kMaxBlockPitchBytes));
  Value aligned = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::eq,
      arith::AndIOp::create(builder, loc, pitch, cst(pitchAlignment - 1)),
      cst(0));
  return arith::AndIOp::create(
      builder, loc, arith::AndIOp::create(builder, loc, geMin, leMax), aligned);
}

template <typename T> static T product(const std::vector<T> &vec) {
  return std::accumulate(vec.begin(), vec.end(), static_cast<T>(1),
                         std::multiplies<T>());
}

std::optional<unsigned> getLaneFastChangeDim(const LinearLayout &ll,
                                             MLIRContext *ctx) {
  auto kLane = StringAttr::get(ctx, "lane");
  if (!ll.hasInDim(kLane))
    return std::nullopt;
  // First lane basis vector (fastest-varying lane bit). Mirrors the gate in
  // getBlockIOTileSize: the lane base must move along exactly one tensor
  // dimension, else the layout is not a clean 2D block-I/O tile.
  ArrayRef<int32_t> laneBase0 = ll.getBasis(kLane, /*pos=*/0);
  if (llvm::count_if(laneBase0, [](int32_t x) { return x > 0; }) != 1)
    return std::nullopt;
  auto it = llvm::find_if(laneBase0, [](int32_t x) { return x > 0; });
  return static_cast<unsigned>(std::distance(laneBase0.begin(), it));
}

// Return the tileHeight, tileWidth, numElemPerPackedVal, vBlocks, row Dim and
// column Dim.
template <unsigned MAX_TILE_HEIGHT, unsigned MAX_BITS_WIDTH_TRANSPOSE>
BlockIOTileSizeInfo
getBlockIOTileSize(const LinearLayout &ll, unsigned memContiguousDim,
                   unsigned elemSizeInBits, AxisInfo *maskAxisInfo,
                   bool oneMatrixPerLoadForBT, bool innerRowDimOnly,
                   unsigned maxRowGrowthHeight = 0) {
  if (elemSizeInBits > 64)
    return BlockIOTileSizeInfo::unknown();

  const size_t rank = ll.getOutDims().size();
  std::vector<unsigned> tileShape(rank, 1);

  const LinearLayout::BasesT &bases = ll.getBases();
  auto getBase = [&](const std::string &inDim) {
    for (const auto &base : bases) {
      StringAttr attr = base.first;
      if (attr.getValue().compare(inDim) == 0)
        return base.second;
    }
    llvm_unreachable(("Could not find the input dim:" + inDim +
                      ", on the ll:" + ll.toString())
                         .c_str());
  };

  auto validateBase = [](const std::vector<int> &vec) {
    // Check there is only one element that is greater than 0
    return llvm::count_if(vec, [](int x) { return x > 0; }) == 1;
  };

  auto getFirstNonZeroDim = [](const std::vector<int> &vec) {
    auto it = llvm::find_if(vec, [](int x) { return x > 0; });
    return (it != vec.end()) ? std::distance(vec.begin(), it) : -1;
  };

  using BaseType = LinearLayout::BasesT::value_type::second_type;
  const BaseType &basesOfLane = getBase("lane");

  if (!validateBase(basesOfLane[0]))
    return BlockIOTileSizeInfo::unknown();

  // The IGC scalar backend always vectorize the non-uniform value in row
  // major. So the first non-zero dimension of the lane base is used as column
  // dim for block io.
  int fastChangeDim = getFirstNonZeroDim(basesOfLane[0]);

  // The mask constancy has to be power of 2 for block IO.
  if (maskAxisInfo &&
      !llvm::isPowerOf2_64(maskAxisInfo->getConstancy(fastChangeDim)))
    return BlockIOTileSizeInfo::unknown();

  unsigned maskConstancyFastChangeDimLimit =
      maskAxisInfo ? maskAxisInfo->getConstancy(fastChangeDim)
                   : std::numeric_limits<unsigned>::max();
  bool transpose = fastChangeDim != memContiguousDim;

  // Register bases drive both the tile geometry and the ordered list of packed
  // register indices (regPackBases) that downstream lowering turns into the
  // register mapping. Rather than assuming the bases are listed in canonical
  // (increasing-stride) order, the growth phases below consume them by geometry
  // (dim + stride) via the index built next. This makes the tile
  // order-independent for swizzled / permuted-but-equivalent linear layouts
  // (issue #7806). Genuine multi-dim (XOR) register bases are not trivially
  // packable; as before, they are left for the leftover pass.
  const BaseType &basesOfRegister = getBase("register");
  int numElemPerPackedVal = 1;
  constexpr unsigned MAX_BITS_NORMAL = 64;
  // Hardware supports the d64 for transposing. But for packing
  // transpose, we'd prefer smaller d32 type cause hardware could
  // transpose more to reduce the number of mov operation in register.
  constexpr unsigned MAX_BITS_TRANSPOSE = 32;
  constexpr unsigned MAX_BITS_VNNI = 32;
  constexpr unsigned MAX_BITS_WIDTH_NORMAL = 64 * 8; // 64 bytes.
  constexpr unsigned TRANSPOSE_LOAD_D64_HEIGHT = 8;
  unsigned maxTileHeight = (transpose && elemSizeInBits == 64)
                               ? TRANSPOSE_LOAD_D64_HEIGHT
                               : MAX_TILE_HEIGHT;
  unsigned MAX_BITS = transpose ? MAX_BITS_TRANSPOSE : MAX_BITS_NORMAL;
  unsigned MAX_BITS_WIDTH =
      transpose ? MAX_BITS_WIDTH_TRANSPOSE : MAX_BITS_WIDTH_NORMAL;

  SetVector<unsigned> regPackBases;

  // Index of trivial (single-non-zero-dim) register bases: dim -> stride ->
  // regBaseIter. Non-trivial bases are intentionally excluded (they cannot be
  // packed into a dense tile and fall through to the leftover pass).
  //
  // Two bases share a (dim, stride) only when the layout holds the same
  // element in more than one register. Keeping the first one is safe: both are
  // the same vector, so the tile is the same whichever is consumed, and the
  // other falls through to the leftover pass, where it becomes an extra message
  // that loads the same elements again -- redundant, but correct. The previous
  // list-order walk behaved the same way.
  DenseMap<unsigned, DenseMap<unsigned, unsigned>> regBaseByDimStride;
  for (unsigned regBaseIter = 0; regBaseIter < basesOfRegister.size();
       ++regBaseIter) {
    const std::vector<int> &base = basesOfRegister[regBaseIter];
    if (!validateBase(base))
      continue;
    unsigned baseDim = getFirstNonZeroDim(base);
    regBaseByDimStride[baseDim].try_emplace(base[baseDim], regBaseIter);
  }

  // Look up an unconsumed trivial register base by geometry: the base along
  // `dim` whose stride is exactly `stride`. Returns its regBaseIter, or
  // nullopt if there is none or it was already consumed. Consuming bases by
  // geometry (rather than by list position) is what makes the tile
  // order-independent.
  auto findRegBase = [&](unsigned dim,
                         unsigned stride) -> std::optional<unsigned> {
    auto dimIt = regBaseByDimStride.find(dim);
    if (dimIt == regBaseByDimStride.end())
      return std::nullopt;
    auto strideIt = dimIt->second.find(stride);
    if (strideIt == dimIt->second.end())
      return std::nullopt;
    if (regPackBases.contains(1 << strideIt->second))
      return std::nullopt;
    return strideIt->second;
  };

  auto packRegister = [&](unsigned dim, unsigned maxPackNum) {
    while (numElemPerPackedVal < static_cast<int>(maxPackNum)) {
      std::optional<unsigned> regBaseIter = findRegBase(dim, tileShape[dim]);
      if (!regBaseIter)
        break; // No (further) register can be trivially packed along `dim`.
      // The value can be loaded as a packed value.
      tileShape[dim] <<= 1;
      numElemPerPackedVal <<= 1;
      regPackBases.insert(1 << *regBaseIter);
    }
  };

  packRegister(memContiguousDim,
               mlir::ceil<unsigned>(MAX_BITS, elemSizeInBits));

  // For the transpose case, elements up to d32 must be packed to d32.
  if (transpose && elemSizeInBits <= MAX_BITS &&
      (numElemPerPackedVal * elemSizeInBits) != MAX_BITS)
    return BlockIOTileSizeInfo::unknown();

  // We already get the basic tile shape in packing values.
  // To increase the tile shape along each lane dimension.
  bool vnni = false;
  bool lanesSpanRows = false;
  for (const std::vector<int> &base : basesOfLane) {
    if (!validateBase(base))
      break; // break if the lane bases are not trivial.
    int dim = getFirstNonZeroDim(base);
    // Only non-interleaved lane tile growth is supported: grow the entire
    // fast-changing dimension first, then grow the row dimension without
    // returning to the first dimension. For example, column-row-column lane
    // bits can describe a dense tile, but do not match block IO's delivery
    // order. The per-dimension stride and density checks below do not reject
    // that interleaving, so check the dimension order explicitly here.
    if (dim == fastChangeDim && lanesSpanRows)
      return BlockIOTileSizeInfo::unknown();
    lanesSpanRows |= dim != fastChangeDim;
    if (tileShape[dim] != base[dim]) {
      if (numElemPerPackedVal == 1) {
        // There is no register packing yet.
        if (dim != fastChangeDim) {
          // Try to pack along the non-fast change dim with VNNI capability.
          packRegister(dim,
                       mlir::ceil<unsigned>(MAX_BITS_VNNI, elemSizeInBits));
          if (numElemPerPackedVal != 1) {
            // Check if packRegister partially packed the register along the
            // non-fast change dim.
            if ((numElemPerPackedVal * elemSizeInBits) == MAX_BITS_VNNI) {
              vnni = true;
            } else {
              // break if the numElemPerPackedVal not matched to the VNNI
              // packing bits number.
              return BlockIOTileSizeInfo::unknown();
            }
          }
        }
      }
      // Temporarily changed tileShape by packRegister is safe because the
      // lane-density check below will reject it.
      if (tileShape[dim] != base[dim]) {
        // break if we can not increase the tile shape along this dim after
        // VNNI packing.
        break;
      }
    }
    tileShape[dim] <<= 1;
  }

  const unsigned numLanes = 1 << basesOfLane.size();
  // Density check: every lane must own exactly one packed value.  This
  // enforces the hardware's fixed delivery rule (lane = packedFlatIndex %
  // threadsPerWarp, register = packedFlatIndex / threadsPerWarp).  A register
  // basis that sits below full lane coverage — e.g. at packed-flat stride 1
  // when threadsPerWarp = 32 — means one lane's values are interleaved with
  // another's and cannot be expressed as a valid 2D block tile.  The
  // packing loop must absorb all per-lane register bases before the lane
  // walk reaches them; if it cannot (due to the MAX_BITS cap), the layout
  // is unsupported and this check rejects it.
  if ((product<unsigned>(tileShape) / numElemPerPackedVal) != numLanes)
    return BlockIOTileSizeInfo::unknown();

  unsigned sliceRank = 0;
  int rowDim = -1;
  for (size_t i = 0; i < rank; ++i) {
    if (tileShape[i] > 1) {
      sliceRank++;
      // if the slice has more than one non-zero size. Chose the
      // non-fast change dim as the row dim.
      if (i != fastChangeDim)
        rowDim = i;
    }
  }

  // The block IO only supports 2D shape.
  if (sliceRank > 2)
    return BlockIOTileSizeInfo::unknown();

  // When transposed, width and height constraints swap between fastChangeDim
  // and rowDim: fastChangeDim is constrained by block io tile width in the
  // non-transposed case and by block io tile height in the transposed case,
  // while rowDim uses the opposite limits.

  // The tile shape sizes should not exceed the hardware limit.
  unsigned fastChangeDimLimit =
      !transpose ? MAX_BITS_WIDTH / elemSizeInBits : maxTileHeight;
  unsigned rowDimLimit =
      !transpose ? maxTileHeight : MAX_BITS_WIDTH / elemSizeInBits;

  // The tile shape sizes should not exceed the mask constancy limit.
  fastChangeDimLimit =
      std::min(fastChangeDimLimit, maskConstancyFastChangeDimLimit);

  unsigned maskConstancyRowDimLimit = std::numeric_limits<unsigned>::max();
  if (rowDim >= 0) {
    // The mask constancy has to be power of 2 for block IO.
    if (maskAxisInfo &&
        !llvm::isPowerOf2_64(maskAxisInfo->getConstancy(rowDim)))
      return BlockIOTileSizeInfo::unknown();
    if (maskAxisInfo)
      maskConstancyRowDimLimit = maskAxisInfo->getConstancy(rowDim);
  }

  rowDimLimit = std::min(rowDimLimit, maskConstancyRowDimLimit);

  if (tileShape[fastChangeDim] > fastChangeDimLimit)
    return BlockIOTileSizeInfo::unknown();

  if (rowDim >= 0 && tileShape[rowDim] > rowDimLimit)
    return BlockIOTileSizeInfo::unknown();

  if (!oneMatrixPerLoadForBT && transpose &&
      tileShape[memContiguousDim] == numElemPerPackedVal) {
    // Increase the tile shape along the col dimension for transpose case.
    while (std::optional<unsigned> regBaseIter =
               findRegBase(fastChangeDim, tileShape[fastChangeDim])) {
      if ((tileShape[fastChangeDim] << 1) > maxTileHeight)
        break; // The col dim is the height.
      if ((tileShape[fastChangeDim] << 1) > maskConstancyFastChangeDimLimit)
        break; // Should not exceed the mask constancy limit.
      tileShape[fastChangeDim] <<= 1;
      regPackBases.insert(1 << *regBaseIter);
    }
  }

  // Note: we only walk thru register packing order by increasing the
  // tileHeight and vBlocks for simplicity. This may cause low efficiency in
  // block store for some cases because the block store doesn't support
  // vBlocks > 1 (foldColumnBlockIntoRow handles the 16-bit SG16 case).
  // Illustration of the tile shape and register packing:
  // clang-format off
  //                 vBlocks=2
  //                     ^
  //          ┌───────────────────┐
  //     tileWidth=16        tileWidth=16
  //           ^                   ^
  // ┌───────────────────┬───────────────────┐
  // lane 0 1 2 .....  15 lane 0 1 2 .....  15
  // ┌────┬────┬────┬────┬────┬────┬────┬────┐
  // │R0  │    │    │    │R1  │    │    │    │
  // │    │    │    │    │    │    │    │    │
  // ├────┼────┼────┼────┼────┼────┼────┼────┤
  // │R2  │    │    │    │R3  │    │    │    │
  // │    │    │    │    │    │    │    │    │
  // └────┴────┴────┴────┴────┴────┴────┴────┘
  // We will pack the R0 and R2 as the first matrix. R1 and R3 as the second matrix with vBlocks=2 for 2 matrixes.
  // Block store only supports vBlocks=1, so for 16-bit SG16 tiles foldColumnBlockIntoRow produces the tile shape below
  // (lanes shown as in the layout; a folded store sends this register image to the GenISA block write unchanged).
  //               tileWidth=32
  //                     ^
  // ┌───────────────────┬───────────────────┐
  // lane 0 1 2 .....  15 lane 0 1 2 .....  15
  // ┌────┬────┬────┬────┬────┬────┬────┬────┐
  // │R0  │    │    │    │R1  │    │    │    │
  // │    │    │    │    │    │    │    │    │
  // ├────┼────┼────┼────┼────┼────┼────┼────┤
  // │R2  │    │    │    │R3  │    │    │    │
  // │    │    │    │    │    │    │    │    │
  // └────┴────┴────┴────┴────┴────┴────┴────┘
  // clang-format on

  // Increase the tile shape along the row dimension. (Increase the
  // tileHeight.) If rowDim is not yet known, discover it order-independently.
  if (rowDim < 0) {
    if (transpose) {
      // A transposed tile walks its rows along the memory contiguous dim, and
      // the check after the growth loop rejects any other row dim, so there is
      // nothing to discover. Picking an inner dim here instead would only
      // throw away a tile the transpose path can express.
      rowDim = memContiguousDim;
    } else {
      // The row dim is the non-fastChange dim along which the row-growth loop
      // below gets furthest, i.e. the one that gives the tallest tile and so
      // the fewest messages. A dim whose mask constancy is not a power of 2
      // would reject the tile, so it is not a candidate. Ties go to the inner
      // (higher index) dim. If no dim grows past one row, rowDim is left to
      // the fallback below, which picks the inner one as well.
      int firstCandidateDim =
          innerRowDimOnly ? std::max(0, static_cast<int>(rank) - 2) : 0;
      unsigned bestHeight = 1;
      for (int dim = static_cast<int>(rank) - 1; dim >= firstCandidateDim;
           --dim) {
        if (dim == fastChangeDim)
          continue;
        unsigned heightLimit = maxTileHeight;
        if (maskAxisInfo) {
          int64_t constancy = maskAxisInfo->getConstancy(dim);
          if (!llvm::isPowerOf2_64(constancy))
            continue;
          heightLimit = std::min<int64_t>(heightLimit, constancy);
        }
        unsigned height = 1;
        while ((height << 1) <= heightLimit && findRegBase(dim, height))
          height <<= 1;
        if (height > bestHeight) {
          bestHeight = height;
          rowDim = dim;
        }
      }
    }
    if (rowDim >= 0) {
      // The mask constancy has to be power of 2 for block IO.
      if (maskAxisInfo &&
          !llvm::isPowerOf2_64(maskAxisInfo->getConstancy(rowDim)))
        return BlockIOTileSizeInfo::unknown();
      if (maskAxisInfo)
        maskConstancyRowDimLimit = maskAxisInfo->getConstancy(rowDim);
    }
  }
  if (rowDim >= 0) {
    // `maxRowGrowthHeight` only stops a non-transposed tile from growing its
    // rows from registers, so it never rejects a tile.
    unsigned rowGrowthLimit = maxRowGrowthHeight
                                  ? std::min(maxTileHeight, maxRowGrowthHeight)
                                  : maxTileHeight;
    while (std::optional<unsigned> regBaseIter =
               findRegBase(rowDim, tileShape[rowDim])) {
      if (!transpose) {
        if ((tileShape[rowDim] << 1) > rowGrowthLimit)
          break; // If the tile height is limited, we stop here.
      } else {
        if (((tileShape[rowDim] << 1) * elemSizeInBits) > MAX_BITS_WIDTH)
          break; // The row is the width.
      }
      // The size should not exceed the mask constancy limit.
      if ((tileShape[rowDim] << 1) > maskConstancyRowDimLimit)
        break;
      tileShape[rowDim] <<= 1;
      regPackBases.insert(1 << *regBaseIter);
    }
  }

  if (transpose) {
    // For transpose, the row dim has to be the memory contiguous dim.
    // If rowDim is determined (>= 0) and it is not memory contiguous dim,
    // reject.
    if (rowDim >= 0 && rowDim != memContiguousDim)
      return BlockIOTileSizeInfo::unknown();
  }

  if (rowDim < 0) {
    int lastDim = static_cast<int>(rank - 1);
    rowDim = (fastChangeDim != lastDim) ? lastDim : lastDim - 1;
  }

  if (transpose && elemSizeInBits == 64) {
    // D64 transpose only supports 8 rows.
    if (tileShape[fastChangeDim] != TRANSPOSE_LOAD_D64_HEIGHT)
      return BlockIOTileSizeInfo::unknown();
  }

  unsigned vBlocks = 1;
  // Increase the tile shape along the tile width dimension. (Increase the
  // vBlocks.)
  // For the transpose case, increase the vBlocks along row dim to increase the
  // size of the tile width for prefetch.
  unsigned vBlocksDim = transpose ? rowDim : fastChangeDim;
  while (std::optional<unsigned> regBaseIter =
             findRegBase(vBlocksDim, tileShape[vBlocksDim] * vBlocks)) {
    if ((tileShape[vBlocksDim] * (vBlocks << 1)) >
        maskConstancyFastChangeDimLimit)
      break; // Should not exceed the mask constancy limit.
    vBlocks <<= 1;
    regPackBases.insert(1 << *regBaseIter);
  }
  for (unsigned regBaseIter = 0; regBaseIter < basesOfRegister.size();
       ++regBaseIter) {
    if (regPackBases.contains(1 << regBaseIter))
      continue; // Skip the register already packed.
    // insert the remaining register base.
    regPackBases.insert(1 << regBaseIter);
  }

  // VNNI packing doesn't impact the tileWidth and tileHeight which
  // is transparent to HW.
  unsigned packedValueNumber = vnni ? 1 : numElemPerPackedVal;

  int tileHeight = tileShape[transpose ? fastChangeDim : rowDim];
  int tileWidth =
      tileShape[transpose ? rowDim : fastChangeDim] / packedValueNumber;

  return BlockIOTileSizeInfo(tileHeight, tileWidth, packedValueNumber, vBlocks,
                             rowDim, fastChangeDim, transpose, vnni,
                             std::move(regPackBases));
}

BlockIOTileSizeInfo
getBlockIOLoadTileSize(const LinearLayout &ll, unsigned memContiguousDim,
                       unsigned elemSizeInBits, AxisInfo *maskAxisInfo,
                       bool oneMatrixPerLoadForBT, bool innerRowDimOnly,
                       unsigned maxRowGrowthHeight) {
  constexpr unsigned MAX_TILE_HEIGHT_LOAD = 32;
  constexpr unsigned MAX_BITS_WIDTH_TRANSPOSE = 8 * 4 * 8; // 8xd32. (and 4xd64)
  auto sizeInfo =
      getBlockIOTileSize<MAX_TILE_HEIGHT_LOAD, MAX_BITS_WIDTH_TRANSPOSE>(
          ll, memContiguousDim, elemSizeInBits, maskAxisInfo,
          oneMatrixPerLoadForBT, innerRowDimOnly, maxRowGrowthHeight);

  // Cap vBlocks for loads based on HW constraints.
  unsigned vBlocks = sizeInfo.vBlocks;
  if (sizeInfo.transpose) {
    vBlocks = 1;
  } else {
    unsigned packedElemSizeInBits =
        elemSizeInBits * sizeInfo.numElemPerPackedVal;
    vBlocks = std::min(vBlocks, TritonGEN::getMax2DBlockLoadVBlocks(
                                    packedElemSizeInBits, sizeInfo.tileWidth));
    constexpr unsigned GRF_SIZE = 64;
    if (sizeInfo.tileHeight * sizeInfo.tileWidth * packedElemSizeInBits / 8 <
        GRF_SIZE)
      vBlocks = 1;
  }
  sizeInfo.vBlocks = vBlocks;
  return sizeInfo;
}

unsigned getBlockIOLoadMaxRowGrowthHeight(Operation *op,
                                          RankedTensorType type) {
  auto mod = op->getParentOfType<ModuleOp>();
  if (!mod ||
      !mod->hasAttr(TritonIntelGPUDialect::getDotBLoadOneKStepAttrName()))
    return 0;
  if (!hasDotDpasEncoding(type) ||
      getOpIdx(type) != DpasEncodingAttr::OpIdx::OperandB)
    return 0;
  // Rows of B are its K dim, so one DPAS K step is the instruction's K depth.
  return getDpasLayout(type).getDPASInstShapeB()[0];
}

BlockIOTileSizeInfo getBlockIOStoreTileSize(const LinearLayout &ll,
                                            unsigned memContiguousDim,
                                            unsigned elemSizeInBits,
                                            AxisInfo *maskAxisInfo) {
  constexpr unsigned MAX_TILE_HEIGHT_STORE = 8;
  constexpr unsigned MAX_BITS_WIDTH_TRANSPOSE =
      8 * 4 * 8; // the transpose store is not supported. This is a dummy input
  return getBlockIOTileSize<MAX_TILE_HEIGHT_STORE, MAX_BITS_WIDTH_TRANSPOSE>(
      ll, memContiguousDim, elemSizeInBits, maskAxisInfo,
      /*oneMatrixPerLoadForBT=*/false, /*innerRowDimOnly=*/false);
}

BlockIOTileSizeInfo getBlockIOPrefetchTileSize(const LinearLayout &ll,
                                               unsigned memContiguousDim,
                                               unsigned elemSizeInBits,
                                               AxisInfo *maskAxisInfo,
                                               bool allow256Bytes) {
  constexpr unsigned MAX_TILE_HEIGHT_LOAD = 32;
  constexpr unsigned MAX_BITS_WIDTH_TRANSPOSE =
      64 * 8; // for prefetching, still 64 bytes for transpose case.
  auto sizeInfo =
      getBlockIOTileSize<MAX_TILE_HEIGHT_LOAD, MAX_BITS_WIDTH_TRANSPOSE>(
          ll, memContiguousDim, elemSizeInBits, maskAxisInfo,
          /*oneMatrixPerLoadForBT=*/false, /*innerRowDimOnly=*/false);

  // Cap vBlocks for prefetches based on HW constraints.
  unsigned vBlocks = sizeInfo.vBlocks;
  constexpr int MAX_WIDTH_BYTES = 64;
  constexpr int MAX_WIDTH_256_BYTES = 256;
  unsigned packedElemSizeInBits = elemSizeInBits * sizeInfo.numElemPerPackedVal;
  unsigned totalBytesPerRowPerMatrix =
      mlir::ceil<unsigned>(sizeInfo.tileWidth * packedElemSizeInBits, 8);
  if (allow256Bytes &&
      totalBytesPerRowPerMatrix * vBlocks >= MAX_WIDTH_256_BYTES) {
    // Change it to 256 bytes.
    vBlocks =
        mlir::ceil<unsigned>(MAX_WIDTH_256_BYTES, totalBytesPerRowPerMatrix);
  } else {
    // Change it to <=64 bytes.
    vBlocks =
        std::min(vBlocks, static_cast<unsigned>(MAX_WIDTH_BYTES /
                                                totalBytesPerRowPerMatrix));
  }
  // Adjust for tileHeight, tileWidth for prefetching.
  sizeInfo.tileWidth *= vBlocks;
  sizeInfo.vBlocks = 1;

  // Workaround for OCL interface supports 8b_?r32x2c for 64 bytes per row of 8
  // bits element.
  switch (packedElemSizeInBits) {
  case 8:
    if (sizeInfo.tileWidth == 64) {
      sizeInfo.vBlocks = 2;
      sizeInfo.tileWidth = 32;
    }
    break;
  }

  return sizeInfo;
}

bool check2DBlockAddressPayloadRestriction(unsigned packedElemSizeInBits,
                                           unsigned tileWidth) {
  // Return false if tile width is not supported by HW.
  // Note: Tile width is not changeable.
  switch (packedElemSizeInBits) {
  case 8:
    if (tileWidth < 4 || tileWidth > 64)
      return false;
    break;
  case 16:
    if (tileWidth < 2 || tileWidth > 32)
      return false;
    break;
  case 32:
    if (tileWidth > 16)
      return false;
    break;
  case 64:
    if (tileWidth > 8)
      return false;
    break;
  default:
    // invalid element type for 2D block io.
    return false;
  }
  return true;
}

DpasEncodingAttr::OpIdx getOpIdx(RankedTensorType tensorTy) {
  if (hasDpasEncoding(tensorTy))
    return DpasEncodingAttr::OpIdx::OperandC;
  assert(hasDotDpasEncoding(tensorTy) && "Expecting dot layout");
  auto dotLayout =
      cast<triton::gpu::DotOperandEncodingAttr>(tensorTy.getEncoding());
  return static_cast<DpasEncodingAttr::OpIdx>(dotLayout.getOpIdx());
}

DpasEncodingAttr getDpasLayout(RankedTensorType tensorTy) {
  Attribute encoding = tensorTy.getEncoding();
  return cast<DpasEncodingAttr>(
      hasDpasEncoding(tensorTy)
          ? encoding
          : cast<triton::gpu::DotOperandEncodingAttr>(encoding).getParent());
}

bool transposeWithBitcast(MLIRContext *ctx, const LinearLayout &srcLayout,
                          const LinearLayout &dstLayout) {
  StringAttr kRegister = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  // Conservatively check the bitcast layout changes limitation.
  // 1st: No lane to reg mapping or vise versa.
  // 2nd: lane to lane mapping has to be identical.
  // 3rc: reg to reg mapping has to be identical.
  LinearLayout comp = srcLayout.invertAndCompose(dstLayout);
  if (!comp.sublayout({kLane}, {kLane}).isIdentityOnOutDim(kLane) ||
      !comp.sublayout({kRegister}, {kRegister}).isIdentityOnOutDim(kRegister) ||
      !comp.sublayoutIsZero({kLane}, {kRegister}) ||
      !comp.sublayoutIsZero({kRegister}, {kLane}))
    return false;
  return true;
}

FailureOr<LinearLayout> computeTransposeShuffleMapping(
    RankedTensorType tensorType, const LinearLayout &regMapping,
    int64_t numElemsPerLoad, const BlockIOTileSizeInfo &sizeInfo,
    unsigned threadsPerWarp, bool hasDPASOperandType, MLIRContext *ctx) {
  StringAttr kRegister = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  LinearLayout shuffleMapping =
      LinearLayout::identity1D(numElemsPerLoad, kRegister, kRegister);

  if (hasDPASOperandType) {
    // For shuffle the transposed Dot operands matrix, we can shuffle the
    // loaded matrix in an reverse order.
    auto invertMapping = regMapping.invert();
    bool foundSurjective = false;
    for (unsigned numElemsPerSurjectiveTile = numElemsPerLoad;
         numElemsPerSurjectiveTile > 0; numElemsPerSurjectiveTile >>= 1) {
      auto layout =
          invertMapping.resizeInDim(kRegister, numElemsPerSurjectiveTile)
              .resizeOutDim(kRegister, numElemsPerSurjectiveTile);
      if (layout.isSurjective()) {
        shuffleMapping =
            layout * LinearLayout::identity1D(numElemsPerLoad /
                                                  numElemsPerSurjectiveTile,
                                              kRegister, kRegister);
        foundSurjective = true;
        break;
      }
    }
    if (!foundSurjective)
      return failure();
  }

  Attribute encoding = tensorType.getEncoding();
  std::optional<LinearLayout> llEncoding =
      cast<DistributedEncodingTrait>(encoding).toLinearLayout(
          tensorType.getShape());
  assert(llEncoding.has_value() && "expected valid linear layout");
  if (sizeInfo.transpose) {
    // As for the transpose case, the value from the 2D block IO load is in the
    // packed i32 transposed order. We need to do extra transpose within
    // register if the matrix is not fully transposed by DataPort when load
    // back. (Extra shuffle and transpose happened in unpackBlockLoadResult.)
    // Let's take the example for extra transpose of DPAS layout OpsChan=2 of
    // fp8 type. (which is from case to do fp8 DPAS on BMG) The 2D block IO tile
    // size is of height = 16, width = 4, numElemPerPackedVal = 4, transpose =
    // True. The value in register will be filled by DataPort as the layout
    // clang-format off
    // which is only transposed at i32 granularity:
    //              i32
    // r0 (0),  (1),  (2),  (3)   | .....     x16
    // r1 (64), (65), (66), (67)  | .....     x16
    // r2 (128),(129),(130),(131) | .....     x16
    // r3 (192),(193),(194),(195) | .....     x16
    // The extra transpose to i16 granularity is required to make the value
    // layout as:
    //       i16           i16
    // r0 (0),  (1),  | (4),  (5), | .....   x8  (2),  (3),  | (6),  (7), | .....   x8
    // r1 (64), (65), | (68), (69),| .....   x8  (66), (67), | (70), (71),| .....   x8
    // r2 (128),(129),|(132),(133),| .....   x8  (130),(131),|(134),(135),| .....   x8
    // r3 (192),(193),|(196),(197),| .....   x8  (194),(195),|(198),(199),| .....   x8
    // A transpose is required on each GRF like:
    // r0: (0), (1), (2), (3), (4), (5), (6), (7), ... (32), (33), (34), (35), (36), (37), (38), (39), (40), ...
    // r0: (0), (1), (4), (5), (8), (9), (12), (13), ... (2), (3), (6), (7), (10), (11), (14), (15), ...
    // clang-format on
    // It could be expressed by the ops `bitcast i32 -> 2xi16` when
    // sub-group-size=16. But the semantic is not same when sub-group-size=32.
    // We need an extra interface to express within register
    // transposing/transforming to do this.

    // Right now we only support naive case which the returned value layout is
    // same to the expected layout. More information of PoC of inline VISA:
    // https://github.com/intel/intel-xpu-backend-for-triton/issues/3572#issuecomment-3550809750
    auto dims = llvm::to_vector(llEncoding->getOutDimNames());
    SmallVector<StringAttr> loadDimName = {dims[sizeInfo.rowDim],
                                           dims[sizeInfo.colDim]};
    LinearLayout blockLoadLayoutWithInSubgroup =
        llEncoding->sublayout({kRegister, kLane}, loadDimName);

    auto comp =
        regMapping * LinearLayout::identity1D(threadsPerWarp, kLane, kLane);
    blockLoadLayoutWithInSubgroup = comp.compose(blockLoadLayoutWithInSubgroup);

    LinearLayout expectedLoadUnpackLayout =
        blockLoadLayoutWithInSubgroup
            .resizeOutDim(dims[sizeInfo.rowDim],
                          sizeInfo.tileWidth * sizeInfo.numElemPerPackedVal)
            .resizeOutDim(dims[sizeInfo.colDim], sizeInfo.tileHeight)
            .resizeInDim(kRegister, numElemsPerLoad);

    // Construct the layout of a transposed 2D block load result:
    // - Register bases (first group): pack sub-elements within a lane along row
    // dim because it is transposed.
    // - Lane bases: lanes < tileHeight map to the col dimension (original rows
    // become
    //   columns after transpose); remaining lanes map to the row dimension
    // - Register bases (second group): cover rows/cols when numElemsPerLoad >
    // numElemPerPackedVal
    std::vector<std::vector<int32_t>> regBases;
    int32_t colBase = 1, rowBase = 1;
    for (int32_t i = 1; i < sizeInfo.numElemPerPackedVal; i *= 2) {
      regBases.push_back({rowBase, 0});
      rowBase <<= 1;
    }
    std::vector<std::vector<int32_t>> laneBases;
    for (int32_t i = 1; i < threadsPerWarp; i *= 2) {
      if (i < sizeInfo.tileHeight) {
        laneBases.push_back({0, colBase});
        colBase <<= 1;
      } else {
        laneBases.push_back({rowBase, 0});
        rowBase <<= 1;
      }
    }
    assert(numElemsPerLoad % sizeInfo.numElemPerPackedVal == 0 &&
           "numElemsPerLoad must be a multiple of numElemPerPackedVal");
    for (int32_t i = 1; i < numElemsPerLoad / sizeInfo.numElemPerPackedVal;
         i *= 2) {
      if (i < mlir::ceil(sizeInfo.tileHeight, (int32_t)threadsPerWarp)) {
        regBases.push_back({0, colBase});
        colBase <<= 1;
      } else {
        regBases.push_back({rowBase, 0});
        rowBase <<= 1;
      }
    }
    LinearLayout transPackedLayout = LinearLayout(
        {{kRegister, regBases}, {kLane, laneBases}}, ArrayRef(loadDimName));
    if (sizeInfo.rowDim > sizeInfo.colDim) {
      // to align the output dims order to the input linear layout.
      std::swap(loadDimName[0], loadDimName[1]);
      transPackedLayout = transPackedLayout.transposeOuts(loadDimName);
    }
    if (!transposeWithBitcast(ctx, transPackedLayout,
                              expectedLoadUnpackLayout)) {
      // Improve this. The current 2D block load only transposes the matrix at
      // i32 granularity. We still need to perform an additional in-register
      // transpose from i32 -> (N × ElemSizeInBits) tiles, using the tile width.
      // At the moment, we can only achieve this using a bitcast operation,
      // which implicitly uses the sub-group size as the transpose width. To
      // optimize further, we should implement this with inline VISA
      // instructions.
      // E.g. a case that loads fp8 B matrix with DPAS opsChan=2 layout under
      // sub-group-size=32.
      return failure();
    }
  }

  return shuffleMapping;
}

bool validate2DBlockLoadTile(const LinearLayout &ll, unsigned memContiguousDim,
                             unsigned elemSizeInBits,
                             RankedTensorType tensorType,
                             bool oneMatrixPerLoadForBT, AxisInfo *maskAxisInfo,
                             bool innerRowDimOnly) {
  auto sizeInfo =
      getBlockIOLoadTileSize(ll, memContiguousDim, elemSizeInBits, maskAxisInfo,
                             oneMatrixPerLoadForBT, innerRowDimOnly);
  if (!sizeInfo.isValid())
    return false;

  unsigned packedElemSizeInBits = elemSizeInBits * sizeInfo.numElemPerPackedVal;
  if (!check2DBlockAddressPayloadRestriction(packedElemSizeInBits,
                                             sizeInfo.tileWidth))
    return false;

  constexpr int MAX_WIDTH = 64;
  unsigned totalBytesPerRowPerMatrix =
      sizeInfo.tileWidth * packedElemSizeInBits / 8;
  if (totalBytesPerRowPerMatrix > MAX_WIDTH)
    return false;

  // For transposed loads, verify computeTransposeShuffleMapping will succeed.
  // sizeInfo.vBlocks is already capped by getBlockIOTileSize.
  if (sizeInfo.transpose && sizeInfo.regPackedBases.has_value()) {
    MLIRContext *ctx = ll.getBases().begin()->first.getContext();
    StringAttr kRegister = StringAttr::get(ctx, "register");
    std::vector<std::vector<int>> bases(sizeInfo.regPackedBases->size());
    llvm::transform(*sizeInfo.regPackedBases, bases.begin(),
                    [](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, ll.getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);

    unsigned threadsPerWarp = ll.getInDimSize(StringAttr::get(ctx, "lane"));
    int64_t numElemsPerLoad =
        mlir::ceil(sizeInfo.tileHeight * sizeInfo.tileWidth *
                       sizeInfo.numElemPerPackedVal * sizeInfo.vBlocks,
                   (int)threadsPerWarp);

    bool hasDPASOperandType = false;
    if (hasDpasEncoding(tensorType) || hasDotDpasEncoding(tensorType)) {
      auto dpasLayout = getDpasLayout(tensorType);
      unsigned opsPerChannel = dpasLayout.getOpsPerChannel();
      auto opIdx = getOpIdx(tensorType);

      bool matchesDPASPrecision =
          (opsPerChannel == 4 && elemSizeInBits == 8) ||
          (opsPerChannel == 2 && elemSizeInBits == 16) ||
          (opsPerChannel == 1 && elemSizeInBits == 32);
      if (matchesDPASPrecision && (opIdx == DpasEncodingAttr::OpIdx::OperandA ||
                                   opIdx == DpasEncodingAttr::OpIdx::OperandB))
        hasDPASOperandType = true;
      if (opIdx == DpasEncodingAttr::OpIdx::OperandC)
        hasDPASOperandType = true;
    }

    if (failed(computeTransposeShuffleMapping(
            tensorType, regMapping, numElemsPerLoad, sizeInfo, threadsPerWarp,
            hasDPASOperandType, ctx)))
      return false;
  }

  return true;
}

// Folds the first column v-block of a 16-wide, 16-bit SG16 store tile into a
// 32-wide row by moving its register basis ahead of the row bases, so each
// lane's registers are ordered [r0 blk0, r0 blk1, r1 blk0, ...].
static bool foldColumnBlockIntoRow(const LinearLayout &ll,
                                   BlockIOTileSizeInfo &sizeInfo,
                                   unsigned elemSizeInBits, MLIRContext *ctx) {
  constexpr int kSubGroupSize = 16;
  StringAttr kRegister = StringAttr::get(ctx, "register");
  if (elemSizeInBits != 16 || sizeInfo.vBlocks < 2 ||
      !sizeInfo.regPackedBases ||
      ll.getInDimSize(StringAttr::get(ctx, "lane")) != kSubGroupSize)
    return false;

  // The tile walk orders the bases [packed..., rows..., v-blocks..., rest...];
  // a 16-column first v-block right after the rows means unpacked lanes.
  const SetVector<unsigned> &bases = *sizeInfo.regPackedBases;
  auto basisOf = [&](unsigned regBit) {
    return ll.getBasis(kRegister, llvm::Log2_32(regBit));
  };
  unsigned numRows = 0;
  while (numRows < bases.size() && basisOf(bases[numRows])[sizeInfo.rowDim] > 0)
    ++numRows;
  if (numRows == bases.size() ||
      basisOf(bases[numRows])[sizeInfo.colDim] != kSubGroupSize)
    return false;

  SetVector<unsigned> reordered;
  reordered.insert(bases[numRows]);
  reordered.insert(bases.begin(), bases.end());
  sizeInfo.regPackedBases = std::move(reordered);
  sizeInfo.tileWidth *= 2;
  return true;
}

bool validate2DBlockStoreTile(const LinearLayout &ll, unsigned memContiguousDim,
                              unsigned elemSizeInBits,
                              RankedTensorType tensorType,
                              AxisInfo *maskAxisInfo,
                              BlockIOTileSizeInfo &sizeInfoOut,
                              bool &foldedColumnBlockOut,
                              bool allowColumnBlockFold) {
  // Compute the store tile geometry and reject configurations the 2D block
  // store cannot express. This mirrors the checks the store lowering applies;
  // keeping them here (rather than duplicated inline in each store lowering
  // pattern) makes this the single source of truth for store eligibility.
  BlockIOTileSizeInfo sizeInfo = getBlockIOStoreTileSize(
      ll, memContiguousDim, elemSizeInBits, maskAxisInfo);
  if (!sizeInfo.isValid())
    return false;

  unsigned packedElemSizeInBits = elemSizeInBits * sizeInfo.numElemPerPackedVal;
  if (!check2DBlockAddressPayloadRestriction(packedElemSizeInBits,
                                             sizeInfo.tileWidth))
    return false;

  // 2D block store does not support transpose.
  if (sizeInfo.transpose)
    return false;

  // 2D block store does not support vnni packing.
  if (sizeInfo.vnni)
    return false;

  foldedColumnBlockOut = allowColumnBlockFold &&
                         foldColumnBlockIntoRow(ll, sizeInfo, elemSizeInBits,
                                                tensorType.getContext());

  // The store always issues a single v-block per message.
  sizeInfo.vBlocks = 1;

  sizeInfoOut = sizeInfo;
  return true;
}

std::optional<triton::gpu::BlockedEncodingAttr>
pickBlockIOLoadEncoding(RankedTensorType type, unsigned numWarps,
                        unsigned threadsPerWarp,
                        std::optional<unsigned> reducedDim) {
  // Check isIntOrFloat before taking the bit width, which asserts on !tt.ptr.
  Type elemTy = type.getElementType();
  if (type.getRank() != 2 || !elemTy.isIntOrFloat())
    return std::nullopt;
  unsigned bits = elemTy.getIntOrFloatBitWidth();
  if (bits < 8 || bits > 64 || bits % 8 != 0)
    return std::nullopt;

  // Lanes fill up to one 64-byte row of the contiguous dim, then stack rows.
  ArrayRef<int64_t> shape = type.getShape();
  unsigned cols =
      std::min<int64_t>({threadsPerWarp, 64 / (bits / 8), shape[1]});
  if (threadsPerWarp % cols != 0)
    return std::nullopt;
  unsigned rows = threadsPerWarp / cols;
  if (shape[0] % rows != 0)
    return std::nullopt;

  // Warps split the columns first, which gives taller per-warp tiles, unless
  // the reduction runs along them.
  int64_t groups[] = {shape[0] / rows, shape[1] / cols};
  unsigned wd = (reducedDim == 1u) ? 0 : 1;
  SmallVector<unsigned, 2> warpsPerCTA(2);
  warpsPerCTA[wd] = std::min<int64_t>(numWarps, groups[wd]);
  if (numWarps % warpsPerCTA[wd] != 0)
    return std::nullopt;
  warpsPerCTA[1 - wd] = numWarps / warpsPerCTA[wd];
  // More warps than lane tiles along the other dim would replicate data.
  if (warpsPerCTA[1 - wd] > groups[1 - wd])
    return std::nullopt;

  auto enc = triton::gpu::BlockedEncodingAttr::get(
      type.getContext(), /*sizePerThread=*/{1, 1},
      /*threadsPerWarp=*/{rows, cols}, warpsPerCTA, /*order=*/{1, 0},
      triton::gpu::getCGALayout(type.getEncoding()));
  if (!validate2DBlockLoadTile(enc.toLinearLayout(shape),
                               /*memContiguousDim=*/1, bits,
                               type.cloneWithEncoding(enc))) {
    LDBG("Tile validation failed for picked layout " << enc << " of " << type);
    return std::nullopt;
  }
  return enc;
}

bool isMemoryRowMajor(Operation *op) {
  auto blockIOAttr = op->getAttrOfType<StringAttr>(
      TritonIntelGPUDialect::getBlockIOAttrName());
  assert(blockIOAttr && "expected block_io attribute");
  std::optional<BlockIOMode> mode =
      symbolizeBlockIOMode(blockIOAttr.getValue());
  return !mode || *mode == BlockIOMode::RowMajor;
}

bool isInnerDimsTranspose(ArrayRef<int32_t> order) {
  unsigned rank = order.size();
  if (rank < 2)
    return false;
  for (unsigned i = 0; i + 2 < rank; ++i)
    if (order[i] != static_cast<int32_t>(i))
      return false;
  return order[rank - 2] == static_cast<int32_t>(rank - 1) &&
         order[rank - 1] == static_cast<int32_t>(rank - 2);
}

bool isBlockIOEligible(Operation *loadOp, RankedTensorType tensorTy) {
  if (!loadOp->hasAttr(TritonIntelGPUDialect::getBlockIOAttrName()))
    return false;

  if (tensorTy.getRank() < 2)
    return false;

  bool hasDpas = hasDpasEncoding(tensorTy) || hasDotDpasEncoding(tensorTy);

  std::optional<bool> enableBlockIOForAllLayout =
      triton::tools::isEnvValueBool(mlir::triton::intel_env::getStrEnv(
          "TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS"));
  if (enableBlockIOForAllLayout.has_value() &&
      !enableBlockIOForAllLayout.value() && !hasDpas)
    return false;

  return true;
}

/// isDescriptorLoadTileLowerable, returning the tile size it validated.
static std::optional<BlockIOTileSizeInfo>
getLowerableDescriptorLoadTile(triton::DescriptorLoadOp op,
                               RankedTensorType tensorTy, bool transposed) {
  if (!isBlockIOEligible(op, tensorTy))
    return std::nullopt;

  unsigned rank = tensorTy.getRank();
  unsigned elemSizeInBits = tensorTy.getElementTypeBitWidth();

  // Validate that tile computation will succeed during LLVM lowering.
  bool oneMatrixPerLoadForBT =
      op->hasAttr(TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());

  unsigned contiguousDim = transposed ? rank - 2 : rank - 1;
  auto encoding = dyn_cast_if_present<triton::gpu::DistributedEncodingTrait>(
      tensorTy.getEncoding());
  if (!encoding) {
    LDBG("Not a distributed encoding: " << tensorTy);
    return std::nullopt;
  }
  LinearLayout llEncoding = encoding.toLinearLayout(tensorTy.getShape());
  if (!validate2DBlockLoadTile(llEncoding, contiguousDim, elemSizeInBits,
                               tensorTy, oneMatrixPerLoadForBT,
                               /*maskAxisInfo=*/nullptr,
                               /*innerRowDimOnly=*/true)) {
    LDBG("Tile validation failed for descriptor load: " << *op);
    return std::nullopt;
  }

  BlockIOTileSizeInfo sizeInfo =
      getBlockIOLoadTileSize(llEncoding, contiguousDim, elemSizeInBits,
                             /*maskAxisInfo=*/nullptr, oneMatrixPerLoadForBT,
                             /*innerRowDimOnly=*/true);

  // For descriptor loads, the 2D block I/O tile must use only the inner 2
  // dims. Reject if rowDim or colDim falls in a batch dimension.
  if (rank > 2) {
    int innerDimStart = static_cast<int>(rank - 2);
    if (sizeInfo.rowDim < innerDimStart || sizeInfo.colDim < innerDimStart) {
      LDBG("Batch dim in tile for descriptor load: " << *op);
      return std::nullopt;
    }
  }

  return sizeInfo;
}

bool isDescriptorLoadTileLowerable(triton::DescriptorLoadOp op,
                                   RankedTensorType tensorTy, bool transposed) {
  return getLowerableDescriptorLoadTile(op, tensorTy, transposed).has_value();
}

bool isDescriptorLoadLowerableTo2DBlock(
    triton::DescriptorLoadOp op, RankedTensorType tensorTy,
    triton::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis, bool transposed) {
  std::optional<BlockIOTileSizeInfo> tile =
      getLowerableDescriptorLoadTile(op, tensorTy, transposed);
  if (!tile)
    return false;

  unsigned rank = tensorTy.getRank();
  unsigned elemSizeInBits = tensorTy.getElementTypeBitWidth();

  // Find all MakeTensorDescOps that could define this descriptor.
  Value desc = op.getDesc();
  triton::intel::DescriptorDefinitions defs =
      triton::intel::findDescriptorDefinitions(desc);
  if (defs.empty()) {
    LDBG("Could not find MakeTensorDescOp for: " << *op);
    return false;
  }

  if (!defs.consistentPadding()) {
    LDBG("Inconsistent padding across descriptor candidates for: " << *op);
    return false;
  }

  auto descType = cast<triton::TensorDescType>(desc.getType());
  unsigned descRank = descType.getBlockType().getRank();
  assert(descRank >= rank && "descriptor rank must be >= result tensor rank");

  const BlockIOTileSizeInfo &sizeInfo = *tile;
  unsigned packedVals = sizeInfo.numElemPerPackedVal;
  // X is encoded in packed instruction elements, not bytes. Lowering divides
  // the logical column by packedVals, so an unaligned column loses its
  // remainder and reads earlier elements. AxisInfo also handles runtime and
  // loop-carried indices, including values with frontend alignment hints.
  const AxisInfo *colInfo =
      axisInfoAnalysis.getAxisInfo(op.getIndices()[descRank - 1]);
  if (packedVals > 1 &&
      (!colInfo || colInfo->getDivisibility(0) % packedVals)) {
    LDBG("Column not divisible by the packing for descriptor load: " << *op);
    return false;
  }

  unsigned packedBits = elemSizeInBits * packedVals;
  // Base-alignment compensation adds the base's byte remainder to X. For d64,
  // the logical 4-byte base alignment is insufficient: the base and every
  // batch contribution must preserve 8-byte alignment to keep packed X exact.
  // Checking the descriptor column alone is therefore insufficient, even when
  // it is zero: a 4-byte base remainder cannot be represented in d64 X units.
  if (needs2DBlockIOAlignmentCompensation(op) && packedBits > 32) {
    if (!defs.allSatisfy([&](triton::MakeTensorDescOp d) {
          // Tile dimensions index the result layout. Rank reduction drops
          // leading descriptor dimensions, so shift to descriptor coordinates
          // before excluding the surface dims from the batch-stride checks.
          return isDescriptorBaseAlignedToPacking(
              d, op.getIndices(), tensorTy, packedVals,
              sizeInfo.rowDim + (descRank - rank),
              sizeInfo.colDim + (descRank - rank), axisInfoAnalysis);
        })) {
      LDBG("Compensated descriptor base is not aligned to packed elements: "
           << *op);
      return false;
    }
  }

  // The 2D block message encodes base_width (bytes), base_height (rows) and
  // base_pitch (bytes) as value-1 in 24-bit fields, so each must be in
  // [1, 2^24]. Where the target needs 64-byte base alignment, the lowering
  // adds the base's misalignment (base & 63) to base_width, so base_width
  // must leave 63 bytes of room. This is the last point a descriptor load
  // can fall back: Subgroup2DBlockLoadOpConversion does not re-validate.
  // Bail if ANY candidate MakeTensorDescOp has a compile-time-foldable field
  // outside that range. Read the defining MakeTensorDescOp(s): the
  // ttig.extract_desc values LowerTo2DBlockLoad builds do not fold.
  //
  // Not checked here:
  //  - Non-foldable (runtime) values are trusted to be in range.
  //  - General alignment (base 4B, width multiple of 4B), beyond the
  //    compensated packed-base check above:
  //    in the normal pipeline MaterializeBlockPointer checks it before it
  //    tags the load (runtime values rely on the tt.make_tensor_descriptor
  //    target alignment contract); hand-tagged IR is not re-checked here.
  //  - The HW 64-byte minimum for width/pitch is deliberately not enforced;
  //    it would move narrow descriptors off 2D block I/O.
  //  - pitch >= width (a TritonGEN verifier rule) is not a range check and
  //    is not enforced here either.
  int64_t maxBaseWidth = needs2DBlockIOAlignmentCompensation(op)
                             ? kMax2DBlockField - 63
                             : kMax2DBlockField;
  int64_t elemBytesConst = elemSizeInBits / 8;
  auto isOutOfRange = [&](unsigned operandIdx, int64_t scale, int64_t maxValue,
                          StringRef field) {
    return llvm::any_of(defs, [&](triton::MakeTensorDescOp d) {
      std::optional<int64_t> folded =
          triton::intel::getFoldedConstantValue(d->getOperand(operandIdx));
      if (!folded)
        return false;
      int64_t value;
      if (!llvm::MulOverflow(*folded, scale, value) && value >= 1 &&
          value <= maxValue)
        return false;
      LDBG("Invalid " << field << " (" << *folded << " x " << scale
                      << ") for descriptor load: " << *op);
      return true;
    });
  };
  // MakeTensorDescOp operands: base, shape[descRank], strides[descRank].
  if (isOutOfRange(/*inner shape*/ 1 + (descRank - 1), elemBytesConst,
                   maxBaseWidth, "base_width") ||
      isOutOfRange(/*outer shape*/ 1 + (descRank - 2), /*scale=*/1,
                   kMax2DBlockField, "base_height") ||
      isOutOfRange(/*pitch stride*/ 1 + descRank + (descRank - 2),
                   elemBytesConst, kMax2DBlockField, "base_pitch"))
    return false;

  return true;
}

// Cost of a load that delivers its data via a per-element gather (the
// fallback when 2D block I/O does not apply). The cost is the number of
// vectorized memory accesses: numElements / vectorization width, where the
// width is the layout's contiguity along the fastest-varying dimension.
static unsigned estimateGatherCost(RankedTensorType type) {
  triton::gpu::LinearEncodingAttr lin = triton::gpu::toLinearEncoding(type);
  SmallVector<unsigned> order = triton::gpu::getOrder(lin, type.getShape());
  SmallVector<unsigned> contig = triton::gpu::getContigPerThread(type);
  unsigned gatherVec = order.empty() ? 1u : std::max(1u, contig[order[0]]);
  return llvm::divideCeil(static_cast<unsigned>(type.getNumElements()),
                          gatherVec);
}

unsigned estimateLoadHWCost(RankedTensorType type, Operation *loadOp) {
  // Anything that cannot use 2D block I/O is costed as a gather.
  if (!isBlockIOEligible(loadOp, type))
    return estimateGatherCost(type);

  unsigned elemSizeInBits = getIntOrFloatOrPtrBitWidth(type.getElementType());
  if (elemSizeInBits > 64)
    return estimateGatherCost(type);

  bool rowMajor = isMemoryRowMajor(loadOp);
  unsigned rank = type.getRank();
  unsigned contiguousDim = rowMajor ? rank - 1 : rank - 2;

  LinearLayout ll =
      cast<triton::gpu::DistributedEncodingTrait>(type.getEncoding())
          .toLinearLayout(type.getShape());

  bool oneMatrixPerLoadForBT =
      loadOp->hasAttr(TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());
  // Size the tile the way the lowering will: a descriptor load can only tile
  // its inner two dims. The one exception is
  // getBlockIOLoadMaxRowGrowthHeight's limit, left out here:
  // `ttig.dot_b_load_one_k_step` trades messages for smaller loads on purpose,
  // and costing that would make a DPAS B layout look worse than the layout it
  // replaces, so the option would also change which layout a load gets.
  bool innerRowDimOnly = isa<triton::DescriptorLoadOp>(loadOp);

  if (!validate2DBlockLoadTile(ll, contiguousDim, elemSizeInBits, type,
                               oneMatrixPerLoadForBT,
                               /*maskAxisInfo=*/nullptr, innerRowDimOnly))
    return estimateGatherCost(type);

  BlockIOTileSizeInfo info = getBlockIOLoadTileSize(
      ll, contiguousDim, elemSizeInBits,
      /*maskAxisInfo=*/nullptr, oneMatrixPerLoadForBT, innerRowDimOnly);
  if (!info.isValid())
    return estimateGatherCost(type);

  // Number of 2D block messages = ceil(rows / tileHeight) *
  // ceil(cols / colsPerMessage), where one message spans tileHeight rows and
  // (tileWidth * numElemPerPackedVal * vBlocks) element-columns. tileWidth is
  // measured in PACKED values (see getBlockIOTileSize: tileWidth =
  // tileShape[fastChangeDim] / numElemPerPackedVal), so the packing factor
  // must be multiplied back in to recover the element-column span. Full-tensor
  // extents are used so two candidate encodings compare apples-to-apples.
  ArrayRef<int64_t> shape = type.getShape();
  unsigned rows = static_cast<unsigned>(shape[info.rowDim]);
  unsigned cols = static_cast<unsigned>(shape[info.colDim]);
  unsigned colsPerMessage =
      info.tileWidth * info.numElemPerPackedVal * info.vBlocks;
  if (info.tileHeight == 0 || colsPerMessage == 0)
    return estimateGatherCost(type);

  return llvm::divideCeil(rows, info.tileHeight) *
         llvm::divideCeil(cols, colsPerMessage);
}

Attribute canonicalCoalescedDescStoreLayout(RankedTensorType type, int numWarps,
                                            int threadsPerWarp) {
  // Replicate lib/Dialect/TritonGPU/Transforms/Coalesce.cpp's
  // pickDescriptorLoadStoreLayout EXACTLY. This is the canonical layout that
  // tritongpu-coalesce inserts for descriptor stores.
  auto shapePerCTA = triton::gpu::getShapePerCTA(type);
  int numElems = mlir::product<int64_t>(shapePerCTA);
  int numThreads = numWarps * threadsPerWarp;
  int numElemsPerThread = std::max(numElems / numThreads, 1);

  // 128-bit max per-thread vector access (the coalesced-access granularity);
  // mirrors Coalesce.cpp. Divide by the element width to get elements/lane.
  int maxVectorSize = 128 / getIntOrFloatOrPtrBitWidth(type.getElementType());

  int vectorSize = std::min(numElemsPerThread, maxVectorSize);
  SmallVector<unsigned> sizePerThread(type.getRank(), 1);
  sizePerThread.back() = vectorSize;

  SmallVector<unsigned> order =
      getMatrixOrder(type.getRank(), /*rowMajor*/ true);
  auto cgaLayout = triton::gpu::getCGALayout(type.getEncoding());

  Attribute layout = triton::gpu::BlockedEncodingAttr::get(
      type.getContext(), type.getShape(), sizePerThread, order, numWarps,
      threadsPerWarp, cgaLayout);
  return layout;
}

namespace {

/// Look through single-operand *widening* integer casts (`extsi`/`extui`) to
/// find the underlying value. Excludes `trunci`/`index_cast`, since a
/// narrowing cast can wrap and break contiguity.
///
/// NOTE: `MaterializeBlockPointer::lookThroughCasts` (and its
/// `isCanonicalLinearIndex` matcher) is a near-twin of this and the
/// `matchBaseAndRange` below, but accepts any `CastOpInterface`. The two are
/// kept separate because the row-limit rewrite below turns the mask into a
/// hardware `base_height` clamp, which is only correct if the compared index
/// provably equals `base + arange`; the permissive variant is only used for
/// stride/contiguity heuristics. Keep the two in sync when changing either.
Value lookThroughCasts(Value val) {
  while (Operation *def = val.getDefiningOp()) {
    if (!isa<arith::ExtSIOp, arith::ExtUIOp>(def))
      break;
    val = def->getOperand(0);
  }
  return val;
}

/// Repeatedly look through `tt.expand_dims` layers to find the value they
/// wrap, however many are nested (a rank > 2 row-limit comparison can have
/// degenerate dims inserted on both sides of the bounded dim).
Value stripExpandDims(Value val) {
  while (auto expandOp = val.getDefiningOp<triton::ExpandDimsOp>())
    val = expandOp.getSrc();
  return val;
}

/// Match `val` against `base + arange(0, expectedEnd)` (either operand
/// order), or a bare `arange(0, expectedEnd)`. Returns the base scalar (null
/// for the bare-arange, zero-base case), or std::nullopt if `val` doesn't
/// have this shape. Does not check `base` wrapping near INT_MAX/INT_MIN,
/// which is a theoretical gap only.
std::optional<Value> matchBaseAndRange(Value val, int64_t expectedEnd) {
  val = lookThroughCasts(stripExpandDims(lookThroughCasts(val)));
  if (auto makeRange = val.getDefiningOp<triton::MakeRangeOp>()) {
    if (makeRange.getStart() == 0 &&
        static_cast<int64_t>(makeRange.getEnd()) == expectedEnd)
      return Value();
    return std::nullopt;
  }
  auto addI = val.getDefiningOp<arith::AddIOp>();
  if (!addI)
    return std::nullopt;
  Value lhs = lookThroughCasts(addI.getLhs());
  Value rhs = lookThroughCasts(addI.getRhs());
  for (int i = 0; i < 2; ++i) {
    auto makeRange = lhs.getDefiningOp<triton::MakeRangeOp>();
    auto splatOp = rhs.getDefiningOp<triton::SplatOp>();
    if (makeRange && splatOp && makeRange.getStart() == 0 &&
        static_cast<int64_t>(makeRange.getEnd()) == expectedEnd)
      return splatOp.getSrc();
    std::swap(lhs, rhs);
  }
  return std::nullopt;
}

/// Strip `tt.broadcast` layers to reach the narrowest tensor a value is built
/// from.
Value peelBroadcasts(Value v) {
  while (auto broadcastOp = v.getDefiningOp<triton::BroadcastOp>())
    v = broadcastOp.getSrc();
  return v;
}

/// Flatten an `arith.andi` tree into its conjuncts. A `tt.broadcast` of an AND
/// is distributed over it (`broadcast(and(a, b))` == `and(broadcast(a),
/// broadcast(b))`), since `tt-reorder-broadcast` may have sunk the AND below
/// the broadcast; the conjuncts are then matched on their own narrow tensors.
/// The tree is a DAG, so each value is visited once: a shared AND would
/// otherwise be expanded once per path to it. AND being idempotent, that also
/// drops a repeated conjunct.
void collectConjuncts(Value v, SmallPtrSetImpl<Value> &visited,
                      SmallVectorImpl<Value> &conjuncts) {
  if (!visited.insert(v).second)
    return;
  if (auto broadcastOp = v.getDefiningOp<triton::BroadcastOp>())
    if (broadcastOp.getSrc().getDefiningOp<arith::AndIOp>())
      return collectConjuncts(broadcastOp.getSrc(), visited, conjuncts);
  if (auto andOp = v.getDefiningOp<arith::AndIOp>()) {
    collectConjuncts(andOp.getLhs(), visited, conjuncts);
    collectConjuncts(andOp.getRhs(), visited, conjuncts);
    return;
  }
  conjuncts.push_back(v);
}

/// The dims `v` varies along, i.e. the non-degenerate dims of the narrowest
/// tensor it is built from. `std::nullopt` if `v` is not a tensor of the same
/// rank as the mask, which leaves its per-dim behaviour unknown.
///
/// A splat varies along nothing, whatever its shape: a scalar flag in a user
/// mask, `(offs < M) & flag`, reaches here as a `tt.splat` of an i1.
std::optional<SmallVector<unsigned>>
varyingDims(Value v, ArrayRef<int64_t> tensorShape) {
  Value narrow = peelBroadcasts(v);
  DenseElementsAttr splatAttr;
  if (narrow.getDefiningOp<triton::SplatOp>() ||
      (matchPattern(narrow, m_Constant(&splatAttr)) && splatAttr.isSplat()))
    return SmallVector<unsigned>{};

  auto ty = dyn_cast<RankedTensorType>(narrow.getType());
  if (!ty || ty.getRank() != tensorShape.size())
    return std::nullopt;
  SmallVector<unsigned> dims;
  for (auto [dim, extent] : llvm::enumerate(ty.getShape()))
    if (extent != 1)
      dims.push_back(dim);
  return dims;
}

/// One side of a per-dimension boundary check.
struct LimitCmp {
  bool isUpperBound;  // `index < bound` rather than `index >= 0`
  Value base;         // null for a bare `arange`
  OpFoldResult bound; // null for a lower bound
};

/// Match a single boundary-check conjunct along a dim of extent \p extent:
/// `index < splat(bound)` or `index >= 0`, either with the index on the
/// left or swapped, where `index` is `base + arange(0, extent)` (see
/// `matchBaseAndRange`). Signed only: an unsigned comparison means something
/// else for a negative index, which is the case the lower bound covers.
/// With \p allowConstBounds the bound may also be a splat constant.
std::optional<LimitCmp> matchLimitCmp(Value conjunct, int64_t extent,
                                      bool allowConstBounds) {
  Value cmpCandidate = stripExpandDims(peelBroadcasts(conjunct));
  auto cmpOp = cmpCandidate.getDefiningOp<arith::CmpIOp>();
  if (!cmpOp)
    return std::nullopt;

  Value index = cmpOp.getLhs(), bound = cmpOp.getRhs();
  arith::CmpIPredicate pred = cmpOp.getPredicate();
  if (pred == arith::CmpIPredicate::sgt || pred == arith::CmpIPredicate::sle) {
    pred = pred == arith::CmpIPredicate::sgt ? arith::CmpIPredicate::slt
                                             : arith::CmpIPredicate::sge;
    std::swap(index, bound);
  }
  if (pred != arith::CmpIPredicate::slt && pred != arith::CmpIPredicate::sge)
    return std::nullopt;

  std::optional<Value> base = matchBaseAndRange(index, extent);
  if (!base)
    return std::nullopt;
  // matchBaseAndRange looks through extsi/extui, so the base must have the
  // compare's own type, or an extension between them (around the add, or on
  // the base splat) would be lost and computeRowLimitHeight would sign-extend
  // a zero-extended base (e.g. `extui(base32 + arange) < bound64` with base
  // 0x80000000), giving the wrong height.
  if (*base && base->getType() != getElementTypeOrSelf(index.getType()))
    return std::nullopt;

  if (pred == arith::CmpIPredicate::sge) {
    // A lower bound is only recognised against zero: a non-zero one bounds a
    // sub-range the hardware clamp cannot express.
    Value zero = bound;
    if (auto splatOp = zero.getDefiningOp<triton::SplatOp>())
      zero = splatOp.getSrc();
    if (!matchPattern(zero, m_Zero()))
      return std::nullopt;
    return LimitCmp{/*isUpperBound=*/false, *base, Value()};
  }

  // computeRowLimitHeight handles i32 and i64 (e.g. an index promoted to i64
  // by `.to(tl.int64)`, issue #8565).
  Type boundTy = getElementTypeOrSelf(bound.getType());
  if (!boundTy.isInteger(32) && !boundTy.isInteger(64))
    return std::nullopt;
  if (auto boundSplat = bound.getDefiningOp<triton::SplatOp>())
    return LimitCmp{/*isUpperBound=*/true, *base, boundSplat.getSrc()};
  DenseElementsAttr constBound;
  if (allowConstBounds && matchPattern(bound, m_Constant(&constBound)) &&
      constBound.isSplat())
    return LimitCmp{/*isUpperBound=*/true, *base,
                    constBound.getSplatValue<IntegerAttr>()};
  return std::nullopt;
}

} // namespace

bool isZeroFillOther(Value other) {
  if (!other)
    return true;
  DenseElementsAttr constAttr;
  if (!matchPattern(other, m_Constant(&constAttr)) || !constAttr.isSplat())
    return false;
  Type elemTy = constAttr.getElementType();
  if (isa<FloatType>(elemTy))
    return constAttr.getSplatValue<APFloat>().isZero() &&
           !constAttr.getSplatValue<APFloat>().isNegative();
  if (isa<IntegerType>(elemTy))
    return constAttr.getSplatValue<APInt>().isZero();
  return false;
}

std::optional<BoundaryMaskInfo>
matchBoundaryCheckMask(Value mask, Value other, ArrayRef<int64_t> tensorShape,
                       unsigned contiguousDim, bool pitchDimIsBroadcast,
                       Operation *loadOp, bool allowConstBounds) {
  if (!mask || tensorShape.size() < 2 || !isZeroFillOther(other))
    return std::nullopt;

  unsigned rank = tensorShape.size();
  unsigned pitchDim = (contiguousDim == rank - 1) ? rank - 2 : rank - 1;

  SmallPtrSet<Value, 8> visited;
  SmallVector<Value> conjuncts;
  collectConjuncts(mask, visited, conjuncts);

  BoundaryMaskInfo info{pitchDim, {}, {}, {}, {}, {}};
  bool seenRowLower = false, seenColLower = false;
  for (Value conjunct : conjuncts) {
    std::optional<SmallVector<unsigned>> varying =
        varyingDims(conjunct, tensorShape);
    if (!varying)
      return std::nullopt;
    ArrayRef<unsigned> dims = *varying;
    // Uniform along the pitch and contiguous dims: a batch-dims-only
    // predicate (or a splatted scalar flag), which stays a mask.
    if (!llvm::is_contained(dims, pitchDim) &&
        !llvm::is_contained(dims, contiguousDim)) {
      info.extraPreds.push_back(conjunct);
      continue;
    }

    // Anything else has to be a bound along exactly one of the two dims the
    // hardware clamps.
    if (dims.size() != 1)
      return std::nullopt;
    unsigned dim = dims.front();
    std::optional<LimitCmp> limit =
        matchLimitCmp(conjunct, tensorShape[dim], allowConstBounds);
    if (!limit)
      return std::nullopt;

    Value &base = (dim == pitchDim) ? info.rowBase : info.colBase;
    OpFoldResult &bound = (dim == pitchDim) ? info.rowBound : info.colBound;
    bool &seenLower = (dim == pitchDim) ? seenRowLower : seenColLower;
    // A dim's two bounds must agree on where the index starts, or they are
    // not the two halves of one boundary check.
    if ((bound || seenLower) && base != limit->base)
      return std::nullopt;
    base = limit->base;
    if (limit->isUpperBound) {
      if (bound)
        return std::nullopt;
      bound = limit->bound;
    } else {
      if (seenLower)
        return std::nullopt;
      seenLower = true;
    }
  }

  // A lone lower bound has nothing for the surface to clamp to.
  if ((seenRowLower && !info.rowBound) || (seenColLower && !info.colBound))
    return std::nullopt;
  if (!info.rowBound && !info.colBound)
    return std::nullopt;
  // `base_height` cannot express a row bound when every row is the same row.
  if (info.rowBound && pitchDimIsBroadcast)
    return std::nullopt;

  // Both surfaces start at the tensor, so an index before it is read like any
  // other. A lower bound is therefore only dropped where it is vacuous, i.e.
  // where the index provably cannot be negative at the load. A null base is a
  // bare `arange`, which starts at zero.
  auto isNonNegative = [&](Value base) {
    return !base || (loadOp && valueIsNonNegative(base, loadOp));
  };
  if ((seenRowLower && !isNonNegative(info.rowBase)) ||
      (seenColLower && !isNonNegative(info.colBase)))
    return std::nullopt;

  return info;
}

std::optional<RowLimitMaskInfo> matchRowLimitMask(Value mask, Value other,
                                                  ArrayRef<int64_t> tensorShape,
                                                  unsigned contiguousDim,
                                                  bool pitchDimIsBroadcast) {
  std::optional<BoundaryMaskInfo> m = matchBoundaryCheckMask(
      mask, other, tensorShape, contiguousDim, pitchDimIsBroadcast,
      /*loadOp=*/nullptr);
  if (!m || m->colBound || m->extraPreds.size() > 1)
    return std::nullopt;
  // Without `allowConstBounds` a bound is always a scalar.
  return RowLimitMaskInfo{m->boundedDim, m->rowBase, cast<Value>(m->rowBound),
                          m->extraPreds.empty() ? Value()
                                                : m->extraPreds.front()};
}

/// Whether \p v is a multiple of \p divisor: a constant by its value, a null
/// one being a bare `arange`'s zero base. A scalar needs both checks, as in
/// `isDescriptorIndexAligned`: `isDivisible` refuses some forms the analysis
/// admits (an `arith.shli`, for one), so the conjunction only refuses more
/// than either alone.
bool isProvablyMultipleOf(OpFoldResult v, int64_t divisor,
                          triton::intel::ModuleAxisInfoAnalysis &axisInfo) {
  if (!v)
    return true;
  if (auto attr = dyn_cast<Attribute>(v))
    return cast<IntegerAttr>(attr).getValue().srem(divisor) == 0;
  auto scalar = cast<Value>(v);
  const AxisInfo *axis = axisInfo.getAxisInfo(scalar);
  int64_t div = axis ? axis->getDivisibility(0) : 1;
  return div % divisor == 0 &&
         isDivisible(triton::intel::getFinalValue(scalar), divisor);
}

bool colLimitIsHWCompatible(const BoundaryMaskInfo &info,
                            triton::intel::ModuleAxisInfoAnalysis &axisInfo,
                            unsigned elemSizeInBits) {
  if (!info.colBound)
    return true;
  // The width is counted in bytes, so a sub-byte element has no exact one.
  if (elemSizeInBits < 8 || elemSizeInBits % 8 != 0)
    return false;
  unsigned divisor =
      get2DBlockIOWidthGranuleBytes(elemSizeInBits) / (elemSizeInBits / 8);
  return isProvablyMultipleOf(info.colBound, divisor, axisInfo) &&
         isProvablyMultipleOf(info.colBase, divisor, axisInfo);
}

StoreBoundaryClamp
matchStoreBoundaryClamp(triton::StoreOp op, unsigned contiguousDim,
                        std::optional<int64_t> pitchBytes,
                        triton::intel::ModuleAxisInfoAnalysis &axisInfo) {
  // Read on every call: a cached value would outlive a change to it.
  if (mlir::triton::intel_env::getBoolEnv(
          "TRITON_INTEL_DISABLE_STORE_BOUNDARY_CLAMP"))
    return {};
  auto tensorTy = dyn_cast<RankedTensorType>(op.getValue().getType());
  if (!tensorTy || !pitchBytes)
    return {};
  ArrayRef<int64_t> shape = tensorTy.getShape();
  if (shape.size() < 2 || contiguousDim >= shape.size())
    return {};
  unsigned elemSizeInBits =
      getIntOrFloatOrPtrBitWidth(tensorTy.getElementType());

  // A message the clamp enables is new and needs pitch >= base_width, which is
  // at most max(rowBytes, 64) plus 63 bytes of alignment compensation.
  int64_t rowBytes = llvm::divideCeil(shape[contiguousDim] * elemSizeInBits, 8);
  int64_t compensation = needs2DBlockIOAlignmentCompensation(op) ? 63 : 0;
  if (*pitchBytes < std::max<int64_t>(rowBytes, 64) + compensation)
    return {};

  // A pitch is given only for a positive stride.
  std::optional<BoundaryMaskInfo> m = matchBoundaryCheckMask(
      op.getMask(), /*other=*/Value(), shape, contiguousDim,
      /*pitchDimIsBroadcast=*/false, op, /*allowConstBounds=*/true);
  if (!m || !m->extraPreds.empty())
    return {};

  // `INT_MAX` is `P - 1` modulo a power of two `P`, so a base that is a
  // multiple of `P >= extent` leaves room for `base + arange(0, extent)`.
  auto clampDim = [&](Value base, OpFoldResult bound,
                      int64_t extent) -> std::optional<StoreDimClamp> {
    if (!bound ||
        !isProvablyMultipleOf(base, llvm::PowerOf2Ceil(extent), axisInfo))
      return std::nullopt;
    return StoreDimClamp{base, bound, extent};
  };
  StoreBoundaryClamp clamp;
  clamp.row = clampDim(m->rowBase, m->rowBound, shape[m->boundedDim]);
  if (colLimitIsHWCompatible(*m, axisInfo, elemSizeInBits))
    clamp.col = clampDim(m->colBase, m->colBound, shape[contiguousDim]);
  return clamp;
}

Value materializeExtraPred(OpBuilder &builder, Location loc, Value extraPred,
                           RankedTensorType maskTy) {
  if (extraPred.getType() == maskTy)
    return extraPred;
  while (auto inner = extraPred.getDefiningOp<triton::BroadcastOp>())
    extraPred = inner.getSrc();
  return triton::BroadcastOp::create(builder, loc, maskTy, extraPred);
}

Value computeRowLimitHeight(OpBuilder &builder, Location loc, Value bound,
                            Value rowBase, int64_t rowExtent) {
  Type i64Ty = builder.getI64Type();
  auto widen = [&](Value v) -> Value {
    if (v.getType() == i64Ty)
      return v;
    return arith::ExtSIOp::create(builder, loc, i64Ty, v);
  };
  Value zero64 =
      arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(0));
  Value extent64 = arith::ConstantOp::create(
      builder, loc, builder.getI64IntegerAttr(rowExtent));
  Type i32Ty = builder.getI32Type();

  // i32 inputs (or no rowBase): `bound - rowBase` can't overflow once widened
  // to i64, so a signed clamp is exact.
  bool signedClamp =
      !rowBase || (bound.getType().getIntOrFloatBitWidth() < 64 &&
                   rowBase.getType().getIntOrFloatBitWidth() < 64);
  if (signedClamp) {
    Value diff64 = widen(bound);
    if (rowBase)
      diff64 = arith::SubIOp::create(builder, loc, diff64, widen(rowBase));
    Value clamped = arith::MaxSIOp::create(builder, loc, diff64, zero64);
    clamped = arith::MinSIOp::create(builder, loc, clamped, extent64);
    return arith::TruncIOp::create(builder, loc, i32Ty, clamped);
  }

  // i64 inputs: `bound - rowBase` may overflow i64. Compare first; when
  // `bound >s rowBase` the difference is exact as an unsigned value, so
  // `(bound <=s rowBase) ? 0 : minui(bound - rowBase, rowExtent)`.
  Value bound64 = widen(bound), rowBase64 = widen(rowBase);
  Value empty = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sle,
                                      bound64, rowBase64);
  Value diff64 = arith::SubIOp::create(builder, loc, bound64, rowBase64);
  Value clamped = arith::MinUIOp::create(builder, loc, diff64, extent64);
  clamped = arith::SelectOp::create(builder, loc, empty, zero64, clamped);
  return arith::TruncIOp::create(builder, loc, i32Ty, clamped);
}

Value computeColLimitWidth(OpBuilder &builder, Location loc, Value bound,
                           Value colBase, int64_t colExtent,
                           unsigned elemSizeInBytes) {
  Value elems = computeRowLimitHeight(builder, loc, bound, colBase, colExtent);
  Value elemBytes = arith::ConstantOp::create(
      builder, loc, builder.getI32IntegerAttr(elemSizeInBytes));
  return arith::MulIOp::create(builder, loc, elems, elemBytes);
}

} // namespace mlir::triton::gpu::intel
