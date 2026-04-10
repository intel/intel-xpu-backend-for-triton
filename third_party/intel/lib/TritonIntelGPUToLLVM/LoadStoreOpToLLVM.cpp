#include "Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Utils/GetEnv.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"
#include "intel/include/TritonIntelGPUToLLVM/TargetInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

#include "intel/include/Analysis/StrideInfo.h"
#include "intel/include/Analysis/Utility.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Attributes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/BlockIOUtils.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/Utils/Utility.h"
#include "triton/Tools/LinearLayout.h"
#include <TritonIntelGPUToLLVM/XeAsmFormat.h>
#include <limits>
#include <llvm/IR/InlineAsm.h>
#include <llvm/Support/FormatVariadic.h>
#include <map>
#include <optional>
#include <triton/Tools/Sys/GetEnv.h>

#include "intel/lib/TritonGENToLLVM/GenIntrinsicHelper.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::gpu::intel;

#define S(v) StringAttr::get(ctx, (v))

// #define PRINT_DEBUG 0
namespace {

enum LSC_DATA_SIZE {
  LSC_DATA_SIZE_INVALID,
  LSC_DATA_SIZE_8b,  // DATA:u8...
  LSC_DATA_SIZE_16b, // DATA:u16...
  LSC_DATA_SIZE_32b, // DATA:u32...
  LSC_DATA_SIZE_64b, // DATA:u64...
                     // data types supporting conversion on load
  // 8c32b reads load (8) bits, (c)onvert to (32) bits (zero extending)
  // store truncates
  //
  // In DG2 and PVC the upper bits are undefined.
  // XE2+ makes them zeros.
  LSC_DATA_SIZE_8c32b,   // DATA:u8c32...   (zero-extend / truncate)
  LSC_DATA_SIZE_16c32b,  // DATA:u16c32..   (zero-extend / truncate)
  LSC_DATA_SIZE_16c32bH, // DATA:u16c32h..  h means load to (h)igh 16
                         // data stored in upper 16; zero-fills bottom 16
                         // (bfloat raw conversion to 32b float)
};

// The number of elements per address ("vector" size)
enum LSC_DATA_ELEMS {
  LSC_DATA_ELEMS_INVALID,
  LSC_DATA_ELEMS_1,  // DATA:..x1
  LSC_DATA_ELEMS_2,  // DATA:..x2
  LSC_DATA_ELEMS_3,  // DATA:..x3
  LSC_DATA_ELEMS_4,  // DATA:..x4
  LSC_DATA_ELEMS_8,  // DATA:..x8
  LSC_DATA_ELEMS_16, // DATA:..x16
  LSC_DATA_ELEMS_32, // DATA:..x32
  LSC_DATA_ELEMS_64, // DATA:..x64
};

static unsigned get1DBlockIODataSize(unsigned elemSizeInBits) {
  switch (elemSizeInBits) {
  case 8:
    return LSC_DATA_SIZE_8b;
  case 16:
    return LSC_DATA_SIZE_16b;
  case 32:
    return LSC_DATA_SIZE_32b;
  case 64:
    return LSC_DATA_SIZE_64b;
  default:
    llvm_unreachable("unsupported element size for block IO");
  }
};

static unsigned get1DBlockIOVectorSize(unsigned vecSize) {
  switch (vecSize) {
  case 1:
    return LSC_DATA_ELEMS_1;
  case 2:
    return LSC_DATA_ELEMS_2;
  case 3:
    return LSC_DATA_ELEMS_3;
  case 4:
    return LSC_DATA_ELEMS_4;
  case 8:
    return LSC_DATA_ELEMS_8;
  case 16:
    return LSC_DATA_ELEMS_16;
  case 32:
    return LSC_DATA_ELEMS_32;
  case 64:
    return LSC_DATA_ELEMS_64;
  default:
    llvm_unreachable("unsupported element size for block IO");
  }
};

// Return a predicate that is true only if the current thread holds unique data,
// according to freeVarsMask. The predicate may be null to indicate no
// predication is required.
Value emitRedundantThreadPredicate(
    const llvm::MapVector<StringAttr, int32_t> &freeVarMasks,
    ConversionPatternRewriter &rewriter, Location loc,
    const triton::intel::TargetInfo &targetInfo) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto ctx = rewriter.getContext();
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kBlock = str_attr("block");

  Value zero = b.i32_val(0);
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value blockId = freeVarMasks.lookup(kBlock) == 0
                      ? zero
                      : targetInfo.getClusterCTAId(rewriter, loc);

  Value pred;
  auto dimNames = {kLane, kWarp, kBlock};
  auto dimIds = {laneId, warpId, blockId};
  for (auto [dimName, dimId] : llvm::zip(dimNames, dimIds)) {
    int32_t mask = freeVarMasks.lookup(dimName);
    if (mask != 0) {
      auto dimPred = b.icmp_eq(b.and_(dimId, b.i32_val(mask)), zero);
      pred = maybeAnd(rewriter, loc, pred, dimPred);
    }
  }
  return pred;
}

unsigned getCanonicalIndex(unsigned index, unsigned freeVarMask) {
  return index & ~freeVarMask;
}

/// The 2D block x coordinate, in packed elements, of element column \p offsetX.
/// Signed, unless every negative \p offsetX is dropped (\p negXDropped): its
/// quotient is then unused, and a shift is far cheaper for IGC.
static Value packedOffsetX(TritonLLVMOpBuilder &b, Value offsetX,
                           unsigned numPackedVals, bool negXDropped) {
  if (negXDropped && llvm::isPowerOf2_32(numPackedVals))
    return b.ashr(offsetX, b.i32_val(llvm::Log2_32(numPackedVals)));
  return b.sdiv(offsetX, b.i32_val(numPackedVals));
}

/// Whether math sits between \p storedVal and its dot, load, constant or
/// argument. IGC vectorizes epilogue math from the payload's per-block element
/// order; the interleaved payload stops it (e.g. attention's `acc / l`).
static bool hasEpilogueMath(Value storedVal) {
  SmallVector<Value> worklist = {storedVal};
  SmallPtrSet<Value, 8> visited;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    // SCF reaches this pass as CF, and block signatures are converted first:
    // arguments and control-flow results arrive as casts of block arguments.
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      for (BlockOperand &edge : arg.getOwner()->getUses()) {
        auto branch = dyn_cast<BranchOpInterface>(edge.getOwner());
        if (!branch)
          return true;
        Value incoming = branch.getSuccessorOperands(
            edge.getOperandNumber())[arg.getArgNumber()];
        if (!incoming)
          return true;
        worklist.push_back(incoming);
      }
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (isa<arith::TruncFOp, triton::FpToFpOp, UnrealizedConversionCastOp>(
            def) &&
        def->getNumOperands() == 1) {
      worklist.push_back(def->getOperand(0));
    } else if (!isa<arith::ConstantOp, triton::DotOp, triton::DotScaledOp,
                    triton::LoadOp, triton::DescriptorLoadOp,
                    triton::gpu::intel::Subgroup2DBlockLoadOp,
                    triton::gpu::intel::Subgroup2DBlockLoadFromPtrOp>(def)) {
      return true;
    }
  }
  return false;
}

/// Whether 2D block stores may widen 16-bit rows (validate2DBlockStoreTile).
/// LTS keeps narrow rows because the fold is untested on the LTS driver.
static bool allowStoreColumnBlockFold(Operation *op, Value storedVal) {
  auto mod = op->getParentOfType<ModuleOp>();
  return !mod->hasAttr(TritonIntelGPUDialect::getIsLTSAttrName()) &&
         !mlir::triton::intel_env::getBoolEnv(
             "TRITON_INTEL_DISABLE_WIDE_BLOCK_STORE") &&
         !hasEpilogueMath(storedVal);
}

static constexpr unsigned kCacheLineBytes = 64;

/// Cache control for a 2D block store with rows of \p rowBytes, part of a
/// work-group tile with rows of \p tileRowBytes (the whole tile, also where a
/// mask cuts it at the tensor edge), stored by \p op. The module of \p op keeps
/// the write-back attribute where the driver's default store policy bypasses L1
/// and the module cannot hand data to another work-group (see
/// ConvertTritonGPUToLLVM). There a row narrower than a line goes to L2 as a
/// partial write. The rest of the line comes from the same tile, so writing
/// back through L1 lets the two halves merge first.
///
/// Keep the default if the tile's rows are narrower than a line: the rest of
/// each line then usually belongs to another work-group's tile. A tile edge
/// that covers part of a line is still correct, it just merges less.
static TritonGEN::StoreCacheControl
get2DBlockStoreCacheControl(Operation *op, unsigned rowBytes,
                            unsigned tileRowBytes) {
  if (!mlir::LLVM::intel::hasModuleAttr(
          op, TritonIntelGPUDialect::getStoreL1WriteBackAttrName()) ||
      rowBytes >= kCacheLineBytes || tileRowBytes < kCacheLineBytes)
    return TritonGEN::StoreCacheControl::DEFAULT;
  return TritonGEN::StoreCacheControl::L1WB_L3WB;
}

/// Unpacked tensor descriptor fields: { shape[rank], stride[rank], base }.
struct DescriptorFields {
  SmallVector<Value, 4> shapes;  // shapes[0..rank-1]
  SmallVector<Value, 4> strides; // strides[0..rank-1]
  Value base;
};

/// Unpack a tensor descriptor struct into its constituent fields.
/// TensorDescType struct layout: { shape[rank], stride[rank], base }
/// This differs from block pointers which have: { offset[rank], shape[rank],
/// stride[rank], base }. For tensor descriptors, offsets (indices) are
/// supplied explicitly via the op operands rather than being embedded in the
/// struct.
static DescriptorFields unpackDescriptor(Value llDesc, unsigned rank,
                                         Location loc,
                                         ConversionPatternRewriter &rewriter) {
  const SmallVector<Value> &elems = unpackLLElements(loc, llDesc, rewriter);
  assert(elems.size() == 2 * rank + 1 && "unexpected descriptor struct size");
  DescriptorFields f;
  f.shapes.assign(elems.begin(), elems.begin() + rank);
  f.strides.assign(elems.begin() + rank, elems.begin() + 2 * rank);
  f.base = elems[2 * rank];
  return f;
}

/// Signed `0 <= index < shape` for a descriptor index folded into the base
/// pointer, which the 2D block message's base_width x base_height clamp misses.
/// Signed because nothing verifies a descriptor extent is non-negative. Shapes
/// are i32 values widened to i64 in the descriptor, so truncating them is
/// exact.
static Value emitInDescBounds(TritonLLVMOpBuilder &b, Value index,
                              Value shape) {
  if (shape.getType().getIntOrFloatBitWidth() > 32)
    shape = b.trunc(b.builder->getI32Type(), shape);
  Value isNonNegative = b.icmp_sge(index, b.i32_val(0));
  Value isBelowShape = b.icmp_slt(index, shape);
  return b.and_(isNonNegative, isBelowShape);
}

/// The AND of emitInDescBounds over the first `numDropped` dimensions; null
/// when there are none.
static Value emitDroppedDimsInBoundsPred(TritonLLVMOpBuilder &b,
                                         ValueRange indices, ValueRange shapes,
                                         unsigned numDropped) {
  Value pred;
  for (unsigned d = 0; d < numDropped; ++d)
    pred = maybeAnd(*b.builder, b.loc, pred,
                    emitInDescBounds(b, indices[d], shapes[d]));
  return pred;
}

/// The out-of-bounds fill value of a descriptor load.
static Value paddingConstant(RewriterBase &rewriter, Location loc,
                             Type tensorElemTy, Type elemTy,
                             PaddingOption padding) {
  // e2m1 has no NaN encoding, and e8m0 is padded with zero bits like on the
  // host-descriptor path: both are integers once converted.
  if (padding == PaddingOption::PAD_NAN &&
      !isa<PackedFloat4E2M1Type, Float8E8M0FNUType>(tensorElemTy)) {
    assert(!elemTy.isIntOrIndex() &&
           "Expect element type to be non-integer type");
    auto nan =
        llvm::APFloat::getNaN(cast<FloatType>(elemTy).getFloatSemantics());
    return LLVM::ConstantOp::create(rewriter, loc, elemTy,
                                    rewriter.getFloatAttr(elemTy, nan));
  }
  return LLVM::ConstantOp::create(rewriter, loc, elemTy,
                                  rewriter.getZeroAttr(elemTy));
}

/// A 1-D sub-group block read of a single-row tile: in each read group, lane
/// `l` register `s + j * chunkElems` holds element `s` of word `l + j * SG`.
struct SubGroupBlockRead {
  unsigned chunkElems, vec, groupShift, numGroups;
  IntegerType wordTy;
};

/// Matches a layout whose lanes hold consecutive 32- or 64-bit words of the
/// row. 16-bit words measured slower than the gathers on bf16 rows (see the PR
/// description), and 8-bit words were not measured: both stay on the gathers.
static std::optional<SubGroupBlockRead>
matchSubGroupBlockRead(RankedTensorType type, unsigned subGroupSize) {
  if (llvm::any_of(type.getShape().drop_back(),
                   [](int64_t d) { return d != 1; }))
    return std::nullopt;
  MLIRContext *ctx = type.getContext();
  StringAttr kReg = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  StringAttr kBlock = StringAttr::get(ctx, "block");
  LinearLayout flat = triton::gpu::toLinearLayout(type).flattenOuts();
  StringAttr kOut = *flat.getOutDimNames().begin();
  unsigned elemBits = type.getElementType().getIntOrFloatBitWidth();
  auto isZero = [](ArrayRef<int32_t> basis) {
    return llvm::all_of(basis, [](int32_t v) { return v == 0; });
  };
  for (unsigned wordBits : {64u, 32u}) {
    if (wordBits % elemBits != 0)
      continue;
    unsigned chunkElems = wordBits / elemBits;
    for (unsigned vec : {8u, 4u, 2u, 1u}) {
      LinearLayout tile = LinearLayout::identity1D(chunkElems, kReg, kOut) *
                          LinearLayout::identity1D(subGroupSize, kLane, kOut) *
                          LinearLayout::identity1D(vec, kReg, kOut);
      std::optional<LinearLayout> quot = divideLeft(flat, tile);
      if (!quot)
        continue;
      // Broadcast registers and multi-CTA layouts stay on the gather path.
      if (llvm::any_of(quot->getBases().lookup(kReg), isZero) ||
          !llvm::all_of(quot->getBases().lookup(kBlock), isZero))
        return std::nullopt;
      unsigned groupShift = llvm::Log2_32(chunkElems * vec);
      unsigned numRegs = flat.getInDimSize(kReg);
      return SubGroupBlockRead{chunkElems, vec, groupShift,
                               numRegs >> groupShift,
                               IntegerType::get(ctx, wordBits)};
    }
  }
  return std::nullopt;
}

/// Compute the 2D prefetch shape for each warp given an input 2D tensor.
/// Because a cache line is 64 bytes, and we want to prefetch one cache line a
/// time (per thread), the maximum number of bytes per column is 64. We know
/// that the maximum size for each 2D prefetch is 2048 bytes, therefore the
/// maximum number of rows is given by 2048/64=32.
SmallVector<unsigned, 2> get2DPrefetchShapePerWarp(RankedTensorType tensorTy) {
  Type eltTy = tensorTy.getElementType();
  const ArrayRef<int64_t> tensorShape = tensorTy.getShape();
  unsigned rank = tensorShape.size();
  unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
  unsigned elemSizeInBytes = elemSizeInBits / 8;
  unsigned maxBytesPerCol = 64;
  unsigned numRows = std::min<unsigned>(tensorShape[rank - 2], 32);
  unsigned numCols = std::min<unsigned>(tensorShape[rank - 1],
                                        maxBytesPerCol / elemSizeInBytes);
  return {numRows, numCols};
}

// Contains some helper functions for both Load and Store conversions.
struct LoadStoreConversionBase {
  explicit LoadStoreConversionBase(
      const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis)
      : targetInfo(targetInfo), axisAnalysisPass(axisAnalysisPass),
        strideAnalysis(strideAnalysis) {}

  int64_t getStride(Value ptr, unsigned dim) const {
    triton::intel::StrideInfo *strideInfo = strideAnalysis.getStrideInfo(ptr);
    if (strideInfo) {
      const auto &stride = strideInfo->getStride();
      if (dim < stride.size()) {
        return stride[dim];
      }
      // There is only one case that the regular pointer is defined as the
      // function args.
      assert(stride.size() == 1 && stride[0] == -1 &&
             "get the stride of invalid dim from regular pointer");
    }
    return -1;
  }

  unsigned getContiguity(Value ptr) const {
    return const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
        .getContiguity(ptr);
  }

  static bool hasSupport256bLoadStore(Operation *op) {
    auto mod = op->getParentOfType<ModuleOp>();
    return mod && mod->hasAttr(
                      TritonIntelGPUDialect::getSupport256bLoadStoreAttrName());
  }

  /// Maximum number of elements per-thread vector load/store. 128 bits by
  /// default; 256 bits when the target supports wider load/stores.
  static unsigned getMaxVecWidth(bool support256bLoadStore,
                                 unsigned pointeeBitWidth) {
    unsigned maxBits = support256bLoadStore ? 256u : 128u;
    return std::max(1u, maxBits / std::max(8u, pointeeBitWidth));
  }

  unsigned getVectorSize(bool support256bLoadStore, Value ptr) const {
    if (!isa<RankedTensorType>(ptr.getType()))
      return 1;

    unsigned contiguity = getContiguity(ptr);
    unsigned pointeeBitWidth = triton::getPointeeBitWidth(ptr.getType());
    return std::min<unsigned>(
        getMaxVecWidth(support256bLoadStore, pointeeBitWidth), contiguity);
  }

  unsigned getMaskAlignment(Value mask) const {
    return const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
        .getMaskAlignment(mask);
  }

  /// Returns true if `v` is proven broadcast (the same value in every lane)
  /// by `AxisInfo`, i.e. its constancy covers the full shape in every
  /// dimension. Scalars are trivially broadcast.
  bool isBroadcast(Value v) const {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty)
      return true;
    AxisInfo *info =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getAxisInfo(v);
    if (!info)
      return false;
    ArrayRef<int64_t> shape = ty.getShape();
    for (unsigned d = 0, e = ty.getRank(); d < e; ++d)
      if (info->getConstancy(d) < static_cast<unsigned>(shape[d]))
        return false;
    return true;
  }

  bool hasBroadcastAddrNonBroadcastMask(Value ptr, Value mask) const {
    return mask && isBroadcast(ptr) && !isBroadcast(mask);
  }

  /// Compute vectorization factor for descriptor load/store gather fallback.
  /// Queries the descriptor's address-level AxisInfo (analogous to how
  /// getVectorSize queries the pointer operand's AxisInfo for LoadOp).
  unsigned getDescriptorVecSize(bool support256bLoadStore, Value desc,
                                ValueRange indices, RankedTensorType resultType,
                                Type valueElemTy) const {
    unsigned rank = resultType.getRank();
    if (rank == 0)
      return 1;

    AxisInfo *descAxisInfo =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getAxisInfo(desc);
    if (!descAxisInfo || static_cast<unsigned>(descAxisInfo->getRank()) < rank)
      return 1;
    // The AxisInfo has the block rank, and a rank-reducing access drops leading
    // unit dims, so value dim `d` is descriptor dim `d + rankDelta`.
    const unsigned rankDelta = descAxisInfo->getRank() - rank;

    auto linAttr = triton::gpu::toGenericLinearEncoding(resultType);
    SmallVector<unsigned> order = linAttr.getOrder();
    SmallVector<unsigned> contigPerThread = linAttr.getContigPerThread();

    unsigned descDim = order[0] + rankDelta;

    unsigned pointeeBitWidth = valueElemTy.getIntOrFloatBitWidth();
    unsigned maxVec = getMaxVecWidth(support256bLoadStore, pointeeBitWidth);
    unsigned threadContig = contigPerThread[order[0]];
    unsigned vec = std::min(maxVec, threadContig);
    assert(vec > 0 && "vec must be positive for Log2_32");
    vec = std::max(1u, 1u << llvm::Log2_32(vec));

    assert(descDim < indices.size() && "expected one index per descriptor dim");
    return std::min(
        vec,
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getDescriptorAlignment(desc, descDim, indices[descDim],
                                    pointeeBitWidth));
  }

  std::tuple<SmallVector<Value>, SmallVector<Value>, SmallVector<Value>>
  computeGatherScatterOperands(
      Location loc, Value base, ArrayRef<Value> offsets, ArrayRef<Value> shapes,
      ArrayRef<Value> strides, RankedTensorType tensorType, Type valueElemTy,
      ConversionPatternRewriter &rewriter, ArrayRef<int32_t> boundaryCheck = {},
      ArrayRef<int32_t> blockLevelCheck = {},
      std::optional<PaddingOption> padding = std::nullopt) const {

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    assert(offsets.size() == shapes.size() &&
           offsets.size() == strides.size() &&
           "invalid length of offsets, shapes and strides");
    size_t tensorRank = tensorType.getRank();
    size_t pointerRank = offsets.size();
    assert(pointerRank >= tensorRank &&
           "descriptor rank must be >= result/source tensor rank");
    const unsigned numElems = getTotalElemsPerThread(tensorType);

    // Get the LLVM values for indices in block
    auto indices = emitIndices(loc, rewriter, targetInfo,
                               tensorType.getEncoding(), tensorType, true);

    auto linearize =
        [](ArrayRef<Value> A, ArrayRef<Value> B, Value init,
           std::function<Value(const Value &, const Value &, const Value &)>
               linearizeFunc) {
          unsigned rank = A.size();
          Value accumulate = init;
          if (rank > 0) {
            for (auto [a, b] : llvm::zip(A, B))
              accumulate = linearizeFunc(a, b, accumulate);
          }
          return accumulate;
        };

    SetVector<unsigned> boundaryProtect(boundaryCheck.begin(),
                                        boundaryCheck.end());
    SetVector<unsigned> blockLevelProtect(blockLevelCheck.begin(),
                                          blockLevelCheck.end());
    // Element offsets are computed in i64 so an element 2^31 or more elements
    // past the base does not wrap.
    auto toI64 = [&](Value v) -> Value {
      return v.getType().isInteger(64) ? v : b.sext(i64_ty, v);
    };
    SmallVector<Value> ptrElems(numElems);
    SmallVector<Value> maskElems;
    for (unsigned i = 0; i < numElems; ++i) {
      SmallVector<Value> index = indices[i];
      SmallVector<Value> indicesInTensor(pointerRank);
      for (unsigned j = 0; j < pointerRank - tensorRank; ++j) {
        indicesInTensor[j] = offsets[j];
      }
      for (unsigned j = 0; j < tensorRank; ++j)
        indicesInTensor[j + (pointerRank - tensorRank)] =
            b.add(index[j], offsets[j + (pointerRank - tensorRank)]);

      // Get the LLVM values for pointers
      Value offset = linearize(
          indicesInTensor, strides, b.i64_val(0),
          [&](const Value &index, const Value &stride, const Value &off) {
            // off = off + index * stride
            return b.add(b.mul(toI64(index), toI64(stride)), off);
          });

      ptrElems[i] = b.gep(ptr_ty(rewriter.getContext(), 1 /*global*/),
                          valueElemTy, base, offset);

      if (boundaryProtect.size() > 0 || blockLevelProtect.size() > 0) {
        // Get the LLVM values for mask
        unsigned dim = 0;
        maskElems.push_back(linearize(
            indicesInTensor, shapes, b.int_val(1, 1),
            [&](const Value &index, const Value &shape, const Value &mask) {
              Value result = mask;
              if (boundaryProtect.contains(dim)) {
                // Per-element check: mask = mask && (index < shape) && idx >= 0
                auto is_pos_idx = b.icmp_sge(index, b.i32_val(0));
                result =
                    b.and_(b.and_(b.icmp_slt(index, b.trunc(i32_ty, shape)),
                                  result),
                           is_pos_idx)
                        .getResult();
              } else if (blockLevelProtect.contains(dim)) {
                // Block-level check: use base offset only (no per-thread index)
                Value baseOffset = offsets[dim];
                auto is_pos_offset = b.icmp_sge(baseOffset, b.i32_val(0));
                result = b.and_(b.and_(b.icmp_slt(baseOffset,
                                                  b.trunc(i32_ty, shape)),
                                       result),
                                is_pos_offset)
                             .getResult();
              }
              dim++;
              return result;
            }));
      }
    }

    // Get the LLVM values for `other`
    SmallVector<Value> otherElems;
    if (padding) {
      Value other = paddingConstant(rewriter, loc, tensorType.getElementType(),
                                    valueElemTy, *padding);
      for (unsigned i = 0; i < numElems; ++i)
        otherElems.push_back(other);
    }

    return std::make_tuple(ptrElems, maskElems, otherElems);
  }

  /// Convenience overload that unpacks a tensor descriptor struct and
  /// delegates to computeGatherScatterOperands.
  /// TensorDescType struct layout:
  ///   { shape[rank], stride[rank], base }
  /// Offsets are provided externally via the indices operand of the
  /// DescriptorLoadOp/DescriptorStoreOp (not stored in the struct).
  std::tuple<SmallVector<Value>, SmallVector<Value>, SmallVector<Value>>
  convertTensorDescriptorToTensorOfPtr(
      Location loc, Value descriptorStruct, ValueRange indices,
      RankedTensorType tensorType, unsigned descriptorRank, Type valueElemTy,
      ConversionPatternRewriter &rewriter, ArrayRef<int32_t> boundaryCheck = {},
      ArrayRef<int32_t> blockLevelCheck = {},
      std::optional<PaddingOption> padding = std::nullopt) const {

    DescriptorFields desc =
        unpackDescriptor(descriptorStruct, descriptorRank, loc, rewriter);

    SmallVector<Value> offsets;
    offsets.reserve(descriptorRank);
    assert(indices.size() == descriptorRank &&
           "unexpected descriptor indices rank");
    for (size_t i = 0; i < descriptorRank; ++i)
      offsets.push_back(indices[i]);

    SmallVector<Value> mappedShapes(descriptorRank),
        mappedStrides(descriptorRank);
    for (size_t i = 0; i < descriptorRank; ++i) {
      mappedShapes[i] = desc.shapes[i];
      mappedStrides[i] = desc.strides[i];
    }

    return computeGatherScatterOperands(
        loc, desc.base, offsets, mappedShapes, mappedStrides, tensorType,
        valueElemTy, rewriter, boundaryCheck, blockLevelCheck, padding);
  }

  /// Build per-element NaN masks for out-of-bounds elements.
  ///
  /// Returns a vector of i1 values, one per thread element, where `true`
  /// means the element is in-bounds. The caller should select NaN for
  /// elements where the mask is `false`.
  ///
  /// \p offsets     Base offsets for each dimension (e.g. descriptor indices).
  /// \p shapes      Boundary shapes for each dimension (i64).
  /// \p tensorType  The result tensor type (determines layout and element
  ///                count).
  SmallVector<Value> buildNaNMasks(Location loc, ArrayRef<Value> offsets,
                                   ArrayRef<Value> shapes,
                                   RankedTensorType tensorType,
                                   ConversionPatternRewriter &rewriter) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    size_t rank = tensorType.getRank();
    assert(offsets.size() == rank && shapes.size() == rank);

    const unsigned numElems = getTotalElemsPerThread(tensorType);
    auto indices = emitIndices(loc, rewriter, targetInfo,
                               tensorType.getEncoding(), tensorType, true);

    SmallVector<Value> maskElems;
    for (unsigned i = 0; i < numElems; ++i) {
      SmallVector<Value> index = indices[i];
      Value mask = b.int_val(1, 1);
      for (unsigned j = 0; j < rank; ++j) {
        Value idxInTensor = b.add(index[j], offsets[j]);
        Value inBounds = b.icmp_slt(idxInTensor, b.trunc(i32_ty, shapes[j]));
        Value isPos = b.icmp_sge(idxInTensor, b.i32_val(0));
        mask = b.and_(b.and_(inBounds, mask), isPos).getResult();
      }
      maskElems.push_back(mask);
    }
    return maskElems;
  }

  /// Per-element `col >= 0` keep-masks for the logical column offset \p offsetX
  /// of tensor dimension \p colDim.
  SmallVector<Value>
  buildNonNegColMasks(Location loc, unsigned colDim, Value offsetX,
                      RankedTensorType tensorType,
                      ConversionPatternRewriter &rewriter) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto indices = emitIndices(loc, rewriter, targetInfo,
                               tensorType.getEncoding(), tensorType, true);
    SmallVector<Value> maskElems;
    for (const auto &index : indices)
      maskElems.push_back(
          b.icmp_sge(b.add(index[colDim], offsetX), b.i32_val(0)));
    return maskElems;
  }

  /// True if no 2D block message of \p span columns can straddle column 0.
  /// Layouts reaching here are permutation matrices (ttg.linear; generic_linear
  /// is rejected on descriptor loads), so message starts are span multiples.
  bool cannotStraddleColumnZero(Value idx, int64_t span) const {
    AxisInfo *info =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getAxisInfo(idx);
    return span > 0 && (info ? info->getDivisibility(0) : 1) % span == 0;
  }

  /// Where a 2D block message of \p span columns can start relative to column
  /// 0, given its column index \p idx (lowered: \p llIdx).
  enum class ColumnZero { NonNegative, Aligned, MayStraddle };
  ColumnZero classifyColumnZero(Value idx, Value llIdx, int64_t span) const {
    std::optional<int64_t> colConst =
        triton::intel::getFoldedConstantValue(llIdx);
    if (colConst && *colConst >= 0)
      return ColumnZero::NonNegative;
    return cannotStraddleColumnZero(idx, span) ? ColumnZero::Aligned
                                               : ColumnZero::MayStraddle;
  }

  // Ensure the operation doesn't have attributes that the IGC predicated
  // instruction cannot handle.
  template <typename OpType,
            typename = std::enable_if_t<llvm::is_one_of<
                OpType, LoadOp, StoreOp, DescriptorLoadOp, DescriptorStoreOp,
                mlir::triton::gpu::intel::DescriptorGatherOp,
                mlir::triton::gpu::intel::DescriptorScatterOp>::value>>
  bool canUsePredicatedInstructions(OpType op) const {
    if (!mlir::LLVM::intel::hasModuleAttr(
            op, TritonIntelGPUDialect::getSupportPredicatedIOAttrName()))
      return false;

    // Predicated load and store are enabled by default for all six op types
    // (LoadOp, StoreOp, DescriptorLoadOp, DescriptorStoreOp and the ttig
    // DescriptorGatherOp and DescriptorScatterOp). Either env var
    // (TRITON_INTEL_PREDICATED_LOAD, TRITON_INTEL_PREDICATED_STORE) overrides
    // in both directions.
    //
    // Note that DescriptorLoadOp always emits a boundary-check mask, even for
    // provably in-bounds tiles, so this choice applies to all of its masked
    // fallback loads (2D block loads and single-row sub-group block reads
    // bypass this path entirely). Predicating them costs IGC's folding of the
    // uniformly-true predicates that the control-flow form exposes; that trade
    // measured favorable on Xe2, see issue #7090.
    static const std::optional<bool> usePredicatedLoad = tools::isEnvValueBool(
        mlir::triton::intel_env::getStrEnv("TRITON_INTEL_PREDICATED_LOAD"));
    static const std::optional<bool> usePredicatedStore = tools::isEnvValueBool(
        mlir::triton::intel_env::getStrEnv("TRITON_INTEL_PREDICATED_STORE"));

    // SPIRV predicated load/store does not support volatile qualifier.
    if constexpr (std::is_same_v<OpType, LoadOp>) {
      return (!usePredicatedLoad.has_value() || usePredicatedLoad.value()) &&
             !op.getIsVolatile();
    } else if constexpr (std::is_same_v<OpType, StoreOp>) {
      return !usePredicatedStore.has_value() || usePredicatedStore.value();
    } else if constexpr (llvm::is_one_of<OpType, DescriptorLoadOp,
                                         mlir::triton::gpu::intel::
                                             DescriptorGatherOp>::value) {
      return !usePredicatedLoad.has_value() || usePredicatedLoad.value();
    } else if constexpr (llvm::is_one_of<OpType, DescriptorStoreOp,
                                         mlir::triton::gpu::intel::
                                             DescriptorScatterOp>::value) {
      return !usePredicatedStore.has_value() || usePredicatedStore.value();
    }

    llvm_unreachable("unsupported operation type for predicated instruction");
  }

  // Convert Triton cache modifier to Intel GEN load cache control enum.
  //
  // Explicit cache modifiers (cg/cv/ca) always win. When no cache modifier is
  // set, fall back to the frontend-provided eviction policy hint (e.g.
  // inductor's `eviction_policy='evict_last'`) and route it to the closest
  // LSC cache mode:
  //   EVICT_FIRST -> DEFAULT    (ignored, see below)
  //   EVICT_LAST  -> L1C_L3C    (cache at all levels: keep the line warm for
  //                              anticipated reuse)
  //   NORMAL      -> DEFAULT    (let the hardware decide)
  template <typename OpType,
            typename = std::enable_if_t<llvm::is_one_of<
                OpType, LoadOp, DescriptorLoadOp,
                triton::gpu::intel::DescriptorGatherPrefetchOp>::value>>
  TritonGEN::LoadCacheControl tritonToIntelCacheModifier(OpType &op) const {
    CachePolicy cachePolicy = getCachePolicy(op.getCachePolicyAttr());

    /******** LoadOp ********
     * ""   -> DEFAULT (No cache modifier provided)
     * "cg" -> L1UC_L3C (Cache at global level, not L1)
     * "cs" -> L1S_L3C (Streaming in L1, still cached in L3)
     * "cv" -> L1UC_L3UC (Do not cache at all)
     * "ca" -> L1C_L3C (Cache at all levels)
     **/
    switch (cachePolicy.cacheModifier) {
    case CacheModifier::NONE:
      // No explicit cache modifier: EVICT_LAST keeps the line cached for
      // anticipated reuse (no L1 bypass; see getNonTemporalFlag()). EVICT_FIRST
      // is deliberately ignored: it marks the *value* as last-use, but its L1
      // line is often re-read by other lanes or loop iterations. Both L1IAR_L3C
      // and L1S_L3C were measured slower than DEFAULT on such loads (#8109).
      switch (cachePolicy.evictionPolicy) {
      case EvictionPolicy::EVICT_LAST:
        return TritonGEN::LoadCacheControl::L1C_L3C;
      case EvictionPolicy::EVICT_FIRST:
      case EvictionPolicy::NORMAL:
        break;
      }
      return TritonGEN::LoadCacheControl::DEFAULT;
    case CacheModifier::CG:
      return TritonGEN::LoadCacheControl::L1UC_L3C;
    case CacheModifier::CS:
      // `cs` is "streaming": the line is expected to be touched once, so it is
      // marked for early replacement in L1 rather than evicted from it. There
      // is no L1S_L3S load control (unlike the store side), and L3 must stay
      // cached for the same reason `cg` maps to L1UC_L3C -- see
      // getNonTemporalFlag().
      return TritonGEN::LoadCacheControl::L1S_L3C;
    case CacheModifier::CV:
      return TritonGEN::LoadCacheControl::L1UC_L3UC;
    case CacheModifier::CA:
      return TritonGEN::LoadCacheControl::L1C_L3C;
    default:
      llvm_unreachable("invalid cache modifier for LoadOp");
    }
  }

  template <typename OpType,
            typename = std::enable_if_t<std::is_same_v<OpType, StoreOp>>>
  TritonGEN::StoreCacheControl tritonToIntelCacheModifier(OpType &op) const {
    CacheModifier cacheModifier =
        getCachePolicy(op.getCachePolicyAttr()).cacheModifier;

    /******** StoreOp ********
     * ""   -> DEFAULT (No cache modifier provided)
     * "wb" -> L1WB_L3WB (Cache write-back at all levels.)
     * "cg" -> L1UC_L3WB (Cache at global level, not L1)
     * "cs" -> L1S_L3S (Cache streaming at all levels)
     * "wt" -> L1WT_L3WT (Cache write-through at all levels)
     * "ca" -> L1WB_L3WB (Cache at all levels)
     * "cv" -> L1UC_L3UC (Bypass cache at all levels)
     **/
    switch (cacheModifier) {
    case CacheModifier::NONE:
      return TritonGEN::StoreCacheControl::DEFAULT;
    case CacheModifier::WB:
      return TritonGEN::StoreCacheControl::L1WB_L3WB;
    case CacheModifier::CG:
      return TritonGEN::StoreCacheControl::L1UC_L3WB;
    case CacheModifier::CS:
      return TritonGEN::StoreCacheControl::L1S_L3S;
    case CacheModifier::WT:
      return TritonGEN::StoreCacheControl::L1WT_L3WT;
    case CacheModifier::CA:
      return TritonGEN::StoreCacheControl::L1WB_L3WB;
    case CacheModifier::CV:
      // Reconciles with the plain-store arm which maps cv to !nontemporal
      // (IGC lowers to LSC .uc.uc = L1UC_L3UC).
      return TritonGEN::StoreCacheControl::L1UC_L3UC;
    }
    llvm_unreachable("invalid cache modifier for StoreOp");
  }

  template <typename OpType,
            typename = std::enable_if_t<llvm::is_one_of<
                OpType, LoadOp, StoreOp, DescriptorLoadOp>::value>>
  bool getNonTemporalFlag(OpType op) const {
    switch (getCachePolicy(op.getCachePolicyAttr()).cacheModifier) {
    case triton::CacheModifier::CG:
    case triton::CacheModifier::CS:
      // `!nontemporal` is a *single bit*, and IGC turns it into LSC `.uc.uc` --
      // bypass L1 **and** L3. That is the exact meaning of `cv` (L1UC_L3UC) but
      // it over-states `cg` (L1UC_L3C) and `cs` (L1S_L3C), both of which keep
      // L3 cached. Emitting an L3 bypass for `cg` destroyed cross-kernel L3
      // reuse and cost 1.58x end-to-end on TorchBench pyhpc_isoneutral_mixing
      // (issue #7843), so no load may take that path.
      //
      // The faithful encoding is a per-level SPV_INTEL_cache_controls
      // decoration, which is what the predicated path emits via the
      // `cache_control` operand of TritonGEN::PredicatedLoadOp. It cannot be
      // reused here: the decoration would have to ride on the `llvm.load` as
      // `!spirv.DecorationCacheControlINTEL` metadata, and LLVM InstCombine
      // folds `load <N x iM>` + `bitcast` into a retyped `load <N x fM>`,
      // recreating the instruction and copying only the metadata kinds it knows
      // about. Custom SPIR-V metadata is dropped there, long before IGC sees
      // it; `!nontemporal` survives only because it has a first-class
      // `MD_nontemporal` kind. The predicated path is immune because its
      // carrier is a call, which InstCombine never retypes.
      //
      // So a plain load or store leaves both modifiers unannotated. A plain
      // load then runs at the hardware default (`.ca.ca`); a plain store runs
      // at the platform store default, which is not `.ca.ca` and whose policy
      // is not established here. Cache modifiers are performance hints, so
      // caching more than asked is always safe, and for loads it measures
      // fastest of the available options on the workload above. Revisit if LLVM
      // starts preserving unknown metadata across load retyping.
      //
      // This covers every arm of `tt.load`, `tt.descriptor_load` and `tt.store`
      // that emits a plain `llvm.load`/`llvm.store`: the unmasked access, the
      // masked fallback that guards a plain access with control flow, the
      // masked store whose mask is statically uniform across the vector group,
      // and the fast arm of the two-armed predicated store block. Explicit
      // per-level cache controls are emitted only on the paths that pass a
      // Load/StoreCacheControl to TritonGEN::Predicated{Load,Store}Op, and on a
      // volatile `tt.load` other than `cv` (see
      // getVolatileLoadCacheControls()). Which of the masked arms is taken
      // depends on TRITON_INTEL_PREDICATED_{LOAD,STORE}, so no arm may rely on
      // the flag.
      //
      // NOTE: for `cs` this is a deliberate approximation. `L1S_L3S` cannot be
      // expressed on a plain store, so the only choice is between bypassing L3
      // (which `cs` did not ask for) and the platform default (which may retain
      // in L1). We take the default: it is what the predicated arm ends up with
      // anyway, since IGC was measured to drop the explicit `L1S_L3S`, and
      // caching more than asked cannot affect correctness -- these modifiers
      // are performance hints.
      return false;
    case triton::CacheModifier::CV:
      return true;
    case triton::CacheModifier::CA:
    case triton::CacheModifier::NONE:
      // Do NOT derive the nontemporal (L1-bypass) flag from the eviction
      // policy. An `evict_first` hint means the loaded *value* is single-use
      // within this kernel; it does NOT mean the underlying cache line lacks
      // spatial reuse. These loads are typically coalesced across the subgroup
      // (adjacent lanes read adjacent elements of the same L1 line), so marking
      // them nontemporal bypasses L1 and defeats that intra-line sharing,
      // roughly doubling memory traffic (regression #7520, mobilevit_s).
      // tritonToIntelCacheModifier() ignores EVICT_FIRST for the same reason
      // (#8109).
    default:
      return false;
    }
  }

  // A volatile load must not hit a stale L1 line: L1 is not coherent across
  // Xe-cores. Bypass L1 and keep L3 cached (L1UC_L3C, LSC `.uc.ca`), whatever
  // the cache hint, except `cv` which keeps its exact `nontemporal` encoding.
  // The decoration rides on the plain `llvm.load`: InstCombine never retypes a
  // volatile load, so the metadata survives (unlike non-volatile loads, see
  // getNonTemporalFlag()).
  TritonGEN::DecorationCacheControlAttr
  getVolatileLoadCacheControls(triton::LoadOp op, Builder &builder) const {
    if (!op.getIsVolatile() ||
        getCachePolicy(op.getCachePolicyAttr()).cacheModifier ==
            triton::CacheModifier::CV)
      return {};
    using Ctl = TritonGEN::LoadCacheControlDecorationEnum;
    return builder.getAttr<TritonGEN::DecorationCacheControlAttr>(
        SmallVector<Attribute>{
            builder.getAttr<TritonGEN::LoadCacheControlDecorationAttr>(
                0, Ctl::Uncached, 0),
            builder.getAttr<TritonGEN::LoadCacheControlDecorationAttr>(
                1, Ctl::Cached, 0)});
  }

protected:
  const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass;
  triton::intel::ModuleStrideAnalysis &strideAnalysis;
  const triton::intel::TargetInfo &targetInfo;
};

/// The 2D-block-IO HW encodes base_width / base_height / base_pitch in
/// **24 bits** on the wire (the TritonGEN→LLVM lowering subtracts 1 before
/// passing the field, so the user-facing max is 2^24; anything larger
/// wraps mod 2^24 and produces a garbage surface). See
/// verify2DBlockAddressPayloadRestriction() in TritonGEN which enforces
/// the same 24-bit bound on already-emitted ops.
static constexpr int64_t kMax2DBlockField = int64_t(1) << 24;

struct BlockIOConversionBase : public LoadStoreConversionBase {
  explicit BlockIOConversionBase(
      const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis)
      : LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  // Determine whether the given operation can be lowered to using block IO
  // instructions.
  template <typename OpTy,
            std::enable_if_t<
                llvm::is_one_of<OpTy, triton::LoadOp, triton::StoreOp>::value,
                bool> = true>
  static bool isBlockIOCandidate(OpTy op) {
    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    if (!mod->hasAttr(triton::gpu::intel::TritonIntelGPUDialect::
                          getSupport2DBlockIOAttrName()))
      return false;

    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    if (!blockIOAttr)
      return false;

    std::optional<bool> enableBlockIOForAllLayout =
        mlir::triton::tools::isEnvValueBool(mlir::triton::intel_env::getStrEnv(
            "TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS"));

    // Only lower operation with dpas layout encoding.
    auto tensorTy =
        cast<RankedTensorType>(getPointeeType(op.getPtr().getType()));
    bool hasDpas = hasDpasEncoding(tensorTy) || hasDotDpasEncoding(tensorTy);
    return !enableBlockIOForAllLayout.has_value() ||
           enableBlockIOForAllLayout.value() || hasDpas;
  }

  /// Return the pitch (in bytes) for an op annotated by the 1D→2D reshape.
  /// The stride attribute is in elements; this converts to bytes.
  /// Returns std::nullopt if the attribute is absent, non-positive, or if
  /// the resulting byte pitch exceeds the HW 24-bit pitch field.
  template <typename OpTy>
  static std::optional<int64_t>
  getAnnotated1DReshapePitch(OpTy op, unsigned elemSizeInBits) {
    auto strideAttr = op->template getAttrOfType<IntegerAttr>(
        TritonIntelGPUDialect::getBlockIOStrideAttrName());
    if (!strideAttr)
      return std::nullopt;
    int64_t strideElems = strideAttr.getInt();
    if (strideElems <= 0)
      return std::nullopt;
    int64_t pitchBytes = strideElems * elemSizeInBits / 8;
    if (pitchBytes > kMax2DBlockField)
      return std::nullopt;
    return pitchBytes;
  }

  // Determine whether the given descriptor op can be lowered to using
  // block IO instructions.
  template <typename OpTy,
            std::enable_if_t<llvm::is_one_of<OpTy, triton::DescriptorLoadOp,
                                             triton::DescriptorStoreOp>::value,
                             bool> = true>
  static bool isDescriptorBlockIOCandidate(OpTy op) {
    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    if (!mod->hasAttr(triton::gpu::intel::TritonIntelGPUDialect::
                          getSupport2DBlockIOAttrName()))
      return false;

    RankedTensorType tensorTy;
    if constexpr (std::is_same_v<OpTy, triton::DescriptorLoadOp>)
      tensorTy = cast<RankedTensorType>(op.getType());
    else
      tensorTy = cast<RankedTensorType>(op.getSrc().getType());

    // Rank must be at least 2 for 2D block I/O.
    if (tensorTy.getRank() < 2)
      return false;

    // Require block_io attribute (set by MaterializeBlockPointer).
    if (!op->template getAttrOfType<StringAttr>(
            triton::gpu::intel::TritonIntelGPUDialect::getBlockIOAttrName()))
      return false;

    std::optional<bool> enableBlockIOForAllLayout =
        mlir::triton::tools::isEnvValueBool(mlir::triton::intel_env::getStrEnv(
            "TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS"));
    if (enableBlockIOForAllLayout.has_value() &&
        !enableBlockIOForAllLayout.value() && !hasDpasEncoding(tensorTy) &&
        !hasDotDpasEncoding(tensorTy))
      return false;

    return true;
  }

  template <
      typename OpTy,
      std::enable_if_t<llvm::is_one_of<OpTy, triton::gpu::intel::PrefetchOp,
                                       triton::LoadOp, triton::StoreOp>::value,
                       bool> = true>
  static bool isMemoryRowMajor(OpTy op) {
    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    assert(blockIOAttr && "Expecting block IO attribute");

    auto mode = symbolizeBlockIOMode(cast<StringAttr>(blockIOAttr).getValue());
    assert(mode && "Only row_major or column_major is supported");
    return *mode == BlockIOMode::RowMajor;
  }

  static DpasEncodingAttr::OpIdx getOpIdx(RankedTensorType tensorTy) {
    return triton::gpu::intel::getOpIdx(tensorTy);
  }

  static DpasEncodingAttr getDpasLayout(RankedTensorType tensorTy) {
    return triton::gpu::intel::getDpasLayout(tensorTy);
  }

  // Pitch (row stride in bytes) for a regular pointer, or null when it is not
  // a usable compile-time constant. Prefetch falls back to getRuntimePitch().
  Value getPitch(ConversionPatternRewriter &rewriter, Value ptr,
                 unsigned elemSizeInBits, unsigned dim) const {
    Location loc = ptr.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    int64_t stride = getStride(ptr, dim);
    // If the stride is 0, we assume a minimum pitch of 64 bytes.
    constexpr int64_t MIN_PITCH = 64;
    if (stride == 0)
      return b.i32_val(MIN_PITCH);

    if (stride > 0) {
      int64_t pitch = stride * elemSizeInBits / 8;
      if (pitch < MIN_PITCH)
        return nullptr; // unsupported pitch
      // The HW pitch field is 24 bits (value encoded as value-1); bail
      // rather than silently truncating.
      if (pitch > kMax2DBlockField)
        return nullptr;
      return b.i32_val(static_cast<int32_t>(pitch));
    }
    assert(stride == -1 && "invalid stride < 0");
    return nullptr;
  }

  // Recover a runtime pitch when the constant stride is unknown: build
  // pitch = runtime_stride * elemSizeInBytes, like the 2D block load does.
  // Returns null if there is no runtime stride or the row is too narrow.
  //
  // A runtime pitch cannot be range-checked at compile time and the verifier
  // only checks constant pitches, so we reuse the load path guards: the
  // 16-byte alignment is proven by MaterializeBlockPointer, and the
  // full_row >= 64 check below covers the minimum. Only prefetch uses this;
  // the store path still needs a constant pitch.
  Value getRuntimePitch(ConversionPatternRewriter &rewriter, Value ptr,
                        unsigned elemSizeInBits, unsigned dim,
                        int64_t fullRowElems) const {
    Location loc = ptr.getLoc();

    constexpr int64_t MIN_PITCH = 64;
    if (fullRowElems * elemSizeInBits / 8 < MIN_PITCH)
      return nullptr;

    Value lda = getRuntimeStrideValue(strideAnalysis, ptr, dim);
    if (!lda)
      return nullptr;
    return materializePitchBytes(rewriter, loc, lda, elemSizeInBits / 8);
  }

  /// Configuration produced by configureDPASLoadTypes().
  struct DPASLoadConfig {
    Type packedDPASOperandType; // null if not DPAS
    Type unpackedType;
    Type load2DGenXType;
    Type packedType;
    bool useVNNIFormat = false;
    unsigned tileHeight;
    unsigned tileWidth;
    unsigned vBlocks;
    int64_t numElemsPerLoad;
    unsigned numValuesPerLoad;
  };

  /// Full configuration for emitting a 2D block load sequence.
  /// Produced by buildBlock2DLoadConfig() from a BlockIOTileSizeInfo.
  struct Block2DLoadConfig {
    // Tile geometry (post-DPAS configuration — may differ from sizeInfo).
    unsigned tileHeight;
    unsigned tileWidth;
    unsigned numPackedVals;
    unsigned vBlocks;
    int rowDim;
    int colDim;
    bool isTransposeRequired;

    // Derived sizes.
    unsigned packedElemSizeInBits;
    unsigned threadsPerWarp;
    unsigned numElems;
    int64_t numElemsPerLoad;
    unsigned numValuesPerLoad;

    // LLVM types for the load sequence.
    Type load2DGenXType;
    Type unpackedType;
    Type packedType;
    Type packedDPASOperandType; // null if not DPAS
    bool useVNNIFormat = false;

    // Mappings for register indexing and shuffle.
    LinearLayout regMapping;
    LinearLayout shuffleMapping;
  };

  /// Configure load types for DPAS encoding.
  ///
  /// For the DPAS layout, there are three types of block loads used.
  /// (For non-DPAS layouts, only two types are involved.)
  ///   1. load2DGenXType
  ///   2. packedDPASOperandType – (This is null for non-DPAS layouts.)
  ///   3. unpackedType
  ///
  // clang-format off
  /// The load operation generates the following block load sequence:
  ///   %0 = load_2d %ptr : <load2DGenXType>
  ///   %1 = shufflevector <load2DGenXType> %0, <load2DGenXType> %0,
  ///         <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  ///   %2 = shufflevector <load2DGenXType> %0, <load2DGenXType> %0,
  ///         <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ///   %3 = bitcast %1 : <packedDPASOperandType> -> <unpackedType>
  ///   %4 = bitcast %2 : <packedDPASOperandType> -> <unpackedType>
  ///   <operations for packLLElements>
  // clang-format on
  ///
  /// The `tt.dot` operation generates the DPAS instruction sequence:
  // clang-format off
  ///   <operations for unpackLLElements>
  ///   %5 = bitcast %3 : <unpackedType> -> <packedDPASOperandType>
  ///   %6 = bitcast %4 : <unpackedType> -> <packedDPASOperandType>
  ///   %7 = dpas %5, %6, %other : <packedDPASOperandType>, ...
  // clang-format on
  ///
  /// The LLVM optimizer eliminates redundant pack/unpack element pairs
  /// and corresponding bitcast operations. The final optimized IR for
  /// the dot product becomes:
  ///
  // clang-format off
  ///   %0 = load_2d %ptr : <load2DGenXType>
  ///   %1 = shufflevector <load2DGenXType> %0, <load2DGenXType> %0,
  ///         <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  ///   %2 = shufflevector <load2DGenXType> %0, <load2DGenXType> %0,
  ///         <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ///   %3 = dpas %1, %2, %other : <packedDPASOperandType>, ...
  // clang-format on
  ///
  /// The `packedDPASOperandType` together with the `shufflevector`
  /// operations defines the computation flow for the dot product.
  static DPASLoadConfig configureDPASLoadTypes(
      RankedTensorType tensorType, Type eltTy, Type initialPackedType,
      Type initialLoad2DGenXType, Type initialUnpackedType,
      unsigned elemSizeInBits, unsigned numPackedVals, unsigned threadsPerWarp,
      unsigned tileHeight, unsigned tileWidth, unsigned vBlocks,
      int64_t numElemsPerLoad, unsigned numValuesPerLoad,
      bool isTransposeRequired, MLIRContext *ctx) {
    DPASLoadConfig cfg;
    cfg.packedDPASOperandType = nullptr;
    cfg.unpackedType = initialUnpackedType;
    cfg.load2DGenXType = initialLoad2DGenXType;
    cfg.packedType = initialPackedType;
    cfg.useVNNIFormat = false;
    cfg.tileHeight = tileHeight;
    cfg.tileWidth = tileWidth;
    cfg.vBlocks = vBlocks;
    cfg.numElemsPerLoad = numElemsPerLoad;
    cfg.numValuesPerLoad = numValuesPerLoad;

    if (!hasDpasEncoding(tensorType) && !hasDotDpasEncoding(tensorType))
      return cfg;

    auto dpasLayout = getDpasLayout(tensorType);
    unsigned opsPerChannel = dpasLayout.getOpsPerChannel();
    DpasEncodingAttr::OpIdx opIdx = getOpIdx(tensorType);

    auto numDPASOperandsPerLoad = [=](const SmallVector<unsigned> &shape) {
      unsigned elemsPerLanePerDPASInst =
          product<unsigned>(shape) / threadsPerWarp;
      unsigned numOps = 0;
      // Make sure the tile shape can fit the DPAS instruction shape.
      if (cfg.tileHeight >= shape[isTransposeRequired ? 1 : 0] &&
          (cfg.tileWidth * numPackedVals * cfg.vBlocks) >=
              shape[isTransposeRequired ? 0 : 1]) {
        numOps =
            mlir::ceil<unsigned>(cfg.numElemsPerLoad, elemsPerLanePerDPASInst);
      }
      return std::make_tuple(numOps, elemsPerLanePerDPASInst);
    };

    switch (opIdx) {
    case DpasEncodingAttr::OpIdx::OperandA: {
      auto [numDPASOperands, elemsPerLanePerDPASInst] =
          numDPASOperandsPerLoad(dpasLayout.getDPASInstShapeA());

      if (((opsPerChannel == 4 && elemSizeInBits == 8) ||
           (opsPerChannel == 2 && elemSizeInBits == 16) ||
           (opsPerChannel == 1 && elemSizeInBits == 32)) &&
          numDPASOperands) {
        // Add the packedDPASOperandType to add the shuffle and bitcast ops.
        cfg.packedDPASOperandType = LLVM::getVectorType(
            cfg.packedType, elemsPerLanePerDPASInst / numPackedVals);
        cfg.unpackedType = LLVM::getVectorType(eltTy, elemsPerLanePerDPASInst);
      }
    } break;
    case DpasEncodingAttr::OpIdx::OperandB: {
      auto [numDPASOperands, elemsPerLanePerDPASInst] =
          numDPASOperandsPerLoad(dpasLayout.getDPASInstShapeB());

      if (((opsPerChannel == 4 && elemSizeInBits == 8) ||
           (opsPerChannel == 2 && elemSizeInBits == 16) ||
           (opsPerChannel == 1 && elemSizeInBits == 32)) &&
          numDPASOperands) {
        if (!isTransposeRequired &&
            ((opsPerChannel == 4 && elemSizeInBits == 8) ||
             (opsPerChannel == 2 && elemSizeInBits == 16))) {
          // Use the VNNI packing format for DotOp B layout.
          cfg.numValuesPerLoad = cfg.numElemsPerLoad / opsPerChannel;
          cfg.packedType = IntegerType::get(ctx, 32);
          cfg.load2DGenXType =
              LLVM::getVectorType(cfg.packedType, cfg.numValuesPerLoad);
          cfg.useVNNIFormat = true;
        }

        // Add the packedDPASOperandType to add the shuffle and bitcast
        // ops.
        cfg.packedDPASOperandType = LLVM::getVectorType(
            cfg.packedType, elemsPerLanePerDPASInst / opsPerChannel);
        cfg.unpackedType = LLVM::getVectorType(eltTy, elemsPerLanePerDPASInst);
      }
    } break;
    case DpasEncodingAttr::OpIdx::OperandC: {
      auto [numDPASOperands, elemsPerLanePerDPASInst] =
          numDPASOperandsPerLoad(dpasLayout.getDPASInstShapeC());
      // Block 2D loads multiple Cs.
      if (cfg.numElemsPerLoad >= elemsPerLanePerDPASInst) {
        static const bool multipleCPerLoad =
            mlir::triton::intel_env::getBoolEnv(
                "TRITON_INTEL_2DBLOCK_MULTIPLE_C_MATRICES_PER_LOAD");
        // Use the C instruction shape only when the clamped tile holds it.
        if (!isTransposeRequired && !multipleCPerLoad && numDPASOperands) {
          assert(numPackedVals == 1 &&
                 "invalid numPackedVals for DPAS C operand");
          cfg.tileHeight = dpasLayout.getDPASInstShapeC()[0];
          cfg.tileWidth = dpasLayout.getDPASInstShapeC()[1];
          cfg.vBlocks = 1;
          cfg.numElemsPerLoad = elemsPerLanePerDPASInst;
          cfg.numValuesPerLoad = cfg.numElemsPerLoad;
          cfg.load2DGenXType =
              LLVM::getVectorType(cfg.packedType, cfg.numElemsPerLoad);
          cfg.unpackedType = LLVM::getVectorType(eltTy, cfg.numElemsPerLoad);
        } else {
          // Add the packedDPASOperandType to add the shuffle and bitcast
          // ops.
          cfg.packedDPASOperandType = LLVM::getVectorType(
              cfg.packedType, elemsPerLanePerDPASInst / numPackedVals);
          cfg.unpackedType =
              LLVM::getVectorType(eltTy, elemsPerLanePerDPASInst);
        }
      }
    } break;
    }

    return cfg;
  }

  static FailureOr<LinearLayout> computeTransposeShuffleMapping(
      RankedTensorType tensorType, const LinearLayout &regMapping,
      int64_t numElemsPerLoad, const BlockIOTileSizeInfo &sizeInfo,
      unsigned threadsPerWarp, bool hasDPASOperandType, MLIRContext *ctx) {
    return triton::gpu::intel::computeTransposeShuffleMapping(
        tensorType, regMapping, numElemsPerLoad, sizeInfo, threadsPerWarp,
        hasDPASOperandType, ctx);
  }

  /// Build a Block2DLoadConfig from a validated BlockIOTileSizeInfo.
  /// Consolidates register mapping, type computation, DPAS configuration,
  /// and shuffle mapping into a single config object.
  static Block2DLoadConfig
  buildBlock2DLoadConfig(RankedTensorType tensorType, Type eltTy,
                         const BlockIOTileSizeInfo &sizeInfo,
                         const LinearLayout &llEncoding,
                         unsigned threadsPerWarp, MLIRContext *ctx) {
    assert(sizeInfo.isValid() && "expected valid tile size info");
    assert(sizeInfo.regPackedBases.has_value() &&
           "invalid register bases for packing elems.");

    Block2DLoadConfig cfg;
    cfg.numPackedVals = sizeInfo.numElemPerPackedVal;
    cfg.rowDim = sizeInfo.rowDim;
    cfg.colDim = sizeInfo.colDim;
    cfg.isTransposeRequired = sizeInfo.transpose;
    cfg.threadsPerWarp = threadsPerWarp;

    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
    cfg.packedElemSizeInBits = elemSizeInBits * cfg.numPackedVals;

    // Build register mapping from packed bases.
    StringAttr kRegister = S("register");
    std::vector<std::vector<int>> bases(sizeInfo.regPackedBases->size());
    llvm::transform(*sizeInfo.regPackedBases, bases.begin(),
                    [](int base) { return std::vector<int>{base}; });
    cfg.regMapping = LinearLayout(
        {{kRegister, bases}}, {{kRegister, llEncoding.getInDimSize(kRegister)}},
        /*requireSurjective=*/true);

    cfg.numElems = getTotalElemsPerThread(tensorType);

    // Compute initial load types.
    cfg.numElemsPerLoad =
        mlir::ceil(sizeInfo.tileHeight * sizeInfo.tileWidth *
                       static_cast<int>(cfg.numPackedVals) * sizeInfo.vBlocks,
                   static_cast<int>(threadsPerWarp));
    // For the VNNI hardware format, use the packed i32 type as the load result
    // type. Note: the cfg.numPackedVals is still 1 for VNNI format which it is
    // not same as non-vnni packing.
    cfg.numValuesPerLoad =
        mlir::ceil(static_cast<unsigned>(cfg.numElemsPerLoad),
                   sizeInfo.vnni ? (32 / elemSizeInBits) : cfg.numPackedVals);
    cfg.packedType =
        IntegerType::get(ctx, sizeInfo.vnni ? 32 : cfg.packedElemSizeInBits);
    cfg.load2DGenXType =
        LLVM::getVectorType(cfg.packedType, cfg.numValuesPerLoad);
    cfg.unpackedType = LLVM::getVectorType(eltTy, cfg.numElemsPerLoad);

    // Apply DPAS-specific type configuration.
    DPASLoadConfig dpasCfg = configureDPASLoadTypes(
        tensorType, eltTy, cfg.packedType, cfg.load2DGenXType, cfg.unpackedType,
        elemSizeInBits, cfg.numPackedVals, threadsPerWarp, sizeInfo.tileHeight,
        sizeInfo.tileWidth, sizeInfo.vBlocks, cfg.numElemsPerLoad,
        cfg.numValuesPerLoad, cfg.isTransposeRequired, ctx);
    cfg.packedDPASOperandType = dpasCfg.packedDPASOperandType;
    cfg.unpackedType = dpasCfg.unpackedType;
    cfg.load2DGenXType = dpasCfg.load2DGenXType;
    cfg.packedType = dpasCfg.packedType;
    cfg.useVNNIFormat = sizeInfo.vnni || dpasCfg.useVNNIFormat;
    cfg.tileHeight = dpasCfg.tileHeight;
    cfg.tileWidth = dpasCfg.tileWidth;
    cfg.vBlocks = dpasCfg.vBlocks;
    cfg.numElemsPerLoad = dpasCfg.numElemsPerLoad;
    cfg.numValuesPerLoad = dpasCfg.numValuesPerLoad;

    // Build shuffle mapping (identity unless transpose required).
    cfg.shuffleMapping =
        LinearLayout::identity1D(cfg.numElemsPerLoad, kRegister, kRegister);
    if (cfg.isTransposeRequired) {
      auto maybeShuffleMapping = computeTransposeShuffleMapping(
          tensorType, cfg.regMapping, cfg.numElemsPerLoad, sizeInfo,
          threadsPerWarp, !!cfg.packedDPASOperandType, ctx);
      assert(succeeded(maybeShuffleMapping) &&
             "validate2DBlockLoadTile should have rejected this configuration");
      cfg.shuffleMapping = *maybeShuffleMapping;
    }

    return cfg;
  }

  /// Unpack a 2D block load result into individual element values.
  /// Populates unpackedLoadedVals[registerIdx] for each unpacked element.
  /// Optionally applies mask/other/NaN padding when otherElems or
  /// nanMaskElems are non-empty (zero instead of NaN if padWithZero).
  static void unpackBlockLoadResult(
      Value ret, MutableArrayRef<Value> unpackedLoadedVals, size_t elemIdx,
      const LinearLayout &regMapping, const LinearLayout &shuffleMapping,
      Type packedDPASOperandType, Type unpackedType, unsigned numValuesPerLoad,
      unsigned numPackedVals, Value pred, ArrayRef<Value> otherElems,
      ArrayRef<Value> nanMaskElems, Location loc,
      ConversionPatternRewriter &rewriter, MLIRContext *ctx,
      bool padWithZero = false) {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    StringAttr kRegister = S("register");

    unsigned numElemsPerUnpackedType =
        LLVM::getVectorNumElements(unpackedType).getKnownMinValue();
    unsigned numValsPerDPASOperand =
        packedDPASOperandType
            ? LLVM::getVectorNumElements(packedDPASOperandType)
                  .getKnownMinValue()
            : numValuesPerLoad;
    unsigned numOperandsPerLoad = numValuesPerLoad / numValsPerDPASOperand;

    for (size_t opsIdx = 0; opsIdx < numOperandsPerLoad; ++opsIdx) {
      Value unpackedVal;
      if (numValsPerDPASOperand != numValuesPerLoad) {
        // Decompose the return value to multiple DPAS operands.
        SmallVector<int32_t> indices(numValsPerDPASOperand);
        for (int i = 0; i < numValsPerDPASOperand; ++i) {
          unsigned packedElemIdx =
              (opsIdx * numValsPerDPASOperand + i) * numPackedVals;
          unsigned shuffleIdx =
              shuffleMapping.apply({{kRegister, packedElemIdx}})[0].second;
          indices[i] = shuffleIdx / numPackedVals;
        }
        DenseI32ArrayAttr attr = rewriter.getDenseI32ArrayAttr(indices);
        Value dpasOperand = LLVM::ShuffleVectorOp::create(
            rewriter, loc, packedDPASOperandType, ret, ret, attr);

        unpackedVal = b.bitcast(dpasOperand, unpackedType);
      } else {
        // if (isTransposeRequired) {
        //   if (numPackedVals > 1 && tileHeight != threadsPerWarp) {
        //     std::string simdAsm = TransposeAsm(
        //         threadsPerWarp, tileHeight, numPackedVals,
        //         threadsPerWarp * numValuesPerLoad * numPackedVals, eltTy,
        //         XeArch::Xe2);
        //
        //     XeBuilder xeBuilder;
        //     XeInstr &transpose = *xeBuilder.create<XeInstr>(simdAsm);
        //     XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
        //     XeBuilder::Operand *unpackIn = xeBuilder.newOperand(ret, "rw");
        //     transpose({res, unpackIn}, /*onlyAttachMLIRArgs=*/true);
        //     unpackedVal =
        //         xeBuilder.launch(rewriter, loc, unpackedType, false);
        //   } else {
        //     // we can use the bitcast to do the transpose
        //     unpackedVal = b.bitcast(ret, unpackedType);
        //   }
        // } else
        unpackedVal = b.bitcast(ret, unpackedType);
      }

      SmallVector<int32_t> unpackIndices(numElemsPerUnpackedType);
      for (int i = 0; i < numElemsPerUnpackedType; ++i) {
        unsigned elemIdxInPackedValue = opsIdx * numElemsPerUnpackedType + i;
        unsigned shuffledIdx =
            shuffleMapping.apply({{kRegister, elemIdxInPackedValue}})[0].second;
        unsigned registerIdx =
            regMapping.apply({{kRegister, elemIdx + shuffledIdx}})[0].second;
        unpackIndices[i] = registerIdx;
      }

      if (otherElems.size()) {
        assert(pred && "pred must be set when otherElems is non-empty");
        Value other = b.undef(unpackedType);
        for (const auto [i, registerIdx] : llvm::enumerate(unpackIndices)) {
          Value falseVal = otherElems[registerIdx];
          other = b.insert_element(other, falseVal, b.i32_val(i));
        }
        unpackedVal = b.select(pred, unpackedVal, other);
      } else if (nanMaskElems.size() != 0) {
        Type unpackedElemType = getElementTypeOrSelf(unpackedType);
        Attribute fill =
            padWithZero ? Attribute(rewriter.getZeroAttr(unpackedElemType))
                        : Attribute(FloatAttr::get(
                              unpackedElemType,
                              APFloat::getNaN(cast<FloatType>(unpackedElemType)
                                                  .getFloatSemantics())));
        SmallVector<Attribute> constOtherElems(numElemsPerUnpackedType, fill);

        Value other = LLVM::ConstantOp::create(
            rewriter, loc, unpackedType,
            DenseElementsAttr::get(
                VectorType::get(numElemsPerUnpackedType, unpackedElemType),
                constOtherElems));

        Value packedPred =
            b.undef(VectorType::get(numElemsPerUnpackedType, i1_ty));

        for (const auto [i, registerIdx] : llvm::enumerate(unpackIndices)) {
          packedPred = b.insert_element(packedPred, nanMaskElems[registerIdx],
                                        b.i32_val(i));
        }
        unpackedVal = b.select(packedPred, unpackedVal, other);
      }

      for (const auto [i, registerIdx] : llvm::enumerate(unpackIndices)) {
        unpackedLoadedVals[registerIdx] =
            b.extract_element(unpackedVal, b.i32_val(i));
      }
    }
  }

  /// Adjust other dimension offsets and optionally add boundary checking.
  /// Used by both LoadOp and DescriptorLoadOp to handle batch dimensions.
  void adjustOtherDimension(Value &adjustedOffset, Value &addrElem, Value &pred,
                            Type eltTy, ArrayRef<Value> strides,
                            ArrayRef<Value> shapes, unsigned dim,
                            bool hasBoundaryCheck, Location loc,
                            ConversionPatternRewriter &rewriter,
                            TritonLLVMOpBuilder &b) const {
    MLIRContext *ctx = rewriter.getContext();
    Type i64Ty = IntegerType::get(ctx, 64);
    adjustedOffset = b.zext(i64Ty, adjustedOffset);
    Value p = b.mul(adjustedOffset, strides[dim]);
    addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, p);
    if (hasBoundaryCheck) {
      // Add boundary checking for other dims with predication.
      pred = maybeAnd(rewriter, loc, pred,
                      b.icmp_ult(adjustedOffset, shapes[dim]));
    }
  }
};

struct DescriptorGatherIOConversionBase : public BlockIOConversionBase {
  using BlockIOConversionBase::BlockIOConversionBase;

  // the block read can do 256 bytes
  static constexpr unsigned MAX_1D_BLOCK_IO_BITS_NUM = 256 * 32;

#if 0
  std::tuple<SmallVector<Value>, SmallVector<Value>, SmallVector<Value>>
  convertTensorDescriptorToTensorOfPtr(
      Location loc, Value descriptorStruct, ValueRange indices,
      unsigned gatherDim, RankedTensorType tensorType, unsigned descriptorRank,
      Type valueElemTy, ConversionPatternRewriter &rewriter,
      ArrayRef<int32_t> boundaryCheck = {},
      std::optional<PaddingOption> padding = std::nullopt) const {

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    DescriptorFields desc =
        unpackDescriptor(descriptorStruct, descriptorRank, loc, rewriter);
    const size_t rank = tensorType.getRank();
    assert(descriptorRank >= rank &&
           "descriptor rank must be >= result/source tensor rank");
    const size_t rankDelta = descriptorRank - rank;

    SmallVector<Value> offsets;
    offsets.reserve(rank);
    if (indices.size() == descriptorRank) {
      for (size_t i = 0; i < rank; ++i)
        offsets.push_back(indices[i + rankDelta]);
    } else {
      assert(indices.size() == rank && "unexpected descriptor indices rank");
      offsets.append(indices.begin(), indices.end());
    }

    SmallVector<Value> mappedShapes(rank), mappedStrides(rank);
    for (size_t i = 0; i < rank; ++i) {
      mappedShapes[i] = desc.shapes[i + rankDelta];
      if (gatherDim == i)
        mappedStrides[i] = b.i64_val(0);
      else
        mappedStrides[i] = desc.strides[i + rankDelta];
    }

    return computeGatherScatterOperands(loc, desc.base, offsets, mappedShapes,
                                        mappedStrides, tensorType, valueElemTy,
                                        rewriter, boundaryCheck, padding);
  }
#endif
};

// Compute the 2D prefetch tile shape and warp tiling for cooperative
// prefetching. The tensor shape must be in row-major order.
// Returns: {tileHeight, tileWidth, warpsM, warpsN}
static std::tuple<unsigned, unsigned, unsigned, unsigned>
get2DPrefetchWarpsPerCTA(ArrayRef<int64_t> tensorShape, Type eltTy,
                         unsigned numWarps, bool isPrefetch256BSupported) {
  unsigned rank = tensorShape.size();
  assert(rank >= 2 && "Only rank >= 2 tensor is supported for now");
  unsigned dimM = rank - 2, dimN = rank - 1;
  unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
  unsigned elemSizeInBytes = elemSizeInBits / 8;
  unsigned numColsPerPrefOps = std::min<unsigned>(
      tensorShape[dimN],
      (isPrefetch256BSupported ? 256 : 64) / elemSizeInBytes);
  if (isPrefetch256BSupported && (numColsPerPrefOps * elemSizeInBytes) != 256) {
    // Fallback to 64 bytes per row.
    numColsPerPrefOps =
        std::min<unsigned>(numColsPerPrefOps, 64 / elemSizeInBytes);
  }

  unsigned repNumN = mlir::ceil((unsigned)tensorShape[dimN], numColsPerPrefOps);
  unsigned warpsNumN = std::min(numWarps, repNumN);
  unsigned warpsNumM = mlir::ceil(numWarps, warpsNumN);

  // Get the number of rows per warp to fit the shape to the tensor shape to
  // avoid duplication in prefetching.
  unsigned rowNumPerWarp = mlir::ceil<unsigned>(tensorShape[dimM], warpsNumM);
  constexpr unsigned maxNumRows = 32u;
  unsigned numRowsPerPrefOps = std::min<unsigned>(rowNumPerWarp, maxNumRows);

  return {numRowsPerPrefOps, numColsPerPrefOps, warpsNumM, warpsNumN};
}

// Get the linear layout for cooperative prefetching.
// tileShape and warpsPerCTA are always rank-2 (inner M×N dims).
// For rank > 2 tensors, they are padded with leading 1s for batch dims.
static LinearLayout getPrefetchLinearLayout(MLIRContext *ctx,
                                            ArrayRef<int64_t> tensorShape,
                                            ArrayRef<unsigned> tileShape,
                                            ArrayRef<unsigned> warpsPerCTA) {
  unsigned tensorRank = tensorShape.size();
  assert(tensorRank >= 2 && "Only rank >= 2 tensor is supported");

  // Pad tile/warp shapes with leading 1s for batch dimensions.
  SmallVector<unsigned> fullTileShape(tensorRank, 1);
  SmallVector<unsigned> fullWarpsPerCTA(tensorRank, 1);
  fullTileShape[tensorRank - 2] = tileShape[0];
  fullTileShape[tensorRank - 1] = tileShape[1];
  fullWarpsPerCTA[tensorRank - 2] = warpsPerCTA[0];
  fullWarpsPerCTA[tensorRank - 1] = warpsPerCTA[1];

  SmallVector<unsigned> order(tensorRank);
  for (unsigned i = 0; i < tensorRank; ++i)
    order[i] = tensorRank - i - 1;

  LinearLayout ctaLayout =
      identityStandardND(S("offset"), fullTileShape, order) *
      identityStandardND(S("warp"), fullWarpsPerCTA, order);

  return combineCtaCgaWithShape(std::move(ctaLayout),
                                CGAEncodingAttr::get1CTALayout(ctx, tensorRank),
                                tensorShape);
}

// Prefetch-specific cache control mapping. Differs from LoadOp in that
// `NONE` defaults to L1C_L3C (traditional prefetch-aggressively policy)
// rather than DEFAULT. Explicit user/pass-set modifiers (e.g., `.cg` from
// the AnnotateCacheControl pass) still propagate through.
static TritonGEN::LoadCacheControl prefetchCacheControl(CacheModifier cm) {
  switch (cm) {
  case CacheModifier::NONE:
  case CacheModifier::CA:
    return TritonGEN::LoadCacheControl::L1C_L3C;
  case CacheModifier::CG:
    return TritonGEN::LoadCacheControl::L1UC_L3C;
  case CacheModifier::CV:
    return TritonGEN::LoadCacheControl::L1UC_L3UC;
  default:
    return TritonGEN::LoadCacheControl::L1C_L3C;
  }
}

/// Narrow `v` to the i32 slot of a 2D-block-IO surface field measured in
/// rows (base_height). Returns `Value()` when `v` folds to a value
/// exceeding the HW's 24-bit field (see kMax2DBlockField). Callers should
/// bail with `failure()` on null. Non-foldable (runtime) values pass
/// through unchecked — the HW verifier catches invalid sizes for
/// already-constant ops, but a runtime overflow is the caller's
/// responsibility. Lower-bound (positivity / MIN_*) policy is left to
/// callers. For byte-valued fields (pitch, base_width) use
/// narrowSurfaceBytesOrNull instead.
static Value narrowSurfaceRowsOrNull(ConversionPatternRewriter &rewriter,
                                     Location loc, Value v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (auto folded = triton::intel::getFoldedConstantValue(v)) {
    if (*folded > kMax2DBlockField)
      return Value();
  }
  return b.trunc(i32_ty, v);
}

/// Materialize `stride * elemBytes` as the i32 slot of a 2D-block-IO
/// surface field measured in bytes (pitch or base_width). Returns
/// `Value()` when the byte product folds to a value exceeding the HW's
/// 24-bit field (see kMax2DBlockField). Callers should bail with
/// `failure()` on null. Non-foldable (runtime) strides pass through
/// unchecked — the HW pitch operand is i32 but only 24 bits are honored,
/// so the caller is trusting the stride to fit at runtime; that matches
/// getRuntimePitch()'s policy. Lower-bound (positivity / MIN_PITCH) policy
/// is left to callers. For row-valued fields (base_height) use
/// narrowSurfaceRowsOrNull instead.
static Value narrowSurfaceBytesOrNull(ConversionPatternRewriter &rewriter,
                                      Location loc, Value stride,
                                      int64_t elemBytes) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (auto folded = triton::intel::getFoldedConstantValue(stride)) {
    // elemBytes fits in a handful of bits (element sizes are ≤ 8 bytes),
    // so the int64 product is safe from overflow.
    int64_t product = *folded * elemBytes;
    if (product > kMax2DBlockField)
      return Value();
  }
  Value i64Stride = stride;
  if (auto intTy = dyn_cast<IntegerType>(stride.getType())) {
    if (intTy.getWidth() < 64)
      i64Stride = b.sext(i64_ty, stride);
  }
  Value product = b.mul(i64Stride, b.i64_val(elemBytes));
  return b.trunc(i32_ty, product);
}

/// Emit 2D block prefetch operations for a tiled prefetch.
///
/// Converts base dimensions to bytes, determines vBlocks from element size,
/// computes per-tile offsets via the linear layout, and creates
/// Matrix2DBlockPrefetchOp for each tile. Erases the original op on success.
static LogicalResult emit2DBlockPrefetchOps(
    Operation *op, ConversionPatternRewriter &rewriter, Location loc,
    Value base, Value baseWidth, Value baseHeight, Value rowStride,
    Value offsetBaseX, Value offsetBaseY, Type eltTy, unsigned tileWidthInElem,
    unsigned tileHeightInElem, unsigned numTilesPerWarp,
    unsigned tileSizeInElem, const LinearLayout &llEncoding, unsigned rank = 2,
    ArrayRef<Value> extraDimStridesInBytes = {},
    ArrayRef<Value> extraDimBaseOffsets = {}, Value scalarPred = {},
    TritonGEN::LoadCacheControl cacheOpt =
        TritonGEN::LoadCacheControl::L1C_L3C) {
  assert(extraDimStridesInBytes.size() == rank - 2 &&
         extraDimBaseOffsets.size() == rank - 2 &&
         "extraDim arrays must have rank - 2 elements");
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  MLIRContext *ctx = rewriter.getContext();

  // Convert baseWidth and rowStride to bytes and narrow to the HW's 24-bit
  // surface field (see kMax2DBlockField), bailing out if a compile-time
  // foldable byte pitch/base_width would exceed it. baseHeight is a raw row
  // count with no multiply, but goes through the same 24-bit guard.
  int64_t elemBytes = eltTy.getIntOrFloatBitWidth() / 8;
  Value baseWidthI32 = narrowSurfaceBytesOrNull(rewriter, loc, baseWidth,
                                                /*elemBytes=*/elemBytes);
  Value baseHeightI32 = narrowSurfaceRowsOrNull(rewriter, loc, baseHeight);
  if (!baseWidthI32 || !baseHeightI32)
    return failure();
  baseWidth = baseWidthI32;
  baseHeight = baseHeightI32;

  Value rowStrideInBytes = narrowSurfaceBytesOrNull(rewriter, loc, rowStride,
                                                    /*elemBytes=*/elemBytes);
  if (!rowStrideInBytes)
    return failure();

  unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
  unsigned vBlocks = 1;
  switch (elemSizeInBits) {
  case 8:
    if (tileWidthInElem == 64) {
      // OCL interface supports 8b_?r32x2c for 64 bytes per row of 8 bits
      // element.
      vBlocks = 2;
      tileWidthInElem = 32;
    }
    break;
  }

  StringAttr kOffset = S("offset");
  StringAttr kWarp = S("warp");
  StringAttr kBlock = S("block");

  Value warpId = arith::IndexCastOp::create(
      rewriter, loc, i32_ty,
      mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                      /*upperBound=*/nullptr));

  for (unsigned tile = 0; tile < numTilesPerWarp; ++tile) {
    unsigned off = tile * tileSizeInElem;
    auto offsets = applyLinearLayout(
        loc, rewriter, llEncoding,
        {{kOffset, b.i32_val(off)}, {kWarp, warpId}, {kBlock, b.i32_val(0)}});
    Value offsetX = b.add(offsets[rank - 1].second, offsetBaseX);
    Value offsetY = b.add(offsets[rank - 2].second, offsetBaseY);

    // If a uniform predicate is supplied (e.g. from loop-pipeline epilogue
    // predication), set offsetY to baseHeight when the predicate is false so
    // the HW out-of-bounds check skips the prefetch without generating
    // spurious traffic.
    if (scalarPred)
      offsetY = b.select(scalarPred, offsetY, baseHeight);

    // Fold extra dimensions (beyond the inner 2) into the base pointer.
    Value adjustedBase = base;
    Type i8Ty = IntegerType::get(ctx, 8);
    Type i64Ty = IntegerType::get(ctx, 64);
    for (unsigned d = 0; d < rank - 2; ++d) {
      Value extraOff = b.add(b.zext(i64Ty, extraDimBaseOffsets[d]),
                             b.zext(i64Ty, offsets[d].second));
      Value byteOff = b.mul(extraOff, extraDimStridesInBytes[d]);
      adjustedBase = b.gep(ptr_ty(ctx, 1), i8Ty, adjustedBase, byteOff);
    }

    auto newOp = TritonGEN::Matrix2DBlockPrefetchOp::create(
        rewriter, loc,
        /*ptr*/ adjustedBase,
        /*base_width*/ baseWidth,
        /*base_height*/ baseHeight,
        /*base_pitch*/ rowStrideInBytes,
        /*x*/ offsetX,
        /*y*/ offsetY,
        /*elem_size_in_bits*/ elemSizeInBits,
        /*tile_width*/ tileWidthInElem,
        /*tile_height*/ tileHeightInElem,
        /*v_blocks*/ vBlocks,
        /*cache_opt*/ cacheOpt);
    if (failed(newOp.verify())) {
      // Delete the op so that the verifier will not abort the pass
      // pipeline later, as we can fail this path and try a different
      // approach.
      rewriter.eraseOp(newOp);
      return failure();
    }
  }

  rewriter.eraseOp(op);
  return success();
}

struct PrefetchOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::gpu::intel::PrefetchOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::gpu::intel::PrefetchOp>::ConvertTritonGPUOpToLLVMPattern;

  PrefetchOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::gpu::intel::PrefetchOp>(
            converter, benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  // The matched row-limit mask. `computeRowLimitHeight` is deferred until the
  // lowering can no longer bail out, so a failed lowering leaves no dead ops.
  struct RowLimit {
    Value bound;
    Value rowBase; // May be null.
    int64_t rowExtent;
    unsigned boundedDim;
    Value extraGuard; // May be null.
    // Lowered batch-dims-only predicate of a rank > 2 mask (may be null). It
    // is degenerate along the pitch and contiguous dims, so it is uniform per
    // hardware message and is ANDed into that message's predicate.
    Value extraPred;
    // Tensor type of `extraPred` before lowering. Its shape is narrower than
    // the tile's when the mask's AND sat below the final broadcast.
    RankedTensorType extraPredTy;
  };

  /// Expand the per-thread elements of a narrow batch predicate (size 1 along
  /// the dims the full tile varies over) to the elements of the full tile, in
  /// the order `tt.broadcast` would produce them.
  ///
  /// TODO: this duplicates `BroadcastOpConversion`'s logic; make it a utility
  /// in the general code (next to `emitOffsetForLayout`) and reuse it there.
  static SmallVector<Value> broadcastPredElems(ArrayRef<Value> narrowVals,
                                               RankedTensorType narrowTy,
                                               RankedTensorType fullTy) {
    SmallVector<SmallVector<unsigned>> srcOffsets =
        emitOffsetForLayout(narrowTy.getEncoding(), narrowTy);
    SmallVector<SmallVector<unsigned>> resultOffsets =
        emitOffsetForLayout(fullTy.getEncoding(), fullTy);
    std::map<SmallVector<unsigned>, Value> srcValues;
    for (size_t i = 0; i < srcOffsets.size(); ++i)
      srcValues[srcOffsets[i]] = narrowVals[i];
    SmallVector<Value> resultVals;
    for (SmallVector<unsigned> offset : resultOffsets) {
      for (size_t d = 0; d < narrowTy.getRank(); ++d)
        if (narrowTy.getDimSize(d) == 1)
          offset[d] = 0;
      resultVals.push_back(srcValues.at(offset));
    }
    return resultVals;
  }

  std::optional<RowLimit>
  matchPrefetchRowLimitMask(triton::gpu::intel::PrefetchOp op,
                            ArrayRef<int64_t> tensorShape,
                            unsigned contiguousDim, unsigned pitchTensorDim,
                            ConversionPatternRewriter &rewriter) const {
    if (!op.getMask() || tensorShape.size() < 2)
      return std::nullopt;

    Value maskVal = op.getMask();
    bool pitchDimIsBroadcast = getStride(op.getPtr(), pitchTensorDim) == 0;
    Value otherConjunct;
    auto m = matchRowLimitMask(maskVal, /*other=*/Value(), tensorShape,
                               contiguousDim, pitchDimIsBroadcast);
    if (!m) {
      if (auto andOp = maskVal.getDefiningOp<arith::AndIOp>()) {
        if ((m = matchRowLimitMask(andOp.getLhs(), /*other=*/Value(),
                                   tensorShape, contiguousDim,
                                   pitchDimIsBroadcast)))
          otherConjunct = andOp.getRhs();
        else if ((m = matchRowLimitMask(andOp.getRhs(), /*other=*/Value(),
                                        tensorShape, contiguousDim,
                                        pitchDimIsBroadcast)))
          otherConjunct = andOp.getLhs();
      }
    }
    if (!m)
      return std::nullopt;

    Value extraGuardRemapped;
    if (otherConjunct) {
      // Only a uniform splat conjunct is expressible as a predicate;
      // anything else means giving up row-limit treatment entirely.
      if (auto splatOp = otherConjunct.getDefiningOp<triton::SplatOp>())
        extraGuardRemapped = rewriter.getRemappedValue(splatOp.getSrc());
      if (!extraGuardRemapped || !extraGuardRemapped.getType().isInteger(1))
        return std::nullopt;
    }

    Value boundRemapped = rewriter.getRemappedValue(m->bound);
    Value baseRemapped =
        m->rowBase ? rewriter.getRemappedValue(m->rowBase) : Value();
    if (!boundRemapped || (m->rowBase && !baseRemapped))
      return std::nullopt;

    Value extraPredRemapped;
    if (m->extraPred) {
      extraPredRemapped = rewriter.getRemappedValue(m->extraPred);
      if (!extraPredRemapped)
        return std::nullopt;
    }

    return RowLimit{boundRemapped,
                    baseRemapped,
                    tensorShape[m->boundedDim],
                    m->boundedDim,
                    extraGuardRemapped,
                    extraPredRemapped,
                    m->extraPred
                        ? cast<RankedTensorType>(m->extraPred.getType())
                        : RankedTensorType()};
  }

  LogicalResult
  matchAndRewrite(triton::gpu::intel::PrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    LogicalResult res = rewriteRegularPointerPrefetch(op, adaptor, rewriter);
    if (succeeded(res))
      return success();

    res = rewriteCooperativePrefetch(op, adaptor, rewriter);
    if (succeeded(res))
      return success();

    // FIXME: the prefetch lowering code should never fail. Currently it does in
    // some cases. We should address those cases instead of removing the
    // prefetch operation.
    op.emitWarning("Prefetch operation could not be converted to LLVM. "
                   "The operation was erased.");
    rewriter.eraseOp(op);

    return success();
  }

  LogicalResult
  rewriteRegularPointerPrefetch(triton::gpu::intel::PrefetchOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    if (!blockIOAttr)
      return failure();

    auto tensorOfPointers = cast<RankedTensorType>(op.getPtr().getType());
    ArrayRef<int64_t> tensorShape = tensorOfPointers.getShape();
    unsigned rank = tensorShape.size();

    auto mode = symbolizeBlockIOMode(cast<StringAttr>(blockIOAttr).getValue());
    bool use1DBlockIO = true;
    unsigned contiguousDim;
    const bool memoryRowMajor = isMemoryRowMajor(op);
    contiguousDim = memoryRowMajor ? rank - 1 : rank - 2;
    unsigned pitchTensorDim = (contiguousDim == rank - 1) ? rank - 2 : rank - 1;

    Location loc = op.getLoc();

    // A row-limit mask can become this prefetch's dynamic base_height
    // instead of a per-subtile predicate, so decide this before
    // `maskAxisInfo` below treats the prefetch as masked.
    std::optional<RowLimit> rowLimit = matchPrefetchRowLimitMask(
        op, tensorShape, contiguousDim, pitchTensorDim, rewriter);

    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(tensorOfPointers.getEncoding())
            .toLinearLayout(tensorShape);
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");

    auto ptrType = cast<PointerType>(tensorOfPointers.getElementType());
    Type eltTy = getTypeConverter()->convertType(ptrType.getPointeeType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();

    // Get the maximum tile shapes for the given mask constancy. Skipped for
    // a row-limit mask: its bound is handled via base_height below, not by
    // clamping the tile.
    AxisInfo *maskAxisInfo = nullptr;
    if (op.getMask() && !rowLimit) {
      maskAxisInfo =
          const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
              .getAxisInfo(op.getMask());
    }

    auto m = op->template getParentOfType<mlir::ModuleOp>();
    bool isPrefetch256BSupported =
        m->hasAttr(TritonIntelGPUDialect::getSupportPrefetch256BAttrName());
    auto getTileSize = [&]() {
      return getBlockIOPrefetchTileSize(llEncoding.value(), contiguousDim,
                                        elemSizeInBits, maskAxisInfo,
                                        isPrefetch256BSupported);
    };
    BlockIOTileSizeInfo sizeInfo = getTileSize();
    if (!sizeInfo.isValid())
      return failure();
    // base_height only bounds the tile's pitch dim. matchRowLimitMask assumed
    // the conventional pitch dim, but for rank > 2 the tile's actual one can
    // land on a batch dim, so a mismatch would apply the bound to the wrong
    // dimension. Fall back to the per-subtile mask path, redoing tile
    // selection with the mask's real axis info.
    if (rowLimit &&
        rowLimit->boundedDim !=
            (sizeInfo.transpose ? sizeInfo.colDim : sizeInfo.rowDim)) {
      rowLimit = std::nullopt;
      maskAxisInfo =
          const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
              .getAxisInfo(op.getMask());
      sizeInfo = getTileSize();
      if (!sizeInfo.isValid())
        return failure();
    }
    auto [tileHeight, tileWidth, numPackedVals, vBlocks, rowDim, colDim,
          isTransposeRequired, _, regPackedBases] = std::move(sizeInfo);
    unsigned packedElemSizeInBits = elemSizeInBits * numPackedVals;

    auto b = TritonLLVMOpBuilder(loc, rewriter);

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();

    // Get the LLVM values for pointers
    SmallVector<Value> ptrElems = unpackLLElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElems;
    // A row-limit mask is handled via base_height; its elements are unused,
    // except for the batch-dims `extraPred` ANDed into each message.
    if (rowLimit && rowLimit->extraPred) {
      maskElems = unpackLLElements(loc, rowLimit->extraPred, rewriter);
      if (rowLimit->extraPredTy.getShape() != tensorShape)
        maskElems = broadcastPredElems(
            maskElems, rowLimit->extraPredTy,
            RankedTensorType::get(tensorShape, rewriter.getI1Type(),
                                  tensorOfPointers.getEncoding()));
    } else if (llMask && !rowLimit)
      maskElems = unpackLLElements(loc, llMask, rewriter);

    unsigned pitchDim = isTransposeRequired ? colDim : rowDim;
    Value rowStrideInBytes =
        getPitch(rewriter, op.getPtr(), elemSizeInBits, pitchDim);
    if (!rowStrideInBytes) {
      // No constant pitch: a prefetch may use a runtime stride. The full row
      // width is the contiguous tensor dimension.
      int64_t fullRowElems = tensorShape[rowDim];
      rowStrideInBytes = getRuntimePitch(rewriter, op.getPtr(), elemSizeInBits,
                                         pitchDim, fullRowElems);
    }
    if (mode && !rowStrideInBytes)
      return failure();

    // If the stride is 0, we want to load only the first row. For a
    // row-limit mask, the computed row-limit height replaces this; the loop
    // below adjusts it per message.
    int64_t stride = getStride(op.getPtr(), pitchDim);
    Value baseHeight =
        rowLimit ? computeRowLimitHeight(rewriter, loc, rowLimit->bound,
                                         rowLimit->rowBase, rowLimit->rowExtent)
                 : b.i32_val(stride == 0 ? 1 : tileHeight);
    Value baseWidth =
        b.i32_val(vBlocks * tileWidth * (packedElemSizeInBits / 8));

    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());
    unsigned numElemsPerPrefetch =
        mlir::ceil((unsigned)tileWidth * tileHeight * numPackedVals * vBlocks,
                   threadsPerWarp);
    int64_t numElems = getTotalElemsPerThread(tensorOfPointers);

    MLIRContext *ctx = op->getContext();
    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");
    assert(regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    std::vector<std::vector<int>> bases(regPackedBases->size());
    llvm::transform(*regPackedBases, bases.begin(),
                    [&](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, llEncoding->getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);

    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                        /*upperBound=*/nullptr));

    Intrinsic blockIO1D;
    if (use1DBlockIO) {
      blockIO1D =
          GenISA<llvm::GenISAIntrinsic::ID::GenISA_LSCSimdBlockPrefetch>(
              rewriter,
              mlir::LLVM::LLVMPointerType::get(
                  ctx, TritonGEN::TritonGENMemorySpace::kCrossWorkgroup));
    }

    static constexpr unsigned MIN_BASE_WIDTH_BYTES = 64;
    for (size_t elemIdx = 0; elemIdx < numElems;
         elemIdx += numElemsPerPrefetch) {
      unsigned registerIdx = regMapping.apply({{kRegister, elemIdx}})[0].second;

      // Need to apply the linear layout to get the offsets to the base of the
      // block pointer.
      // TODO: add annotation uniform to the offsets. Make sure the IGC detect
      // the offsets as uniform.
      auto offsets = applyLinearLayout(loc, rewriter, *llEncoding,
                                       {{kRegister, b.i32_val(registerIdx)},
                                        {kLane, b.i32_val(0)},
                                        {kWarp, warpId},
                                        {kBlock, b.i32_val(0)}});

      // Use the top-left address of the block to load the data.
      Value addrElem = ptrElems[registerIdx];
      Value offsetX, offsetY;
      Value adjustedBaseWidth = baseWidth;
      Value pred;

      addrElem = targetInfo.shuffleIdx(rewriter, loc, addrElem, 0);

      // Use the top-left address and mask of the block to load the data.
      // (The first value referred to by the registerIdx.)
      Value messageBaseHeight = baseHeight;
      if (rowLimit) {
        // Relative to the tile's first row; a message starting partway in
        // must subtract its own row offset. If nothing is valid, push it
        // out of bounds via offsetY instead of base_height 0, which would
        // underflow the GenISA `base_height - 1` encoding.
        Value rowOffset = offsets[pitchDim].second;
        Value localHeight = b.sub(baseHeight, rowOffset);
        Value isValid = b.icmp_sgt(localHeight, b.i32_val(0));
        messageBaseHeight = b.smax(localHeight, b.i32_val(1));
        // The extra loop-drain guard (if any) still gates the message too.
        pred = rowLimit->extraGuard ? b.and_(isValid, rowLimit->extraGuard)
                                    : isValid;
        if (rowLimit->extraPred)
          pred = b.and_(pred, targetInfo.shuffleIdx(rewriter, loc,
                                                    maskElems[registerIdx], 0));
      } else if (maskElems.size()) {
        pred = targetInfo.shuffleIdx(rewriter, loc, maskElems[registerIdx], 0);
      }

      assert(numPackedVals > 0 && "numPackedVals should be greater than zero.");

      if (use1DBlockIO) {
        blockIO1D(rewriter, loc,
                  {addrElem,
                   /*data size*/ b.i32_val(elemSizeInBits),
                   /*vector size*/ b.i32_val(1),
                   /*cache controls*/
                   b.i32_val(static_cast<int>(
                       mlir::triton::TritonGEN::LoadCacheControl::DEFAULT))});
      } else {
        // Adjust the baseWidth, offsetX and base address use the original base
        // of the BLOCK.
        offsetX = offsets[isTransposeRequired ? rowDim : colDim].second;
        offsetY = b.i32_val(0);
        Value negativeOffsetX = b.sub(b.i32_val(0), offsetX);
        addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, negativeOffsetX);
        // The offset is in number of original elements. So we need to scale it
        // by element bytes size.
        adjustedBaseWidth =
            b.add(baseWidth, b.mul(offsetX, b.i32_val(elemSizeInBits / 8)));
        adjustedBaseWidth =
            b.umax(adjustedBaseWidth, b.i32_val(MIN_BASE_WIDTH_BYTES));
      }

      if (pred) {
        // We leverage the GPU block I/O hardware out-of-bound protection
        // feature by setting the offset to an invalid value when 'pred'
        // is false (the HW will not read out-of-bounds values). Later on,
        // after issuing the 2d block read operation, we will select the
        // result of the load only if the mask evaluate to true, otherwise
        // we will use 'other'.
        offsetY = b.select(pred, offsetY, messageBaseHeight);
      }

      assert(numPackedVals > 0 && "numPackedVals should be greater than zero.");
      auto newOp = TritonGEN::Matrix2DBlockPrefetchOp::create(
          rewriter, loc,
          /*ptr*/ addrElem,
          /*base_width*/ adjustedBaseWidth,
          /*base_height*/ messageBaseHeight,
          /*base_pitch*/ rowStrideInBytes,
          // offsetX was in terms of original elements. The 2d block io
          // requires offsetX to be in terms of packed elements.
          /*x*/ b.udiv(offsetX, b.i32_val(numPackedVals)),
          /*y*/ offsetY,
          /*elem_size_in_bits*/ packedElemSizeInBits,
          /*tile_width*/ tileWidth,
          /*tile_height*/ tileHeight,
          /*v_blocks*/ vBlocks,
          /*cache_opt*/ prefetchCacheControl(op.getCache()));
      if (failed(newOp.verify())) {
        // delete the op so that the verifier will not abort the pass
        // pipeline later, as we can fail this path and try a different
        // approach.
        rewriter.eraseOp(newOp);
        return failure();
      }
    }

    rewriter.eraseOp(op);
    return success();
  }

  /// Handle prefetch for loads with BlockedEncodingAttr (non-dot).
  /// Follows the same cooperative 2D-block-prefetch pattern as
  /// DescriptorPrefetchOpConversion::rewriteTensorDescriptorPrefetch() but
  /// extracts base/stride from tensor-of-pointers instead of a descriptor.
  LogicalResult
  rewriteCooperativePrefetch(triton::gpu::intel::PrefetchOp op,
                             OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter) const {
    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    if (!blockIOAttr)
      return failure();

    // Masked prefetches can arise from loop-pipeline epilogue predication.
    // `MatmulLoopPipeline::predicateOp` wraps the existing mask with
    // `tt::getPredMask`, which yields either `splat(pred)` (when the prefetch
    // had no prior mask) or `arith.andi(splat(pred), priorMask)` (when it
    // did, e.g. the load had a bounds check). The cooperative path uses a
    // single uniform base pointer plus per-warp offsets and can only honor a
    // uniform (scalar) predicate; the per-element `priorMask` component
    // cannot be applied here. Because a prefetch is a hint (dropping a
    // per-element mask is safe — the HW bounds check on the 2D surface
    // still rejects out-of-surface offsets), we extract any uniform
    // component(s) and AND them into a scalar predicate. If no uniform
    // component can be found (e.g., the mask is purely `arith.cmpi`), bail
    // so the generic path can handle it.
    const bool memoryRowMajor = isMemoryRowMajor(op);
    if (!memoryRowMajor)
      return failure();

    // Collect operands that `AxisInfo` proves are broadcast, descending
    // through `arith.andi` chains (as produced by `tt::getPredMask`).
    // Non-broadcast leaves are dropped — safe for a prefetch hint.
    SmallVector<Value> broadcastOps;
    std::function<void(Value)> collect = [&](Value v) {
      if (isBroadcast(v)) {
        broadcastOps.push_back(v);
        return;
      }
      if (auto andOp = v.getDefiningOp<arith::AndIOp>()) {
        collect(andOp.getLhs());
        collect(andOp.getRhs());
      }
    };

    Value scalarPred;
    if (Value mask = op.getMask()) {
      collect(mask);
      if (broadcastOps.empty())
        return failure();

      // Reduce each broadcast operand to a scalar `i1` (element 0 of the
      // packed LLVM representation — all lanes hold the same value by
      // definition of broadcast constancy) and AND them together.
      auto tb = TritonLLVMOpBuilder(op.getLoc(), rewriter);
      for (Value v : broadcastOps) {
        Value remapped = rewriter.getRemappedValue(v);
        if (!remapped)
          return failure();
        Value scalar;
        if (isa<RankedTensorType>(v.getType())) {
          SmallVector<Value> elems =
              unpackLLElements(op.getLoc(), remapped, rewriter);
          if (elems.empty())
            return failure();
          scalar = elems[0];
        } else {
          scalar = remapped;
        }
        scalarPred = scalarPred ? tb.and_(scalarPred, scalar) : scalar;
      }
    }

    auto tensorOfPointers = dyn_cast<RankedTensorType>(op.getPtr().getType());
    if (!tensorOfPointers)
      return failure();
    unsigned rank = tensorOfPointers.getRank();
    if (rank < 2)
      return failure();

    ArrayRef<int64_t> tensorShape = tensorOfPointers.getShape();
    auto ptrType = cast<PointerType>(tensorOfPointers.getElementType());
    Type elementType = ptrType.getPointeeType();
    Type eltTy = getTypeConverter()->convertType(elementType);
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
    // 2D block prefetch requires byte-addressable element sizes. Sub-byte
    // types (e.g. i1, i4) would trigger division by zero in
    // get2DPrefetchWarpsPerCTA and downstream byte-based math.
    if (elemSizeInBits < 8 || elemSizeInBits % 8 != 0)
      return failure();
    unsigned elemSizeInBytes = elemSizeInBits / 8;

    int numWarps = triton::gpu::lookupNumWarps(op);
    auto m = op->getParentOfType<ModuleOp>();
    bool isPrefetch256BSupported =
        m->hasAttr(TritonIntelGPUDialect::getSupportPrefetch256BAttrName());

    auto [tileHeightInElem, tileWidthInElem, warpsM, warpsN] =
        get2DPrefetchWarpsPerCTA(tensorShape, eltTy, numWarps,
                                 isPrefetch256BSupported);
    auto llEncoding = getPrefetchLinearLayout(
        getContext(), tensorShape, {tileHeightInElem, tileWidthInElem},
        {warpsM, warpsN});

    unsigned tileSizeInElem = tileHeightInElem * tileWidthInElem;
    int64_t totalElems = 1;
    for (auto s : tensorShape)
      totalElems *= s;
    unsigned numTilesPerWarp = totalElems / (tileSizeInElem * numWarps);

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Recover a uniform scalar base pointer from the tensor-of-pointers.
    // The cooperative path relies on a single base with per-warp offsets added
    // later via applyLinearLayout(kWarp=warpId). Using ptrElems[0] would give
    // each warp its register-0 pointer, which already encodes that warp's
    // position — combining it with the warp offset would double-shift the
    // address. Require the tensor-of-pointers to be produced by a chain of
    // `tt.addptr` ending in `tt.splat(%base)` so we can extract the scalar
    // `%base` as the uniform pointer. Otherwise bail out so the generic
    // fallback can handle it.
    Value cur = op.getPtr();
    while (auto addPtrOp = cur.getDefiningOp<triton::AddPtrOp>())
      cur = addPtrOp.getPtr();
    auto splatOp = cur.getDefiningOp<triton::SplatOp>();
    if (!splatOp)
      return failure();
    Value base = rewriter.getRemappedValue(splatOp.getSrc());
    if (!base)
      return failure();

    // Row stride in elements (i64) -- emit2DBlockPrefetchOps converts to bytes.
    int64_t stride = getStride(op.getPtr(), rank - 2);
    if (stride < 0)
      return failure();
    Value rowStride = b.i64_val(stride);

    // Surface dimensions for the 2D block prefetch hardware.
    Value baseWidth;
    Value baseHeight;
    if (stride == 0) {
      // Broadcast row (M == 1): single row, real surface width, inflated pitch
      // (see #7267). baseWidth stays the true extent so HW x-bounds checking is
      // preserved; pitch gets headroom so it stays >= baseWidth after alignment
      // widens baseWidth by up to 63 bytes. With baseHeight == 1, pitch never
      // affects the address, so inflating it is free.
      constexpr int64_t MIN_PITCH = 64;
      constexpr int64_t ALIGNMENT_HEADROOM = 64;
      int64_t surfaceWidthElems = tensorShape[rank - 1];
      int64_t surfaceWidthBytes =
          surfaceWidthElems * static_cast<int64_t>(elemSizeInBytes);
      baseWidth = b.i64_val(surfaceWidthElems);
      int64_t pitchBytes =
          std::max<int64_t>(MIN_PITCH, surfaceWidthBytes + ALIGNMENT_HEADROOM);
      pitchBytes = (pitchBytes + 15) & ~15;
      rowStride = b.i64_val(pitchBytes / elemSizeInBytes);
      baseHeight = b.i64_val(1);
    } else {
      // baseWidth is the row stride (surface width); baseHeight is the full
      // tensor height so HW bounds checking spans the whole surface.
      baseWidth = b.i64_val(stride);
      baseHeight = b.i64_val(tensorShape[rank - 2]);
    }

    // Offsets start at 0; per-warp offsets computed by emit2DBlockPrefetchOps.
    Value offsetBaseX = b.i32_val(0);
    Value offsetBaseY = b.i32_val(0);

    // Prepare extra-dim strides (bytes, i64) and base offsets (i32) for
    // rank > 2. Silently substituting 0 for an unknown/negative stride
    // would synthesize aliasing addresses across outer-dim slices (all
    // slices would prefetch the same (x,y) surface), so bail out instead.
    SmallVector<Value> extraDimStrides, extraDimBaseOffsets;
    for (unsigned d = 0; d < rank - 2; ++d) {
      int64_t dimStride = getStride(op.getPtr(), d);
      if (dimStride <= 0)
        return failure();
      extraDimStrides.push_back(
          b.i64_val(dimStride * static_cast<int64_t>(elemSizeInBytes)));
      extraDimBaseOffsets.push_back(b.i32_val(0));
    }

    return emit2DBlockPrefetchOps(
        op, rewriter, loc, base, baseWidth, baseHeight, rowStride, offsetBaseX,
        offsetBaseY, eltTy, tileWidthInElem, tileHeightInElem, numTilesPerWarp,
        tileSizeInElem, llEncoding, rank, extraDimStrides, extraDimBaseOffsets,
        scalarPred, prefetchCacheControl(op.getCache()));
  }
};

struct DescriptorPrefetchOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<
          triton::gpu::intel::DescriptorPrefetchOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::gpu::intel::DescriptorPrefetchOp>::
      ConvertTritonGPUOpToLLVMPattern;

  DescriptorPrefetchOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<
            triton::gpu::intel::DescriptorPrefetchOp>(converter, benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::gpu::intel::DescriptorPrefetchOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    LogicalResult res = rewriteTensorDescriptorPrefetch(op, adaptor, rewriter);

    // FIXME: the prefetch lowering code should never fail. Currently it does in
    // some cases. We should address those cases instead of removing the
    // prefetch operation.
    if (failed(res)) {
      op.emitWarning("Descriptor prefetch operation could not be converted to "
                     "LLVM. The operation was erased.");
      rewriter.eraseOp(op);
    }

    return success();
  }

  LogicalResult
  rewriteTensorDescriptorPrefetch(triton::gpu::intel::DescriptorPrefetchOp op,
                                  OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const {
    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    if (!blockIOAttr) {
      rewriter.eraseOp(op);
      return success();
    }

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Extract the tensor type from the TensorDescType.
    // Unlike PrefetchOp which gets its type from PointerType::getPointeeType(),
    // DescriptorPrefetchOp gets it from TensorDescType::getBlockType().
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    RankedTensorType tensorType = descType.getBlockType();
    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    const ArrayRef<int64_t> shapeRef = tensorType.getShape();
    SmallVector<int64_t> tensorShape{shapeRef.begin(), shapeRef.end()};

    // TODO: Revisit when TensorDescriptor supports column-major layout.
    // Currently, TensorDescriptor is always row major.

    unsigned numWarps = triton::gpu::lookupNumWarps(op);

    auto m = op->getParentOfType<ModuleOp>();
    bool isPrefetch256BSupported =
        m->hasAttr(TritonIntelGPUDialect::getSupportPrefetch256BAttrName());

    auto [tileHeightInElem, tileWidthInElem, warpsM, warpsN] =
        get2DPrefetchWarpsPerCTA(tensorShape, eltTy, numWarps,
                                 isPrefetch256BSupported);
    auto llEncoding = getPrefetchLinearLayout(
        getContext(), tensorShape, {tileHeightInElem, tileWidthInElem},
        {warpsM, warpsN});

    unsigned tileSizeInElem = tileHeightInElem * tileWidthInElem;
    int64_t totalElems = 1;
    for (auto s : tensorShape)
      totalElems *= s;
    unsigned numTilesPerWarp = totalElems / (tileSizeInElem * numWarps);

    // Unpack the tensor descriptor struct.
    unsigned rank = tensorType.getRank();
    unsigned rowIdx = rank - 2, colIdx = rank - 1;
    DescriptorFields desc =
        unpackDescriptor(adaptor.getDesc(), rank, loc, rewriter);

    // Get base width and height from the descriptor shape fields.
    // TODO: baseWidth/baseHeight come from the MakeTensorDescOp shape operands
    // which represent the bounds of the underlying memory, not the tile shape
    // (set by MakeTensorDescOp). Verify this is consistent.
    Value baseWidth = desc.shapes[colIdx];
    Value baseHeight = desc.shapes[rowIdx];
    Value rowStride = desc.strides[rowIdx];

    // Get offset bases from the indices operand.
    // For tensor descriptors, indices are supplied explicitly via the op
    // (unlike block pointers where offsets are embedded in the struct).
    ValueRange indices = adaptor.getIndices();
    assert(indices.size() == rank &&
           "Expected indices count to match tensor rank");
    Value offsetBaseY = indices[rowIdx]; // row offset
    Value offsetBaseX = indices[colIdx]; // col offset

    // Prepare extra-dim strides (in bytes, i64) and base offsets (i32) for
    // dimensions beyond the inner 2.
    unsigned elemSizeInBytes = eltTy.getIntOrFloatBitWidth() / 8;
    SmallVector<Value> extraDimStrides, extraDimBaseOffsets;
    for (unsigned d = 0; d < rank - 2; ++d) {
      extraDimStrides.push_back(
          b.mul(desc.strides[d], b.i64_val(elemSizeInBytes)));
      extraDimBaseOffsets.push_back(indices[d]);
    }

    // Emit the 2D block prefetch operations.
    return emit2DBlockPrefetchOps(
        op, rewriter, loc, desc.base, baseWidth, baseHeight, rowStride,
        offsetBaseX, offsetBaseY, eltTy, tileWidthInElem, tileHeightInElem,
        numTilesPerWarp, tileSizeInElem, llEncoding, rank, extraDimStrides,
        extraDimBaseOffsets, /*scalarPred=*/Value{},
        prefetchCacheControl(op.getCache()));
  }
};

struct DescriptorGatherPrefetchOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<
          triton::gpu::intel::DescriptorGatherPrefetchOp>,
      public DescriptorGatherIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::gpu::intel::DescriptorGatherPrefetchOp>::
      ConvertTritonGPUOpToLLVMPattern;

  DescriptorGatherPrefetchOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<
            triton::gpu::intel::DescriptorGatherPrefetchOp>(converter, benefit),
        DescriptorGatherIOConversionBase(targetInfo, axisAnalysisPass,
                                         strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::gpu::intel::DescriptorGatherPrefetchOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    LogicalResult res =
        rewriteTensorDescriptorGatherPrefetch(op, adaptor, rewriter);

    // Mirror DescriptorPrefetchOpConversion: prefetch is a hint, so if we can't
    // lower it, erase it instead of failing the whole pipeline.
    if (failed(res)) {
      op.emitWarning("Descriptor gather prefetch operation could not be "
                     "converted to LLVM. "
                     "The operation was erased.");
      rewriter.eraseOp(op);
    }

    return success();
  }

private:
  LogicalResult rewriteTensorDescriptorGatherPrefetch(
      triton::gpu::intel::DescriptorGatherPrefetchOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();

    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    if (!blockIOAttr) {
      return failure();
    }
    assert(symbolizeBlockIOMode(cast<StringAttr>(blockIOAttr).getValue()) ==
               BlockIOMode::RowMajor &&
           "TDESC gather has to be row_major");

    // Unpack descriptor and figure out element type / rank.
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    RankedTensorType descTensorType = descType.getBlockType();
    unsigned descRank = descTensorType.getRank();

    RankedTensorType refType = descTensorType;
    Type eltTy = typeConverter->convertType(refType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
    unsigned blockWidth = refType.getShape()[descRank - 1];
    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());
    unsigned prefetchBitsNumTotal =
        std::min(blockWidth * elemSizeInBits, MAX_1D_BLOCK_IO_BITS_NUM);
    unsigned prefetchBitsNum =
        std::min(prefetchBitsNumTotal / threadsPerWarp, 32u);
    unsigned prefetchVecSize =
        (prefetchBitsNumTotal / threadsPerWarp) / prefetchBitsNum;
    unsigned prefetchOpsNumPerRow =
        (blockWidth * elemSizeInBits) / prefetchBitsNumTotal;
    // llvm::outs() << "johnlu blockWidth:" << blockWidth << "\n";
    // llvm::outs() << "johnlu elemSizeInBits:" << elemSizeInBits << "\n";
    // llvm::outs() << "johnlu threadsPerWarp:" << threadsPerWarp << "\n";
    // llvm::outs() << "johnlu prefetchBitsNum:" << prefetchBitsNum << "\n";
    // llvm::outs() << "johnlu prefetchVecSize:" << prefetchVecSize << "\n";
    // llvm::outs() << "johnlu prefetchOpsNumPerRow:" << prefetchOpsNumPerRow <<
    // "\n";

    auto offsetXType = dyn_cast<RankedTensorType>(op.getXOffsets().getType());
    auto encoding = offsetXType.getEncoding();
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            offsetXType.getShape());
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");
    // llvm::outs() << "johnlu encoding:" << encoding << "\n";
    // llvm::outs() << "johnlu llEncoding: " << llEncoding << "\n";

    const LinearLayout::BasesT &bases = llEncoding->getBases();
    auto getBase = [&](const std::string &inDim) {
      for (const auto &base : bases) {
        StringAttr attr = base.first;
        if (attr.getValue().compare(inDim) == 0)
          return base.second;
      }
      llvm_unreachable(("Could not find the input dim:" + inDim +
                        ", on the ll:" + llEncoding->toString())
                           .c_str());
    };
    const auto &warpBases = getBase("warp");
    std::vector<std::vector<int>> warpMappingBases(warpBases.size());
    const auto &regBases = getBase("register");
    unsigned prefetchRowsNum = 0x1 << regBases.size();
    int numWarpsM = 1, numWarpsN = 1;

    static const bool useCoorpPrefetch =
        tools::getBoolEnv("TRITON_INTEL_ENABLE_COORP_GATHER_PREFETCH");

    for (size_t i = 0; i < warpBases.size(); i++) {
      if (warpBases[i][/*row dim*/ 0] == 0) {
        if (useCoorpPrefetch & (numWarpsM < prefetchRowsNum)) {
          warpMappingBases[i] = {numWarpsM, 0};
          numWarpsM <<= 1;
          continue;
        } else if (numWarpsN < prefetchOpsNumPerRow) {
          warpMappingBases[i] = {numWarpsN, 0};
          numWarpsN <<= 1;
          continue;
        }
      }

      warpMappingBases[i] = {0, 0};
    }
    StringAttr kWarp = str_attr("warp");
    LinearLayout warpMapping(
        {{kWarp, warpMappingBases}},
        {{str_attr("dim0"), numWarpsM}, {str_attr("dim1"), numWarpsN}},
        /*requireSurjective=*/false);
    // llvm::outs() << "johnlu warpMapping: " << warpMapping << "\n";

    unsigned prefetchRowsNumPerWarp =
        mlir::ceil(prefetchRowsNum, (unsigned)numWarpsM);
    unsigned prefetchColsNumPerWarp =
        mlir::ceil(prefetchOpsNumPerRow, (unsigned)numWarpsN);
    // llvm::outs() << "johnlu numWarpsM: " << numWarpsM << "\n";
    // llvm::outs() << "johnlu numWarpsN: " << numWarpsN << "\n";
    // llvm::outs() << "johnlu prefetchRowsNumPerWarp: " <<
    // prefetchRowsNumPerWarp << "\n"; llvm::outs() << "johnlu
    // prefetchColsNumPerWarp: " << prefetchColsNumPerWarp << "\n";

    SmallVector<Value> offsetsX =
        unpackLLElements(loc, adaptor.getXOffsets(), rewriter);
    VectorType offsetXVecType = vec_ty(offsetsX[0].getType(), offsetsX.size());
    Value offsetXVec = b.undef(offsetXVecType);
    if (useCoorpPrefetch) {
      for (size_t i = 0; i < offsetsX.size(); i++) {
        Value indexVal =
            LLVM::createIndexConstant(rewriter, loc, typeConverter, i);
        offsetXVec = b.insert_element(offsetXVec, offsetsX[i], indexVal);
      }
    }
    DescriptorFields desc =
        unpackDescriptor(adaptor.getDesc(), descRank, loc, rewriter);
    Value baseAddress = desc.base;

    Intrinsic blockIO1D =
        GenISA<llvm::GenISAIntrinsic::ID::GenISA_LSCSimdBlockPrefetch>(
            rewriter,
            mlir::LLVM::LLVMPointerType::get(
                ctx, TritonGEN::TritonGENMemorySpace::kCrossWorkgroup));
    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                        /*upperBound=*/nullptr));
    for (size_t row = 0; row < prefetchRowsNumPerWarp; row++) {
      Value addrElem = targetInfo.shuffleIdx(rewriter, loc, baseAddress, 0);
      // update offset X.
      auto offsets =
          applyLinearLayout(loc, rewriter, warpMapping, {{kWarp, warpId}});
      Value offsetX;
      if (useCoorpPrefetch) {
        Value offsetXIdx = b.add(offsets[0].second, b.i32_val(row * numWarpsM));
        offsetX = b.zext(int_ty(64), b.extract_element(offsetXVec, offsetXIdx));
      } else {
        offsetX = b.zext(int_ty(64), offsetsX[row]);
      }

      Value rowPred = b.icmp_ult(offsetX, desc.shapes[/*row dim*/ 0]);
      Value offsetXStrided = b.mul(offsetX, desc.strides[/*row dim*/ 0]);
      addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, offsetXStrided);
      // update offset Y.
      Value offsetY =
          b.mul(offsets[1].second,
                b.i32_val(prefetchBitsNum * prefetchVecSize / elemSizeInBits));
      Value rowAddress = addrElem;
      unsigned prefetchElems =
          prefetchBitsNum * prefetchVecSize * threadsPerWarp / elemSizeInBits;
      for (size_t col = 0; col < prefetchColsNumPerWarp; col++) {
        Value colOffset =
            b.add(b.sext(i64_ty, adaptor.getYOffset()),
                  b.add(b.zext(i64_ty, offsetY),
                        b.i64_val(col * numWarpsN * prefetchBitsNum *
                                  prefetchVecSize / elemSizeInBits)));
        // Prefetch has no per-element mask: skip partially out-of-bounds
        // blocks.
        Value colEnd = b.add(colOffset, b.i64_val(prefetchElems));
        Value pred =
            b.and_(rowPred, b.and_(b.icmp_ult(colOffset, desc.shapes[1]),
                                   b.icmp_ule(colEnd, desc.shapes[1])));
        addrElem = b.gep(ptr_ty(ctx, 1), eltTy, rowAddress, colOffset);
        addrElem = b.bitcast(addrElem, ptr_ty(ctx, 1 /*global*/));
        auto createLoadWithAttrs = [&]() {
          blockIO1D(
              rewriter, loc,
              {addrElem,
               /*data size*/ b.i32_val(get1DBlockIODataSize(prefetchBitsNum)),
               /*vector size*/
               b.i32_val(get1DBlockIOVectorSize(prefetchVecSize)),
               /*cache controls*/
               // Temporary CRI experiment: L1C_L2C_L3C.
               b.i32_val(25)});
          return SmallVector<Value>{};
        };

        Block &endBlock = LLVM::intel::createPredicatedBlock(
            rewriter, loc, pred, createLoadWithAttrs);
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct LoadOpToBlockIOConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::LoadOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::LoadOp>::ConvertTritonGPUOpToLLVMPattern;

  using ValueTable = std::map<std::pair<int, int>, Value>;

  LoadOpToBlockIOConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::LoadOp>(converter, benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isBlockIOCandidate(op))
      return failure();

    bool oneMatrixPerLoadForBT =
        op->hasAttr(triton::gpu::intel::TritonIntelGPUDialect::
                        getOneMatrixPerLoadAttrName());

    // Get the max tile shape supported by the layout.
    Type resultType = op.getType();
    auto tensorType = cast<RankedTensorType>(resultType);
    Attribute encoding = tensorType.getEncoding();
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorType.getShape());
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");

    // TODO: use the axis info to general the handling for both regular pointer
    // and block pointer.
    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    auto mode = symbolizeBlockIOMode(cast<StringAttr>(blockIOAttr).getValue());
    const unsigned rank = tensorType.getRank();
    bool use1DBlockIO = true;
    unsigned contiguousDim;
    if (mode) {
      const bool memoryRowMajor = isMemoryRowMajor(op);
      contiguousDim = memoryRowMajor ? rank - 1 : rank - 2;
      use1DBlockIO = false;
    } else {
      // 1d block IO.
      auto value = cast<StringAttr>(blockIOAttr).getValue();
      contiguousDim = atoi(value.data());
    }
    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();

    // Get the maximum tile shapes for the given mask constancy.
    AxisInfo *maskAxisInfo = nullptr;
    if (op.getMask()) {
      maskAxisInfo =
          const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
              .getAxisInfo(op.getMask());
    }
    BlockIOTileSizeInfo sizeInfo = BlockIOTileSizeInfo::unknown();
    auto blockedEnc = dyn_cast<BlockedEncodingAttr>(encoding);
    bool has1DReshapeStride =
        op->hasAttr(TritonIntelGPUDialect::getBlockIOStrideAttrName());
    if (has1DReshapeStride && blockedEnc && rank == 2) {
      // For loads annotated by the 1D->2D reshape, the explicit load encoding
      // has sizePerThread=[H/warps, 1], threadsPerWarp=[1, tpw]. This matches
      // 2D block load HW delivery (lane k = col k, registers = rows).
      unsigned numWarpsRow = blockedEnc.getWarpsPerCTA()[0];
      int height = tensorType.getDimSize(0) / numWarpsRow;
      int width = tensorType.getDimSize(rank - 1);
      auto *ctx = rewriter.getContext();
      StringAttr kRegister = str_attr("register");
      unsigned regDimSize = llEncoding->getInDimSize(kRegister);
      SetVector<unsigned> regPackBases;
      for (unsigned i = 1; i < regDimSize; i <<= 1)
        regPackBases.insert(i);
      sizeInfo =
          BlockIOTileSizeInfo(height, width, /*numElemPerPackedVal=*/1,
                              /*vBlocks=*/1, /*rowDim=*/0,
                              /*colDim=*/rank - 1, /*vnni=*/false,
                              /*transpose=*/false, std::move(regPackBases));
    } else {
      AxisInfo *ptrAxisInfo =
          const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
              .getAxisInfo(op.getPtr());
      // sizeInfo = getBlockIOLoadTileSize(
      //     llEncoding.value(), contiguousDim, elemSizeInBits, ptrAxisInfo,
      //     maskAxisInfo, oneMatrixPerLoadForBT);
      sizeInfo = getBlockIOLoadTileSize(llEncoding.value(), contiguousDim,
                                        elemSizeInBits, maskAxisInfo,
                                        oneMatrixPerLoadForBT);
    }
    if (!sizeInfo.isValid())
      return failure();
    // Extract members to regular variables for C++17 compatibility
    // (capturing structured bindings in lambdas requires C++20)
    int tileHeight = sizeInfo.tileHeight;
    int tileWidth = sizeInfo.tileWidth;
    int numPackedVals = sizeInfo.numElemPerPackedVal;
    int vBlocks = sizeInfo.vBlocks;
    int rowDim = sizeInfo.rowDim;
    int colDim = sizeInfo.colDim;
    bool isTransposeRequired = sizeInfo.transpose;
    std::optional<SetVector<unsigned>> regPackedBases =
        std::move(sizeInfo.regPackedBases);

#ifdef PRINT_DEBUG
    llvm::outs() << "johnlu the tileHeight " << tileHeight << "\n";
    llvm::outs() << "johnlu the tileWidth " << tileWidth << "\n";
    llvm::outs() << "johnlu the numPackedVals " << numPackedVals << "\n";
    llvm::outs() << "johnlu the vBlocks " << vBlocks << "\n";
    llvm::outs() << "johnlu the rowDim " << rowDim << "\n";
    llvm::outs() << "johnlu the colDim " << colDim << "\n";
    llvm::outs() << "johnlu the trans " << isTransposeRequired << "\n";
    llvm::outs() << "johnlu the vnni " << useVNNIFormat << "\n";
    llvm::outs() << "johnlu the register index: [";
    for (auto &it : *regPackedBases) {
      llvm::outs() << it << " ";
    }
    llvm::outs() << "]\n";
#endif

    unsigned packedElemSizeInBits = elemSizeInBits * numPackedVals;
    if (!check2DBlockAddressPayloadRestriction(packedElemSizeInBits, tileWidth))
      return failure();

    // 2D block load supports 64 bytes per row at most.
    constexpr int MAX_WIDTH = 64;
    unsigned totalBytesPerRowPerMatrix = tileWidth * packedElemSizeInBits / 8;
    if (totalBytesPerRowPerMatrix > MAX_WIDTH)
      return failure();

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());

    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");
    assert(regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    std::vector<std::vector<int>> bases(regPackedBases->size());
    llvm::transform(*regPackedBases, bases.begin(),
                    [&](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, llEncoding->getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);

    // Get the LLVM values for pointers
    Value ptr = op.getPtr();
    Value llPtr = adaptor.getPtr();
    unsigned numElems = getTotalElemsPerThread(resultType);
    SmallVector<Value> ptrElems =
        unpackLLElements(ptr.getLoc(), llPtr, rewriter);
    assert(ptrElems.size() == numElems &&
           "the number of pointer values is not matched with the number of "
           "elements");

    SmallVector<Value> maskElems;
    Value llMask = adaptor.getMask();

    // Get the LLVM values for mask
    if (llMask) {
      Value mask = op.getMask();
      maskElems = unpackLLElements(loc, llMask, rewriter);
      assert(maskElems.size() == numElems &&
             "the number of mask values is not matched with the number of "
             "elements");
    }

    // Get the LLVM values for other
    Value other = op.getOther();
    SmallVector<Value> otherElems;
    Value llOther = adaptor.getOther();
    DenseElementsAttr constAttr;
    if (other) {
      if (matchPattern(other, m_Constant(&constAttr)) && constAttr.isSplat()) {
        Type elemTy = constAttr.getElementType();
        auto handleSplatValue = [&](auto splatVal) {
          if (!splatVal.isZero()) {
            otherElems = SmallVector<Value>(
                numElems,
                LLVM::ConstantOp::create(rewriter, loc, elemTy, splatVal));
          }
        };

        TypeSwitch<mlir::Type>(elemTy)
            .Case<FloatType>([&](FloatType) {
              handleSplatValue(constAttr.getSplatValue<APFloat>());
            })
            .Case<IntegerType>([&](IntegerType) {
              handleSplatValue(constAttr.getSplatValue<APInt>());
            });
      } else {
        otherElems = unpackLLElements(loc, llOther, rewriter);
      }
    }

    int64_t numElemsPerLoad = mlir::ceil(
        tileHeight * tileWidth * numPackedVals * vBlocks, (int)threadsPerWarp);
    unsigned numValuesPerLoad = mlir::ceil((int)numElemsPerLoad, numPackedVals);
    Type packedType = IntegerType::get(ctx, packedElemSizeInBits);
    Type load2DGenXType = LLVM::getVectorType(packedType, numValuesPerLoad);
    Type unpackedType = LLVM::getVectorType(eltTy, numElemsPerLoad);

    // Use the explicit stride attribute if set by the 1D->2D reshape,
    // otherwise compute pitch from pointer element analysis.
    Value pitch;
    if (auto pitchBytes = getAnnotated1DReshapePitch(op, elemSizeInBits)) {
      pitch = b.i32_val(*pitchBytes);
    } else {
      pitch = getPitch(rewriter, ptr, elemSizeInBits,
                       isTransposeRequired ? colDim : rowDim);
    }
    if (mode && !pitch)
      return failure();

    auto dpasCfg = configureDPASLoadTypes(
        tensorType, eltTy, packedType, load2DGenXType, unpackedType,
        elemSizeInBits, numPackedVals, threadsPerWarp, tileHeight, tileWidth,
        vBlocks, numElemsPerLoad, numValuesPerLoad, isTransposeRequired, ctx);
    Type packedDPASOperandType = dpasCfg.packedDPASOperandType;
    unpackedType = dpasCfg.unpackedType;
    load2DGenXType = dpasCfg.load2DGenXType;
    packedType = dpasCfg.packedType;
    bool useVNNIFormat = dpasCfg.useVNNIFormat;
    tileHeight = dpasCfg.tileHeight;
    tileWidth = dpasCfg.tileWidth;
    vBlocks = dpasCfg.vBlocks;
    numElemsPerLoad = dpasCfg.numElemsPerLoad;
    numValuesPerLoad = dpasCfg.numValuesPerLoad;

    // If the stride is 0, we want to load only the first row.
    int stride = getStride(ptr, isTransposeRequired ? colDim : rowDim);
    // Only tileWidth == threadsPerWarp/2 is handled in the baseHeight==1 fixup.
    if (stride == 0 && tileHeight > 1 && tileWidth < threadsPerWarp &&
        tileWidth * 2 != threadsPerWarp)
      return failure();
    Value baseHeight = b.i32_val((stride == 0 ? 1 : tileHeight));
    Value baseWidth =
        b.i32_val(vBlocks * tileWidth * (packedElemSizeInBits / 8));

    LinearLayout shuffleMapping =
        LinearLayout::identity1D(numElemsPerLoad, kRegister, kRegister);
    if (isTransposeRequired) {
      auto result = computeTransposeShuffleMapping(
          tensorType, regMapping, numElemsPerLoad, sizeInfo, threadsPerWarp,
          /*hasDPASOperandType=*/!!packedDPASOperandType, ctx);
      if (failed(result))
        return failure();
      shuffleMapping = *result;
    }

    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                        /*upperBound=*/nullptr));

    SmallVector<Value> unpackedLoadedVals(numElems);
#ifdef PRINT_DEBUG
    llvm::outs() << "johnlu shuffleMapping:" << shuffleMapping << "\n";
#endif

    Intrinsic blockIO1D;
    if (use1DBlockIO) {
      blockIO1D = GenISA<llvm::GenISAIntrinsic::ID::GenISA_simdBlockRead>(
          rewriter, load2DGenXType,
          mlir::LLVM::LLVMPointerType::get(
              ctx, TritonGEN::TritonGENMemorySpace::kCrossWorkgroup));
    }

    for (size_t elemIdx = 0; elemIdx < numElems; elemIdx += numElemsPerLoad) {
      unsigned registerIdx = regMapping.apply({{kRegister, elemIdx}})[0].second;

      // Need to apply the linear layout to get the offsets to the base of the
      // block pointer.
      // TODO: add annotation uniform to the offsets. Make sure the IGC detect
      // the offsets as uniform.
      auto offsets = applyLinearLayout(loc, rewriter, *llEncoding,
                                       {{kRegister, b.i32_val(registerIdx)},
                                        {kLane, b.i32_val(0)},
                                        {kWarp, warpId},
                                        {kBlock, b.i32_val(0)}});

      // Use the top-left address of the block to load the data.
      Value addrElem =
          targetInfo.shuffleIdx(rewriter, loc, ptrElems[registerIdx], 0);
      Value adjustedBaseWidth = baseWidth, adjustedBaseHeight = baseHeight;
      Value pred;

      Value offsetX = b.i32_val(0);
      Value offsetY = b.i32_val(0);

      // Use the top-left address and mask of the block to load the data.
      // (The first value referred to by the registerIdx.)
      if (maskElems.size()) {
        pred = targetInfo.shuffleIdx(rewriter, loc, maskElems[registerIdx], 0);
      }

      assert(numPackedVals > 0 && "numPackedVals should be greater than zero.");
      Value ret;
      if (use1DBlockIO) {
        auto create1dLoad = [&]() {
          return SmallVector<Value>{blockIO1D(rewriter, loc, {addrElem})};
        };

        Block &endBlock = LLVM::intel::createPredicatedBlock(
            rewriter, loc, maybeAnd(rewriter, loc, pred, b.i1_val(1)),
            SmallVector<Value, 1>{b.undef(load2DGenXType)}, create1dLoad);
        ret = *endBlock.args_begin();
      } else {

        // Adjust the baseWidth, offsetX and base address use the original base
        // of the BLOCK.
        offsetX = offsets[isTransposeRequired ? rowDim : colDim].second;
        Value negativeOffsetX = b.sub(b.i32_val(0), offsetX);
        addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, negativeOffsetX);
        // The offset is in number of original elements. So we need to scale it
        // by element bytes size.
        adjustedBaseWidth =
            b.add(baseWidth, b.mul(offsetX, b.i32_val(elemSizeInBits / 8)));
        // Use the top-left address and mask of the block to load the data.
        // (The first value referred to by the registerIdx.)
        if (maskElems.size()) {
          pred =
              targetInfo.shuffleIdx(rewriter, loc, maskElems[registerIdx], 0);
        }

        if (pred) {
          // We leverage the GPU block I/O hardware out-of-bound protection
          // feature by setting the offset to an invalid value when 'pred'
          // is false (the HW will not read out-of-bounds values). Later on,
          // after issuing the 2d block read operation, we will select the
          // result of the load only if the mask evaluate to true, otherwise
          // we will use 'other'.
          offsetY = b.select(pred, offsetY, adjustedBaseHeight);
        }

        ret = TritonGEN::Matrix2DBlockLoadOp::create(
            rewriter, loc, load2DGenXType,
            /*ptr*/ addrElem,
            /*base_width*/ adjustedBaseWidth,
            /*base_height*/ adjustedBaseHeight,
            /*base_pitch*/ pitch ? pitch : adjustedBaseWidth,
            // offsetX was in terms of original elements. The 2d block io
            // requires offsetX to be in terms of packed elements.
            /*x*/ b.udiv(offsetX, b.i32_val(numPackedVals)),
            /*y*/ offsetY,
            /*elem_size_in_bits*/ packedElemSizeInBits,
            /*tile_width*/ tileWidth,
            /*tile_height*/ tileHeight,
            /*v_blocks*/ vBlocks,
            /*transpose*/ isTransposeRequired,
            /*vnni_transform*/ !isTransposeRequired && useVNNIFormat);
      }
      // targetInfo.printf(
      //     rewriter,
      //     "johnlu load: warp id: %d, lane id: %d addr %p baseWidth %d "
      //     "baseHeight %d pitch %d offsetX %d offsetY %d packedElemSizeInBits
      //     "
      //     "%d tileWidth %d tileHeight %d vBlocks %d ret %f",
      //     {warpId, laneId, addrElem, baseWidth, baseHeight, pitch, offsetX,
      //      offsetY, b.i32_val(packedElemSizeInBits), b.i32_val(tileWidth),
      //      b.i32_val(tileHeight), b.i32_val(vBlocks),
      //      b.bitcast(ret, unpackedType)});
      {
        // When strides[0] is 0, we only want to load the first row, so we
        // set the base height to be 1. If tile height is bigger than 1,
        // then only the first row contain valid data. To ensure the entire
        // tile is filled with valid data, we must replicate the first row
        // throughout the tile.
        if (auto baseHeightInt =
                mlir::triton::intel::getFoldedConstantValue(baseHeight)) {
          if (baseHeightInt < tileHeight && baseHeightInt == 1) {
            unsigned numIndicesPerMatrix = numValuesPerLoad / vBlocks;
            SmallVector<int32_t> shuffleIndices(numValuesPerLoad);

            // Create a vector to store the data of the first index of each
            // matrix.
            VectorType vecTy = vec_ty(packedType, vBlocks);
            Value firstIndexVec = b.undef(vecTy);

            for (unsigned valueIndex = 0; valueIndex < numValuesPerLoad;
                 ++valueIndex) {
              unsigned firstIndexVecIdx = valueIndex / numIndicesPerMatrix;
              // Handle case where an index spans two rows.
              if (valueIndex % numIndicesPerMatrix == 0) {
                Value oldVal = b.extract_element(ret, b.i32_val(valueIndex));
                Value newVal = oldVal;
                if (tileWidth < threadsPerWarp) {
                  assert(tileWidth * 2 == threadsPerWarp &&
                         "Expecting tileWidth to be 2x threadsPerWarp");
                  Value threadId = getThreadId(rewriter, loc);
                  newVal = targetInfo.shuffleIdx(
                      rewriter, loc, oldVal,
                      b.urem(threadId, b.i32_val(tileWidth)));
                }
                firstIndexVec =
                    b.insert_element(firstIndexVec.getType(), firstIndexVec,
                                     newVal, b.i32_val(firstIndexVecIdx));
              }

              shuffleIndices[valueIndex] = firstIndexVecIdx;
            }
            DenseI32ArrayAttr attr =
                rewriter.getDenseI32ArrayAttr(shuffleIndices);
            ret = LLVM::ShuffleVectorOp::create(rewriter, loc, load2DGenXType,
                                                firstIndexVec, firstIndexVec,
                                                attr);
          }
        }
      }

      unpackBlockLoadResult(ret, unpackedLoadedVals, elemIdx, regMapping,
                            shuffleMapping, packedDPASOperandType, unpackedType,
                            numValuesPerLoad, numPackedVals, pred, otherElems,
                            /*nanMaskElems=*/{}, loc, rewriter, ctx);
    }

    auto typeConverter = getTypeConverter();
    Type llvmResultStructTy = typeConverter->convertType(op.getType());
    Value resultStruct = packLLElements(loc, typeConverter, unpackedLoadedVals,
                                        rewriter, llvmResultStructTy);
    rewriter.replaceOp(op, {resultStruct});

    return success();
  }
};

static void assertDescriptorInnerShapeCompatible(
    Operation *op, ArrayRef<int64_t> descBlockShape,
    ArrayRef<int64_t> tensorShape, bool permuteInnerDims) {
  const size_t descRank = descBlockShape.size();
  const size_t rank = tensorShape.size();
  assert(descRank >= rank && "descriptor rank must be >= tensor rank");
  const size_t rankDelta = descRank - rank;
  for (size_t i = 0; i < rankDelta; ++i) {
    if (descBlockShape[i] != 1) {
      op->emitError() << "rank-reducing descriptor op only supports dropping "
                         "leading dimensions of size 1, but descriptor dim["
                      << i << "] = " << descBlockShape[i];
      llvm_unreachable("rank-reducing descriptor dropped dim mismatch");
    }
  }
  for (size_t i = 0; i < rank; ++i) {
    size_t descDim = rankDelta + i;
    if (permuteInnerDims && rank >= 2) {
      if (i == rank - 2)
        descDim = descRank - 1;
      else if (i == rank - 1)
        descDim = descRank - 2;
    }
    if (descBlockShape[descDim] != tensorShape[i]) {
      op->emitError() << "descriptor inner dim[" << i
                      << "] = " << descBlockShape[descDim]
                      << " does not match tensor dim[" << i
                      << "] = " << tensorShape[i];
      llvm_unreachable("rank-reducing descriptor inner shape mismatch");
    }
  }
}

struct DescriptorLoadOpToBlockIOConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::DescriptorLoadOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::DescriptorLoadOp>::ConvertTritonGPUOpToLLVMPattern;

  DescriptorLoadOpToBlockIOConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::DescriptorLoadOp>(converter,
                                                                  benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::DescriptorLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isDescriptorBlockIOCandidate(op))
      return failure();

    // Get padding from the propagated attribute (set by
    // MaterializeBlockPointer).
    PaddingOption padding = PaddingOption::PAD_ZERO;
    if (auto paddingAttr = op->getAttrOfType<triton::PaddingOptionAttr>(
            TritonIntelGPUDialect::getDescPaddingAttrName()))
      padding = paddingAttr.getValue();

    // Result type and encoding setup.
    Type resultType = op.getType();
    auto tensorType = cast<RankedTensorType>(resultType);
    Attribute encoding = tensorType.getEncoding();
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorType.getShape());
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");

    // Read memory layout from block_io attribute (set by
    // MaterializeBlockPointer; column_major set by
    // FuseTransWithDescriptorLoad).
    StringRef blockIOName = TritonIntelGPUDialect::getBlockIOAttrName();
    StringAttr blockIOAttr = op->getAttrOfType<StringAttr>(blockIOName);
    assert(
        blockIOAttr &&
        "block_io attribute required; checked by isDescriptorBlockIOCandidate");
    const unsigned rank = tensorType.getRank();
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    const unsigned descRank = descType.getBlockType().getRank();
    assert(descRank >= rank &&
           "descriptor rank must be >= result rank for descriptor load");
    const unsigned rankDelta = descRank - rank;
    auto mapResultDimToDescDim = [rankDelta](unsigned dim) {
      return dim + rankDelta;
    };
    auto mode = symbolizeBlockIOMode(blockIOAttr.getValue());
    // The ColumnMajor mode means the descriptor load needs to permute
    // the last 2 dim to align the load result type.
    bool permuteDescDim = mode && *mode == BlockIOMode::ColumnMajor;
    assertDescriptorInnerShapeCompatible(op, descType.getBlockType().getShape(),
                                         tensorType.getShape(), permuteDescDim);
    // For the permuted case, the tensor descriptor's dimension space needs to
    // be aligned with the result type. Specifically, the (rank - 1) dimension
    // of the tensor descriptor is mapped to the (rank - 2) dimension of the
    // result type when permuted. Note: The getBlockIOTileSize function expects
    // the input dimension based on the result type, not the tensor descriptor
    // type.
    unsigned contiguousDim = !permuteDescDim ? rank - 1 : rank - 2;

    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();

    // Tile size computation (no mask for descriptors).
    // FIXME: Remove once IGC can split large 2D block loads.
    bool oneMatrixPerLoadForBT =
        op->hasAttr(triton::gpu::intel::TritonIntelGPUDialect::
                        getOneMatrixPerLoadAttrName());
    BlockIOTileSizeInfo sizeInfo = getBlockIOLoadTileSize(
        llEncoding.value(), contiguousDim, elemSizeInBits,
        // /*ptrAxisInfo=*/nullptr,
        /*maskAxisInfo=*/nullptr, oneMatrixPerLoadForBT);
    if (!sizeInfo.isValid())
      return failure();

    // For descriptor loads, the 2D block I/O tile must use only the inner 2
    // dims. Reject if rowDim or colDim falls in a batch dimension.
    int innerDimStart = static_cast<int>(rank - 2);
    if (sizeInfo.rowDim < innerDimStart || sizeInfo.colDim < innerDimStart)
      return failure();

    int tileHeight = sizeInfo.tileHeight;
    int tileWidth = sizeInfo.tileWidth;
    int numPackedVals = sizeInfo.numElemPerPackedVal;
    int vBlocks = sizeInfo.vBlocks;
    int rowDim = sizeInfo.rowDim;
    int colDim = sizeInfo.colDim;
    bool isTransposeRequired = sizeInfo.transpose;
    std::optional<SetVector<unsigned>> regPackedBases =
        std::move(sizeInfo.regPackedBases);

    unsigned packedElemSizeInBits = elemSizeInBits * numPackedVals;
    if (!check2DBlockAddressPayloadRestriction(packedElemSizeInBits, tileWidth))
      return failure();

    // 2D block load supports 64 bytes per row at most.
    constexpr int MAX_WIDTH = 64;
    unsigned totalBytesPerRowPerMatrix = tileWidth * packedElemSizeInBits / 8;
    if (totalBytesPerRowPerMatrix > MAX_WIDTH)
      return failure();

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());

    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");
    assert(regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    std::vector<std::vector<int>> bases(regPackedBases->size());
    llvm::transform(*regPackedBases, bases.begin(),
                    [&](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, llEncoding->getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);

    // Unpack descriptor struct: { shape[rank], stride[rank], base }.
    DescriptorFields desc =
        unpackDescriptor(adaptor.getDesc(), descRank, loc, rewriter);

    const unsigned descRowDim = mapResultDimToDescDim(rowDim);
    const unsigned descColDim = mapResultDimToDescDim(colDim);

    if (permuteDescDim) {
      std::swap(desc.shapes[descRank - 2], desc.shapes[descRank - 1]);
      std::swap(desc.strides[descRank - 2], desc.strides[descRank - 1]);
    }

    // column_major descriptor loads must always produce transposed block I/O
    // (contiguousDim = rank-2 forces transpose in getBlockIOTileSize). If this
    // invariant breaks, the surface parameters below would be incorrect because
    // they index the already-swapped shapes/strides via isTransposeRequired.
    assert((!permuteDescDim || isTransposeRequired) &&
           "column_major descriptor load expects transposed block I/O");

    Value elemBytes = b.i32_val(elemSizeInBits / 8);
    Value surfaceWidth = b.trunc(
        i32_ty, desc.shapes[isTransposeRequired ? descRowDim : descColDim]);
    Value surfaceHeight = b.trunc(
        i32_ty, desc.shapes[isTransposeRequired ? descColDim : descRowDim]);
    Value baseWidth = b.mul(surfaceWidth, elemBytes);
    Value baseHeight = surfaceHeight;
    Value pitch = b.mul(
        b.trunc(i32_ty,
                desc.strides[isTransposeRequired ? descColDim : descRowDim]),
        elemBytes);

    // Base offsets from descriptor load indices.
    // Indices are in descriptor dimension space. When column_major, the result
    // type dimensions are transposed relative to the descriptor, so we swap
    // the indices to align with the result type coordinate system used by
    // the LinearLayout offsets.
    SmallVector<Value> descIndices(adaptor.getIndices().begin(),
                                   adaptor.getIndices().end());
    assert(descIndices.size() == descRank &&
           "descriptor index count must match descriptor rank");
    if (permuteDescDim) {
      // Only swap the inner 2 dims; batch dims stay in place.
      std::swap(descIndices[descRank - 2], descIndices[descRank - 1]);
    }

    // Replicate base pointer for all tiles.
    unsigned numElems = getTotalElemsPerThread(resultType);

    int64_t numElemsPerLoad = mlir::ceil(
        tileHeight * tileWidth * numPackedVals * vBlocks, (int)threadsPerWarp);
    unsigned numValuesPerLoad = mlir::ceil((int)numElemsPerLoad, numPackedVals);
    Type packedType = IntegerType::get(ctx, packedElemSizeInBits);
    Type load2DGenXType = LLVM::getVectorType(packedType, numValuesPerLoad);
    Type unpackedType = LLVM::getVectorType(eltTy, numElemsPerLoad);

    auto dpasCfg = configureDPASLoadTypes(
        tensorType, eltTy, packedType, load2DGenXType, unpackedType,
        elemSizeInBits, numPackedVals, threadsPerWarp, tileHeight, tileWidth,
        vBlocks, numElemsPerLoad, numValuesPerLoad, isTransposeRequired, ctx);
    Type packedDPASOperandType = dpasCfg.packedDPASOperandType;
    unpackedType = dpasCfg.unpackedType;
    load2DGenXType = dpasCfg.load2DGenXType;
    packedType = dpasCfg.packedType;
    bool useVNNIFormat = dpasCfg.useVNNIFormat;
    tileHeight = dpasCfg.tileHeight;
    tileWidth = dpasCfg.tileWidth;
    vBlocks = dpasCfg.vBlocks;
    numElemsPerLoad = dpasCfg.numElemsPerLoad;
    numValuesPerLoad = dpasCfg.numValuesPerLoad;

    LinearLayout shuffleMapping =
        LinearLayout::identity1D(numElemsPerLoad, kRegister, kRegister);
    if (isTransposeRequired) {
      auto result = computeTransposeShuffleMapping(
          tensorType, regMapping, numElemsPerLoad, sizeInfo, threadsPerWarp,
          /*hasDPASOperandType=*/!!packedDPASOperandType, ctx);
      if (failed(result))
        return failure();
      shuffleMapping = *result;
    }

    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                        /*upperBound=*/nullptr));

    // Dimension mapping for offsets.
    // When transpose is required, the row/col assignment to X/Y swaps:
    //   X (block load column offset) maps to the fast-changing dimension.
    //   Y (block load row offset) maps to the slow-changing dimension.
    unsigned blockColIdx = isTransposeRequired ? rowDim : colDim;
    unsigned blockRowIdx = isTransposeRequired ? colDim : rowDim;

    // FIXME: This is a workaround for suboptimal instruction scheduling.
    // Remove once IGC handles the or-expression reassociation correctly
    // (see https://github.com/intel/intel-xpu-backend-for-triton/issues/6540).
    //
    // Pre-apply 64-byte alignment compensation to the base pointer and column
    // offset when the descriptor column index is non-zero. This bakes the
    // alignment adjustment into the column index BEFORE per-tile layout offsets
    // are added, ensuring LLVM builds tile 1's x-coordinate as
    // (tile0_x + delta) rather than (descIndex + delta) + misalign. Without
    // this, LLVM's CSE factors out (descIndex + delta) as a common
    // subexpression shared across different operand loads, producing a
    // suboptimal instruction schedule.
    unsigned descBlockColIdx =
        mapResultDimToDescDim(isTransposeRequired ? rowDim : colDim);
    std::optional<int64_t> descColConst =
        mlir::triton::intel::getFoldedConstantValue(
            descIndices[descBlockColIdx]);
    if (!descColConst || *descColConst != 0) {
      constexpr int64_t ALIGNMENT_MASK = 0x3f;
      Value baseAddr = b.ptrtoint(int_ty(64), desc.base);
      Value alignedBaseAddr = b.and_(baseAddr, b.i64_val(~ALIGNMENT_MASK));
      desc.base = b.inttoptr(ptr_ty(ctx, 1), alignedBaseAddr);
      Value offsetInBytes =
          b.trunc(i32_ty, b.and_(baseAddr, b.i64_val(ALIGNMENT_MASK)));
      Value misalignElems = b.udiv(offsetInBytes, elemBytes);
      baseWidth = b.add(baseWidth, offsetInBytes);
      descIndices[descBlockColIdx] =
          b.add(descIndices[descBlockColIdx], misalignElems);
    }

    // Build NaN masks for PAD_NAN descriptors. The 2D block load hardware
    // zero-pads OOB accesses; for NaN padding we post-select NaN values.
    SmallVector<Value> nanMaskElems;
    if (padding == PaddingOption::PAD_NAN) {
      // Map descriptor shapes/indices to result dimension space.
      SmallVector<Value> resultOffsets(rank), resultShapes(rank);
      for (unsigned i = 0; i < rank; ++i) {
        unsigned descDim = mapResultDimToDescDim(i);
        resultOffsets[i] = descIndices[descDim];
        resultShapes[i] = desc.shapes[descDim];
      }
      nanMaskElems =
          buildNaNMasks(loc, resultOffsets, resultShapes, tensorType, rewriter);
    }

    SmallVector<Value> unpackedLoadedVals(numElems);
    for (size_t elemIdx = 0; elemIdx < numElems; elemIdx += numElemsPerLoad) {
      unsigned registerIdx = regMapping.apply({{kRegister, elemIdx}})[0].second;

      auto offsets = applyLinearLayout(loc, rewriter, *llEncoding,
                                       {{kRegister, b.i32_val(registerIdx)},
                                        {kLane, b.i32_val(0)},
                                        {kWarp, warpId},
                                        {kBlock, b.i32_val(0)}});

      Value addrElem = desc.base;
      Value offsetX, offsetY;
      Value adjustedBaseWidth = baseWidth;
      Value adjustedBaseHeight = baseHeight;

      // Compute per-tile offsets: descriptor indices + linear layout offsets.
      // Boundary check is always enabled for descriptors.
      for (auto [dim, offsetPair] : llvm::enumerate(offsets)) {
        unsigned descDim = mapResultDimToDescDim(dim);
        Value adjustedOffset = b.add(descIndices[descDim], offsetPair.second);
        if (dim == blockRowIdx)
          offsetY = adjustedOffset;
        else if (dim == blockColIdx)
          offsetX = adjustedOffset;
        else {
          // Batch dimensions: fold into base pointer via GEP.
          Value pred; // Unused for descriptors (boundary checking is built-in).
          adjustOtherDimension(adjustedOffset, addrElem, pred, eltTy,
                               desc.strides, desc.shapes, dim,
                               /*hasBoundaryCheck=*/false, loc, rewriter, b);
        }
      }

      assert(numPackedVals > 0 && "numPackedVals should be greater than zero.");
      Value ret = TritonGEN::Matrix2DBlockLoadOp::create(
          rewriter, loc, load2DGenXType,
          /*ptr*/ addrElem,
          /*base_width*/ adjustedBaseWidth,
          /*base_height*/ adjustedBaseHeight,
          /*base_pitch*/ pitch,
          /*x*/ b.udiv(offsetX, b.i32_val(numPackedVals)),
          /*y*/ offsetY,
          /*elem_size_in_bits*/ packedElemSizeInBits,
          /*tile_width*/ tileWidth,
          /*tile_height*/ tileHeight,
          /*v_blocks*/ vBlocks,
          /*transpose*/ isTransposeRequired,
          /*vnni_transform*/ !isTransposeRequired && useVNNIFormat);

      unpackBlockLoadResult(ret, unpackedLoadedVals, elemIdx, regMapping,
                            shuffleMapping, packedDPASOperandType, unpackedType,
                            numValuesPerLoad, numPackedVals,
                            /*pred=*/Value(), /*otherElems=*/{}, nanMaskElems,
                            loc, rewriter, ctx);
    }

    auto typeConverter = getTypeConverter();
    Type llvmResultStructTy = typeConverter->convertType(op.getType());
    Value resultStruct = packLLElements(loc, typeConverter, unpackedLoadedVals,
                                        rewriter, llvmResultStructTy);
    rewriter.replaceOp(op, {resultStruct});

    return success();
  }
};

struct LoadOpConversion : public ConvertOpToLLVMPattern<triton::LoadOp>,
                          public LoadStoreConversionBase {
  using ConvertOpToLLVMPattern<triton::LoadOp>::ConvertOpToLLVMPattern;

  LoadOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::LoadOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  /// Loads a single row of contiguous, word-aligned addresses under a uniform
  /// mask with sub-group block reads under one branch, like the single-row
  /// descriptor loads. Returns the loaded elements, or std::nullopt when the
  /// load must take the gather path.
  std::optional<SmallVector<Value>> lowerToSubGroupBlockRead(
      triton::LoadOp op, ConversionPatternRewriter &rewriter, Type valueElemTy,
      ArrayRef<Value> ptrElems, ArrayRef<Value> maskElems,
      ArrayRef<Value> otherElems) const {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    // This lowering builds global (addrspace 1) addresses only.
    if (!type || op.getIsVolatile() || valueElemTy.isInteger(1) ||
        cast<PointerType>(getElementTypeOrSelf(op.getPtr().getType()))
                .getAddressSpace() != PtrAddrSpace::Global ||
        mlir::triton::intel_env::getBoolEnv(
            "TRITON_INTEL_DISABLE_DESCRIPTOR_SG_BLOCK_READ") ||
        !supportsSubGroupBlockIO(op->getParentOfType<ModuleOp>()))
      return std::nullopt;
    std::optional<SubGroupBlockRead> read = matchSubGroupBlockRead(
        type,
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>()));
    if (!read)
      return std::nullopt;

    auto &axisInfo =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass);
    unsigned dim = type.getRank() - 1;
    AxisInfo *ptrInfo = axisInfo.getAxisInfo(op.getPtr());
    if (!ptrInfo || ptrInfo->getContiguity(dim) < type.getShape()[dim])
      return std::nullopt;
    int64_t ptrDiv = ptrInfo->getDivisibility(dim);
    if ((ptrDiv & -ptrDiv) < read->wordTy.getWidth() / 8)
      return std::nullopt;
    if (op.getMask() && !isBroadcast(op.getMask()))
      return std::nullopt;

    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned numElems = ptrElems.size();
    Type readTy = read->vec == 1 ? Type(read->wordTy)
                                 : Type(vec_ty(read->wordTy, read->vec));
    Type chunkTy = read->chunkElems == 1
                       ? valueElemTy
                       : Type(vec_ty(valueElemTy, read->chunkElems));
    TritonGEN::LoadCacheControl cacheControl = tritonToIntelCacheModifier(op);
    auto emitReads = [&]() {
      SmallVector<Value> vals(numElems);
      for (unsigned g = 0; g < read->numGroups; ++g) {
        unsigned reg0 = g << read->groupShift;
        // FIXME: Remove this workaround once the IGC bug is fixed, see
        // https://github.com/intel/intel-xpu-backend-for-triton/issues/8959.
        // The address is the same in every lane, but IGC can crash on its
        // lane-dependent form, so broadcast lane 0's pointer.
        Value ptr0 = targetInfo.shuffleIdx(rewriter, loc, ptrElems[reg0], 0);
        Value words = TritonGEN::SubGroupBlockReadOp::create(
            rewriter, loc, readTy, ptr0, cacheControl);
        for (unsigned j = 0; j < read->vec; ++j) {
          Value word = read->vec == 1 ? words
                                      : b.extract_element(read->wordTy, words,
                                                          b.i32_val(j));
          Value chunk = b.bitcast(word, chunkTy);
          unsigned reg = reg0 + j * read->chunkElems;
          for (unsigned s = 0; s < read->chunkElems; ++s)
            vals[reg + s] =
                read->chunkElems == 1
                    ? chunk
                    : b.extract_element(valueElemTy, chunk, b.i32_val(s));
        }
      }
      return vals;
    };
    if (maskElems.empty())
      return emitReads();
    SmallVector<Value> fill(otherElems);
    if (fill.empty())
      fill.assign(numElems,
                  LLVM::ConstantOp::create(rewriter, loc, valueElemTy,
                                           rewriter.getZeroAttr(valueElemTy)));
    Block &end = LLVM::intel::createPredicatedBlock(rewriter, loc, maskElems[0],
                                                    fill, emitReads);
    return SmallVector<Value>(end.args_begin(), end.args_end());
  }

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();

    // original values
    Value ptr = op.getPtr();
    Value mask = op.getMask();
    Value other = op.getOther();

    // adaptor values
    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(op.getType()));
    unsigned numElems = getTotalElemsPerThread(op.getType());
    unsigned vec = getVectorSize(hasSupport256bLoadStore(op), ptr);
    if (llMask)
      vec = std::min<size_t>(vec, getMaskAlignment(mask));

    // Get the LLVM values for pointers
    SmallVector<Value> ptrElems =
        unpackTensorElements(loc, llPtr, rewriter, ptr.getType());
    assert(ptrElems.size() == numElems);

    // Get the LLVM values for mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems =
          unpackTensorElements(loc, llMask, rewriter, op.getMask().getType());
      assert(maskElems.size() == numElems);
    }

    // Get the LLVM values for `other`
    // TODO: (goostavz) handle when other is const but not splat, which
    //       should be rarely seen
    SmallVector<Value> otherElems;
    bool otherIsSplatConstInt = false;
    APInt splatVal;
    DenseElementsAttr constAttr;
    if (other && isa<IntegerType>(valueElemTy) &&
        matchPattern(other, m_Constant(&constAttr)) && constAttr.isSplat() &&
        isa<IntegerType>(constAttr.getElementType())) {
      otherIsSplatConstInt = true;
      splatVal = constAttr.getSplatValue<APInt>();
    }
    if (other) {
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, other.getType());
    }

    if (std::optional<SmallVector<Value>> vals = lowerToSubGroupBlockRead(
            op, rewriter, valueElemTy, ptrElems, maskElems, otherElems)) {
      rewriter.replaceOp(op, packTensorElements(loc, typeConverter, *vals,
                                                rewriter, op.getType()));
      return success();
    }

    // vectorized iteration through all the pointer/mask/other elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const int numVecs = numElems / vec;

    // Load redundantly in all dims except reg
    llvm::MapVector<StringAttr, int> freeVarMasks =
        getFreeVariableMasks(ptr.getType());
    uint32_t regMask = freeVarMasks[str_attr("register")];

    SmallVector<Value> loadedVals;
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      if (unsigned canonicalVecStart = getCanonicalIndex(vecStart, regMask);
          vecStart != canonicalVecStart) {
        // For redundant registers, refer back to the canonical load
        for (int iVec = 0; iVec < vec; ++iVec)
          loadedVals.push_back(loadedVals[canonicalVecStart + iVec]);

        continue;
      }

      // TODO: optimization when ptr is GEP with constant offset
      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      const size_t movWidth = width < 16 ? 16 : width;
      assert(wordNElems * nWords * numVecs == numElems);

      Value pred = maskElems.size() ? maskElems[vecStart] : Value{};

      SmallVector<Type> retTys(nWords, IntegerType::get(ctx, width));
      Type retTy = retTys.size() > 1
                       ? vec_ty(IntegerType::get(ctx, width), nWords)
                       : retTys[0];

      Value other_ = b.undef(retTy);
      if (otherElems.empty()) {
        other_ = LLVM::ConstantOp::create(rewriter, loc, retTy,
                                          rewriter.getZeroAttr(retTy));
      } else {
        for (size_t ii = 0; ii < nWords; ++ii) {
          size_t size = width / valueElemNBits;
          VectorType vecTy = vec_ty(valueElemTy, size);
          Value v = b.undef(vecTy);
          for (size_t s = 0; s < size; ++s) {
            Value falseVal = otherElems[vecStart + ii * size + s];
            Value sVal = createIndexAttrConstant(
                rewriter, loc, typeConverter->getIndexType(), s);
            v = b.insert_element(vecTy, v, falseVal, sVal);
          }
          v = b.bitcast(v, IntegerType::get(ctx, width));

          if (otherIsSplatConstInt) {
            APInt bits = splatVal.zextOrTrunc(valueElemNBits);
            v = b.int_val(width, APInt::getSplat(width, bits).getSExtValue());
          }

          other_ =
              (nWords > 1)
                  ? b.insert_element(
                        retTy, other_, v,
                        createIndexAttrConstant(
                            rewriter, loc, typeConverter->getIndexType(), ii))
                  :

                  v;
        }
      }
      assert(other_ && "Expecting a valid value");

      Value addrElem = b.bitcast(ptrElems[vecStart], ptr_ty(ctx, 1 /*global*/));
      uint32_t alignment = nWords * width / 8;
      auto createLoadWithAttrs = [&]() {
        LLVM::LoadOp load = b.load(retTy, addrElem, alignment,
                                   op.getIsVolatile(), getNonTemporalFlag(op));
        if (TritonGEN::DecorationCacheControlAttr cacheControls =
                getVolatileLoadCacheControls(op, rewriter))
          load->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                        cacheControls);
        return SmallVector<Value>{load};
      };

      // FIXME: this is a workaround for IGC bug. For details see
      // https://github.com/intel/intel-xpu-backend-for-triton/issues/8374.
      bool avoidPredicatedInstructions =
          hasBroadcastAddrNonBroadcastMask(ptr, mask);

      Value ret;
      if (!pred)
        ret = createLoadWithAttrs()[0];
      else if (canUsePredicatedInstructions(op) &&
               !avoidPredicatedInstructions) {
        auto cacheModifier = tritonToIntelCacheModifier(op);
        ret = TritonGEN::PredicatedLoadOp::create(
            rewriter, loc, retTy, addrElem, pred, other_, cacheModifier);
      } else {
        Block &endBlock = LLVM::intel::createPredicatedBlock(
            rewriter, loc, pred, SmallVector<Value, 1>{other_},
            createLoadWithAttrs);
        ret = *endBlock.args_begin();
      }
      assert(ret && "Expecting a valid value");

      // Extract and store return values
      SmallVector<Value> rets;
      for (unsigned int ii = 0; ii < nWords; ++ii) {
        Value curr = isa<VectorType>(retTy)
                         ? b.extract_element(IntegerType::get(ctx, width), ret,
                                             b.i32_val(ii))
                         : ret;
        unsigned numElem = width / valueElemNBits;
        if (numElem == 1)
          curr = b.bitcast(curr, valueElemTy);
        else
          curr = b.bitcast(curr, LLVM::getVectorType(valueElemTy, numElem));
        rets.push_back(curr);
      }

      int tmp = width / valueElemNBits;
      for (size_t ii = 0; ii < vec; ++ii) {
        Value loaded = rets[ii / tmp];
        if (isa<VectorType>(loaded.getType()))
          loaded = b.extract_element(valueElemTy, loaded, b.i32_val(ii % tmp));
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packTensorElements(loc, typeConverter, loadedVals,
                                            rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};
#if 0
struct DescriptorGatherOpConversion
    : public ConvertOpToLLVMPattern<
          mlir::triton::gpu::intel::DescriptorGatherOp>,
      public DescriptorGatherIOConversionBase {
  using ConvertOpToLLVMPattern<
      mlir::triton::gpu::intel::DescriptorGatherOp>::ConvertOpToLLVMPattern;

  DescriptorGatherOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertOpToLLVMPattern<mlir::triton::gpu::intel::DescriptorGatherOp>(
            converter, benefit),
        DescriptorGatherIOConversionBase(targetInfo, axisAnalysisPass,
                                         strideAnalysis) {}

  LogicalResult
  matchAndRewrite(mlir::triton::gpu::intel::DescriptorGatherOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();
    // Get the descriptor and indices
    Value llDesc = adaptor.getDesc();
    SmallVector<Value> offsetsX =
        unpackLLElements(loc, adaptor.getXOffsets(), rewriter);
    RankedTensorType offXTy = op.getXOffsets().getType();
    std::optional<LinearLayout> offsetsXLLEncoding =
        cast<DistributedEncodingTrait>(offXTy.getEncoding())
            .toLinearLayout(offXTy.getShape());
    assert(offsetsXLLEncoding.has_value() &&
           "unexpected failure when getting linear layout");

    Value offsetY = adaptor.getYOffset();
    // Get result type information
    auto resultType = cast<RankedTensorType>(op.getType());
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(resultType.getEncoding())
            .toLinearLayout(resultType.getShape());
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");
    // llvm::outs() << "johnlu llEncoding: " << llEncoding << "\n";
    auto subLayout = llEncoding->sublayout(
        llvm::to_vector(llEncoding->getInDimNames()), {str_attr("dim0")});
    // llvm::outs() << "johnlu subLayout: " << subLayout << "\n";
    // llvm::outs() << "johnlu offsetsXLLEncoding: " << offsetsXLLEncoding <<
    // "\n";
    auto regMLayout = subLayout.invertAndCompose(*offsetsXLLEncoding);
    // llvm::outs() << "johnlu subLayout.invertCompse: " << regMLayout << "\n";

    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");

    std::optional<LinearLayout> conversion = regMLayout.quotient(kBlock);
    assert(conversion && "invalid quotient by block");
    conversion = conversion->quotient(kWarp);
    assert(conversion && "invalid quotient by warp");
    conversion = conversion->quotient(kLane);
    assert(conversion && "invalid quotient by lane");
    // llvm::outs() << "johnlu conversion: " << *conversion << "\n";
    auto offsetYLayout = llEncoding->sublayout(kRegister, {str_attr("dim1")});
    // llvm::outs() << "johnlu offsetYLayout: " << offsetYLayout << "\n";
    //  *conversion *= offsetYLayout;
    //  llvm::outs() << "johnlu conversion: " << *conversion << "\n";

    size_t resultRank = resultType.getRank();
    Type valueElemTy = typeConverter->convertType(resultType.getElementType());
    unsigned numElems = getTotalElemsPerThread(resultType);

    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    RankedTensorType descTensorType = descType.getBlockType();
    size_t descRank = descTensorType.getRank();
    // auto blockIOAttr = op->getAttrOfType<StringAttr>(
    //     TritonIntelGPUDialect::getBlockIOAttrName());
    // assert(symbolizeBlockIOMode(blockIOAttr.getValue()) ==
    //            BlockIOMode::RowMajor &&
    //        "TDESC gather has to be row_major");

    unsigned elemSizeInBits = std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    BlockIOTileSizeInfo sizeInfo =
        getBlockIOTileSize<true, 8>(llEncoding.value(), resultRank - 1,
                                    elemSizeInBits, nullptr, nullptr, false);

    if (!sizeInfo.isValid())
      return failure();
    // Extract members to regular variables for C++17 compatibility
    // (capturing structured bindings in lambdas requires C++20)
    int tileHeight = sizeInfo.tileHeight;
    int tileWidth = sizeInfo.tileWidth;
    int numPackedVals = sizeInfo.numElemPerPackedVal;
    int vBlocks = 1; // sizeInfo.vBlocks;
    int rowDim = sizeInfo.rowDim;
    int colDim = sizeInfo.colDim;
    bool isTransposeRequired = sizeInfo.transpose;
    bool useVNNIFormat = sizeInfo.vnni;
    // assert(tileHeight == 1 && "1D block I/O should have tileHeight of 1");
    assert(isTransposeRequired == false &&
           "1D block I/O should not require transpose");
    assert(useVNNIFormat == false &&
           "1D block I/O should not require useVNNIFormat");
    assert(rowDim == 0 && "only support rowDim=0 for 1D block I/O");
    assert(colDim == 1 && "only support colDim=1 for 1D block I/O");
    // assert(tileWidth == threadsPerWarp &&
    //        "1D block I/O should have tileWidth equal to threads per warp");
    std::optional<SetVector<unsigned>> regPackedBases =
        std::move(sizeInfo.regPackedBases);

    unsigned bytesPerRow = numPackedVals * tileWidth * elemSizeInBits / 8;
    unsigned bytesPerLane = 8; // 16
    unsigned maxBytes = 8;
    unsigned lanesPerRow = ceil(bytesPerRow, bytesPerLane);
    unsigned numPtrsPerLoad = lanesPerRow * tileHeight;
    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());
    assert((numPtrsPerLoad == 16 || numPtrsPerLoad == 32) &&
           "wrong in vector gather");
    // unsigned numValuesPerLoad = tileHeight * tileWidth / threadsPerWarp;
    unsigned numValuesPerLoad = bytesPerLane / maxBytes;
    unsigned numElemsPerLoad =
        (tileHeight * tileWidth / threadsPerWarp) * numPackedVals;

    auto getBase = [&](const LinearLayout &ll, const std::string &inDim) {
      const LinearLayout::BasesT &bases = ll.getBases();
      for (const auto &base : bases) {
        StringAttr attr = base.first;
        if (attr.getValue().compare(inDim) == 0)
          return base.second;
      }
      llvm_unreachable(("Could not find the input dim:" + inDim +
                        ", on the ll:" + ll.toString())
                           .c_str());
    };
#if 0
    auto outDimSize = offsetsXLLEncoding->getOutDimSizeLog2(str_attr("dim0"));
    std::vector<std::vector<int>> offsetBases(outDimSize, {0});
    const LinearLayout::BasesT &_bases = offsetsXLLEncoding->getBases();
    for (const auto &base : _bases) {
      StringAttr attr = base.first;
      if (attr.getValue().compare(str_attr("register")) == 0) {
        auto regBases = base.second;
        for (size_t i = 0; i < regBases.size(); ++i) {
          if (regBases[i][0]) {
            // llvm::outs() << "offsetBases[" << llvm::Log2_32(regBases[i][0]) << "] {"
            //              << (1 << i) <<
            //              "}\n";
            offsetBases[llvm::Log2_32(regBases[i][0])] = {1 << i};
          } else {
            // llvm::outs() << "offsetBases[" << llvm::Log2_32(regBases[i][0]) << "] {"
            //              << 0 <<
            //              "}\n";
            offsetBases[llvm::Log2_32(regBases[i][0])] = {0};
          }
        }
        break;
      }
    }
#endif
    std::vector<std::vector<int>> laneBases;
    for (size_t i = 0; i < llvm::Log2_32(threadsPerWarp); ++i) {
      if (i < llvm::Log2_32(lanesPerRow)) {
        // llvm::outs() << "bases {0, "
        //              << ((bytesPerLane / (elemSizeInBits / 8)) << i) <<
        //              "}\n";
        laneBases.push_back(
            {0, (int)(bytesPerLane / (elemSizeInBits / 8)) << i});
      } else {
        // llvm::outs() << "bases {" << (1 << (i - llvm::Log2_32(lanesPerRow)))
        //              << ", 0}\n";
        laneBases.push_back({1 << (i - llvm::Log2_32(lanesPerRow)), 0});
      }
    }

    // llvm::outs() << "offx_idx inDimSize:" << inDimSize << "\n";
    auto offsetXIndexBases = getBase(*conversion, "register");
    auto offsetYBases = getBase(offsetYLayout, "register");
    std::vector<std::vector<int>> offsetMapBases;
    for (auto const &[oXI, oY] : llvm::zip(offsetXIndexBases, offsetYBases)) {
      offsetMapBases.push_back({oXI[0], oY[0]});
      // llvm::outs() << "offsetMapBases {" << oXI[0] << ", " << oY[0] << "}\n";
    }
    auto inDimSize = offsetsXLLEncoding->getInDimSize(str_attr("register"));
    LinearLayout offMapping(
        {{str_attr("register"), offsetMapBases}, {str_attr("lane"), laneBases}},
        {{str_attr("offx_idx"), inDimSize},
         {str_attr("dim1"), llEncoding->getOutDimSize(str_attr("dim1"))}},
        /*requireSurjective=*/false);
    // llvm::outs() << "johnlu offMapping: " << offMapping << "\n";

    DescriptorFields desc = unpackDescriptor(llDesc, descRank, loc, rewriter);
    assert(regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    std::vector<std::vector<int>> bases(regPackedBases->size());
    llvm::transform(*regPackedBases, bases.begin(),
                    [&](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, llEncoding->getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);
    LinearLayout shuffleMapping =
        LinearLayout::identity1D(numElemsPerLoad, kRegister, kRegister);

    // llvm::outs() << "regMapping: " << regMapping << "\n";
    // llvm::outs() << "shuffleMapping: " << shuffleMapping << "\n";
    // Get padding from the propagated attribute (set by
    // MaterializeBlockPointer).
    Type dpasType = IntegerType::get(ctx, bytesPerLane * 8);
    Type packedType = IntegerType::get(ctx, bytesPerLane * 8);
    Type load1DGenXType = LLVM::getVectorType(packedType, numValuesPerLoad);
    Type unpackedType = LLVM::getVectorType(valueElemTy, numElemsPerLoad);
    // llvm::outs() << "dpasType: " << dpasType << "\n";
    // llvm::outs() << "packedType: " << packedType << "\n";
    // llvm::outs() << "load1DGenXType: " << load1DGenXType << "\n";
    // llvm::outs() << "unpackedType: " << unpackedType << "\n";
    uint32_t alignment = bytesPerLane;
    // llvm::outs() << "alignment: " << alignment << "\n";

    PaddingOption padding = PaddingOption::PAD_ZERO;
    if (auto paddingAttr = op->getAttrOfType<triton::PaddingOptionAttr>(
            TritonIntelGPUDialect::getDescPaddingAttrName()))
      padding = paddingAttr.getValue();

    SmallVector<Value> loadedVals(numElems);
    // Value warpId = arith::IndexCastOp::create(
    //     rewriter, loc, i32_ty,
    //     mlir::gpu::SubgroupIdOp::create(rewriter, loc,
    //     /*upperBound=*/nullptr));
    auto pid = targetInfo.programId(
        rewriter, loc, op->getParentOfType<ModuleOp>(), ProgramIDDim::X);

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

    VectorType offsetXVecType = vec_ty(offsetsX[0].getType(), offsetsX.size());
    Value offsetXVec = b.undef(offsetXVecType);
    for (size_t i = 0; i < offsetsX.size(); i++) {
      Value indexVal =
          LLVM::createIndexConstant(rewriter, loc, typeConverter, i);
      offsetXVec = b.insert_element(offsetXVec, offsetsX[i], indexVal);
    }

    // Intrinsic reinterpretCast =
    //     GenISA<llvm::GenISAIntrinsic::ID::GenISA_SubgroupBitcastShuffle>(
    //         rewriter, unpackedType, dpasType);

    for (size_t elemIdx = 0; elemIdx < numElems; elemIdx += numElemsPerLoad) {
      unsigned registerIdx = regMapping.apply({{kRegister, elemIdx}})[0].second;

      Value addrElem = desc.base;
      // update offset Y.
      addrElem = b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, offsetY);
#if 0
      auto offsets = applyLinearLayout(loc, rewriter, *llEncoding,
                                       {{kRegister, b.i32_val(registerIdx)},
                                        {kLane, b.i32_val(0)},
                                        {kWarp, warpId},
                                        {kBlock, b.i32_val(0)}});
      for (auto [dim, offsetPair] : llvm::enumerate(offsets)) {
        if (dim == colDim) {
          addrElem =
              b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, offsetPair.second);
        }
      }
#endif
#if 0
      // Make a nonuniform pointer of vector.
      {
        constexpr StringLiteral nonUniformPtrDefine = R"({
  .decl ADDR v_type=G type=uq num_elts=16 align=wordx32 alias=<$0, 0>
  mov (M1_NM, 1) $ADDR(0, 0)<1> $1(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 1)<1> $2(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 2)<1> $3(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 3)<1> $4(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 4)<1> $5(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 5)<1> $6(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 6)<1> $7(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(0, 7)<1> $8(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 0)<1> $9(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 1)<1> $10(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 2)<1> $11(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 3)<1> $12(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 4)<1> $13(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 5)<1> $14(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 6)<1> $15(0, 0)<0;1,0>
  mov (M1_NM, 1) $ADDR(1, 7)<1> $16(0, 0)<0;1,0>
})";
        XeBuilder xeBuilder;
        XeInstr &packPtr =
            *xeBuilder.create<XeInstr>(nonUniformPtrDefine.str());
        XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
        SmallVector<XeBuilder::Operand *> args{res};
        for (size_t i = 0; i < tileHeight; ++i) {
          unsigned offsetIdx =
              regMapping.apply({{kRegister, elemIdx + i}})[0].second;
          auto offsets = offMapping.apply(
              {{kRegister, offsetIdx}, {kLane, 0}, {kWarp, 0}, {kBlock, 0}});

          for (auto [dim, offsetIdx] : offsets) {
            // Update offset X
            Value offsetX = b.zext(int_ty(64), offsetsX[offsetIdx]);
            Value offset64 = b.mul(offsetX, desc.strides[rowDim]);
            Value addr0 =
                b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, offset64);
            Value addr1 = b.gep(ptr_ty(ctx, 1), valueElemTy, addr0,
                                b.i32_val(bytesPerLane * 8 / elemSizeInBits));
            // Update offset Y
            args.push_back(xeBuilder.newOperand(b.ptrtoint(i64_ty, addr0), "rw"));
            args.push_back(xeBuilder.newOperand(b.ptrtoint(i64_ty, addr1), "rw"));
            break;
          }
        }

        packPtr(args, /*onlyAttachMLIRArgs=*/true);

        addrElem = xeBuilder.launch(rewriter, loc, i64_ty, false);
      }

      // Load with the nonuniform pointer
      Value ret;
      {
        constexpr StringLiteral gatherLoad = R"({
  .decl ADDR v_type=G type=uq num_elts=16 align=wordx32 alias=<$1, 0>
  lsc_load.ugm (M1, 16)  $0:d32x4  flat[ADDR]:a64
})";

        XeBuilder xeBuilder;
        XeInstr &loadGather = *xeBuilder.create<XeInstr>(gatherLoad.str());
        XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
        XeBuilder::Operand *addr = xeBuilder.newOperand(addrElem, "rw");
        SmallVector<XeBuilder::Operand *> args{res, addr};
        loadGather(args, /*onlyAttachMLIRArgs=*/true);
        ret = xeBuilder.launch(rewriter, loc, load1DGenXType, false);
      }
#elif 1
      SmallVector<Value> addrs, predicts;
      auto linearOffsetY =
          offMapping.apply({{kRegister, registerIdx}, {kLane, 0}})[1];
      assert(linearOffsetY.first == str_attr("dim1"));
      addrElem = b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem,
                       b.i32_val(linearOffsetY.second));
      SmallVector<Value> uniformOffsetsX;
      for (size_t i = 0; i < tileHeight; ++i) {
        unsigned newRegIdx = regMapping.apply(
                                           {{ kRegister,
                                              elemIdx + i }})[0]
                                 .second;
        auto offsetXIdx =
            offMapping.apply({{kRegister, newRegIdx}, {kLane, 0}})[0];
        assert(offsetXIdx.first == str_attr("offx_idx"));
        unsigned elemNum = bytesPerLane * 8 / elemSizeInBits;
        Value offsetUniform = targetInfo.shuffleIdx(
            rewriter, loc, offsetsX[offsetXIdx.second], 0);
        uniformOffsetsX.push_back(offsetUniform);
        Value offsetX = b.zext(int_ty(64), offsetUniform);
        Value pred = b.icmp_ult(offsetX, desc.shapes[0]);
        Value offset64 = b.mul(offsetX, desc.strides[rowDim]);

        Value offsetY0 = b.i32_val(0 * elemNum);
        Value offsetY1 = b.i32_val(1 * elemNum);
        Value offsetY2 = b.i32_val(2 * elemNum);
        Value offsetY3 = b.i32_val(3 * elemNum);
        predicts.push_back(b.and_(
            pred, b.icmp_ult(b.zext(int_ty(64), b.add(offsetY0, offsetY)),
                             desc.shapes[1])));
        predicts.push_back(b.and_(
            pred, b.icmp_ult(b.zext(int_ty(64), b.add(offsetY1, offsetY)),
                             desc.shapes[1])));
        predicts.push_back(b.and_(
            pred, b.icmp_ult(b.zext(int_ty(64), b.add(offsetY2, offsetY)),
                             desc.shapes[1])));
        predicts.push_back(b.and_(
            pred, b.icmp_ult(b.zext(int_ty(64), b.add(offsetY3, offsetY)),
                             desc.shapes[1])));

        Value addr0 = b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, offset64);
        Value addr1 = b.gep(ptr_ty(ctx, 1), valueElemTy, addr0, offsetY1);
        Value addr2 = b.gep(ptr_ty(ctx, 1), valueElemTy, addr0, offsetY2);
        Value addr3 = b.gep(ptr_ty(ctx, 1), valueElemTy, addr0, offsetY3);

        // Update offset Y
        addrs.push_back(b.ptrtoint(i64_ty, addr0));
        addrs.push_back(b.ptrtoint(i64_ty, addr1));
        addrs.push_back(b.ptrtoint(i64_ty, addr2));
        addrs.push_back(b.ptrtoint(i64_ty, addr3));
      }
      Value ptrVec = b.undef(vec_ty(i64_ty, addrs.size()));
      Value predVec = b.undef(vec_ty(i1_ty, addrs.size()));
      for (size_t i = 0; i < addrs.size(); ++i) {
        Value sVal = createIndexAttrConstant(rewriter, loc,
                                             typeConverter->getIndexType(), i);
        ptrVec = b.insert_element(ptrVec, addrs[i], sVal);
        predVec = b.insert_element(predVec, predicts[i], sVal);
      }

      constexpr StringLiteral abDecl = R"({
  .decl RET v_type=G type=uq num_elts=32 align=wordx32 alias=<$0, 0>
  .decl ADDR v_type=G type=uq num_elts=32 align=wordx32 alias=<$1, 0>
  .decl PRED v_type=P num_elts=32
  cmp.eq (M1_NM, 32) PRED 0x1:b $2(0, 0)<1;1,0>
  (PRED) lsc_load.ugm (M1_NM, 32)  RET:d64  flat[ADDR]:a64
})";

      std::string simdAsm = abDecl.str();

      XeBuilder xeBuilder;
      XeInstr &loadGather = *xeBuilder.create<XeInstr>(simdAsm);
      XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
      XeBuilder::Operand *ptrs = xeBuilder.newOperand(ptrVec, "rw.u");
      XeBuilder::Operand *preds = xeBuilder.newOperand(predVec, "rw.u");
      SmallVector<XeBuilder::Operand *> args{res, ptrs, preds};
      loadGather(args, /*onlyAttachMLIRArgs=*/true);
      Value ret = xeBuilder.launch(rewriter, loc, unpackedType, false);

#if 0
      Value r0 = b.bitcast(b.extract_element(ret, b.i32_val(0)), i16_ty);
      Value r1 = b.bitcast(b.extract_element(ret, b.i32_val(1)), i16_ty);
      Value r2 = b.bitcast(b.extract_element(ret, b.i32_val(2)), i16_ty);
      Value r3 = b.bitcast(b.extract_element(ret, b.i32_val(3)), i16_ty);
      Value r4 = b.bitcast(b.extract_element(ret, b.i32_val(4)), i16_ty);
      Value r5 = b.bitcast(b.extract_element(ret, b.i32_val(5)), i16_ty);
      Value r6 = b.bitcast(b.extract_element(ret, b.i32_val(6)), i16_ty);
      Value r7 = b.bitcast(b.extract_element(ret, b.i32_val(7)), i16_ty);
      TritonLLVMIRRewriter tb(loc, rewriter);
      r0 = triton::intel::convertWithFunctionCall(
          tb, r0, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r1 = triton::intel::convertWithFunctionCall(
          tb, r1, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r2 = triton::intel::convertWithFunctionCall(
          tb, r2, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r3 = triton::intel::convertWithFunctionCall(
          tb, r3, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r4 = triton::intel::convertWithFunctionCall(
          tb, r4, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r5 = triton::intel::convertWithFunctionCall(
          tb, r5, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r6 = triton::intel::convertWithFunctionCall(
          tb, r6, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r7 = triton::intel::convertWithFunctionCall(
          tb, r7, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());
      targetInfo.printf(
          rewriter,
          "johnlu load: pid: %d, warp id: %d, lane id: %d addr %p offsetX (%d, %d, %d, %d, %d, %d, %d, %d) offsetY %d ret %f, %f, %f, %f, %f, %f, %f, %f",
          {pid, warpId, laneId, addrs[0], uniformOffsetsX[0], uniformOffsetsX[1], uniformOffsetsX[2], uniformOffsetsX[3], uniformOffsetsX[4], uniformOffsetsX[5], uniformOffsetsX[6], uniformOffsetsX[7], offsetY, r0, r1,
           r2, r3, r4, r5, r6, r7});
#endif

#else

      Value offsetXIdx, offsetX, linearOffsetY;
      {
        auto offsets = applyLinearLayout(
            loc, rewriter, offMapping,
            {{kRegister, b.i32_val(registerIdx)}, {kLane, laneId}});
        for (auto [dim, offsetPair] : llvm::enumerate(offsets)) {
          if (dim == colDim) {
            linearOffsetY = offsetPair.second;
            addrElem =
                b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, linearOffsetY);
            continue;
          } else if (dim == rowDim) { // Update offset X
            offsetXIdx = offsetPair.second;
            offsetX = b.zext(int_ty(64),
                             b.extract_element(offsetXVec, offsetPair.second));
            Value offset64 = b.mul(offsetX, desc.strides[rowDim]);
            addrElem = b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, offset64);
            continue;
          }
          llvm_unreachable("unexpected dim in offset mapping");
        }
      }
      // Value ret = b.undef(load1DGenXType);
      Value ret = b.load(load1DGenXType, addrElem, alignment,
                         /*isVolatile=*/false, /*isNonTemporal=*/false);
      // ret = b.bitcast(ret, dpasType);

      // /// Inlined ASM
      // {
      //   .decl DPAS_TRANS v_type=G type=ud num_elts=32 align=wordx32
      //   alias=<V0318, 0>
      // }
      /// End Inlined ASM
      constexpr StringLiteral transposeVal = R"({
        .decl DPAS_TRANS v_type=G type=ud num_elts=64 align=wordx32 alias=<$1, 0>
        .decl DPAS v_type=G type=ud num_elts=64 align=wordx32 alias=<$0, 0>
         mov (M1_NM, 16) DPAS(0,0)<4>  DPAS_TRANS(0,0)<1;1,0>
         mov (M1_NM, 16) DPAS(0,1)<4>  DPAS_TRANS(1,0)<1;1,0>
         mov (M1_NM, 16) DPAS(0,2)<4>  DPAS_TRANS(2,0)<1;1,0>
         mov (M1_NM, 16) DPAS(0,3)<4>  DPAS_TRANS(3,0)<1;1,0>
      })";

      XeBuilder xeBuilder;
      XeInstr &transOp = *xeBuilder.create<XeInstr>(transposeVal.str());
      XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
      XeBuilder::Operand *re = xeBuilder.newOperand(ret, "rw");
      SmallVector<XeBuilder::Operand *> args{res, re};
      transOp(args, /*onlyAttachMLIRArgs=*/true);
      ret = xeBuilder.launch(rewriter, loc, unpackedType, false);
      // ret = b.bitcast(ret, unpackedType);
      // ret = reinterpretCast(rewriter, loc, ret);

#endif
#if 0
      TritonLLVMIRRewriter tb(loc, rewriter);
      Value r0 = b.bitcast(b.extract_element(ret, b.i32_val(0)), i16_ty);
      Value r1 = b.bitcast(b.extract_element(ret, b.i32_val(1)), i16_ty);
      Value r2 = b.bitcast(b.extract_element(ret, b.i32_val(2)), i16_ty);
      Value r3 = b.bitcast(b.extract_element(ret, b.i32_val(3)), i16_ty);
      Value r4 = b.bitcast(b.extract_element(ret, b.i32_val(4)), i16_ty);
      Value r5 = b.bitcast(b.extract_element(ret, b.i32_val(5)), i16_ty);
      Value r6 = b.bitcast(b.extract_element(ret, b.i32_val(6)), i16_ty);
      Value r7 = b.bitcast(b.extract_element(ret, b.i32_val(7)), i16_ty);
      r0 = triton::intel::convertWithFunctionCall(
          tb, r0, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r1 = triton::intel::convertWithFunctionCall(
          tb, r1, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r2 = triton::intel::convertWithFunctionCall(
          tb, r2, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r3 = triton::intel::convertWithFunctionCall(
          tb, r3, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r4 = triton::intel::convertWithFunctionCall(
          tb, r4, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r5 = triton::intel::convertWithFunctionCall(
          tb, r5, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r6 = triton::intel::convertWithFunctionCall(
          tb, r6, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());

      r7 = triton::intel::convertWithFunctionCall(
          tb, r7, "__spirv_ConvertBF16ToFINTEL", i16_ty, f32_ty,
          TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName());
      targetInfo.printf(
          rewriter,
          "johnlu load: pid: %d, warp id: %d, lane id: %d addr %p offsetY %d ret %f, %f, %f, %f, %f, %f, %f, %f",
          {pid, warpId, laneId, addrs[0], offsetY, r0, r1,
           r2, r3, r4, r5, r6, r7});
#endif
      unpackBlockLoadResult(ret, loadedVals, elemIdx, regMapping,
                            shuffleMapping, {}, unpackedType, numValuesPerLoad,
                            numPackedVals, {}, {},
                            /*nanMaskElems=*/{}, loc, rewriter, ctx);
    }
#if 0
    // Boundary check all dimensions — tensor descriptors always encode shape
    // bounds and don't have a user-facing boundaryCheck attribute.
    SmallVector<int32_t> allDims(resultRank);
    for (size_t i = 0; i < resultRank; ++i)
      allDims[i] = static_cast<int32_t>(i);

    // Reuse the shared gather/scatter operand computation.
    SmallVector<Value> ptrElems, maskElems, otherElems;
    std::tie(ptrElems, maskElems, otherElems) =
        convertTensorDescriptorToTensorOfPtr(
            loc, llDesc, {b.i32_val(0), offsetY}, rowDim, resultType, descRank,
            valueElemTy, rewriter, allDims, padding);

    // Determine vectorization by querying the descriptor's address-level
    // AxisInfo, analogous to how LoadOp queries getVectorSize(ptr).
    // unsigned vec = getDescriptorVecSize(
    //     hasSupport256bLoadStore(op), op.getDesc(), resultType, valueElemTy,
    //     op->getAttrOfType<StringAttr>(
    //         TritonIntelGPUDialect::getBlockIOAttrName()));
    //
    // // vectorized iteration through all pointer elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    // const int numVecs = numElems / vec;

    // Load redundantly in all dims except reg
    llvm::MapVector<StringAttr, int> freeVarMasks =
        getFreeVariableMasks(resultType);
    uint32_t regMask = freeVarMasks[str_attr("register")];

    // const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
    // const size_t totalWidth = valueElemNBits * vec;
    // const size_t width = std::min(totalWidth, maxWordWidth);
    // const size_t nWords = std::max<size_t>(1, totalWidth / width);
    // assert((width / valueElemNBits) * nWords * numVecs == numElems);

    // SmallVector<Type> retTys(nWords, IntegerType::get(ctx, width));
    Type packedType = IntegerType::get(ctx, valueElemNBits * numPackedVals);
    Type load1DGenXType = LLVM::getVectorType(packedType, vBlocks);
    Type unpackedType =
        LLVM::getVectorType(valueElemTy, numPackedVals * vBlocks);
    Intrinsic blockIO1D = blockIO1D =
        GenISA<llvm::GenISAIntrinsic::ID::GenISA_simdBlockRead>(
            rewriter, load1DGenXType,
            mlir::LLVM::LLVMPointerType::get(
                ctx, TritonGEN::TritonGENMemorySpace::kCrossWorkgroup));

    SmallVector<Value> loadedVals(numElems);
    // unsigned ptrIdx = 0;
    // for(auto &p: ptrElems) {
    //   targetInfo.printf(
    //       rewriter,
    //       "johnlu load: pid: %d, warp id: %d, lane id: %d ptr[%d] %p",
    //       {pid, warpId, laneId, b.i32_val(ptrIdx++), p});
    // }
    for (size_t elemIdx = 0; elemIdx < numElems; elemIdx += numElemsPerLoad) {
      // if (unsigned canonicalVecStart = getCanonicalIndex(vecStart, regMask);
      //     vecStart != canonicalVecStart) {
      //   // For redundant registers, refer back to the canonical load
      //   for (unsigned iVec = 0; iVec < vec; ++iVec)
      //     loadedVals.push_back(loadedVals[canonicalVecStart + iVec]);
      //   continue;
      // }
      Value addrElem =
          targetInfo.shuffleIdx(rewriter, loc, ptrElems[registerIdx], 0);
      addrElem = b.bitcast(addrElem, ptr_ty(ctx, 1 /*global*/));

      // update offset X.
      Value offsetX;
      auto offsets = llEncoding->apply(
          {{kRegister, registerIdx}, {kLane, 0}, {kWarp, 0}, {kBlock, 0}});

      for (auto [dim, offsetIdx] : offsets) {
        if (dim == str_attr("dim0")) {
          offsetX = b.zext(int_ty(64), offsetsX[offsetIdx]);
          Value offset64 = b.mul(offsetX, desc.strides[rowDim]);
          addrElem = b.gep(ptr_ty(ctx, 1), valueElemTy, addrElem, offset64);
          break;
        }
      }

      // Get the predicate mask for this element (always present for
      // DescriptorLoadOp since we always do boundary checking)
      Value loadPred =
          targetInfo.shuffleIdx(rewriter, loc, maskElems[registerIdx], 0);
      loadPred =
          b.and_(loadPred, b.icmp_ule(offsetX, desc.shapes[/*row dim*/ 0]));

      auto createLoadWithAttrs = [&]() {
        return SmallVector<Value>{blockIO1D(rewriter, loc, {addrElem})};
      };

      Value ret;
      Block &endBlock = LLVM::intel::createPredicatedBlock(
          rewriter, loc, loadPred,
          SmallVector<Value, 1>{b.undef(load1DGenXType)}, createLoadWithAttrs);
      ret = *endBlock.args_begin();
      assert(ret && "Expecting a valid value");


      unpackBlockLoadResult(ret, loadedVals, elemIdx, regMapping,
                            shuffleMapping, {}, unpackedType, numValuesPerLoad,
                            numPackedVals, maskElems[registerIdx], otherElems,
                            /*nanMaskElems=*/{}, loc, rewriter, ctx);
    } // end vec
#endif
    Type llvmResultStructTy = typeConverter->convertType(op.getType());
    Value resultStruct = packLLElements(loc, typeConverter, loadedVals,
                                        rewriter, llvmResultStructTy);
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};
#endif

struct DescriptorGatherConversionBase : public BlockIOConversionBase {
  DescriptorGatherConversionBase(
      const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis)
      : BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  static LinearLayout buildRegisterMapping(const SetVector<unsigned> &regBases,
                                           const LinearLayout &llEncoding,
                                           MLIRContext *ctx) {
    StringAttr kRegister = StringAttr::get(ctx, "register");
    std::vector<std::vector<int>> bases(regBases.size());
    llvm::transform(regBases, bases.begin(),
                    [](int base) { return std::vector<int>{base}; });
    return LinearLayout({{kRegister, bases}},
                        {{kRegister, llEncoding.getInDimSize(kRegister)}},
                        /*requireSurjective=*/true);
  }

  static const std::vector<std::vector<int>> &
  getInputDimBasesOrCrash(const LinearLayout &ll, StringRef inDim) {
    const LinearLayout::BasesT &bases = ll.getBases();
    auto it = llvm::find_if(bases, [&](const auto &base) {
      return base.first.getValue() == inDim;
    });
    if (it != bases.end())
      return it->second;
    std::string msg = (Twine("Could not find input dim '") + inDim +
                       "' in layout: " + ll.toString())
                          .str();
    llvm_unreachable(msg.c_str());
  }

  /// Configuration for DescriptorGather fast-path load decomposition.
  struct DescriptorGatherLoadConfig {
    int numPackedVals;
    std::optional<SetVector<unsigned>> regPackedBases;
    unsigned numAddressSlots;
    unsigned numLoadsPerTile;
    unsigned bytesPerPtr;
    unsigned numElemsPerLoad;
    LinearLayout offsetMapping;
  };

  static FailureOr<DescriptorGatherLoadConfig> buildDescriptorGatherLoadConfig(
      MLIRContext *ctx, const LinearLayout &llEncoding,
      const LinearLayout &offsetsXLLEncoding, Type valueElemTy,
      unsigned threadsPerWarp, unsigned bytesPerPtr) {
    size_t resultRank = llEncoding.getNumOutDims();
    unsigned elemSizeInBits = std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    BlockIOTileSizeInfo sizeInfo = getBlockIOLoadTileSize(
        llEncoding, resultRank - 1, elemSizeInBits, nullptr, false);
    if (!sizeInfo.isValid() || sizeInfo.transpose)
      return failure();
    // TODO: Support VNNI row packing with an additional shuffle and bitcast.
    // The current shuffle reconstructs a non-VNNI register order.
    if (sizeInfo.vnni)
      return failure();

    DescriptorGatherLoadConfig cfg{
        sizeInfo.numElemPerPackedVal,
        std::move(sizeInfo.regPackedBases),
        0,
        0,
        0,
        0,
        LinearLayout::empty(),
    };

    // Keep the original conservative 256-byte cap on work per gather tile.
    constexpr unsigned totalBytesPerGatherLoadNonTrans = 256;
    unsigned bytesPerRow =
        sizeInfo.numElemPerPackedVal * sizeInfo.tileWidth * elemSizeInBits / 8;
    if (bytesPerRow == 0 || bytesPerRow > totalBytesPerGatherLoadNonTrans)
      return failure();
    sizeInfo.tileHeight = std::min(
        sizeInfo.tileHeight,
        static_cast<int>(totalBytesPerGatherLoadNonTrans / bytesPerRow));

    unsigned numElemsPerTile =
        sizeInfo.tileHeight * sizeInfo.tileWidth * cfg.numPackedVals;
    unsigned totalBytesPerTile = numElemsPerTile * (elemSizeInBits / 8);
    if (cfg.numPackedVals != 1 || bytesPerRow % bytesPerPtr != 0)
      return failure();
    cfg.bytesPerPtr = bytesPerPtr;
    cfg.numAddressSlots = totalBytesPerTile / bytesPerPtr;
    unsigned ptrsPerRow = bytesPerRow / bytesPerPtr;
    // A row must fit within the logical address lanes; excess tile addresses
    // are split into multiple loads per subgroup.
    if (cfg.numAddressSlots < threadsPerWarp ||
        cfg.numAddressSlots % threadsPerWarp != 0 ||
        ptrsPerRow > threadsPerWarp)
      return failure();
    cfg.numLoadsPerTile = cfg.numAddressSlots / threadsPerWarp;
    cfg.numElemsPerLoad = numElemsPerTile / threadsPerWarp;
    if (cfg.numAddressSlots != threadsPerWarp &&
        !llEncoding.sublayoutIsZero({S("lane")}, {S("dim0")}))
      return failure();

    FailureOr<LinearLayout> offsetMapping = buildDescriptorGatherOffsetMapping(
        ctx, llEncoding, offsetsXLLEncoding, cfg.numAddressSlots, ptrsPerRow,
        cfg.bytesPerPtr, elemSizeInBits);
    if (failed(offsetMapping))
      return failure();
    cfg.offsetMapping = *offsetMapping;
    return std::move(cfg);
  }

  static FailureOr<LinearLayout> buildDescriptorGatherOffsetMapping(
      MLIRContext *ctx, const LinearLayout &llEncoding,
      const LinearLayout &offsetsXLLEncoding, unsigned numAddressSlots,
      unsigned ptrsPerRow, unsigned bytesPerPtr, unsigned elemSizeInBits) {
    StringAttr kRegister = StringAttr::get(ctx, "register");
    StringAttr kLane = StringAttr::get(ctx, "lane");
    StringAttr kWarp = StringAttr::get(ctx, "warp");
    StringAttr kBlock = StringAttr::get(ctx, "block");
    StringAttr dim0Attr = StringAttr::get(ctx, "dim0");
    StringAttr dim1Attr = StringAttr::get(ctx, "dim1");
    StringAttr rowSelectorAttr = StringAttr::get(ctx, "row_selector");

    auto subLayout = llEncoding.sublayout(
        llvm::to_vector(llEncoding.getInDimNames()), {dim0Attr});
    auto regMLayout = subLayout.invertAndCompose(offsetsXLLEncoding);
    std::optional<LinearLayout> conversion = regMLayout.quotient(kBlock);
    if (!conversion)
      return failure();
    conversion = conversion->quotient(kWarp);
    if (!conversion)
      return failure();
    conversion = conversion->quotient(kLane);
    if (!conversion)
      return failure();

    auto offsetYLayout = llEncoding.sublayout(kRegister, {dim1Attr});
    if (!llvm::isPowerOf2_32(numAddressSlots) ||
        !llvm::isPowerOf2_32(ptrsPerRow))
      return failure();
    unsigned rowsPerTile = numAddressSlots / ptrsPerRow;
    if (rowsPerTile > offsetsXLLEncoding.getOutDimSize(dim0Attr))
      return failure();

    std::vector<std::vector<int>> ptrBases;
    for (unsigned i = 0; i < llvm::Log2_32(numAddressSlots); ++i) {
      if (i < llvm::Log2_32(ptrsPerRow)) {
        ptrBases.push_back({0, (int)(bytesPerPtr / (elemSizeInBits / 8)) << i});
      } else {
        ptrBases.push_back({1 << (i - llvm::Log2_32(ptrsPerRow)), 0});
      }
    }

    const auto &offsetXIndexBases =
        getInputDimBasesOrCrash(*conversion, "register");
    const auto &offsetYBases =
        getInputDimBasesOrCrash(offsetYLayout, "register");
    std::vector<std::vector<int>> offsetMapBases;
    for (auto const &[offsetXBase, offsetYBase] :
         llvm::zip(offsetXIndexBases, offsetYBases)) {
      offsetMapBases.push_back({offsetXBase[0], offsetYBase[0]});
    }

    // Register bases index the original offsets, while lane bases describe
    // rows in the address tile; the intermediate domain must fit both.
    int32_t rowSelectorSize =
        std::max(offsetsXLLEncoding.getInDimSize(kRegister),
                 static_cast<int32_t>(rowsPerTile));
    return LinearLayout({{kRegister, offsetMapBases}, {kLane, ptrBases}},
                        {{rowSelectorAttr, rowSelectorSize},
                         {dim1Attr, llEncoding.getOutDimSize(dim1Attr)}},
                        /*requireSurjective=*/false);
  }

  struct GatherAddressAndPred {
    Value pred;
    Value addr;
  };

  struct GatherLayoutConfig {
    unsigned numElemsPerLoad = 1;
    unsigned numLoadsPerTile = 1;
    // The fast path redistributes components with a subgroup bitcast shuffle.
    bool needsSubgroupBitcastShuffle = false;
    LinearLayout regMapping;
    // Maps address registers, lanes, warps and blocks to column displacements.
    LinearLayout offsetYMapping;
    // Maps registers, lanes, warps and blocks to logical dim0 row coordinates.
    // Defines the prepared Offset-X encoding, including register broadcasts.
    LinearLayout offsetXLayout;
  };

  static Value
  getNamedOffset(const SmallVector<std::pair<StringAttr, Value>> &offsets,
                 StringAttr dimName) {
    auto it = llvm::find_if(
        offsets, [&](const auto &offset) { return offset.first == dimName; });
    assert(it != offsets.end() && "expected offset for requested dimension");
    return it->second;
  }

  GatherAddressAndPred
  buildGatherAddressAndPred(TritonLLVMOpBuilder &b, MLIRContext *ctx,
                            Type valueElemTy, const DescriptorFields &desc,
                            Value offsetX, Value offsetY) const {
    // Sign-extend so a negative (e.g. i16) row offset fails the unsigned check.
    Value offsetX64 = b.sext(IntegerType::get(ctx, 64), offsetX);
    // Compare against the zero-extended i32 shape, as the pointer expansion
    // does: against the sign-extended one, LLVM narrows the check to i32.
    Value shapeX = b.zext(IntegerType::get(ctx, 64),
                          b.trunc(IntegerType::get(ctx, 32), desc.shapes[0]));
    Value predX = b.icmp_ult(offsetX64, shapeX);

    Value yOffset64 = b.zext(IntegerType::get(ctx, 64), offsetY);
    Value predY = b.icmp_ult(yOffset64, desc.shapes[1]);

    Value pred = b.and_(predX, predY);
    Value xLinearOffset = b.mul(offsetX64, desc.strides[0]);
    Value yLinearOffset = b.mul(yOffset64, desc.strides[1]);
    Value linearOffset = b.add(xLinearOffset, yLinearOffset);
    Value addr = b.gep(ptr_ty(ctx, 1), valueElemTy, desc.base, linearOffset);
    return {pred, addr};
  }

  /// Build the default per-lane mapping without redistributing row offsets.
  static GatherLayoutConfig
  buildDefaultLayoutConfig(const LinearLayout &llEncoding,
                           RankedTensorType resultType) {
    MLIRContext *ctx = resultType.getContext();
    StringAttr kRegister = S("register");
    StringAttr kDim0 = S("dim0");
    StringAttr kDim1 = S("dim1");
    unsigned numElems = getTotalElemsPerThread(resultType);

    GatherLayoutConfig config;

    config.regMapping =
        LinearLayout::identity1D(numElems, {kRegister}, {kRegister});

    config.offsetXLayout = llEncoding.sublayout(
        llvm::to_vector(llEncoding.getInDimNames()), {kDim0});
    config.offsetYMapping = llEncoding.sublayout(
        llvm::to_vector(llEncoding.getInDimNames()), {kDim1});
    return config;
  }

  // For the default gather and scatter paths, each lane accesses `vec`
  // adjacent columns of one row. `vec` divides shape[1] and is aligned with y,
  // so a chunk is wholly in or out of bounds and its first predicate covers it.
  // The fast gather path instead uses a subgroup bitcast shuffle.
  struct VectorizedAccess {
    unsigned vec;
    Type type;
    unsigned alignment;
  };

  VectorizedAccess getVectorizedAccess(Operation *op, RankedTensorType tensorTy,
                                       Type valueElemTy,
                                       unsigned descriptorAlignment) const {
    auto encoding = triton::gpu::toGenericLinearEncoding(tensorTy);
    unsigned vec = 1;
    if (encoding.getOrder()[0] == 1) {
      unsigned maxVec = getMaxVecWidth(hasSupport256bLoadStore(op),
                                       valueElemTy.getIntOrFloatBitWidth());
      unsigned contiguity = std::min(maxVec, encoding.getContigPerThread()[1]);
      vec = std::min(1u << llvm::Log2_32(contiguity), descriptorAlignment);
    }
    unsigned elemBits = std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    unsigned totalWidth = elemBits * vec;
    unsigned width = std::min(totalWidth, std::max(32u, elemBits));
    unsigned nWords = std::max(1u, totalWidth / width);
    Type wordTy = IntegerType::get(tensorTy.getContext(), width);
    Type type = nWords > 1 ? vec_ty(wordTy, nWords) : wordTy;
    return {vec, type, nWords * width / 8};
  }

  struct GatherLoweringConfig {
    GatherLayoutConfig layout;
    VectorizedAccess access;
  };

  // Redistribute a tile into contiguous address chunks: low address bits
  // select columns, followed by row bits. Each subgroup load uses one address
  // per lane; any remaining address bits become low register bits for
  // successive loads. Convert the row offsets to this address layout, load
  // and pack the chunks, then use a subgroup bitcast shuffle to restore the
  // result layout. The shuffle orders components across lanes before moving
  // to the next component.
  //
  // For a tile with W columns, element size E bytes, address size A bytes,
  // and subgroup size S, there are W * E / A lanes per row and S divided by
  // that value rows per subgroup load. The number of loads follows from the
  // tile's total address count divided by S.
  //
  // Unlike the default path, which coalesces only elements already adjacent
  // within each lane, redistribution can gather a larger tile with fewer
  // per-lane load operations when elements are distributed across lanes.
  // This trades the offset conversion and result shuffle for wider accesses.
  static FailureOr<GatherLoweringConfig> buildFastLayoutConfig(
      Operation *op, RankedTensorType resultType, RankedTensorType offXTy,
      const LinearLayout &llEncoding, const LinearLayout &offsetsXLLEncoding,
      Type valueElemTy, unsigned descriptorAlignment, unsigned bytesPerPtr) {
    MLIRContext *ctx = op->getContext();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    // LTS does not implement the GenISA subgroup bitcast shuffle.
    if (mod->hasAttr(TritonIntelGPUDialect::getIsLTSAttrName()))
      return failure();
    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");
    StringAttr kDim1 = S("dim1");
    unsigned elemBits = std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    if (getFreeVariableMasks(resultType)[kRegister] != 0)
      return failure();

    unsigned threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    auto loadConfig = buildDescriptorGatherLoadConfig(
        ctx, llEncoding, offsetsXLLEncoding, valueElemTy, threadsPerWarp,
        bytesPerPtr);
    if (failed(loadConfig))
      return failure();

    unsigned elemBytes = elemBits / 8;
    unsigned chunkElems = loadConfig->bytesPerPtr / elemBytes;
    // Redistribution only saves loads when an address combines elements.
    if (chunkElems == 1)
      return failure();
    if (loadConfig->bytesPerPtr % elemBytes != 0 ||
        !llvm::isPowerOf2_32(chunkElems) ||
        descriptorAlignment % chunkElems != 0)
      return failure();

    StringAttr kDim0 = S("dim0");
    StringAttr kRowSelector = S("row_selector");
    GatherLayoutConfig layout;
    layout.needsSubgroupBitcastShuffle = true;
    layout.numElemsPerLoad = loadConfig->numElemsPerLoad;
    layout.numLoadsPerTile = loadConfig->numLoadsPerTile;
    LinearLayout offsetMapping = std::move(loadConfig->offsetMapping);

    auto ptrToOffX = offsetMapping.sublayout({kLane}, {kRowSelector});
    auto ptrToOffY = offsetMapping.sublayout({kLane}, {kDim1});
    unsigned numPtrToOffY =
        ptrToOffY.removeZeroBasesAlongDim(kLane).getInDimSize(kLane);
    unsigned numPtrToOffX =
        ptrToOffX.removeZeroBasesAlongDim(kLane).getInDimSize(kLane);
    assert(numPtrToOffX * numPtrToOffY == loadConfig->numAddressSlots &&
           "invalid ptrToOffMapping");

    LinearLayout::BasesT rowBases;
    unsigned laneRowMask = 0;
    for (unsigned i = 0; i < offsetMapping.getInDimSizeLog2(kLane); ++i)
      laneRowMask |= offsetMapping.getBasis(kLane, i, kRowSelector);
    for (StringAttr dim : offsetsXLLEncoding.getInDimNames()) {
      std::vector<std::vector<int>> bases;
      if (dim == kRegister) {
        for (unsigned i = 0; i < offsetMapping.getInDimSizeLog2(kRegister);
             ++i) {
          unsigned offsetReg =
              offsetMapping.getBasis(kRegister, i, kRowSelector);
          int row = offsetsXLLEncoding
                        .apply({{kRegister, offsetReg},
                                {kLane, 0},
                                {kWarp, 0},
                                {kBlock, 0}})[0]
                        .second;
          // Rows within the packed tile are now selected by lanes.
          bases.push_back({row & ~static_cast<int>(laneRowMask)});
        }
      } else if (dim == kLane) {
        for (unsigned i = 0; i < offsetMapping.getInDimSizeLog2(kLane); ++i)
          bases.push_back({offsetMapping.getBasis(kLane, i, kRowSelector)});
      } else {
        bases = getInputDimBasesOrCrash(offsetsXLLEncoding, dim.getValue());
      }
      rowBases.insert({dim, std::move(bases)});
    }
    layout.offsetXLayout = LinearLayout(
        std::move(rowBases), {{kDim0, offsetsXLLEncoding.getOutDimSize(kDim0)}},
        /*requireSurjective=*/false);
    if (!layout.offsetXLayout.isSurjective())
      return failure();
    if (loadConfig->numAddressSlots > threadsPerWarp) {
      // Keep the excess address bits in the low register bits.
      auto splitAddressLanes = [&](const LinearLayout &mapping) {
        SmallVector<StringAttr> originalOrder(mapping.getInDimNames());
        SmallVector<StringAttr> reshapeOrder{kLane, kRegister};
        SmallVector<std::pair<StringAttr, int32_t>> dimensions{
            {kLane, threadsPerWarp},
            {kRegister,
             mapping.getInDimSize(kRegister) * loadConfig->numLoadsPerTile}};
        for (StringAttr dim : originalOrder) {
          if (dim == kLane || dim == kRegister)
            continue;
          reshapeOrder.push_back(dim);
          dimensions.push_back({dim, mapping.getInDimSize(dim)});
        }
        return mapping.transposeIns(reshapeOrder)
            .reshapeIns(dimensions)
            .transposeIns(originalOrder);
      };
      offsetMapping = splitAddressLanes(offsetMapping);
      layout.offsetXLayout = splitAddressLanes(layout.offsetXLayout);
    }
    assert(loadConfig->regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    layout.regMapping =
        buildRegisterMapping(*loadConfig->regPackedBases, llEncoding, ctx);

    auto dstType = RankedTensorType::get(
        offXTy.getShape(), offXTy.getElementType(),
        LinearEncodingAttr::get(ctx, layout.offsetXLayout));
    auto conversion = minimalCvtLayout(offXTy, dstType);
    if (llvm::is_contained(conversion.getInDimNames(), kWarp) ||
        llvm::is_contained(conversion.getInDimNames(), kBlock))
      return failure();

    unsigned outerColumnBits = 0;
    unsigned threadColumnBits = 0;
    for (StringAttr dim : {kWarp, kBlock})
      for (unsigned i = 0; i < llEncoding.getInDimSizeLog2(dim); ++i)
        outerColumnBits |= llEncoding.getBasis(dim, i, kDim1);
    for (StringAttr dim : {kRegister, kLane})
      for (unsigned i = 0; i < llEncoding.getInDimSizeLog2(dim); ++i)
        threadColumnBits |= llEncoding.getBasis(dim, i, kDim1);
    // Preserve disjoint outer and thread columns of the address tile.
    if (outerColumnBits & threadColumnBits)
      return failure();

    layout.offsetYMapping =
        offsetMapping.sublayout({kRegister, kLane}, {kDim1})
            .concatIns(llEncoding.sublayout({kWarp, kBlock}, {kDim1}));
    // Shape and y alignment keep the column predicate constant across a
    // chunk. Check every address basis, including SG16's extra register bit.
    for (StringAttr dim : {kRegister, kLane})
      for (unsigned i = 0; i < layout.offsetYMapping.getInDimSizeLog2(dim); ++i)
        if (layout.offsetYMapping.getBasis(dim, i, kDim1) % chunkElems != 0)
          return failure();
    if (outerColumnBits % chunkElems != 0)
      return failure();

    assert(llvm::isPowerOf2_32(layout.numElemsPerLoad) &&
           "elements per load must be a power of two");
    unsigned loadBits = layout.numElemsPerLoad * elemBits;
    unsigned addressBits = loadConfig->bytesPerPtr * 8;
    assert(loadBits == addressBits * layout.numLoadsPerTile &&
           "load width must match the address decomposition");
    VectorizedAccess access{
        layout.numElemsPerLoad,
        vec_ty(IntegerType::get(ctx, addressBits), loadBits / addressBits),
        addressBits / 8};
    return GatherLoweringConfig{std::move(layout), access};
  }

  /// Prefer a redistributed tile whose column chunks share bounds predicates;
  /// otherwise coalesce per lane.
  GatherLoweringConfig buildLayoutConfig(
      Operation *op, RankedTensorType resultType, RankedTensorType offXTy,
      Value desc, Value yOffset, const LinearLayout &llEncoding,
      const LinearLayout &offsetsXLLEncoding, Type valueElemTy) const {
    unsigned elemBits = std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    // Both paths predicate a whole contiguous chunk using its first column.
    unsigned descriptorAlignment =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getDescriptorAlignment(desc, /*dim=*/1, yOffset, elemBits);
    // The subgroup bitcast shuffle assumes unpacked loads of at least 4 bytes
    // per address; try the wider chunks first.
    if (!mlir::triton::intel_env::getBoolEnv(
            "TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_FAST_PATH"))
      for (unsigned bytesPerPtr : {8u, 4u})
        if (auto config = buildFastLayoutConfig(
                op, resultType, offXTy, llEncoding, offsetsXLLEncoding,
                valueElemTy, descriptorAlignment, bytesPerPtr);
            succeeded(config))
          return std::move(*config);

    GatherLayoutConfig layout =
        buildDefaultLayoutConfig(llEncoding, resultType);
    VectorizedAccess access =
        getVectorizedAccess(op, resultType, valueElemTy, descriptorAlignment);
    layout.numElemsPerLoad = access.vec;
    return {std::move(layout), access};
  }
};

struct DescriptorGatherOpConversion
    : public ConvertOpToLLVMPattern<
          mlir::triton::gpu::intel::DescriptorGatherOp>,
      public DescriptorGatherConversionBase {
  using ConvertOpToLLVMPattern<
      mlir::triton::gpu::intel::DescriptorGatherOp>::ConvertOpToLLVMPattern;

  DescriptorGatherOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertOpToLLVMPattern<mlir::triton::gpu::intel::DescriptorGatherOp>(
            converter, benefit),
        DescriptorGatherConversionBase(targetInfo, axisAnalysisPass,
                                       strideAnalysis) {}

  LogicalResult
  matchAndRewrite(mlir::triton::gpu::intel::DescriptorGatherOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return lowerDescriptorGather(op, adaptor, rewriter);
  }

private:
  struct GatherLoadCommon {
    const DescriptorFields &desc;
    ArrayRef<Value> offsetsX;
    Value offsetY;
    Type valueElemTy;
    Type unpackedType;
    Type loadType;
    unsigned alignment;
  };

  struct GatherStringAttrs {
    StringAttr kRegister;
    StringAttr kLane;
    StringAttr kDim1;
  };

  Value emitGatherLoad(mlir::triton::gpu::intel::DescriptorGatherOp op,
                       Location loc, ConversionPatternRewriter &rewriter,
                       Type loadType, const GatherAddressAndPred &gatherAddr,
                       unsigned alignment) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value zero = LLVM::ZeroOp::create(rewriter, loc, loadType);
    if (canUsePredicatedInstructions(op))
      return TritonGEN::PredicatedLoadOp::create(
          rewriter, loc, loadType, gatherAddr.addr, gatherAddr.pred, zero,
          TritonGEN::LoadCacheControl::DEFAULT);

    auto createLoad = [&]() {
      return SmallVector<Value>{b.load(loadType, gatherAddr.addr, alignment)};
    };
    return *LLVM::intel::createPredicatedBlock(rewriter, loc, gatherAddr.pred,
                                               SmallVector<Value, 1>{zero},
                                               createLoad)
                .args_begin();
  }

  Value generatePerLaneLoad(mlir::triton::gpu::intel::DescriptorGatherOp op,
                            Location loc, ConversionPatternRewriter &rewriter,
                            const GatherLoadCommon &common,
                            const GatherStringAttrs &attrs, Value laneId,
                            Value warpId, unsigned registerIdx,
                            const GatherLayoutConfig &layout) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    unsigned numAddresses = 1;
    unsigned wordsPerAddress = 0;
    VectorType packedType;
    Type addressLoadType = common.loadType;
    Value packed;
    if (layout.needsSubgroupBitcastShuffle) {
      numAddresses = layout.numLoadsPerTile;
      packedType = cast<VectorType>(common.loadType);
      wordsPerAddress = packedType.getNumElements() / numAddresses;
      addressLoadType = vec_ty(packedType.getElementType(), wordsPerAddress);
      packed = b.undef(common.loadType);
    }
    for (unsigned addressIdx = 0; addressIdx < numAddresses; ++addressIdx) {
      // Excess logical lane bits are low register bits in offsetYMapping.
      unsigned addressRegister = registerIdx * numAddresses + addressIdx;
      auto offsetsForY =
          applyLinearLayout(loc, rewriter, layout.offsetYMapping,
                            {{attrs.kRegister, b.i32_val(addressRegister)},
                             {attrs.kLane, laneId},
                             {S("warp"), warpId},
                             {S("block"), b.i32_val(0)}});
      Value columnOffset = getNamedOffset(offsetsForY, attrs.kDim1);

      Value offsetX = common.offsetsX[addressRegister];
      Value laneOffsetY = b.add(common.offsetY, columnOffset);
      GatherAddressAndPred gatherAddr = buildGatherAddressAndPred(
          b, rewriter.getContext(), common.valueElemTy, common.desc, offsetX,
          laneOffsetY);

      Value loadRet = emitGatherLoad(op, loc, rewriter, addressLoadType,
                                     gatherAddr, common.alignment);
      if (!layout.needsSubgroupBitcastShuffle)
        return loadRet;
      for (unsigned word = 0; word < wordsPerAddress; ++word)
        packed =
            b.insert_element(packed,
                             b.extract_element(packedType.getElementType(),
                                               loadRet, b.i32_val(word)),
                             b.i32_val(addressIdx * wordsPerAddress + word));
    }
    Value loadRet = packed;
    auto unpackedType = cast<VectorType>(common.unpackedType);
    Type integerType =
        vec_ty(int_ty(common.valueElemTy.getIntOrFloatBitWidth()),
               unpackedType.getNumElements());
    loadRet = TritonGEN::SubGroupBitcastShuffleOp::create(rewriter, loc,
                                                          integerType, loadRet)
                  ->getResult(0);
    if (integerType != common.unpackedType)
      loadRet = b.bitcast(loadRet, common.unpackedType);
    return loadRet;
  }

  LogicalResult
  lowerDescriptorGather(mlir::triton::gpu::intel::DescriptorGatherOp op,
                        OpAdaptor adaptor,
                        ConversionPatternRewriter &rewriter) const {
    Location loc = op->getLoc();
    auto typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();
    // Get the descriptor and indices (no IR generated yet).
    Value llDesc = adaptor.getDesc();
    RankedTensorType offXTy = op.getXOffsets().getType();
    Value offsetY = adaptor.getYOffset();
    // Get result type information
    auto resultType = cast<RankedTensorType>(op.getType());
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(resultType.getEncoding())
            .toLinearLayout(resultType.getShape());
    if (!llEncoding)
      return rewriter.notifyMatchFailure(
          op, "result encoding not convertible to LinearLayout");
    std::optional<LinearLayout> offsetsXLLEncoding =
        cast<DistributedEncodingTrait>(offXTy.getEncoding())
            .toLinearLayout(offXTy.getShape());
    if (!offsetsXLLEncoding)
      return rewriter.notifyMatchFailure(
          op, "offsetsX encoding not convertible to LinearLayout");

    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kDim1 = S("dim1");
    GatherStringAttrs gatherAttrs{kRegister, kLane, kDim1};

    Type valueElemTy = typeConverter->convertType(resultType.getElementType());
    unsigned numElems = getTotalElemsPerThread(resultType);
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    RankedTensorType descTensorType = descType.getBlockType();
    size_t descRank = descTensorType.getRank();

    GatherLoweringConfig config =
        buildLayoutConfig(op, resultType, offXTy, op.getDesc(), op.getYOffset(),
                          *llEncoding, *offsetsXLLEncoding, valueElemTy);
    const GatherLayoutConfig &layoutConfig = config.layout;
    // All validity checks passed; now generate IR.
    DescriptorFields desc = unpackDescriptor(llDesc, descRank, loc, rewriter);

    auto dstEncoding = LinearEncodingAttr::get(ctx, layoutConfig.offsetXLayout);
    auto dstType = RankedTensorType::get(offXTy.getShape(),
                                         offXTy.getElementType(), dstEncoding);
    auto cvt =
        ConvertLayoutOp::create(rewriter, loc, dstType, op.getXOffsets());
    cvt.setForceWarpShuffleAttr(rewriter.getUnitAttr());
    Type loweredType = typeConverter->convertType(dstType);
    // TODO: we can use a new pass to decompose the convert layout inside
    // lowering and remove the conversion cost here by backward propagating the
    // conversion to the source of the offsets.
    Value lowered = UnrealizedConversionCastOp::create(
                        rewriter, loc, loweredType, cvt.getResult())
                        .getResult(0);
    SmallVector<Value> offsetsX =
        unpackTensorElements(loc, lowered, rewriter, dstType);

    // Share lane and warp IDs across column calculations so LLVM can CSE the
    // i32 column offset; a lone copy can then be widened to i64.
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

    unsigned vec = layoutConfig.numElemsPerLoad;
    unsigned regMask = getFreeVariableMasks(resultType)[kRegister];
    LinearLayout shuffleMapping =
        LinearLayout::identity1D(vec, kRegister, kRegister);
    Type unpackedType = LLVM::getVectorType(valueElemTy, vec);
    GatherLoadCommon common{desc,
                            offsetsX,
                            offsetY,
                            valueElemTy,
                            unpackedType,
                            config.access.type,
                            config.access.alignment};

    SmallVector<Value> loadedVals(numElems);
    for (unsigned elemIdx = 0; elemIdx < numElems; elemIdx += vec) {
      if (unsigned canonical = getCanonicalIndex(elemIdx, regMask);
          canonical != elemIdx) {
        for (unsigned i = 0; i < vec; ++i)
          loadedVals[elemIdx + i] = loadedVals[canonical + i];
        continue;
      }

      unsigned registerIdx =
          layoutConfig.regMapping.apply({{kRegister, elemIdx}})[0].second;
      Value ret =
          generatePerLaneLoad(op, loc, rewriter, common, gatherAttrs, laneId,
                              warpId, registerIdx, layoutConfig);
      // Out-of-bounds elements read zero.
      unpackBlockLoadResult(ret, loadedVals, elemIdx, layoutConfig.regMapping,
                            shuffleMapping, {}, unpackedType, vec,
                            /*numPackedVals=*/1, {}, {},
                            /*nanMaskElems=*/{}, loc, rewriter, ctx);
    }

    Value result = packTensorElements(loc, typeConverter, loadedVals, rewriter,
                                      op.getType());
    rewriter.replaceOp(op, {result});
    return success();
  }
};

struct DescriptorScatterOpConversion
    : public ConvertOpToLLVMPattern<
          mlir::triton::gpu::intel::DescriptorScatterOp>,
      public DescriptorGatherConversionBase {
  using ConvertOpToLLVMPattern<
      mlir::triton::gpu::intel::DescriptorScatterOp>::ConvertOpToLLVMPattern;

  DescriptorScatterOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertOpToLLVMPattern<mlir::triton::gpu::intel::DescriptorScatterOp>(
            converter, benefit),
        DescriptorGatherConversionBase(targetInfo, axisAnalysisPass,
                                       strideAnalysis) {}

  LogicalResult
  matchAndRewrite(mlir::triton::gpu::intel::DescriptorScatterOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    RankedTensorType srcTy = op.getSrc().getType();
    if (!srcTy.getEncoding())
      return rewriter.notifyMatchFailure(op, "source has no encoding");

    ModuleOp mod = op->getParentOfType<ModuleOp>();
    ScatterOperands s;
    s.valueElemTy = getTypeConverter()->convertType(srcTy.getElementType());
    s.threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    s.ll = triton::gpu::toLinearLayout(srcTy);
    MLIRContext *ctx = rewriter.getContext();
    StringAttr kRegister = S("register");
    StringAttr kDim0 = S("dim0");
    StringAttr kOffXIdx = S("offx_idx");
    auto rowLayout =
        s.ll.sublayout(llvm::to_vector(s.ll.getInDimNames()), {kDim0});
    auto rowRegisterMapping = rowLayout.invertAndCompose(
        triton::gpu::toLinearLayout(op.getXOffsets().getType()));
    rowRegisterMapping = rowRegisterMapping.sublayout({kRegister}, {kRegister});
    rowRegisterMapping =
        renameLinearLayoutDims(rowRegisterMapping, /*inDimRenames=*/{},
                               /*outDimRenames=*/{{kRegister, kOffXIdx}});
    StringAttr kLane = S("lane");
    s.offMapping = rowRegisterMapping.concatIns(
        LinearLayout::zeros1D(s.threadsPerWarp, kLane, kOffXIdx,
                              rowRegisterMapping.getOutDimSize(kOffXIdx)));

    // The alignment that isAlignedNativeScatter checks in TTIR: rows and y are
    // 16-byte aligned and stride1 is 1.
    unsigned bits = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
    std::optional<SmallVector<ScatterBlockWriteRun>> runs;
    if (supportsSubGroupBlockIO(mod) &&
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .isDescriptorRow16ByteAligned(op.getDesc(), op.getYOffset(), bits))
      runs = getScatterBlockWriteRuns(srcTy);

    s.desc = unpackDescriptor(adaptor.getDesc(), /*rank=*/2, loc, rewriter);
    s.offsetsX = unpackLLElements(loc, adaptor.getXOffsets(), rewriter);
    s.srcElems = unpackTensorElements(loc, adaptor.getSrc(), rewriter, srcTy);
    s.y64 = b.sext(i64_ty, adaptor.getYOffset());
    Value shape0 = b.trunc(i32_ty, s.desc.shapes[0]);
    s.rowLimit = b.zext(i64_ty, shape0);
    if (runs)
      emitBlockWrites(op, *runs, s, rewriter);
    else
      emitPerLaneStores(op, s, rewriter);
    rewriter.eraseOp(op);
    return success();
  }

private:
  struct ScatterOperands {
    LinearLayout ll;
    LinearLayout offMapping;
    DescriptorFields desc;
    SmallVector<Value> offsetsX;
    SmallVector<Value> srcElems;
    Value y64;
    // The gather's row check is `sext(x) <u rowLimit`.
    Value rowLimit;
    Type valueElemTy;
    unsigned threadsPerWarp;
  };

  // Signed, so that a negative y fails it.
  static Value isColInBounds(TritonLLVMOpBuilder &b,
                             const DescriptorFields &desc, Value col64) {
    Value isNonNegative = b.icmp_sge(col64, b.i64_val(0));
    Value isBelowShape = b.icmp_slt(col64, desc.shapes[1]);
    return b.and_(isNonNegative, isBelowShape);
  }

  void emitStore(mlir::triton::gpu::intel::DescriptorScatterOp op,
                 ConversionPatternRewriter &rewriter, Location loc, Value addr,
                 Value val, Value pred, unsigned alignment) const {
    if (canUsePredicatedInstructions(op)) {
      TritonGEN::PredicatedStoreOp::create(
          rewriter, loc, addr, val, pred,
          TritonGEN::StoreCacheControl::DEFAULT);
      return;
    }
    LLVM::intel::createPredicatedBlock(rewriter, loc, pred, [&] {
      TritonLLVMOpBuilder(loc, rewriter).store(val, addr, alignment);
      return ArrayRef<Value>();
    });
  }

  // One sub-group block write per run. Its predicates are uniform, using the
  // sub-group ID, so the collective is never under a lane-divergent branch.
  void emitBlockWrites(mlir::triton::gpu::intel::DescriptorScatterOp op,
                       ArrayRef<ScatterBlockWriteRun> runs,
                       const ScatterOperands &s,
                       ConversionPatternRewriter &rewriter) const {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");
    StringAttr kDim1 = S("dim1");

    auto &axisInfo =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass);
    AxisInfo *descInfo = axisInfo.getAxisInfo(op.getDesc());
    AxisInfo *yInfo = axisInfo.getAxisInfo(op.getYOffset());
    int64_t shapeAlignment =
        descInfo && descInfo->getRank() > 1 ? descInfo->getContiguity(1) : 1;
    int64_t yAlignment = yInfo ? yInfo->getDivisibility(0) : 1;
    // Both ends of a run are multiples of its span when the shape, offset and
    // all contributing layout bases are aligned. It is then entirely in or
    // out of bounds, including at the signed lower boundary.
    auto isAlignedRun = [&](const ScatterBlockWriteRun &run, unsigned start,
                            unsigned count) {
      int64_t span = count * s.threadsPerWarp;
      if (shapeAlignment % span || yAlignment % span ||
          (run.col + start * s.threadsPerWarp) % span)
        return false;
      for (int i = 0; i < s.ll.getInDimSizeLog2(kWarp); ++i)
        if (s.ll.getBasis(kWarp, i, kDim1) % span)
          return false;
      return true;
    };

    SmallVector<std::pair<ScatterBlockWriteRun, bool>> writeRuns;
    for (const ScatterBlockWriteRun &run : runs) {
      if (!isAlignedRun(run, 0, 1)) {
        writeRuns.emplace_back(run, false);
        continue;
      }
      for (unsigned start = 0; start < run.regs.size();) {
        // The initial one-subgroup proof also holds at every later start.
        unsigned count = 1;
        for (unsigned candidate : {8u, 4u, 2u})
          if (start + candidate <= run.regs.size() &&
              isAlignedRun(run, start, candidate)) {
            count = candidate;
            break;
          }
        ScatterBlockWriteRun part{
            {},
            run.row,
            static_cast<int32_t>(run.col + start * s.threadsPerWarp)};
        part.regs.append(run.regs.begin() + start,
                         run.regs.begin() + start + count);
        writeRuns.emplace_back(std::move(part), true);
        start += count;
      }
    }

    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc, /*upperBound=*/nullptr));
    Value warpOk;
    if (int32_t warpMask = s.ll.getFreeVariableMasks().lookup(kWarp)) {
      Value maskedWarpId = b.and_(warpId, b.i32_val(warpMask));
      warpOk = b.icmp_eq(maskedWarpId, b.i32_val(0));
    }
    Value laneId = b.zext(i64_ty, getLaneAndWarpId(rewriter, loc).first);
    unsigned wordBits = s.valueElemTy.getIntOrFloatBitWidth();
    Type wordTy = int_ty(wordBits);
    auto toWord = [&](unsigned reg) {
      Value elem = s.srcElems[reg];
      return elem.getType() == wordTy ? elem : b.bitcast(elem, wordTy);
    };

    for (const auto &[run, aligned] : writeRuns) {
      auto coords = applyLinearLayout(loc, rewriter, s.ll,
                                      {{kRegister, b.i32_val(run.regs[0])},
                                       {kLane, b.i32_val(0)},
                                       {kWarp, warpId},
                                       {kBlock, b.i32_val(0)}});
      unsigned xIdx =
          s.offMapping.apply({{kRegister, run.regs[0]}, {kLane, 0}})[0].second;
      Value x = targetInfo.shuffleIdx(rewriter, loc, s.offsetsX[xIdx], /*i=*/0);
      Value x64 = b.sext(i64_ty, x);
      Value rowOk = b.icmp_ult(x64, s.rowLimit);
      Value rowOffset = b.mul(x64, s.desc.strides[0]);
      Value c0 = b.add(s.y64, b.zext(i64_ty, getNamedOffset(coords, kDim1)));
      Value ge = b.icmp_sge(c0, b.i64_val(0));
      Value upper = aligned
                        ? b.icmp_slt(c0, s.desc.shapes[1])
                        : b.icmp_sle(c0, b.sub(s.desc.shapes[1],
                                               b.i64_val(run.regs.size() *
                                                         s.threadsPerWarp)));
      Value winOk = b.and_(ge, upper);

      Value inWindow = maybeAnd(rewriter, loc, warpOk, b.and_(rowOk, winOk));
      LLVM::intel::createPredicatedBlock(rewriter, loc, inWindow, [&] {
        Value offset = b.add(rowOffset, c0);
        Value addr = b.gep(ptr_ty(ctx, 1), s.valueElemTy, s.desc.base, offset);
        Value data;
        if (run.regs.size() == 1) {
          data = toWord(run.regs[0]);
        } else {
          data = b.undef(vec_ty(wordTy, run.regs.size()));
          for (auto [i, reg] : llvm::enumerate(run.regs))
            data = b.insert_element(data, toWord(reg), b.i32_val(i));
        }
        TritonGEN::SubGroupBlockWriteOp::create(rewriter, loc, addr, data);
        return ArrayRef<Value>();
      });

      if (aligned)
        continue;
      Value outOfWindow = b.xor_(winOk, b.true_val());
      Value inRows =
          maybeAnd(rewriter, loc, warpOk, b.and_(rowOk, outOfWindow));
      LLVM::intel::createPredicatedBlock(rewriter, loc, inRows, [&] {
        Value laneCol = b.add(c0, laneId);
        for (auto [i, reg] : llvm::enumerate(run.regs)) {
          Value col = b.add(laneCol, b.i64_val(i * s.threadsPerWarp));
          Value offset = b.add(rowOffset, col);
          Value addr =
              b.gep(ptr_ty(ctx, 1), s.valueElemTy, s.desc.base, offset);
          Value colOk = isColInBounds(b, s.desc, col);
          emitStore(op, rewriter, loc, addr, toWord(reg), colOk, wordBits / 8);
        }
        return ArrayRef<Value>();
      });
    }
  }

  // Coalesce adjacent columns within each lane, as in the default gather path.
  void emitPerLaneStores(mlir::triton::gpu::intel::DescriptorScatterOp op,
                         const ScatterOperands &s,
                         ConversionPatternRewriter &rewriter) const {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    StringAttr kRegister = S("register");
    StringAttr kLane = S("lane");
    StringAttr kWarp = S("warp");
    StringAttr kBlock = S("block");
    StringAttr kDim1 = S("dim1");
    RankedTensorType srcTy = op.getSrc().getType();

    unsigned descriptorAlignment =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getDescriptorAlignment(op.getDesc(), /*dim=*/1, op.getYOffset(),
                                    s.valueElemTy.getIntOrFloatBitWidth());
    VectorizedAccess access =
        getVectorizedAccess(op, srcTy, s.valueElemTy, descriptorAlignment);
    unsigned vec = access.vec;

    llvm::MapVector<StringAttr, int32_t> freeVarMasks =
        getFreeVariableMasks(srcTy);
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    for (unsigned vecStart = 0; vecStart < s.srcElems.size(); vecStart += vec) {
      if (!isCanonicalIndex(vecStart, freeVarMasks.lookup(kRegister)))
        continue;
      unsigned xIdx =
          s.offMapping.apply({{kRegister, vecStart}, {kLane, 0}})[0].second;
      auto coords = applyLinearLayout(loc, rewriter, s.ll,
                                      {{kRegister, b.i32_val(vecStart)},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, b.i32_val(0)}});
      Value x64 = b.sext(i64_ty, s.offsetsX[xIdx]);
      Value col64 = b.add(s.y64, b.zext(i64_ty, getNamedOffset(coords, kDim1)));
      Value rowOk = b.icmp_ult(x64, s.rowLimit);
      Value inBounds = b.and_(rowOk, isColInBounds(b, s.desc, col64));
      Value pred = maybeAnd(rewriter, loc, inBounds, threadPred);
      Value rowOffset = b.mul(x64, s.desc.strides[0]);
      Value colOffset = b.mul(col64, s.desc.strides[1]);
      Value offset = b.add(rowOffset, colOffset);
      Value addr = b.gep(ptr_ty(ctx, 1), s.valueElemTy, s.desc.base, offset);
      Value packed = b.undef(vec_ty(s.valueElemTy, vec));
      for (unsigned i = 0; i < vec; ++i)
        packed =
            b.insert_element(packed, s.srcElems[vecStart + i], b.i32_val(i));
      Value val = b.bitcast(packed, access.type);
      emitStore(op, rewriter, loc, addr, val, pred, access.alignment);
    }
  }
};

struct DescriptorLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::DescriptorLoadOp>,
      public LoadStoreConversionBase {
  using ConvertOpToLLVMPattern<
      triton::DescriptorLoadOp>::ConvertOpToLLVMPattern;

  DescriptorLoadOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::DescriptorLoadOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  /// Loads a single-row tile whose bounds checks are all block-level with
  /// sub-group block reads under one uniform branch. Returns the loaded
  /// elements, or std::nullopt when the load must take the gather path.
  std::optional<SmallVector<Value>>
  lowerToSubGroupBlockRead(triton::DescriptorLoadOp op, OpAdaptor adaptor,
                           ConversionPatternRewriter &rewriter,
                           RankedTensorType resultType, Type valueElemTy,
                           unsigned descRank, ArrayRef<int32_t> blockLevelDims,
                           PaddingOption padding) const {
    if (mlir::triton::intel_env::getBoolEnv(
            "TRITON_INTEL_DISABLE_DESCRIPTOR_SG_BLOCK_READ") ||
        !supportsSubGroupBlockIO(op->getParentOfType<ModuleOp>()))
      return std::nullopt;
    std::optional<SubGroupBlockRead> read = matchSubGroupBlockRead(
        resultType,
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>()));
    if (!read)
      return std::nullopt;
    // Every read base must be aligned to the word size. The descriptor's
    // divisibility is 1 unless its innermost stride is 1 (AxisInfoExt), so this
    // also rejects non-contiguous rows. The fast-dim index is a multiple of the
    // block width, hence of the word, on this path.
    AxisInfo *descInfo =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getAxisInfo(op.getDesc());
    int64_t descDiv =
        descInfo && descInfo->getRank() == static_cast<int>(descRank)
            ? descInfo->getDivisibility(descRank - 1)
            : 1;
    if ((descDiv & -descDiv) < read->wordTy.getWidth() / 8)
      return std::nullopt;

    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    ValueRange indices = adaptor.getIndices();
    DescriptorFields desc =
        unpackDescriptor(adaptor.getDesc(), descRank, loc, rewriter);
    Value inBounds;
    for (int32_t d : blockLevelDims)
      inBounds = maybeAnd(rewriter, loc, inBounds,
                          emitInDescBounds(b, indices[d], desc.shapes[d]));
    assert(inBounds && "a uniform-mask load checks at least one dimension");

    LinearLayout ll = triton::gpu::toLinearLayout(resultType);
    StringAttr kReg = str_attr("register"), kLane = str_attr("lane"),
               kWarp = str_attr("warp"), kBlock = str_attr("block");
    unsigned numElems = ll.getInDimSize(kReg);
    unsigned rankDelta = descRank - resultType.getRank();
    Type readTy = read->vec == 1 ? Type(read->wordTy)
                                 : Type(vec_ty(read->wordTy, read->vec));
    Type chunkTy = read->chunkElems == 1
                       ? valueElemTy
                       : Type(vec_ty(valueElemTy, read->chunkElems));
    TritonGEN::LoadCacheControl cacheControl = tritonToIntelCacheModifier(op);
    auto emitReads = [&]() {
      // IGC sees the sub-group id as uniform, but not tid / threadsPerWarp.
      Value warpId = arith::IndexCastOp::create(
          rewriter, loc, i32_ty,
          mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                          /*upperBound=*/nullptr));
      SmallVector<Value> vals(numElems);
      for (unsigned g = 0; g < read->numGroups; ++g) {
        auto coords =
            applyLinearLayout(loc, rewriter, ll,
                              {{kReg, b.i32_val(g << read->groupShift)},
                               {kLane, b.i32_val(0)},
                               {kWarp, warpId},
                               {kBlock, b.i32_val(0)}});
        Value offset = b.i32_val(0);
        for (unsigned i = 0; i < descRank; ++i) {
          Value idx = i < rankDelta
                          ? indices[i]
                          : b.add(indices[i], coords[i - rankDelta].second);
          offset = b.add(offset, b.mul(idx, b.trunc(i32_ty, desc.strides[i])));
        }
        Value ptr = b.gep(ptr_ty(ctx, 1), valueElemTy, desc.base, offset);
        Value words = TritonGEN::SubGroupBlockReadOp::create(
            rewriter, loc, readTy, ptr, cacheControl);
        for (unsigned j = 0; j < read->vec; ++j) {
          Value word = read->vec == 1 ? words
                                      : b.extract_element(read->wordTy, words,
                                                          b.i32_val(j));
          Value chunk = b.bitcast(word, chunkTy);
          unsigned reg = (g << read->groupShift) + j * read->chunkElems;
          for (unsigned s = 0; s < read->chunkElems; ++s)
            vals[reg + s] =
                read->chunkElems == 1
                    ? chunk
                    : b.extract_element(valueElemTy, chunk, b.i32_val(s));
        }
      }
      return vals;
    };
    SmallVector<Value> fill(
        numElems, paddingConstant(rewriter, loc, resultType.getElementType(),
                                  valueElemTy, padding));
    Block &end = LLVM::intel::createPredicatedBlock(rewriter, loc, inBounds,
                                                    fill, emitReads);
    return SmallVector<Value>(end.args_begin(), end.args_end());
  }

  LogicalResult
  matchAndRewrite(triton::DescriptorLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();

    // Get the descriptor and indices
    Value llDesc = adaptor.getDesc();
    ValueRange indices =
        adaptor.getIndices(); // These are the offsets (i32 values)

    // Get result type information
    auto resultType = cast<RankedTensorType>(op.getType());
    Type valueElemTy = typeConverter->convertType(resultType.getElementType());
    // Bools are bytes in memory, as for tl.load; each is narrowed below.
    bool isBool = valueElemTy.isInteger(1);
    if (isBool)
      valueElemTy = i8_ty;
    unsigned numElems = getTotalElemsPerThread(resultType);

    // Descriptor rank may differ from result rank for rank-reducing loads.
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    RankedTensorType descTensorType = descType.getBlockType();
    size_t descRank = descTensorType.getRank();

    // Resolve the out-of-bounds fill value. Provenance is validated *before*
    // the `ttig.desc_padding` attribute is trusted: the attribute is only
    // stamped (by MaterializeBlockPointer) when every candidate descriptor
    // agreed, so the defining ops are the stronger evidence of the two.
    // Checking them first is safe because findDescriptorDefinitions is
    // all-or-nothing -- any untraceable path yields an empty set -- so it can
    // degrade a divergent set to empty but never fabricate a disagreement.
    mlir::triton::intel::DescriptorDefinitions defs =
        mlir::triton::intel::findDescriptorDefinitions(op.getDesc());
    std::optional<PaddingOption> tracedPadding = defs.consistentPadding();
    auto paddingAttr = op->getAttrOfType<triton::PaddingOptionAttr>(
        TritonIntelGPUDialect::getDescPaddingAttrName());

    // Traceable provenance whose candidates disagree: no single compile-time
    // fill value exists, so the descriptor-native path cannot represent this
    // load (part of issue #8102). The TTIR pointer expansion
    // (RewriteTensorDescriptorToPointer) carries the padding mode as a runtime
    // value and selects the fill per branch, and it evicts such descriptors
    // from the descriptor-native path, so this is only reachable from
    // hand-written TTGIR. Fail loudly rather than silently picking a mode.
    if (!defs.empty() && !tracedPadding)
      return op.emitError(
          "descriptor padding is divergent: the operations defining this "
          "descriptor disagree, so there is no single out-of-bounds fill "
          "value; such a descriptor must be expanded to pointers by the "
          "'triton-intel-rewrite-tensor-descriptor-to-pointer' pass, which "
          "encodes the padding mode as a runtime value");

    // The attribute is only stamped when provenance agreed, so a disagreement
    // here means it is stale or hand-written. Neither value can be preferred
    // over the other, and quietly keeping one would reintroduce the silent
    // substitution this check exists to prevent.
    if (paddingAttr && tracedPadding &&
        paddingAttr.getValue() != *tracedPadding)
      return op.emitError("'ttig.desc_padding' disagrees with the padding of "
                          "the operations defining this descriptor");

    if (!paddingAttr && tracedPadding)
      return op.emitError(
          "'ttig.desc_padding' is missing but the operations defining this "
          "descriptor agree on a padding mode: the attribute is stamped by "
          "the 'tritonintelgpu-materialize-block-pointer' pass whenever they "
          "do, so add it to this operation (or run that pass) instead of "
          "relying on the lowering to re-derive it");

    PaddingOption padding;
    if (paddingAttr) {
      padding = paddingAttr.getValue();
    } else {
      // Empty trace: some path reaches an untraceable value (e.g. an opaque
      // function argument in hand-written TTGIR). The trace is all-or-nothing,
      // so other paths may still reach a traceable producer whose padding is
      // lost here. The LLVM descriptor struct carries no padding field, so
      // fall back to PAD_ZERO -- the declared default of
      // `tt.make_tensor_descriptor`. This is a compatibility fallback, not a
      // derivation of the descriptor's padding.
      padding = PaddingOption::PAD_ZERO;
    }

    // Build the boundary-check dimension lists. Classify each dimension:
    //   - perElementDims: shape[i] or offset[i] is NOT divisible by
    //   blockShape[i].
    //     These require per-element mask: (offset[i]+index[i]) < shape[i] &&
    //     (offset[i]+index[i]) >= 0.
    //   - blockLevelDims: Both shape[i] and offset[i] ARE divisible by
    //   blockShape[i].
    //     These use a uniform (block-level) check on the base offset only:
    //     offset[i] < shape[i] && offset[i] >= 0. Divisibility means the tile
    //     is all-in or all-out, but NOT necessarily in-bounds — a fully
    //     out-of-bounds tile (offset >= shape) must be predicated to preserve
    //     zero-padding semantics.
    // `defs` is the provenance already computed for the padding resolution
    // above.
    ArrayRef<int64_t> blockShape = descTensorType.getShape();
    SmallVector<int32_t> perElementDims, blockLevelDims;
    for (size_t i = 0; i < descRank; ++i) {
      int64_t bs = blockShape[i];
      if (bs > 0 && defs.allSatisfy([&](MakeTensorDescOp d) {
            return isDivisible(d.getShape()[i], bs);
          }) &&
          isDivisible(op.getIndices()[i], bs)) {
        blockLevelDims.push_back(i);
      } else {
        perElementDims.push_back(i);
      }
    }

    if (perElementDims.empty() && !isBool) {
      if (std::optional<SmallVector<Value>> vals = lowerToSubGroupBlockRead(
              op, adaptor, rewriter, resultType, valueElemTy, descRank,
              blockLevelDims, padding)) {
        rewriter.replaceOp(op, packTensorElements(loc, typeConverter, *vals,
                                                  rewriter, op.getType()));
        return success();
      }
    }

    SmallVector<Value> ptrElems, maskElems, otherElems;
    std::tie(ptrElems, maskElems, otherElems) =
        convertTensorDescriptorToTensorOfPtr(
            loc, llDesc, indices, resultType, descRank, valueElemTy, rewriter,
            perElementDims, blockLevelDims, padding);

    // Determine vectorization by querying the descriptor's address-level
    // AxisInfo, analogous to how LoadOp queries getVectorSize(ptr).
    unsigned vec =
        getDescriptorVecSize(hasSupport256bLoadStore(op), op.getDesc(),
                             op.getIndices(), resultType, valueElemTy);

    // vectorized iteration through all pointer elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const int numVecs = numElems / vec;

    // Load redundantly in all dims except reg
    llvm::MapVector<StringAttr, int> freeVarMasks =
        getFreeVariableMasks(resultType);
    uint32_t regMask = freeVarMasks[str_attr("register")];

    SmallVector<Value> loadedVals;
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      if (unsigned canonicalVecStart = getCanonicalIndex(vecStart, regMask);
          vecStart != canonicalVecStart) {
        // For redundant registers, refer back to the canonical load
        for (unsigned iVec = 0; iVec < vec; ++iVec)
          loadedVals.push_back(loadedVals[canonicalVecStart + iVec]);
        continue;
      }

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      assert((width / valueElemNBits) * nWords * numVecs == numElems);

      SmallVector<Type> retTys(nWords, IntegerType::get(ctx, width));
      Type retTy = retTys.size() > 1
                       ? vec_ty(IntegerType::get(ctx, width), nWords)
                       : retTys[0];

      Value addrElem = b.bitcast(ptrElems[vecStart], ptr_ty(ctx, 1 /*global*/));
      uint32_t alignment = nWords * width / 8;

      auto createLoadWithAttrs = [&]() {
        return SmallVector<Value>{b.load(retTy, addrElem, alignment,
                                         /*isVolatile=*/false,
                                         getNonTemporalFlag(op))};
      };

      Value ret;
      if (maskElems.empty()) {
        // No boundary checks needed (neither per-element nor block-level): emit
        // an unconditional load.
        ret = createLoadWithAttrs()[0];
      } else {
        Value pred = maskElems[vecStart];

        // Build the "other" value for out-of-bounds elements.
        Value other_ = b.undef(retTy);
        for (size_t ii = 0; ii < nWords; ++ii) {
          size_t size = width / valueElemNBits;
          VectorType vecTy = vec_ty(valueElemTy, size);
          Value v = b.undef(vecTy);
          for (size_t s = 0; s < size; ++s) {
            Value falseVal = otherElems[vecStart + ii * size + s];
            Value sVal = createIndexAttrConstant(
                rewriter, loc, typeConverter->getIndexType(), s);
            v = b.insert_element(vecTy, v, falseVal, sVal);
          }
          v = b.bitcast(v, IntegerType::get(ctx, width));
          other_ =
              (nWords > 1)
                  ? b.insert_element(
                        retTy, other_, v,
                        createIndexAttrConstant(
                            rewriter, loc, typeConverter->getIndexType(), ii))
                  : v;
        }
        assert(other_ && "Expecting a valid value");

        if (canUsePredicatedInstructions(op)) {
          auto cacheModifier = tritonToIntelCacheModifier(op);
          ret = TritonGEN::PredicatedLoadOp::create(
              rewriter, loc, retTy, addrElem, pred, other_, cacheModifier);
        } else {
          Block &endBlock = LLVM::intel::createPredicatedBlock(
              rewriter, loc, pred, SmallVector<Value, 1>{other_},
              createLoadWithAttrs);
          ret = *endBlock.args_begin();
        }
      }
      assert(ret && "Expecting a valid value");

      // Extract and store return values
      SmallVector<Value> rets;
      for (unsigned int ii = 0; ii < nWords; ++ii) {
        Value curr = isa<VectorType>(retTy)
                         ? b.extract_element(IntegerType::get(ctx, width), ret,
                                             b.i32_val(ii))
                         : ret;
        unsigned numElem = width / valueElemNBits;
        if (numElem == 1)
          curr = b.bitcast(curr, valueElemTy);
        else
          curr = b.bitcast(curr, LLVM::getVectorType(valueElemTy, numElem));
        rets.push_back(curr);
      }

      int tmp = width / valueElemNBits;
      for (size_t ii = 0; ii < vec; ++ii) {
        Value loaded = rets[ii / tmp];
        if (isa<VectorType>(loaded.getType()))
          loaded = b.extract_element(valueElemTy, loaded, b.i32_val(ii % tmp));
        if (isBool)
          loaded = b.icmp_ne(loaded, b.i8_val(0));
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packTensorElements(loc, typeConverter, loadedVals,
                                            rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct DescriptorStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::DescriptorStoreOp>,
      public LoadStoreConversionBase {
  using ConvertOpToLLVMPattern<
      triton::DescriptorStoreOp>::ConvertOpToLLVMPattern;

  DescriptorStoreOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::DescriptorStoreOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::DescriptorStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();

    // Get the descriptor, value, and indices
    Value llDesc = adaptor.getDesc();
    Value llValue = adaptor.getSrc();
    auto indices = adaptor.getIndices(); // These are the offsets (i32 values)

    // Get value type information
    auto valueTy = cast<RankedTensorType>(op.getSrc().getType());
    Type valueElemTy = typeConverter->convertType(valueTy.getElementType());
    // Bools are bytes in memory, as for tl.store.
    if (valueElemTy.isInteger(1))
      valueElemTy = i8_ty;
    unsigned numElems = getTotalElemsPerThread(valueTy);

    // Descriptor rank may differ from stored value rank for rank-reducing
    // stores.
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    RankedTensorType descTensorType = descType.getBlockType();
    size_t descRank = descTensorType.getRank();

    // Build the boundary-check dimension lists (same logic as load).
    ArrayRef<int64_t> blockShape = descTensorType.getShape();
    mlir::triton::intel::DescriptorDefinitions defs =
        mlir::triton::intel::findDescriptorDefinitions(op.getDesc());
    SmallVector<int32_t> perElementDims, blockLevelDims;
    for (size_t i = 0; i < descRank; ++i) {
      int64_t bs = blockShape[i];
      if (bs > 0 && defs.allSatisfy([&](MakeTensorDescOp d) {
            return isDivisible(d.getShape()[i], bs);
          }) &&
          isDivisible(op.getIndices()[i], bs)) {
        blockLevelDims.push_back(i);
      } else {
        perElementDims.push_back(i);
      }
    }

    // Reuse the shared gather/scatter operand computation.
    SmallVector<Value> ptrElems, maskElems, dummyOther;
    std::tie(ptrElems, maskElems, dummyOther) =
        convertTensorDescriptorToTensorOfPtr(loc, llDesc, indices, valueTy,
                                             descRank, valueElemTy, rewriter,
                                             perElementDims, blockLevelDims);

    // Unpack the value elements
    auto valueElems = unpackTensorElements(loc, llValue, rewriter, valueTy);
    assert(ptrElems.size() == valueElems.size());

    // NOTE: DescriptorStoreOp does not have a mask operand.
    // Unlike StoreOp which has an optional mask.
    // We use the redundant thread predicate for deduplication across
    // warps/blocks.
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];

    // Determine vectorization by querying the descriptor's address-level
    // AxisInfo, analogous to how StoreOp queries getVectorSize(ptr).
    unsigned vec =
        getDescriptorVecSize(hasSupport256bLoadStore(op), op.getDesc(),
                             op.getIndices(), valueTy, valueElemTy);

    const size_t dtsize =
        std::max<int>(1, valueElemTy.getIntOrFloatBitWidth() / 8);
    const size_t valueElemNBits = dtsize * 8;

    unsigned elemsPerThread = numElems;
    const int numVecs = elemsPerThread / vec;

    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      if (!isCanonicalIndex(vecStart, regMask)) {
        // Don't emit store ops for redundant elements within a thread
        continue;
      }

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      Type valArgTy = IntegerType::get(ctx, width);
      auto wordTy = vec_ty(valueElemTy, wordNElems);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        // llWord is a width-len composition
        Value llWord = b.undef(wordTy);
        // Insert each value element to the composition
        for (size_t elemIdx = 0; elemIdx < wordNElems; ++elemIdx) {
          const size_t elemOffset = vecStart + wordIdx * wordNElems + elemIdx;
          assert(elemOffset < valueElems.size());
          Value elem = valueElems[elemOffset];
          if (elem.getType().isInteger(1))
            elem = b.zext(i8_ty, elem);
          elem = b.bitcast(elem, valueElemTy);

          llWord = b.insert_element(wordTy, llWord, elem, b.i32_val(elemIdx));
        }
        llWord = b.bitcast(llWord, valArgTy);
        std::string constraint =
            (width == 64) ? "l" : ((width == 32) ? "r" : "c");
        asmArgs.emplace_back(llWord, constraint);
      }

      // Combine the thread redundancy predicate with the per-element boundary
      // mask (always present for DescriptorStoreOp since we check all dims).
      Value maskVal = threadPred;
      if (maskElems.size() > 0) {
        auto mask = maskElems[vecStart];
        maskVal = maybeAnd(rewriter, loc, threadPred, mask);
      }

      auto vecTy = vec_ty(valArgTy, nWords);
      Value vecWord = b.undef(vecTy);
      for (size_t index = 0; index < asmArgs.size(); ++index) {
        auto llWord = asmArgs[index].first;
        if (nWords == 1)
          vecWord = llWord;
        else
          vecWord = b.insert_element(vecTy, vecWord, llWord, b.i32_val(index));
      }

      Value addrElem = b.bitcast(ptrElems[vecStart], ptr_ty(ctx, 1 /*global*/));
      uint32_t alignment = nWords * width / 8;

      // NOTE: DescriptorStoreOp does not have isVolatile or cache attributes.
      // StoreOp has these and uses getNonTemporalFlag.
      // For now, generate a simple store without non-temporal hints.
      // TODO: Consider adding cache hint support if needed.
      auto createStoreWithAttrs = [&]() {
        bool isVolatile = false;
        bool isNonTemporal = false;
        b.store(vecWord, addrElem, alignment, isVolatile, isNonTemporal);
        return ArrayRef<Value>();
      };

      if (!maskVal) {
        (void)createStoreWithAttrs();
      } else if (canUsePredicatedInstructions(op)) {
        // DescriptorStoreOp does not have a cache attribute, so use DEFAULT.
        auto cacheModifier = TritonGEN::StoreCacheControl::DEFAULT;
        TritonGEN::PredicatedStoreOp::create(rewriter, loc, addrElem, vecWord,
                                             maskVal, cacheModifier);
      } else {
        LLVM::intel::createPredicatedBlock(rewriter, loc, maskVal,
                                           createStoreWithAttrs);
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct DescriptorStoreOpToBlockIOConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::DescriptorStoreOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::DescriptorStoreOp>::ConvertTritonGPUOpToLLVMPattern;

  DescriptorStoreOpToBlockIOConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      const PackedDescriptorStoreAlignmentAnalysis &packedAlignment,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::DescriptorStoreOp>(converter,
                                                                   benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis),
        packedAlignment(packedAlignment) {}

  LogicalResult
  matchAndRewrite(triton::DescriptorStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // --- Pre-conditions ---
    if (!isDescriptorBlockIOCandidate(op))
      return failure();

    // Get source tensor type and encoding.
    auto tensorType = cast<RankedTensorType>(op.getSrc().getType());

    // FIXME: Support rank > 2 by iterating over batch dimensions.
    if (tensorType.getRank() != 2)
      return failure();

    // Read memory layout from block_io attribute (set by
    // MaterializeBlockPointer).
    StringRef blockIOName = TritonIntelGPUDialect::getBlockIOAttrName();
    StringAttr blockIOAttr = op->getAttrOfType<StringAttr>(blockIOName);
    assert(
        blockIOAttr &&
        "block_io attribute required; checked by isDescriptorBlockIOCandidate");
    const bool memoryRowMajor = (blockIOAttr.getValue() == "row_major");
    assert(memoryRowMajor && "column_major descriptor store not yet supported");
    Attribute encoding = tensorType.getEncoding();

    // --- Linear layout and tile size ---
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorType.getShape());
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");

    unsigned contiguousDim = memoryRowMajor ? 1 : 0;
    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();

    // TODO: DescriptorStoreOp has no mask operand, so maskAxisInfo is always
    // null. If masking support is added in the future, axis info should be
    // propagated here.
    AxisInfo *maskAxisInfo = nullptr;

    // Validate the store tile through the shared helper: it computes the tile
    // geometry, enforces the HW address payload restriction, rejects transpose,
    // and forces vBlocks to 1.
    BlockIOTileSizeInfo sizeInfo = BlockIOTileSizeInfo::unknown();
    bool foldedColumnBlock = false;
    if (!validate2DBlockStoreTile(llEncoding.value(), contiguousDim,
                                  elemSizeInBits, tensorType, nullptr,
                                  maskAxisInfo, sizeInfo, foldedColumnBlock,
                                  allowStoreColumnBlockFold(op, op.getSrc())))
      return failure();
    // A widened row doubles the span checked against column 0 below; keep the
    // narrow row when only the wider one could straddle it.
    if (foldedColumnBlock && needs2DBlockIOAlignmentCompensation(op)) {
      unsigned colIdx =
          op.getIndices().size() - tensorType.getRank() + sizeInfo.colDim;
      int64_t span = int64_t(sizeInfo.tileWidth) * sizeInfo.numElemPerPackedVal;
      if (classifyColumnZero(op.getIndices()[colIdx],
                             adaptor.getIndices()[colIdx],
                             span) == ColumnZero::MayStraddle) {
        [[maybe_unused]] bool valid = validate2DBlockStoreTile(
            llEncoding.value(), contiguousDim, elemSizeInBits, tensorType,
            nullptr, maskAxisInfo, sizeInfo, foldedColumnBlock,
            /*allowColumnBlockFold=*/false);
        assert(valid && "the narrow tile passed the same checks");
      }
    }

    auto [tileHeight, tileWidth, numPackedVals, vBlocks, rowDim, colDim,
          isTransposeRequired, useVNNIFormat, regPackedBases] =
        std::move(sizeInfo);
    assert(!useVNNIFormat && "2D block store does not support VNNI");
    unsigned packedElemSizeInBits = elemSizeInBits * numPackedVals;

    auto &axisInfo =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass);
    AxisInfo *colInfo = axisInfo.getAxisInfo(op.getIndices().back());
    if (numPackedVals > 1 &&
        (!colInfo || colInfo->getDivisibility(0) % numPackedVals))
      return failure();
    if (needs2DBlockIOAlignmentCompensation(op) && packedElemSizeInBits > 32) {
      assert(packedElemSizeInBits == 64 &&
             "d64 is the only packed size wider than 32 bits");
      if (!packedAlignment.isAligned(op))
        return failure();
    }

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                        /*upperBound=*/nullptr));

    // --- Unpack tensor descriptor struct ---
    unsigned rank = tensorType.getRank();
    auto descType = cast<triton::TensorDescType>(op.getDesc().getType());
    unsigned descRank = descType.getBlockType().getRank();
    assert(descRank >= rank &&
           "descriptor rank must be >= source rank for descriptor store");
    unsigned rankDelta = descRank - rank;
    auto mapSrcDimToDescDim = [rankDelta](unsigned dim) {
      return dim + rankDelta;
    };
    DescriptorFields desc =
        unpackDescriptor(adaptor.getDesc(), descRank, loc, rewriter);

    const unsigned descRowDim = mapSrcDimToDescDim(rowDim);
    const unsigned descColDim = mapSrcDimToDescDim(colDim);

    unsigned numElems = getTotalElemsPerThread(tensorType);

    // Each leading index selects a 2D plane: fold it into the base, as
    // LowerTo2DBlockLoad does for loads, and bounds-check it in the predicate.
    ValueRange leadingIndices = adaptor.getIndices().take_front(rankDelta);
    // A sub-byte stride has no byte size to check, as in
    // isLeadingRebaseAligned.
    if (!leadingIndices.empty() && elemSizeInBits % 8 != 0)
      return failure();
    // A 2D block store needs the 4-byte-aligned base MaterializeBlockPointer
    // proves for the descriptor, and rebasing by a 4-byte multiple keeps it.
    // Its tag vouches for runtime strides, so only folded ones are checked.
    const int64_t elemBytes = elemSizeInBits / 8;
    for (auto [index, stride] : llvm::zip(leadingIndices, desc.strides)) {
      std::optional<int64_t> folded =
          triton::intel::getFoldedConstantValue(stride);
      int64_t strideBytes;
      if (folded && !triton::intel::isConstant(index, 0) &&
          (llvm::MulOverflow(*folded, elemBytes, strideBytes) ||
           strideBytes % 4 != 0))
        return failure();
    }
    Value base = desc.base;
    for (auto [index, stride] : llvm::zip(leadingIndices, desc.strides)) {
      Value offset = b.mul(b.sext(i64_ty, index), stride);
      base = b.gep(ptr_ty(ctx, 1), eltTy, base, offset);
    }

    // The base pointer is uniform across all elements (unlike tensor-of-
    // pointers where each element may have a different pointer).
    SmallVector<Value> ptrElems(numElems, base);

    // --- Shapes (base width / height for 2D block IO payload) ---
    // TensorDesc carries shape as i64 values. The 2D block IO payload
    // expects baseWidth in bytes and baseHeight in elements. Both are
    // narrowed to the HW's 24-bit surface field (see kMax2DBlockField),
    // so a compile-time-foldable value exceeding that limit bails the
    // pattern out rather than silently corrupting the surface descriptor.
    Value shapeRow = desc.shapes[descRowDim]; // i64
    Value shapeCol = desc.shapes[descColDim]; // i64
    Value baseWidth =
        narrowSurfaceBytesOrNull(rewriter, loc, shapeCol,
                                 /*elemBytes=*/elemSizeInBits / 8);
    Value baseHeight = narrowSurfaceRowsOrNull(rewriter, loc, shapeRow);

    // --- Pitch (row stride in bytes) ---
    // TODO: DescriptorStoreOp does not expose a "memory order" attribute, so
    // we always use the row-major stride dimension. Once a memory order
    // attribute is added, this should be adjusted.
    Value strideForPitch = desc.strides[descRowDim]; // i64
    Value pitch = narrowSurfaceBytesOrNull(rewriter, loc, strideForPitch,
                                           /*elemBytes=*/elemSizeInBits / 8);
    if (!baseWidth || !baseHeight || !pitch)
      return failure();

    // --- Offsets ---
    // Unlike block pointers which store offsets in the struct, tensor
    // descriptors receive offsets via the indices operand.
    auto indices = adaptor.getIndices();
    assert(indices.size() == descRank &&
           "descriptor index count must match descriptor rank");
    SmallVector<Value> baseOffsets(indices.begin(), indices.end());

    // --- Get the LLVM values for store values ---
    SmallVector<Value> valElems =
        unpackTensorElements(loc, adaptor.getSrc(), rewriter, tensorType);
    assert(valElems.size() == numElems &&
           "the number of store values does not match the number of elements");

    // Although the getBlockTileShape makes sure there is no duplication within
    // a warp, we still need to deduplicate across warps and blocks.
    const llvm::MapVector<StringAttr, int> &freeVarMasks =
        getFreeVariableMasks(tensorType);
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    threadPred = maybeAnd(
        rewriter, loc, threadPred,
        emitDroppedDimsInBoundsPred(b, leadingIndices, desc.shapes, rankDelta));

    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());
    assert((!foldedColumnBlock || unsigned(tileWidth) == 2 * threadsPerWarp) &&
           "a widened row spans the sub-group twice");

    Type packedType = IntegerType::get(ctx, packedElemSizeInBits);
    unsigned numPackedElemsPerStore = (tileHeight * tileWidth) / threadsPerWarp;
    Type store2DGenXType =
        LLVM::getVectorType(packedType, numPackedElemsPerStore);
    unsigned numElemsPerStore = numPackedElemsPerStore * numPackedVals;
    Type store2DComposeType = LLVM::getVectorType(eltTy, numElemsPerStore);

    StringAttr kRegister = str_attr("register");
    StringAttr kLane = str_attr("lane");
    StringAttr kWarp = str_attr("warp");
    StringAttr kBlock = str_attr("block");

    assert(regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    std::vector<std::vector<int>> bases(regPackedBases->size());
    llvm::transform(*regPackedBases, bases.begin(),
                    [](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, llEncoding->getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);

    // The compensation exposes columns [-misalign/elemBytes, 0) to the store. A
    // 2D store cannot be masked per element: drop one wholly left of 0 through
    // its row and leave a possibly straddling one to the masked scatter.
    bool redirectNegCol = false;
    if (needs2DBlockIOAlignmentCompensation(op)) {
      ColumnZero colZero = classifyColumnZero(
          op.getIndices()[descColDim], baseOffsets[descColDim],
          int64_t(tileWidth) * numPackedVals);
      if (colZero == ColumnZero::MayStraddle)
        return failure();
      redirectNegCol = colZero == ColumnZero::Aligned;
    }

    TritonGEN::StoreCacheControl cacheControl = get2DBlockStoreCacheControl(
        op, tileWidth * packedElemSizeInBits / 8,
        tensorType.getDimSize(colDim) * elemSizeInBits / 8);

    // --- Emit 2D block stores ---
    for (size_t valIdx = 0; valIdx < numElems; valIdx += numElemsPerStore) {
      unsigned registerIdx = regMapping.apply({{kRegister, valIdx}})[0].second;

      auto offsets = applyLinearLayout(loc, rewriter, *llEncoding,
                                       {{kRegister, b.i32_val(registerIdx)},
                                        {kLane, b.i32_val(0)},
                                        {kWarp, warpId},
                                        {kBlock, b.i32_val(0)}});
      assert(offsets.size() == 2 && "only support 2D tensor for now.");

      Value addrElem = ptrElems[registerIdx];

      // For tensor descriptors, we always have shape information and always
      // perform boundary protection on all dimensions (unlike block pointers
      // where boundaryCheck is user-specified).
      Value offsetX = b.add(baseOffsets[descColDim], offsets[colDim].second);
      Value offsetY = b.add(baseOffsets[descRowDim], offsets[rowDim].second);

      // Tensor descriptors always encode full shape bounds, so we always
      // use the descriptor's baseWidth/baseHeight for HW boundary
      // protection (no need to expand or adjust like block pointers).
      Value adjustedBaseWidth = baseWidth;
      Value adjustedBaseHeight = baseHeight;

      Value pred = threadPred;
      if (redirectNegCol)
        pred = maybeAnd(rewriter, loc, pred, b.icmp_sge(offsetX, b.i32_val(0)));
      if (pred) {
        // We leverage the GPU block I/O hardware out-of-bound protection
        // feature by setting the offset to an invalid value when 'pred'
        // is false (the HW will not store out-of-bounds values).
        offsetY = b.select(pred, offsetY, adjustedBaseHeight);
      }

      assert(numPackedVals > 0 && "numPackedVals should be greater than zero.");

      // Build the payload in register order, then permute it into tile order.
      SmallVector<unsigned> registerIndices;
      registerIndices.reserve(numElemsPerStore);
      for (size_t i = 0; i < numElemsPerStore; ++i)
        registerIndices.push_back(
            regMapping.apply({{kRegister, valIdx + i}})[0].second);
      SmallVector<unsigned> orderedIndices(registerIndices);
      llvm::sort(orderedIndices);
      Value storeVal = LLVM::UndefOp::create(rewriter, loc, store2DComposeType);
      for (auto [i, registerIdx] : llvm::enumerate(orderedIndices))
        storeVal =
            b.insert_element(storeVal, valElems[registerIdx], b.i32_val(i));
      if (registerIndices != orderedIndices) {
        SmallVector<int32_t> indices;
        indices.reserve(numElemsPerStore);
        for (unsigned registerIdx : registerIndices)
          indices.push_back(llvm::lower_bound(orderedIndices, registerIdx) -
                            orderedIndices.begin());
        storeVal = LLVM::ShuffleVectorOp::create(
            rewriter, loc, store2DComposeType, storeVal, storeVal,
            rewriter.getDenseI32ArrayAttr(indices));
      }
      if (store2DComposeType != store2DGenXType)
        storeVal = b.bitcast(storeVal, store2DGenXType);
      auto newOp = TritonGEN::Matrix2DBlockStoreOp::create(
          rewriter, loc, addrElem, adjustedBaseWidth, adjustedBaseHeight, pitch,
          // offsetX was in terms of original elements. The 2D block IO requires
          // offsetX to be in terms of packed elements.
          packedOffsetX(b, offsetX, numPackedVals, redirectNegCol), offsetY,
          packedElemSizeInBits, tileWidth, tileHeight,
          /*v_blocks, only 1 supported*/ 1, storeVal, cacheControl);
      if (foldedColumnBlock)
        newOp->setAttr("triton_gen.genisa_row_layout", rewriter.getUnitAttr());

      if (failed(newOp.verify())) {
        // Delete the op so that the verifier will not abort the pass
        // pipeline later, as we can fail this path and try a different
        // approach.
        rewriter.eraseOp(newOp);
        return failure();
      }
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  const PackedDescriptorStoreAlignmentAnalysis &packedAlignment;
};

struct StoreOpToBlockIOConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::StoreOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::StoreOp>::ConvertTritonGPUOpToLLVMPattern;

  StoreOpToBlockIOConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::StoreOp>(converter, benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  /// A store's surface clamps and the pitch they were proven for: at least
  /// max(row bytes, 64), plus 63 when the target needs alignment compensation.
  struct SurfaceClamp : StoreBoundaryClamp {
    int64_t pitchBytes;
  };

  /// For a store whose tile the mask's constancy rejects or shortens,
  /// the mask's clamps (remapped) along the dims it relaxes, and in \p sizeInfo
  /// and \p foldedColumnBlock the relaxed tile. Builds no IR and sets both only
  /// on success.
  std::optional<SurfaceClamp>
  matchSurfaceClamp(triton::StoreOp op, const LinearLayout &ll,
                    unsigned contiguousDim, unsigned elemSizeInBits,
                    AxisInfo *maskAxisInfo, bool allowColumnBlockFold,
                    BlockIOTileSizeInfo &sizeInfo, bool &foldedColumnBlock,
                    ConversionPatternRewriter &rewriter) const {
    auto tensorType = cast<RankedTensorType>(op.getValue().getType());
    if (!op.getMask() || !maskAxisInfo || tensorType.getRank() != 2)
      return std::nullopt;

    // The pitch `matchAndRewrite` emits via `getPitch`, narrowed so that no
    // failure can follow: no stride-0 or annotated row, and only a pitch the
    // verifier accepts.
    unsigned pitchTensorDim = 1 - contiguousDim;
    int64_t rowStride = getStride(op.getPtr(), pitchTensorDim);
    int64_t pitch = rowStride * elemSizeInBits / 8;
    std::optional<int64_t> pitchBytes;
    if (!op->hasAttr(TritonIntelGPUDialect::getBlockIOStrideAttrName()) &&
        rowStride > 0 && pitch >= 64 && pitch <= kMax2DBlockField &&
        pitch % 16 == 0)
      pitchBytes = pitch;
    StoreBoundaryClamp clamp = matchStoreBoundaryClamp(
        op, contiguousDim, pitchBytes,
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass));

    // Only a column constancy below the unmasked tile's width, or a row one
    // below its height, is relaxed; any other keeps today's checks, e.g. a
    // non-power of two from a `tt.constancy` hint. The widths compared are
    // unfolded.
    auto unmasked = BlockIOTileSizeInfo::unknown();
    bool unmaskedFolded = false;
    if (!validate2DBlockStoreTile(
            ll, contiguousDim, elemSizeInBits, tensorType, nullptr,
            /*maskAxisInfo=*/nullptr, unmasked, unmaskedFolded,
            /*allowColumnBlockFold=*/false))
      return std::nullopt;
    AxisInfo::DimVectorT constancy = maskAxisInfo->getConstancy();
    if (constancy[contiguousDim] >=
        unmasked.tileWidth * unmasked.numElemPerPackedVal)
      clamp.col.reset();
    if (constancy[pitchTensorDim] >= unmasked.tileHeight)
      clamp.row.reset();
    if (!clamp.col && !clamp.row)
      return std::nullopt;
    if (clamp.col)
      constancy[contiguousDim] = clamp.col->extent;
    if (clamp.row)
      constancy[pitchTensorDim] = clamp.row->extent;

    AxisInfo relaxed(maskAxisInfo->getContiguity(),
                     maskAxisInfo->getDivisibility(), constancy,
                     maskAxisInfo->getConstantValue());
    auto relaxedInfo = BlockIOTileSizeInfo::unknown();
    bool relaxedFolded = false;
    if (!validate2DBlockStoreTile(ll, contiguousDim, elemSizeInBits, tensorType,
                                  nullptr, &relaxed, relaxedInfo, relaxedFolded,
                                  allowColumnBlockFold))
      return std::nullopt;
    assert(relaxedInfo.colDim == static_cast<int>(contiguousDim) &&
           relaxedInfo.rowDim == static_cast<int>(pitchTensorDim) &&
           "a block store tile is never transposed");

    // A valid tile the relaxation does not grow is lowered as it is; an invalid
    // one is `unknown()`, which no relaxed tile equals.
    if (relaxedInfo.tileHeight == sizeInfo.tileHeight &&
        relaxedInfo.tileWidth == sizeInfo.tileWidth)
      return std::nullopt;

    // The shift is whole granules, so it must be whole packed elements.
    if (clamp.col) {
      unsigned granuleElems =
          get2DBlockIOWidthGranuleBytes(elemSizeInBits) / (elemSizeInBits / 8);
      if (granuleElems % relaxedInfo.numElemPerPackedVal != 0)
        return std::nullopt;
    }

    auto remap = [&](std::optional<StoreDimClamp> &dim) {
      if (!dim)
        return true;
      if (dim->base) {
        dim->base = rewriter.getRemappedValue(dim->base);
        if (!dim->base)
          return false;
      }
      if (auto bound = dyn_cast<Value>(dim->bound)) {
        Value remapped = rewriter.getRemappedValue(bound);
        if (!remapped)
          return false;
        dim->bound = remapped;
      }
      return true;
    };
    if (!remap(clamp.col) || !remap(clamp.row))
      return std::nullopt;
    sizeInfo = std::move(relaxedInfo);
    foldedColumnBlock = relaxedFolded;
    return SurfaceClamp{clamp, *pitchBytes};
  }

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isBlockIOCandidate(op))
      return failure();

    // Get the max tile shape supported by the layout.
    auto tensorType = cast<RankedTensorType>(op.getValue().getType());
    Attribute encoding = tensorType.getEncoding();
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorType.getShape());
    assert(llEncoding.has_value() &&
           "unexpected failure when getting linear layout");

    // TODO: use the axis info to general the handling for both regular
    // pointer and block pointer.
    Attribute blockIOAttr =
        op->getAttr(TritonIntelGPUDialect::getBlockIOAttrName());
    auto mode = symbolizeBlockIOMode(cast<StringAttr>(blockIOAttr).getValue());
    if (!mode)
      return failure();
    const bool memoryRowMajor = isMemoryRowMajor(op);
    const unsigned rank = tensorType.getRank();
    if (rank > 2)
      return failure();
    unsigned contiguousDim = memoryRowMajor ? rank - 1 : rank - 2;

    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();
    // Get the maximum tile shapes for the given mask constancy.
    AxisInfo *maskAxisInfo = nullptr;
    if (op.getMask()) {
      maskAxisInfo =
          const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
              .getAxisInfo(op.getMask());
    }
    BlockIOTileSizeInfo sizeInfo = BlockIOTileSizeInfo::unknown();
    MLIRContext *ctx = rewriter.getContext();

    bool allowFold = allowStoreColumnBlockFold(op, op.getValue());
    bool foldedColumnBlock = false;
    bool tileIsValid = validate2DBlockStoreTile(
        llEncoding.value(), contiguousDim, elemSizeInBits, tensorType, nullptr,
        maskAxisInfo, sizeInfo, foldedColumnBlock, allowFold);
    // A valid tile whose mask is constant over the unmasked tile's height is
    // lowered as it is.
    auto unmasked = BlockIOTileSizeInfo::unknown();
    bool unmaskedFolded = false;
    std::optional<SurfaceClamp> clamp;
    if (!tileIsValid ||
        (rank == 2 && maskAxisInfo &&
         validate2DBlockStoreTile(*llEncoding, contiguousDim, elemSizeInBits,
                                  tensorType, nullptr, /*maskAxisInfo=*/nullptr,
                                  unmasked, unmaskedFolded,
                                  /*allowColumnBlockFold=*/false) &&
         maskAxisInfo->getConstancy(1 - contiguousDim) < unmasked.tileHeight))
      clamp = matchSurfaceClamp(op, *llEncoding, contiguousDim, elemSizeInBits,
                                maskAxisInfo, allowFold, sizeInfo,
                                foldedColumnBlock, rewriter);
    if (!tileIsValid && !clamp)
      return failure();

    auto [tileHeight, tileWidth, numPackedVals, vBlocks, rowDim, colDim,
          isTransposeRequired, useVNNIFormat, regPackedBases] =
        std::move(sizeInfo);
    assert(!useVNNIFormat && "2D block store does not support VNNI");
    unsigned packedElemSizeInBits = elemSizeInBits * numPackedVals;

    AxisInfo *ptrInfo =
        const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
            .getAxisInfo(op.getPtr());
    if (packedElemSizeInBits > 32 &&
        (!ptrInfo || ptrInfo->getDivisibility(contiguousDim) % 8))
      return failure();

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value warpId = arith::IndexCastOp::create(
        rewriter, loc, i32_ty,
        mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                        /*upperBound=*/nullptr));

    Value llPtr = adaptor.getPtr();
    Value ptr = op.getPtr();
    unsigned numElems = getTotalElemsPerThread(tensorType);

    // Get the LLVM values for pointers
    SmallVector<Value> ptrElems =
        unpackTensorElements(loc, llPtr, rewriter, op.getPtr().getType());
    assert(ptrElems.size() == numElems &&
           "the number of pointer values is not matched with the number of "
           "elements");

    SmallVector<Value> maskElems;
    Value llMask = adaptor.getMask();
    // Get the LLVM values for mask
    if (llMask) {
      maskElems =
          unpackTensorElements(loc, llMask, rewriter, op.getMask().getType());
      assert(maskElems.size() == numElems &&
             "the number of mask values is not matched with the number of "
             "elements");
    }

    Value baseWidth =
        b.i32_val(vBlocks * tileWidth * (packedElemSizeInBits / 8));
    Value baseHeight = b.i32_val(tileHeight);

    // Use the explicit stride attribute if set by the 1D→2D reshape,
    // otherwise compute pitch from pointer element analysis.
    Value pitch;
    if (auto pitchBytes = getAnnotated1DReshapePitch(op, elemSizeInBits)) {
      pitch = b.i32_val(*pitchBytes);
    } else {
      // Always get the stride of the row dim since block store only supports
      // row major matrix.
      int64_t rowStride = getStride(ptr, rowDim);
      if (rowStride == 0) {
        // stride=0 along rowDim means each row is mapped to the same location.
        // It must be a store height=1 tile. We can set the pitch to an
        // arbitrary value since the row offset is always 0, as long as we can
        // satisfy the HW address payload restriction for the given tile width
        // and element size. Account for the downstream 64-byte alignment
        // compensation (up to 63 bytes added to base_width) and the umax(64)
        // floor so that pitch >= adjusted base_width is always satisfied.
        if (tileHeight != 1)
          return failure();
        constexpr int64_t MIN_PITCH = 64;
        constexpr int64_t MAX_ALIGN_OVERHEAD = 63;
        int64_t surfaceWidthBytes =
            tensorType.getDimSize(colDim) * elemSizeInBits / 8;
        int64_t maxAdjustedWidth =
            std::max(MIN_PITCH, surfaceWidthBytes) + MAX_ALIGN_OVERHEAD;
        // Pitch must be a multiple of 16 bytes.
        pitch = b.i32_val(
            llvm::alignTo(std::max(MIN_PITCH, maxAdjustedWidth), int64_t(16)));
      } else {
        pitch = getPitch(rewriter, ptr, elemSizeInBits, rowDim);
      }
    }
    if (!pitch)
      return failure();

    // The surface ends at the column bound and, when that leaves it narrower
    // than 64 bytes, grows to the left by `colShift`. It ends at the row bound.
    Value colWidth, colShift, colShiftElems, rowHeight;
    if (clamp) {
      // The clamp is only proven for the pitch `matchSurfaceClamp` checked.
      if (getConstantIntValue(pitch) != clamp->pitchBytes)
        return failure();
      auto materialize = [&](OpFoldResult bound) -> Value {
        if (auto value = dyn_cast<Value>(bound))
          return value;
        auto attr = cast<IntegerAttr>(cast<Attribute>(bound));
        return LLVM::ConstantOp::create(rewriter, loc, attr.getType(), attr);
      };
      if (clamp->col) {
        unsigned elemBytes = elemSizeInBits / 8;
        colWidth = computeColLimitWidth(
            rewriter, loc, materialize(clamp->col->bound), clamp->col->base,
            clamp->col->extent, elemBytes);
        colShift = b.smax(b.sub(b.i32_val(64), colWidth), b.i32_val(0));
        colShiftElems = b.udiv(colShift, b.i32_val(elemBytes));
      }
      if (clamp->row)
        rowHeight =
            computeRowLimitHeight(rewriter, loc, materialize(clamp->row->bound),
                                  clamp->row->base, clamp->row->extent);
    }
    Value offsetBaseX = b.i32_val(0);
    Value offsetBaseY = b.i32_val(0);

    // Get the LLVM values for store values
    SmallVector<Value> valElems = unpackTensorElements(
        loc, adaptor.getValue(), rewriter, op.getValue().getType());
    assert(valElems.size() == numElems &&
           "the number of store values does not match the number of elements");

    // Although the getBlockTileShape make sure there is no duplication within
    // warp, still need to deduplicate the value in across warps and blocks;
    const llvm::MapVector<StringAttr, int> &freeVarMasks =
        getFreeVariableMasks(tensorType);
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);

    unsigned threadsPerWarp =
        TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());
    assert((!foldedColumnBlock || unsigned(tileWidth) == 2 * threadsPerWarp) &&
           "a widened row spans the sub-group twice");

    Type packedType =
        IntegerType::get(ctx, packedElemSizeInBits); // make it opaque type.
    unsigned numPackedElemsPerStore = (tileHeight * tileWidth) / threadsPerWarp;
    Type store2DGenXType =
        LLVM::getVectorType(packedType, numPackedElemsPerStore);
    unsigned numElemsPerStore = numPackedElemsPerStore * numPackedVals;
    Type store2DComposeType = LLVM::getVectorType(eltTy, numElemsPerStore);

    StringAttr kRegister = str_attr("register");
    StringAttr kLane = str_attr("lane");
    StringAttr kWarp = str_attr("warp");
    StringAttr kBlock = str_attr("block");

    assert(regPackedBases.has_value() &&
           "invalid register bases for packing elems.");
    std::vector<std::vector<int>> bases(regPackedBases->size());
    llvm::transform(*regPackedBases, bases.begin(),
                    [](int base) { return std::vector<int>{base}; });
    LinearLayout regMapping({{kRegister, bases}},
                            {{kRegister, llEncoding->getInDimSize(kRegister)}},
                            /*requireSurjective=*/true);

    // 2D block stores still ignore an explicit cache modifier, as before; only
    // make sure write-back does not override it.
    TritonGEN::StoreCacheControl cacheControl =
        getCachePolicy(op.getCachePolicyAttr()).cacheModifier ==
                CacheModifier::NONE
            ? get2DBlockStoreCacheControl(
                  op, tileWidth * packedElemSizeInBits / 8,
                  tensorType.getDimSize(colDim) * elemSizeInBits / 8)
            : TritonGEN::StoreCacheControl::DEFAULT;

    // Right now only support to stack the values into a vector in sequential
    // order.
    for (size_t valIdx = 0; valIdx < numElems; valIdx += numElemsPerStore) {
      unsigned registerIdx = regMapping.apply({{kRegister, valIdx}})[0].second;

      // Need to apply the linear layout to get the offsets to the base of
      // the block pointer.
      // TODO: add annotation uniform to the offsets. Make sure the IGC
      // detect the offsets as uniform.
      auto offsets = applyLinearLayout(loc, rewriter, *llEncoding,
                                       {{kRegister, b.i32_val(registerIdx)},
                                        {kLane, b.i32_val(0)},
                                        {kWarp, warpId},
                                        {kBlock, b.i32_val(0)}});
      // TODO: To support rank > 2 tensor, we need to add the offsets of
      // other dim to the base.
      assert(offsets.size() == 2 && "only support 2D tensor for now.");

      // TODO: the threadPred has to be the uniform value. Maybe just add an
      // attribute to notify IGC about this information.
      Value pred = threadPred;
      Value addrElem =
          targetInfo.shuffleIdx(rewriter, loc, ptrElems[registerIdx], 0);
      Value adjustedBaseWidth = baseWidth, adjustedBaseHeight = baseHeight;

      // Adjust the baseWidth, offsetX and base address use the original base
      // of the BLOCK.
      Value offsetX = offsets[colDim].second;
      Value offsetY = b.i32_val(0);
      // Moving the origin left and `x` right by one shift keeps the message.
      Value x0 = offsetX;
      if (colWidth)
        offsetX = b.add(x0, colShiftElems);
      Value negOffsetX = b.sub(b.i32_val(0), offsetX);
      addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, negOffsetX);
      // The offset is in number of original elements. So we need to scale it
      // by element bytes size.
      adjustedBaseWidth =
          b.add(baseWidth, b.mul(x0, b.i32_val(elemSizeInBits / 8)));
      adjustedBaseWidth = b.umax(adjustedBaseWidth, b.i32_val(64));
      if (colWidth)
        adjustedBaseWidth =
            b.add(b.umin(adjustedBaseWidth, colWidth), colShift);
      // Counted from the message's first row; a message with no row left has
      // a false `pred`, so the floor of 1 the encoding needs writes nothing.
      if (rowHeight)
        adjustedBaseHeight =
            b.smax(b.sub(rowHeight, offsets[rowDim].second), b.i32_val(1));

      // Use the top-left address and mask of the block to store the data.
      // (The first value refer by the registerIdx.)
      if (maskElems.size()) {
        assert(maskElems.size() == valElems.size() &&
               "Invalid size of the masks.");
        auto mask = maskElems[registerIdx];
        pred = maybeAnd(rewriter, loc, pred, mask);
        pred = targetInfo.shuffleIdx(rewriter, loc, pred, 0);
      }

      if (pred) {
        // We leverage the GPU block I/O hardware out-of-bound protection
        // feature by setting the offset to an invalid value when 'pred'
        // is false (the HW will not read out-of-bounds values).
        offsetY = b.select(pred, offsetY, adjustedBaseHeight);
      }
      assert(numPackedVals > 0 && "numPackedVals should be greater than zero.");

      // Compose the matrix by stacking the scalar into vector.
      Value storeVal = LLVM::UndefOp::create(rewriter, loc, store2DComposeType);
      for (size_t i = 0; i < numElemsPerStore; ++i) {
        unsigned registerIdx =
            regMapping.apply({{kRegister, valIdx + i}})[0].second;
        storeVal =
            b.insert_element(storeVal, valElems[registerIdx], b.i32_val(i));
      }
      if (store2DComposeType != store2DGenXType)
        storeVal = b.bitcast(storeVal, store2DGenXType);
      auto newOp = TritonGEN::Matrix2DBlockStoreOp::create(
          rewriter, loc, addrElem, adjustedBaseWidth, adjustedBaseHeight, pitch,
          // offsetX was in terms of original elements. The 2d block io requires
          // offsetX to be in terms of packed elements.
          b.udiv(offsetX, b.i32_val(numPackedVals)), offsetY,
          packedElemSizeInBits, tileWidth, tileHeight,
          /*v_blocks, only 1 supported*/ 1, storeVal, cacheControl);
      if (foldedColumnBlock)
        newOp->setAttr("triton_gen.genisa_row_layout", rewriter.getUnitAttr());

      if (failed(newOp.verify())) {
        // delete the op so that the verifier will not abort the pass
        // pipeline later, as we can fail this path and try a different
        // approach.
        rewriter.eraseOp(newOp);
        return failure();
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct StoreOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::StoreOp>,
      public LoadStoreConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::StoreOp>::ConvertTritonGPUOpToLLVMPattern;

  StoreOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::StoreOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *typeConverter = getTypeConverter();
    MLIRContext *ctx = rewriter.getContext();
    Value ptr = op.getPtr();
    Value llMask = adaptor.getMask();

    // Determine the vectorization size
    Type valueTy = op.getValue().getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    unsigned vec = getVectorSize(hasSupport256bLoadStore(op), ptr);
    // Statically-provable alignment of the mask (i.e. the mask is proven
    // constant over blocks of this many elements). Unlike vec, this is no
    // longer used to shrink the vectorization width: even when the mask
    // isn't statically uniform across a vec-group, we still try a single
    // wide store gated on a dynamic AND of the group's mask elements,
    // falling back to the exact per-element behavior otherwise (see below).
    unsigned maskAlignment = llMask ? getMaskAlignment(op.getMask()) : vec;

    Value llPtr = adaptor.getPtr();
    SmallVector<Value> ptrElems =
        unpackTensorElements(loc, llPtr, rewriter, ptr.getType());
    SmallVector<Value> maskElems;
    if (llMask)
      maskElems =
          unpackTensorElements(loc, llMask, rewriter, op.getMask().getType());

    Value llValue = adaptor.getValue();
    auto valueElems =
        unpackTensorElements(loc, llValue, rewriter, op.getValue().getType());
    assert(ptrElems.size() == valueElems.size());
    assert(!maskElems.size() ||
           valueElems.size() == maskElems.size() && "Mask size mismatch");

    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];

    const size_t dtsize =
        std::max<int>(1, valueElemTy.getIntOrFloatBitWidth() / 8);
    const size_t valueElemNBits = dtsize * 8;

    // Widens an i1 element to i8 (stores don't support sub-byte types) and
    // bitcasts it to the store's element type.
    auto toElemTy = [&](Value elem) {
      if (elem.getType().isInteger(1))
        elem = b.sext(i8_ty, elem);
      return b.bitcast(elem, valueElemTy);
    };

    // Dispatches a (possibly predicated) store of `value` to `addr`: an
    // unconditional store if `pred` is null, a `TritonGEN::PredicatedStoreOp`
    // if predicated instructions are available for `op`, or a branch-guarded
    // plain store (via `storeFn`) otherwise.
    auto emitPredicatedStore = [&](Value pred, Value addr, Value value,
                                   auto storeFn) {
      if (!pred)
        (void)storeFn();
      else if (canUsePredicatedInstructions(op)) {
        auto cacheModifier = tritonToIntelCacheModifier(op);
        TritonGEN::PredicatedStoreOp::create(rewriter, loc, addr, value, pred,
                                             cacheModifier);
      } else
        LLVM::intel::createPredicatedBlock(rewriter, loc, pred, storeFn);
    };

    unsigned elemsPerThread = getTotalElemsPerThread(valueTy);
    const int numVecs = elemsPerThread / vec;
    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      if (!isCanonicalIndex(vecStart, regMask)) {
        // Don't emit store ops for redundant elements within a thread
        continue;
      }
      // TODO: optimization when ptr is AddPtr with constant offset
      size_t in_off = 0;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      // TODO(Superjomn) Add cache policy fields to StoreOp.
      // TODO(Superjomn) Deal with cache policy here.

      Type valArgTy = IntegerType::get(ctx, width);
      auto wordTy = vec_ty(valueElemTy, wordNElems);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        // llWord is a width-len composition
        Value llWord = b.undef(wordTy);
        // Insert each value element to the composition
        for (size_t elemIdx = 0; elemIdx < wordNElems; ++elemIdx) {
          const size_t elemOffset = vecStart + wordIdx * wordNElems + elemIdx;
          assert(elemOffset < valueElems.size());
          Value elem = toElemTy(valueElems[elemOffset]);

          llWord = b.insert_element(wordTy, llWord, elem, b.i32_val(elemIdx));
        }
        llWord = b.bitcast(llWord, valArgTy);
        std::string constraint =
            (width == 64) ? "l" : ((width == 32) ? "r" : "c");
        asmArgs.emplace_back(llWord, constraint);
      }

      auto vecTy = vec_ty(valArgTy, nWords);
      Value vecWord = b.undef(vecTy);
      for (int index = 0; index < asmArgs.size(); ++index) {
        auto llWord = asmArgs[index].first;
        if (nWords == 1)
          vecWord = llWord;
        else
          vecWord = b.insert_element(vecTy, vecWord, llWord, b.i32_val(index));
      }

      Value addrElem = b.bitcast(ptrElems[vecStart], ptr_ty(ctx, 1 /*global*/));
      uint32_t alignment = nWords * width / 8;
      auto createStoreWithAttrs = [&]() {
        bool isVolatile = false;
        b.store(vecWord, addrElem, alignment, isVolatile,
                getNonTemporalFlag(op));
        return ArrayRef<Value>();
      };

      // Emits the exact single-element fallback that today's code emits when
      // vec == 1, applied to a single lane `i` of the current group. Used
      // both for the statically-uniform-mask case (vec == 1 always falls
      // here) and as the "slow" per-element arm when the mask isn't
      // statically uniform across the whole group.
      auto storeSingleElem = [&](size_t i) {
        Value elem = toElemTy(valueElems[vecStart + i]);

        Value addrElemI =
            b.bitcast(ptrElems[vecStart + i], ptr_ty(ctx, 1 /*global*/));
        uint32_t alignmentI = dtsize;
        auto createSingleStoreWithAttrs = [&]() {
          bool isVolatile = false;
          b.store(elem, addrElemI, alignmentI, isVolatile,
                  getNonTemporalFlag(op));
          return ArrayRef<Value>();
        };

        Value predI = threadPred;
        if (maskElems.size() > 0)
          predI = maybeAnd(rewriter, loc, threadPred, maskElems[vecStart + i]);

        emitPredicatedStore(predI, addrElemI, elem, createSingleStoreWithAttrs);
      };

      if (maskElems.empty() || maskAlignment >= vec) {
        // Either unmasked, or the mask is statically provably uniform across
        // this whole group: behavior identical to before this change.
        Value maskVal = threadPred;
        if (maskElems.size() > 0)
          maskVal = maybeAnd(rewriter, loc, threadPred, maskElems[vecStart]);

        emitPredicatedStore(maskVal, addrElem, vecWord, createStoreWithAttrs);
      } else {
        // The mask isn't statically uniform across the group. Try a single
        // wide store gated on a dynamic AND of the group's mask elements
        // (the common case away from boundaries); otherwise fall back to
        // the exact per-element behavior, preserving correctness.
        Value groupMask = maskElems[vecStart];
        for (size_t i = 1; i < vec; ++i)
          groupMask = b.and_(groupMask, maskElems[vecStart + i]);
        Value fastMaskVal = maybeAnd(rewriter, loc, threadPred, groupMask);

        LLVM::intel::createTwoArmedPredicatedBlock(
            rewriter, loc, fastMaskVal, createStoreWithAttrs, [&]() {
              for (size_t i = 0; i < vec; ++i)
                storeSingleElem(i);
            });
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct AtomicCASOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::AtomicCASOp>,
      public LoadStoreConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::AtomicCASOp>::ConvertTritonGPUOpToLLVMPattern;

  AtomicCASOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::AtomicCASOp>(converter,
                                                             benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    assert(moduleOp && "Parent ModuleOp not found for AtomicCASOp");

    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();

    auto ptrElements =
        unpackTensorElements(loc, llPtr, rewriter, op.getPtr().getType());
    auto cmpElements =
        unpackTensorElements(loc, llCmp, rewriter, op.getCmp().getType());
    auto valElements =
        unpackTensorElements(loc, llVal, rewriter, op.getVal().getType());

    auto valueTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(valueTy);
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : valueTy;
    auto valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    auto elemsPerThread = getTotalElemsPerThread(op.getVal().getType());

    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value mask =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];
    SmallVector<Value> resultVals(elemsPerThread);

    MemSemantic memSem = op.getSem();
    LLVM::AtomicOrdering successOrdering = getMemoryOrdering(memSem)
                                               ? *getMemoryOrdering(memSem)
                                               : LLVM::AtomicOrdering::acq_rel;
    LLVM::AtomicOrdering failureOrdering = LLVM::AtomicOrdering::monotonic;

    bool support16BitAtomics = moduleOp->hasAttr(
        TritonIntelGPUDialect::getSupport16BitAtomicsAttrName());

    for (size_t i = 0; i < elemsPerThread; ++i) {
      if (auto canonicalStart = getCanonicalIndex(i, regMask);
          canonicalStart != i) {
        resultVals[i] = resultVals[canonicalStart];
        continue;
      }

      Value casPtr = ptrElements[i];
      Value casCmp = cmpElements[i];
      Value casVal = valElements[i];

      assert((valueElemNBits == 16 || valueElemNBits == 32 ||
              valueElemNBits == 64) &&
             "Unexpected width");

      Value ret;
      Value zero = b.int_val(valueElemNBits, 0);
      if (valueElemNBits == 16 && !support16BitAtomics) {
        op.emitWarning("'tt.atomic_cas' op fp16/bf16 datatype is not supported "
                       "in the target HW, software emulation is an "
                       "experimental feature (use at own risk)");

        Block *endBlock =
            emulate16BitsCAS(rewriter, loc, casPtr, casCmp, casVal,
                             mask ? mask : b.true_val(), {zero});
        ret = endBlock->getArgument(0);
      } else {
        if (op.getResult().use_empty() && memSem != MemSemantic::RELAXED)
          TritonGEN::BarrierOp::create(rewriter, loc,
                                       TritonGEN::MemFence::GLOBAL);

        auto createAtomicCASInstruction = [&]() -> SmallVector<Value, 1> {
          Value localCasCmp = b.bitcast(casCmp, zero.getType());
          Value localCasVal = b.bitcast(casVal, zero.getType());

          auto cmpxchg = LLVM::AtomicCmpXchgOp::create(
              rewriter, loc, casPtr, localCasCmp, localCasVal, successOrdering,
              failureOrdering);
          Value newLoaded =
              LLVM::ExtractValueOp::create(rewriter, loc, cmpxchg, 0);
          return SmallVector<Value, 1>{newLoaded};
        };

        if (mask) {
          Block &endBlock = LLVM::intel::createPredicatedBlock(
              rewriter, loc, mask, {zero}, createAtomicCASInstruction);
          ret = endBlock.getArgument(0);
        } else {
          ret = createAtomicCASInstruction()[0];
        }
      }

      resultVals[i] = b.bitcast(ret, valueElemTy);
    }

    if (tensorTy)
      resultVals =
          actionRemoveBroadcastedRegs(triton::gpu::toLinearLayout(tensorTy))
              .apply(resultVals);
    finalizeAtomicResults(op, rewriter, resultVals, mask, targetInfo,
                          getTypeConverter());
    return success();
  }

  Block *emulate16BitsCAS(ConversionPatternRewriter &rewriter, Location loc,
                          Value casPtr, Value casCmp, Value casVal, Value mask,
                          ArrayRef<Value> ops) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Block *insertionBlock = rewriter.getInsertionBlock();
    Block *headerBlock =
        rewriter.splitBlock(insertionBlock, rewriter.getInsertionPoint());
    Block *endBlock = rewriter.splitBlock(headerBlock, headerBlock->begin());

    rewriter.setInsertionPointToEnd(insertionBlock);
    cf::CondBranchOp::create(rewriter, loc, mask, headerBlock, endBlock, ops);
    rewriter.setInsertionPointToStart(headerBlock);

    casCmp = b.bitcast(casCmp, i16_ty);
    casVal = b.bitcast(casVal, i16_ty);

    auto intPtr = b.ptrtoint(i64_ty, casPtr);
    auto lowPtrBits = b.and_(intPtr, b.i64_val(3));
    auto elemIndex = b.trunc(i32_ty, b.lshr(lowPtrBits, b.i64_val(1)));
    auto alignedPtr =
        b.inttoptr(casPtr.getType(), b.sub(intPtr, lowPtrBits).getResult());

    auto firstValInt = b.load(i32_ty, alignedPtr, 4, false, false, false, false,
                              LLVM::AtomicOrdering::acquire);

    Block *bodyBlock =
        rewriter.splitBlock(headerBlock, rewriter.getInsertionPoint());
    auto origValInt =
        bodyBlock->addArgument(firstValInt.getType(), firstValInt.getLoc());
    rewriter.setInsertionPointToEnd(headerBlock);
    cf::BranchOp::create(rewriter, loc, bodyBlock,
                         SmallVector<Value, 1>{firstValInt});
    rewriter.setInsertionPointToStart(bodyBlock);

    auto origValVec = b.bitcast(origValInt, vec_ty(i16_ty, 2));
    auto origVal = b.extract_element(origValVec, elemIndex);

    Value isEqual = b.icmp_eq(origVal, casCmp);

    Block *casBlock =
        rewriter.splitBlock(bodyBlock, rewriter.getInsertionPoint());
    rewriter.setInsertionPointToEnd(bodyBlock);
    SmallVector<Value, 1> exitOps = {origVal};
    cf::CondBranchOp::create(rewriter, loc, isEqual, casBlock, ValueRange{},
                             endBlock, exitOps);
    rewriter.setInsertionPointToStart(casBlock);

    Value newValVec = b.insert_element(origValVec, casVal, elemIndex);
    Value newValInt = b.bitcast(newValVec, i32_ty);

    auto cmpxchg = LLVM::AtomicCmpXchgOp::create(
        rewriter, loc, alignedPtr, origValInt, newValInt,
        LLVM::AtomicOrdering::acq_rel, LLVM::AtomicOrdering::monotonic);

    auto newLoaded = b.extract_val(cmpxchg, 0);
    auto done = b.extract_val(cmpxchg, 1);

    SmallVector<Value, 1> endOps = {origVal};
    cf::CondBranchOp::create(rewriter, loc, done, endBlock, endOps, bodyBlock,
                             SmallVector<Value, 1>{newLoaded});

    for (Value op : ops)
      endBlock->addArgument(op.getType(), op.getLoc());

    rewriter.setInsertionPointToStart(endBlock);
    return endBlock;
  }
};

struct AtomicRMWOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::AtomicRMWOp>,
      public LoadStoreConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::AtomicRMWOp>::ConvertTritonGPUOpToLLVMPattern;

  AtomicRMWOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::AtomicRMWOp>(converter,
                                                             benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    assert(moduleOp && "Parent ModuleOp not found for AtomicRMWOp");

    auto atomicRmwAttr = op.getAtomicRmwOp();
    MemSemantic memSem = op.getSem();
    LLVM::AtomicOrdering llvmMemOrdering = getMemoryOrdering(memSem)
                                               ? *getMemoryOrdering(memSem)
                                               : LLVM::AtomicOrdering::acq_rel;

    Value val = op.getVal();
    Value ptr = op.getPtr();

    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto valElements =
        unpackTensorElements(loc, llVal, rewriter, op.getVal().getType());
    auto ptrElements =
        unpackTensorElements(loc, llPtr, rewriter, op.getPtr().getType());
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements =
          unpackTensorElements(loc, llMask, rewriter, op.getMask().getType());

    auto valueTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(valueTy);
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : valueTy;
    const size_t valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    auto elemsPerThread = getTotalElemsPerThread(val.getType());
    // vec = 1, numElements = 1 for scalar
    unsigned vec = getVectorSize(hasSupport256bLoadStore(op), ptr);
    int numElems = 1;
    // tensor
    if (tensorTy) {
      auto valTy = cast<RankedTensorType>(val.getType());
      auto maxVecSize =
          valueElemNBits / getIntOrFloatOrPtrBitWidth(valTy.getElementType());
      vec = std::min<unsigned>(vec,
                               valTy.getElementType().isF16() ? maxVecSize : 1);
      // mask
      numElems = tensorTy.getNumElements();
    }
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];

    bool support16BitAtomics = moduleOp->hasAttr(
        TritonIntelGPUDialect::getSupport16BitAtomicsAttrName());
    if (valueElemNBits == 16 && !support16BitAtomics &&
        !supports16BitEmulation(atomicRmwAttr, valueElemTy))
      return op.emitError(
          "16-bit atomic RMW is only emulated for fp16/bf16 with "
          "FADD/MAX/MIN/XCHG when the target lacks native 16-bit atomics; "
          "this operation or element type is not supported");

    auto vecTy = vec_ty(valueElemTy, vec);
    SmallVector<Value> resultVals(elemsPerThread);
    for (size_t i = 0; i < elemsPerThread; i += vec) {
      if (auto canonicalStart = getCanonicalIndex(i, regMask);
          canonicalStart != i) {
        for (unsigned ii = 0; ii < vec; ++ii)
          resultVals[i + ii] = resultVals[canonicalStart + ii];
        continue;
      }

      Value rmwVal = b.undef(vecTy);
      for (int ii = 0; ii < vec; ++ii) {
        Value iiVal = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        rmwVal = b.insert_element(vecTy, rmwVal, valElements[i + ii], iiVal);
      }

      Value rmwPtr = ptrElements[i];
      Value rmwMask = llMask
                          ? maybeAnd(rewriter, loc, maskElements[i], threadPred)
                          : threadPred;

      assert((valueElemNBits == 16 || valueElemNBits == 32 ||
              valueElemNBits == 64) &&
             "Unexpected width");

      Value zero =
          TypeSwitch<mlir::Type, Value>(valueElemTy)
              .Case<mlir::IntegerType>(
                  [&](auto ty) { return b.int_val(valueElemNBits, 0); })
              .Case<mlir::Float16Type>([&](auto) { return b.f16_val(0); })
              .Case<mlir::BFloat16Type>([&](auto) { return b.bf16_val(0); })
              .Case<mlir::Float32Type>([&](auto) { return b.f32_val(0); })
              .Case<mlir::Float64Type>([&](auto) { return b.f64_val(0); });

      // TODO: check device capabilities to avoid unnecessary emulation or
      // emit unsupported feature error.
      Value ret;
      if (valueElemNBits == 16 && !support16BitAtomics) {
        op.emitWarning("'tt.atomic_rmw' op fp16/bf16 datatype is not supported "
                       "in the target HW, software emulation is an "
                       "experimental feature (use at own risk)");
        Block *endBlock = AtomicRMWOpConversion::emulate16BitsAtomicRmw(
            rewriter, loc, atomicRmwAttr, valueElemTy, rmwPtr, rmwVal,
            maybeAnd(rewriter, loc, b.true_val(), rmwMask), {zero});
        ret = endBlock->getArgument(0);
      } else {
        if (op.getResult().use_empty() && memSem != MemSemantic::RELAXED)
          TritonGEN::BarrierOp::create(rewriter, loc,
                                       TritonGEN::MemFence::GLOBAL);

        auto createAtomicBinOpInstruction = [&]() -> SmallVector<Value, 1> {
          std::optional<mlir::LLVM::AtomicBinOp> rmwKind =
              matchAtomicOp(atomicRmwAttr);
          if (!rmwKind)
            llvm_unreachable("Unhandled RMWOp in case statement");

          rmwVal = b.bitcast(rmwVal, valueElemTy);
          auto atomRMW = LLVM::AtomicRMWOp::create(
              rewriter, loc, *rmwKind, rmwPtr, rmwVal, llvmMemOrdering);
          return {atomRMW.getRes()};
        };

        if (rmwMask) {
          Block *endBlock = &LLVM::intel::createPredicatedBlock(
              rewriter, loc, rmwMask, {zero}, createAtomicBinOpInstruction);
          ret = endBlock->getArgument(0);
        } else {
          ret = createAtomicBinOpInstruction()[0];
        }
      }
      assert(ret);
      Type retType = (!tensorTy || vec == 1) ? valueElemTy : vecTy;
      ret = b.bitcast(ret, retType);

      for (int ii = 0; ii < vec; ++ii) {
        resultVals[i + ii] =
            vec == 1 ? ret : b.extract_element(valueElemTy, ret, b.i32_val(ii));
      }
    }

    if (tensorTy)
      resultVals =
          actionRemoveBroadcastedRegs(triton::gpu::toLinearLayout(tensorTy))
              .apply(resultVals);
    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }

  // emulate16BitsAtomicRmw only implements fp16/bf16 (FADD + FP MAX/MIN/XCHG).
  // Must stay in sync with the switch there: integer 16-bit ops would either
  // hit llvm_unreachable or be silently miscompiled as floating-point MAX/MIN.
  static bool supports16BitEmulation(mlir::triton::RMWOp atomicOp,
                                     Type valueElemTy) {
    if (!isa<mlir::Float16Type, mlir::BFloat16Type>(valueElemTy))
      return false;
    switch (atomicOp) {
    case RMWOp::FADD:
    case RMWOp::MAX:
    case RMWOp::MIN:
    case RMWOp::XCHG:
      return true;
    default:
      return false;
    }
  }

  // Emulate 16-bit atomicrmw through a loop with 32-bit cmpxchg.
  // TODO: optimize for the case when rmwMask is a true constant?
  static Block *emulate16BitsAtomicRmw(ConversionPatternRewriter &rewriter,
                                       Location loc,
                                       mlir::triton::RMWOp atomicOp,
                                       Type valueElemTy, Value rmwPtr,
                                       Value rmwVal, Value rmwMask,
                                       ArrayRef<Value> ops) {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Block *insertionBlock = rewriter.getInsertionBlock();
    Block *headerBlock =
        rewriter.splitBlock(insertionBlock, rewriter.getInsertionPoint());
    Block *endBlock = rewriter.splitBlock(headerBlock, headerBlock->begin());
    rewriter.setInsertionPointToEnd(insertionBlock);
    cf::CondBranchOp::create(rewriter, loc, rmwMask, headerBlock, endBlock,
                             ops);
    rewriter.setInsertionPointToStart(headerBlock);

    rmwVal = b.bitcast(rmwVal, valueElemTy);

    // Align pointer by 4 bytes by zeroing lower address bits. Atomically read
    // a vector of two fp16 values as a single i32. The second lowest bit is
    // extracted to later be used as an index to extract the required vector
    // element.
    assert(isa<LLVM::LLVMPointerType>(rmwPtr.getType()));
    auto intPtr = b.ptrtoint(i64_ty, rmwPtr);
    auto lowPtrBits = b.and_(intPtr, b.i64_val(3));
    auto elemIndex = b.trunc(i32_ty, b.lshr(lowPtrBits, b.i64_val(1)));
    auto alignPtr =
        b.inttoptr(rmwPtr.getType(), b.sub(intPtr, lowPtrBits).getResult());
    auto firstValInt = b.load(i32_ty, alignPtr, 4, false, false, false, false,
                              LLVM::AtomicOrdering::acquire);

    // Create a loop body block. It has a single parameter which holds the
    // latest loaded i32 value.
    Block *bodyBlock =
        rewriter.splitBlock(headerBlock, rewriter.getInsertionPoint());
    auto origValInt =
        bodyBlock->addArgument(firstValInt.getType(), firstValInt.getLoc());
    rewriter.setInsertionPointToEnd(headerBlock);
    cf::BranchOp::create(rewriter, loc, bodyBlock,
                         SmallVector<Value, 1>{firstValInt});
    rewriter.setInsertionPointToEnd(bodyBlock);

    // Extract value for modification.
    auto origValVec = b.bitcast(origValInt, vec_ty(valueElemTy, 2));
    Value origVal = b.extract_element(origValVec, elemIndex);

    // Apply operation.
    Value newVal = nullptr;
    switch (atomicOp) {
    case RMWOp::FADD:
      newVal = LLVM::FAddOp::create(rewriter, loc, origVal, rmwVal);
      break;
    case RMWOp::MAX:
      newVal = LLVM::MaximumOp::create(rewriter, loc, origVal, rmwVal);
      break;
    case RMWOp::MIN:
      newVal = LLVM::MinimumOp::create(rewriter, loc, origVal, rmwVal);
      break;
    case RMWOp::XCHG:
      newVal = rmwVal;
      break;
    default:
      llvm_unreachable("Unsupported FP16 atomic op");
    }

    // Use modified value to form a new i32 value to write to memory.
    assert(newVal);
    Value newValVec = b.insert_element(origValVec, newVal, elemIndex);
    Value newValInt = b.bitcast(newValVec, i32_ty);

    // Execute cmpxchg and loop back if it fails.
    auto successOrdering = LLVM::AtomicOrdering::acq_rel;
    auto failureOrdering = LLVM::AtomicOrdering::monotonic;
    auto cmpxchg = LLVM::AtomicCmpXchgOp::create(
        rewriter, loc, alignPtr, origValInt, newValInt, successOrdering,
        failureOrdering);
    auto newLoaded = b.extract_val(cmpxchg, 0);
    auto done = b.extract_val(cmpxchg, 1);
    assert(ops.size() == (size_t)1);
    SmallVector<Value, 1> endOps = {origVal};
    cf::CondBranchOp::create(rewriter, loc, done, endBlock, endOps, bodyBlock,
                             SmallVector<Value, 1>{newLoaded});

    for (Value op : ops)
      endBlock->addArgument(op.getType(), op.getLoc());

    rewriter.setInsertionPointToStart(endBlock);
    return endBlock;
  }
};

struct ExtractDescOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::intel::ExtractDescOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::intel::ExtractDescOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::intel::ExtractDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Struct layout: { shapes[rank], strides[rank], base_ptr }.
    // The index attribute directly gives the struct field position.
    unsigned idx = op.getIndex();
    Type resultTy = getTypeConverter()->convertType(op.getResult().getType());
    Value result = LLVM::ExtractValueOp::create(rewriter, op.getLoc(), resultTy,
                                                adaptor.getDesc(), idx);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Per-sub-tile addressing result, produced by the addressing callback
/// passed to lowerBlockLoad2D.
struct SubTileAddress {
  Value addrElem;           // base pointer for this sub-tile
  Value offsetX;            // X coordinate (surface column, in elements)
  Value offsetY;            // Y coordinate (surface row)
  Value adjustedBaseWidth;  // possibly widened base_width (bytes)
  Value adjustedBaseHeight; // base_height (used for HW OOB)
  Value pred;               // mask predicate, or null
  bool negXDropped = false; // offsetX < 0 only where pred drops the sub-tile
};

/// Common lowering body for ttig.2d_block_load and ttig.2d_block_load_from_ptr.
///
/// Computes tile parameters, runs the sub-tile splitting loop, emits
/// triton_gen.2Dblockload for each sub-tile, and replaces the op with the
/// packed result.
///
/// The only thing that differs between descriptor and pointer loads is how
/// each sub-tile's address is computed — provided via `computeAddress`.
/// `staticBaseHeight` enables row-broadcast for stride=0 pointer loads.
static LogicalResult lowerBlockLoad2D(
    Operation *op, const BlockIOConversionBase::Block2DLoadConfig &cfg,
    const LinearLayout &llEncoding, Value pitch,
    function_ref<SubTileAddress(unsigned registerIdx,
                                ArrayRef<std::pair<StringAttr, Value>> offsets)>
        computeAddress,
    ArrayRef<Value> otherElems, ArrayRef<Value> nanMaskElems,
    std::optional<int> staticBaseHeight,
    const triton::intel::TargetInfo &targetInfo,
    const LLVMTypeConverter *typeConverter, Location loc,
    ConversionPatternRewriter &rewriter, bool padWithZero = false) {

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  MLIRContext *ctx = rewriter.getContext();

  StringAttr kRegister = S("register");
  StringAttr kLane = S("lane");
  StringAttr kWarp = S("warp");
  StringAttr kBlock = S("block");

  Value warpId = arith::IndexCastOp::create(
      rewriter, loc, i32_ty,
      mlir::gpu::SubgroupIdOp::create(rewriter, loc,
                                      /*upperBound=*/nullptr));

  // Messages that read the same data share one 2D block load: those at equal
  // static offsets, which register replication produces, and, for a stride=0
  // (broadcast-row) load of a 1-row surface, those that differ only in row. A
  // tile height of 1 is not a broadcast: a non-broadcast load of single-row
  // messages also gets base_height 1, and each message reads a different row.
  bool broadcastRows =
      staticBaseHeight && *staticBaseHeight == 1 && cfg.tileHeight > 1;
  // A broadcast row has a zero row stride, so its memory is row major
  // (LowerTo2DBlockLoad only makes a broadcast load from a row-major tile).
  assert((!broadcastRows || !cfg.isTransposeRequired) &&
         "a broadcast-row 2D block load is never transposed");
  SmallVector<size_t> msgElemIdxs;
  for (size_t elemIdx = 0; elemIdx < cfg.numElems;
       elemIdx += cfg.numElemsPerLoad)
    msgElemIdxs.push_back(elemIdx);
  // groupOf[i] is the index of the first message of message i's group, and
  // exactLeader[i] that of the first one at the same offsets in every dim.
  SmallVector<size_t> groupOf(msgElemIdxs.size());
  SmallVector<size_t> exactLeader(msgElemIdxs.size());
  {
    std::map<SmallVector<int32_t>, size_t> firstMsgAtOffsets, firstMsgOfKey;
    for (auto [i, elemIdx] : llvm::enumerate(msgElemIdxs)) {
      unsigned registerIdx =
          cfg.regMapping.apply({{kRegister, elemIdx}})[0].second;
      auto staticOffsets = llEncoding.apply(
          {{kRegister, registerIdx}, {kLane, 0}, {kWarp, 0}, {kBlock, 0}});
      SmallVector<int32_t> offsets =
          llvm::to_vector(llvm::make_second_range(staticOffsets));
      exactLeader[i] = firstMsgAtOffsets.try_emplace(offsets, i).first->second;
      groupOf[i] = exactLeader[i];
      if (!broadcastRows)
        continue;
      SmallVector<int32_t> key;
      for (auto [dim, offset] : llvm::enumerate(staticOffsets))
        if (static_cast<int>(dim) != cfg.rowDim)
          key.push_back(offset.second);
      auto [it, inserted] = firstMsgOfKey.try_emplace(key, i);
      groupOf[i] = it->second;
    }
  }
  SmallVector<unsigned> groupSize(msgElemIdxs.size(), 0);
  for (size_t g : groupOf)
    ++groupSize[g];

  auto addressOf = [&](size_t elemIdx) {
    unsigned registerIdx =
        cfg.regMapping.apply({{kRegister, elemIdx}})[0].second;
    auto offsets = applyLinearLayout(loc, rewriter, llEncoding,
                                     {{kRegister, b.i32_val(registerIdx)},
                                      {kLane, b.i32_val(0)},
                                      {kWarp, warpId},
                                      {kBlock, b.i32_val(0)}});
    return computeAddress(registerIdx, offsets);
  };
  bool anyShared = llvm::any_of(groupSize, [](unsigned n) { return n > 1; });
  // With shared loads, the addresses of every message come first: a shared
  // load needs the predicates of all its members. Otherwise each address is
  // computed right before its load.
  SmallVector<SubTileAddress> addrs(msgElemIdxs.size());
  if (anyShared)
    for (auto [i, elemIdx] : llvm::enumerate(msgElemIdxs))
      addrs[i] =
          exactLeader[i] == i ? addressOf(elemIdx) : addrs[exactLeader[i]];
  // A shared load reads when any member's predicate holds, so it reads no
  // address the per-message loads would not; each member then applies its
  // own predicate when it is unpacked.
  SmallVector<Value> groupPred(msgElemIdxs.size());
  for (auto [i, g] : llvm::enumerate(groupOf)) {
    if (groupSize[g] < 2 || exactLeader[i] != i)
      continue;
    if (static_cast<size_t>(g) == i) {
      groupPred[g] = addrs[i].pred;
    } else if (groupPred[g] && addrs[i].pred) {
      groupPred[g] = b.or_(groupPred[g], addrs[i].pred);
    } else {
      groupPred[g] = Value(); // a member without a predicate always reads
    }
  }

  // A broadcast load may have read for another row: a member with a predicate
  // and no `other` zero-fills explicitly instead of relying on the hardware's
  // out-of-bounds fill. `otherElems` is empty for `other = None` and for a
  // zero `other` (isZeroFillConst drops it), so those loads always take this.
  // Other shared loads read under each member's own predicate and need no fill.
  SmallVector<Value> zeroElems;
  if (anyShared && broadcastRows && otherElems.empty()) {
    Type elemTy = getElementTypeOrSelf(cfg.unpackedType);
    zeroElems.assign(cfg.numElems,
                     LLVM::ConstantOp::create(rewriter, loc, elemTy,
                                              rewriter.getZeroAttr(elemTy)));
  }
  auto memberOtherOf = [&](const SubTileAddress &addr) -> ArrayRef<Value> {
    return broadcastRows && addr.pred && otherElems.empty()
               ? ArrayRef<Value>(zeroElems)
               : otherElems;
  };

  SmallVector<Value> unpackedLoadedVals(cfg.numElems);
  SmallVector<Value> groupRet(msgElemIdxs.size());
  for (auto [msgIdx, elemIdx] : llvm::enumerate(msgElemIdxs)) {
    size_t group = groupOf[msgIdx];
    bool shared = groupSize[group] >= 2;
    if (!anyShared)
      addrs[msgIdx] = addressOf(elemIdx);
    const SubTileAddress &addr = addrs[msgIdx];
    if (shared && groupRet[group]) {
      // Reuse the group's load; this member's own predicate applies below.
      BlockIOConversionBase::unpackBlockLoadResult(
          groupRet[group], unpackedLoadedVals, elemIdx, cfg.regMapping,
          cfg.shuffleMapping, cfg.packedDPASOperandType, cfg.unpackedType,
          cfg.numValuesPerLoad, cfg.numPackedVals, addr.pred,
          memberOtherOf(addr), nanMaskElems, loc, rewriter, ctx, padWithZero);
      continue;
    }

    Value loadPred = shared ? groupPred[group] : addr.pred;
    Value offsetY = addr.offsetY;
    if (loadPred)
      offsetY = b.select(loadPred, offsetY, addr.adjustedBaseHeight);

    Value ret = TritonGEN::Matrix2DBlockLoadOp::create(
        rewriter, loc, cfg.load2DGenXType,
        /*ptr*/ addr.addrElem,
        /*base_width*/ addr.adjustedBaseWidth,
        /*base_height*/ addr.adjustedBaseHeight,
        /*base_pitch*/ pitch,
        /*x*/
        packedOffsetX(b, addr.offsetX, cfg.numPackedVals, addr.negXDropped),
        /*y*/ offsetY,
        /*elem_size_in_bits*/ cfg.packedElemSizeInBits,
        /*tile_width*/ cfg.tileWidth,
        /*tile_height*/ cfg.tileHeight,
        /*v_blocks*/ cfg.vBlocks,
        /*transpose*/ cfg.isTransposeRequired,
        /*vnni_transform*/ !cfg.isTransposeRequired && cfg.useVNNIFormat);

    // When staticBaseHeight == 1 but tileHeight > 1 (stride=0 broadcast),
    // only the first row contains valid data. Replicate it across the tile.
    if (staticBaseHeight &&
        *staticBaseHeight < static_cast<int>(cfg.tileHeight) &&
        *staticBaseHeight == 1) {
      unsigned numIndicesPerMatrix = cfg.numValuesPerLoad / cfg.vBlocks;
      SmallVector<int32_t> shuffleIndices(cfg.numValuesPerLoad);

      VectorType vecTy = vec_ty(cfg.packedType, cfg.vBlocks);
      Value firstIndexVec = b.undef(vecTy);

      for (unsigned valueIndex = 0; valueIndex < cfg.numValuesPerLoad;
           ++valueIndex) {
        unsigned firstIndexVecIdx = valueIndex / numIndicesPerMatrix;
        if (valueIndex % numIndicesPerMatrix == 0) {
          Value oldVal = b.extract_element(ret, b.i32_val(valueIndex));
          Value newVal = oldVal;
          if (cfg.tileWidth < cfg.threadsPerWarp) {
            assert(cfg.tileWidth * 2 == cfg.threadsPerWarp &&
                   "Expecting tileWidth to be 2x threadsPerWarp");
            Value threadId = getThreadId(rewriter, loc);
            newVal = targetInfo.shuffleIdx(
                rewriter, loc, oldVal,
                b.urem(threadId, b.i32_val(cfg.tileWidth)));
          }
          firstIndexVec =
              b.insert_element(firstIndexVec.getType(), firstIndexVec, newVal,
                               b.i32_val(firstIndexVecIdx));
        }
        shuffleIndices[valueIndex] = firstIndexVecIdx;
      }
      DenseI32ArrayAttr attr = rewriter.getDenseI32ArrayAttr(shuffleIndices);
      ret = LLVM::ShuffleVectorOp::create(rewriter, loc, cfg.load2DGenXType,
                                          firstIndexVec, firstIndexVec, attr);
    }

    if (shared)
      groupRet[group] = ret;
    BlockIOConversionBase::unpackBlockLoadResult(
        ret, unpackedLoadedVals, elemIdx, cfg.regMapping, cfg.shuffleMapping,
        cfg.packedDPASOperandType, cfg.unpackedType, cfg.numValuesPerLoad,
        cfg.numPackedVals, addr.pred, shared ? memberOtherOf(addr) : otherElems,
        nanMaskElems, loc, rewriter, ctx, padWithZero);
  }

  Value resultStruct =
      packTensorElements(loc, typeConverter, unpackedLoadedVals, rewriter,
                         op->getResult(0).getType());
  rewriter.replaceOp(op, {resultStruct});
  return success();
}

struct Subgroup2DBlockLoadOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<
          triton::gpu::intel::Subgroup2DBlockLoadOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::gpu::intel::Subgroup2DBlockLoadOp>::
      ConvertTritonGPUOpToLLVMPattern;

  Subgroup2DBlockLoadOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<
            triton::gpu::intel::Subgroup2DBlockLoadOp>(converter, benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::gpu::intel::Subgroup2DBlockLoadOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tensorType = cast<RankedTensorType>(op.getType());
    Attribute encoding = tensorType.getEncoding();
    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorType.getShape());
    assert(llEncoding.has_value() && "expected valid linear layout");

    BlockIOMode memLayout = op.getMemoryLayout();
    bool memoryRowMajor =
        (memLayout == triton::gpu::intel::BlockIOMode::RowMajor);
    unsigned rank = tensorType.getRank();
    unsigned contiguousDim = memoryRowMajor ? rank - 1 : rank - 2;

    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();

    // Tile size computation.
    // FIXME: Remove once IGC can split large 2D block loads.
    bool oneMatrixPerLoadForBT =
        op->hasAttr(TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());
    // Same tile as isDescriptorLoadLowerableTo2DBlock, which only accepts
    // one in the inner two dims.
    BlockIOTileSizeInfo sizeInfo = getBlockIOLoadTileSize(
        llEncoding.value(), contiguousDim, elemSizeInBits,
        /*maskAxisInfo=*/nullptr, oneMatrixPerLoadForBT,
        /*innerRowDimOnly=*/true);
    assert(sizeInfo.isValid() && "expected valid tile size");

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    unsigned threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());

    Block2DLoadConfig cfg = buildBlock2DLoadConfig(
        tensorType, eltTy, sizeInfo, *llEncoding, threadsPerWarp, ctx);

    Value basePtr = adaptor.getBasePtr();
    Value baseWidth = adaptor.getBaseWidth();
    Value baseHeight = adaptor.getBaseHeight();
    Value pitch = adaptor.getBasePitch();
    Value baseOffsetX = adaptor.getOffsetX();
    Value baseOffsetY = adaptor.getOffsetY();
    ValueRange batchStrides = adaptor.getBatchStrides();
    ValueRange batchOffsets = adaptor.getBatchOffsets();
    ValueRange batchShapes = adaptor.getBatchShapes();

    Value elemBytes = b.i32_val(elemSizeInBits / 8);

    // FIXME: Workaround for suboptimal IGC instruction scheduling.
    // Remove once IGC handles the or-expression reassociation correctly
    // (see https://github.com/intel/intel-xpu-backend-for-triton/issues/6540).
    //
    // Pre-apply 64-byte alignment compensation to the base pointer and column
    // offset when the descriptor column index is non-zero. This bakes the
    // alignment adjustment into the column index BEFORE per-tile layout offsets
    // are added, ensuring LLVM builds tile 1's x-coordinate as
    // (tile0_x + delta) rather than (descIndex + delta) + misalign. Without
    // this, LLVM's CSE factors out (descIndex + delta) as a common
    // subexpression shared across different operand loads, producing a
    // suboptimal instruction schedule.
    //
    // The compensation is skipped entirely on targets whose base-address
    // alignment requirement is already met by the 4-byte alignment that
    // MaterializeBlockPointer guarantees.
    std::optional<int64_t> colConst =
        triton::intel::getFoldedConstantValue(baseOffsetX);
    // The NaN mask needs the logical (pre-compensation) coordinates.
    const Value logicalOffsetX = baseOffsetX;
    const Value logicalBaseWidth = baseWidth;
    const bool compensated = needs2DBlockIOAlignmentCompensation(op) &&
                             (!colConst || *colConst != 0);
    if (compensated) {
      constexpr int64_t ALIGNMENT_MASK = 0x3f;
      Value baseAddr = b.ptrtoint(int_ty(64), basePtr);
      Value alignedBaseAddr = b.and_(baseAddr, b.i64_val(~ALIGNMENT_MASK));
      basePtr = b.inttoptr(ptr_ty(ctx, 1), alignedBaseAddr);
      Value offsetInBytes =
          b.trunc(i32_ty, b.and_(baseAddr, b.i64_val(ALIGNMENT_MASK)));
      Value misalignElems = b.udiv(offsetInBytes, elemBytes);
      baseWidth = b.add(baseWidth, offsetInBytes);
      baseOffsetX = b.add(baseOffsetX, misalignElems);
    }

    unsigned blockRowIdx = cfg.isTransposeRequired ? cfg.colDim : cfg.rowDim;
    unsigned blockColIdx = cfg.isTransposeRequired ? cfg.rowDim : cfg.colDim;

    // `computeAddress` indexes `batch_strides` by dimension number, so the 2D
    // tile must cover exactly the inner two dimensions and each remaining
    // dimension must have a stride. `LowerTo2DBlockLoad` enforces the tile
    // shape when it creates the op, but that shape comes from the layout, so
    // the op verifier can only count the strides. Bail rather than read out of
    // bounds: `ttig` is illegal in this conversion and this is the op's only
    // pattern, so this is a legalization failure, not a fallback to a slower
    // path. No in-tree producer can reach it.
    if (batchStrides.size() != rank - 2 ||
        std::min(blockRowIdx, blockColIdx) != rank - 2 ||
        std::max(blockRowIdx, blockColIdx) != rank - 1)
      return failure();

    // Descriptor batch dimensions the result layout does not span, because a
    // rank-reducing load dropped them. They are the leading entries of
    // `batch_offsets`/`batch_shapes`, so descriptor batch dimension
    // `rankDelta + d` corresponds to result batch dimension `d`.
    unsigned rankDelta = batchOffsets.size() - batchStrides.size();

    // Dropped dimensions are not spanned by the result layout, so their bounds
    // check is the same for every sub-tile. Emit it once here rather than
    // rebuilding it inside `computeAddress`.
    Value droppedDimPred =
        emitDroppedDimsInBoundsPred(b, batchOffsets, batchShapes, rankDelta);

    // Build NaN masks if pad_nan is set.
    SmallVector<Value> nanMaskElems;
    if (op.getPadNan()) {
      SmallVector<Value> resultOffsets(rank, b.i32_val(0));
      SmallVector<Value> resultShapes(rank);
      // Surface space: width bounds the contiguous dim, height the other (the
      // tile's row/col dims swap for transposed loads).
      unsigned surfaceColDim = contiguousDim;
      unsigned surfaceRowDim =
          (contiguousDim == rank - 1) ? rank - 2 : rank - 1;
      for (unsigned i = 0; i < rank; ++i) {
        if (i == surfaceRowDim)
          resultShapes[i] = baseHeight;
        else if (i == surfaceColDim)
          resultShapes[i] = b.udiv(logicalBaseWidth, elemBytes);
        else {
          // Batch dimension: bound it by the descriptor's declared extent at
          // the descriptor's index. The tile extent at index 0 would mark every
          // element in range and pad nothing.
          resultShapes[i] = batchShapes[i + rankDelta];
          resultOffsets[i] = batchOffsets[i + rankDelta];
        }
      }
      resultOffsets[surfaceColDim] = logicalOffsetX;
      resultOffsets[surfaceRowDim] = baseOffsetY;
      nanMaskElems =
          buildNaNMasks(loc, resultOffsets, resultShapes, tensorType, rewriter);
      // Dropped dimensions have no result dimension for the mask to iterate, so
      // gate every element on their bounds check instead.
      if (droppedDimPred)
        for (Value &mask : nanMaskElems)
          mask = b.and_(droppedDimPred, mask);
    }

    // The compensation exposes columns [-misalign/elemBytes, 0) to the load.
    // Push a message wholly left of 0 out of bounds through its row; if one may
    // straddle column 0, mask the loaded values instead.
    bool redirectNegCol = false, maskNegCol = false;
    if (compensated && !op.getPadNan() && !(colConst && *colConst >= 0)) {
      redirectNegCol = cannotStraddleColumnZero(
          op.getOffsetX(),
          int64_t(cfg.tileWidth) * cfg.vBlocks * cfg.numPackedVals);
      maskNegCol = !redirectNegCol;
      if (maskNegCol)
        nanMaskElems = buildNonNegColMasks(loc, contiguousDim, logicalOffsetX,
                                           tensorType, rewriter);
    }

    // Per-sub-tile: combine base offsets with linear layout offsets.
    auto computeAddress =
        [&](unsigned /*registerIdx*/,
            ArrayRef<std::pair<StringAttr, Value>> offsets) -> SubTileAddress {
      Value addrElem = basePtr;
      Value offsetX, offsetY;
      Value pred = droppedDimPred;
      unsigned surfaceColDim = contiguousDim;
      unsigned surfaceRowDim =
          (contiguousDim == rank - 1) ? rank - 2 : rank - 1;
      for (auto [dim, offsetPair] : llvm::enumerate(offsets)) {
        Value baseOff = b.i32_val(0);
        if (dim == surfaceColDim)
          baseOff = baseOffsetX;
        else if (dim == surfaceRowDim)
          baseOff = baseOffsetY;
        Value adjustedOffset = b.add(baseOff, offsetPair.second);
        if (redirectNegCol && dim == surfaceColDim)
          pred = maybeAnd(rewriter, loc, pred,
                          b.icmp_sge(b.add(logicalOffsetX, offsetPair.second),
                                     b.i32_val(0)));
        if (dim == blockRowIdx)
          offsetY = adjustedOffset;
        else if (dim == blockColIdx)
          offsetX = adjustedOffset;
        else {
          // Batch dimensions: fold into base pointer via GEP. The stride is
          // carried by the op (`batch_strides`) — it cannot be recovered from
          // the 2D surface parameters, which describe a single tile plane.
          assert(dim < batchStrides.size() && "missing batch stride");
          Value offset64 = b.zext(int_ty(64), adjustedOffset);
          Value batchOffset = b.mul(offset64, batchStrides[dim]);
          addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, batchOffset);
          // The descriptor index is already in `basePtr`, so the coordinate to
          // bounds-check is that index plus this sub-tile's layout offset.
          unsigned descDim = dim + rankDelta;
          Value index = b.add(batchOffsets[descDim], adjustedOffset);
          pred = maybeAnd(rewriter, loc, pred,
                          emitInDescBounds(b, index, batchShapes[descDim]));
        }
      }
      return {addrElem,   offsetX, offsetY,       baseWidth,
              baseHeight, pred,    redirectNegCol};
    };

    // NaN padding of e2m1 / e8m0 fills zero bits, as on the host-descriptor
    // path: e2m1 has no NaN encoding and both are integers once converted.
    bool padWithZero =
        maskNegCol || isa<PackedFloat4E2M1Type, Float8E8M0FNUType>(
                          tensorType.getElementType());
    return lowerBlockLoad2D(op, cfg, *llEncoding, pitch, computeAddress,
                            /*otherElems=*/{}, nanMaskElems,
                            /*staticBaseHeight=*/std::nullopt, targetInfo,
                            getTypeConverter(), loc, rewriter, padWithZero);
  }
};

struct Subgroup2DBlockLoadFromPtrOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<
          triton::gpu::intel::Subgroup2DBlockLoadFromPtrOp>,
      public BlockIOConversionBase {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::gpu::intel::Subgroup2DBlockLoadFromPtrOp>::
      ConvertTritonGPUOpToLLVMPattern;

  Subgroup2DBlockLoadFromPtrOpConversion(
      LLVMTypeConverter &converter, const triton::intel::TargetInfo &targetInfo,
      const triton::intel::ModuleAxisInfoAnalysis &axisAnalysisPass,
      triton::intel::ModuleStrideAnalysis &strideAnalysis,
      PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<
            triton::gpu::intel::Subgroup2DBlockLoadFromPtrOp>(converter,
                                                              benefit),
        BlockIOConversionBase(targetInfo, axisAnalysisPass, strideAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::gpu::intel::Subgroup2DBlockLoadFromPtrOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tensorType = cast<RankedTensorType>(op.getType());
    Attribute encoding = tensorType.getEncoding();
    unsigned rank = tensorType.getRank();
    Type eltTy = getTypeConverter()->convertType(tensorType.getElementType());
    unsigned elemSizeInBits = eltTy.getIntOrFloatBitWidth();

    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    // Memory layout and tile computation.
    BlockIOMode memLayout = op.getMemoryLayout();
    bool memoryRowMajor = (memLayout == BlockIOMode::RowMajor);
    unsigned contiguousDim = memoryRowMajor ? rank - 1 : rank - 2;

    std::optional<LinearLayout> llEncoding =
        cast<DistributedEncodingTrait>(encoding).toLinearLayout(
            tensorType.getShape());
    assert(llEncoding.has_value() && "expected valid linear layout");

    // Tile size computation.
    // FIXME: Remove once IGC can split large 2D block loads.
    bool oneMatrixPerLoadForBT =
        op->hasAttr(TritonIntelGPUDialect::getOneMatrixPerLoadAttrName());

    AxisInfo *maskAxisInfo = nullptr;
    if (op.getMask())
      maskAxisInfo =
          const_cast<triton::intel::ModuleAxisInfoAnalysis &>(axisAnalysisPass)
              .getAxisInfo(op.getMask());

    BlockIOTileSizeInfo sizeInfo =
        getBlockIOLoadTileSize(*llEncoding, contiguousDim, elemSizeInBits,
                               maskAxisInfo, oneMatrixPerLoadForBT);
    if (!sizeInfo.isValid())
      return failure();

    unsigned threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());

    Block2DLoadConfig cfg = buildBlock2DLoadConfig(
        tensorType, eltTy, sizeInfo, *llEncoding, threadsPerWarp, ctx);

    // Unpack pointer elements.
    SmallVector<Value> ptrElems = unpackTensorElements(
        loc, adaptor.getPtr(), rewriter, op.getPtr().getType());

    // Unpack mask/other elements.
    SmallVector<Value> maskElems;
    Value llMask = adaptor.getMask();
    if (llMask)
      maskElems =
          unpackTensorElements(loc, llMask, rewriter, op.getMask().getType());

    SmallVector<Value> otherElems;
    Value llOther = adaptor.getOther();
    if (llOther && llMask) {
      Value other = op.getOther();
      DenseElementsAttr constAttr;
      if (isZeroFillConst(other)) {
        // The 2D block load fills masked-off elements with zeros. This also
        // matches a zero bitcast to the element type, e.g. the zero padding
        // of packed fp4, which has no constants of its own.
      } else if (matchPattern(other, m_Constant(&constAttr)) &&
                 constAttr.isSplat()) {
        Type elemTy = constAttr.getElementType();
        auto handleSplatValue = [&](auto splatVal) {
          if (!splatVal.isZero() || splatVal.isNegative()) {
            otherElems = SmallVector<Value>(
                cfg.numElems,
                LLVM::ConstantOp::create(rewriter, loc, elemTy, splatVal));
          }
        };
        TypeSwitch<mlir::Type>(elemTy)
            .Case<FloatType>([&](FloatType) {
              handleSplatValue(constAttr.getSplatValue<APFloat>());
            })
            .Case<IntegerType>([&](IntegerType) {
              handleSplatValue(constAttr.getSplatValue<APInt>());
            });
      } else {
        otherElems = unpackTensorElements(loc, llOther, rewriter,
                                          op.getOther().getType());
      }
    }

    // A column-limit `base_width` spans the whole tile: not per message, not
    // per block.
    bool isColLimitWidth =
        op->hasAttr(TritonIntelGPUDialect::getBlockIORuntimeColLimitAttrName());

    Value baseWidth = adaptor.getBaseWidth();
    if (!isColLimitWidth && cfg.vBlocks > 1)
      baseWidth = b.mul(baseWidth, b.i32_val(cfg.vBlocks));
    Value baseHeight = adaptor.getBaseHeight();
    Value pitch = adaptor.getBasePitch();

    unsigned blockColIdx = cfg.isTransposeRequired ? cfg.rowDim : cfg.colDim;
    unsigned blockRowIdx = cfg.isTransposeRequired ? cfg.colDim : cfg.rowDim;

    // A row-limit `base_height` (see ttgi::getBlockIORuntimeRowLimitAttrName)
    // is relative to the tile's first row; each message subtracts its own
    // row offset below, since base_height 0 would underflow the GenISA
    // `base_height - 1` encoding.
    bool isRowLimitHeight =
        op->hasAttr(TritonIntelGPUDialect::getBlockIORuntimeRowLimitAttrName());

    // Per-sub-tile: use ptrElems[registerIdx] with subtraction-based
    // addressing.
    auto computeAddress =
        [&](unsigned registerIdx,
            ArrayRef<std::pair<StringAttr, Value>> offsets) -> SubTileAddress {
      Value addrElem =
          targetInfo.shuffleIdx(rewriter, loc, ptrElems[registerIdx], 0);
      Value offsetX = offsets[blockColIdx].second;
      // A column-limit width may be under the 64-byte minimum, down to zero.
      // Widening it would admit columns past the bound, so move the surface
      // origin left by the shortfall instead: the right edge stays on the
      // bound and the columns gained lie left of the tile, where no message
      // reads. LowerTo2DBlockLoad checks that the column limit preserves
      // alignment to the packed instruction element size.
      Value adjustedBaseWidth;
      if (isColLimitWidth) {
        Value shortfallBytes =
            b.smax(b.sub(b.i32_val(64), baseWidth), b.i32_val(0));
        offsetX = b.add(offsetX,
                        b.udiv(shortfallBytes, b.i32_val(elemSizeInBits / 8)));
        adjustedBaseWidth = b.add(baseWidth, shortfallBytes);
      } else {
        adjustedBaseWidth =
            b.add(baseWidth, b.mul(offsetX, b.i32_val(elemSizeInBits / 8)));
        // The HW requires a base width of at least 64 bytes.
        adjustedBaseWidth = b.umax(adjustedBaseWidth, b.i32_val(64));
      }
      Value negativeOffsetX = b.sub(b.i32_val(0), offsetX);
      addrElem = b.gep(ptr_ty(ctx, 1), eltTy, addrElem, negativeOffsetX);

      Value adjustedBaseHeight = baseHeight;
      Value pred;
      if (isRowLimitHeight) {
        Value rowOffset = offsets[blockRowIdx].second;
        Value localHeight = b.sub(baseHeight, rowOffset);
        pred = b.icmp_sgt(localHeight, b.i32_val(0));
        adjustedBaseHeight = b.smax(localHeight, b.i32_val(1));
      }
      // The row-limit height and a mask aren't mutually exclusive: the mask
      // is matchBoundaryCheckMask's leftover batch-dim extraPred, uniform per
      // message, so it's ANDed into the same `pred`.
      if (maskElems.size()) {
        Value maskPred =
            targetInfo.shuffleIdx(rewriter, loc, maskElems[registerIdx], 0);
        pred = pred ? b.and_(pred, maskPred) : maskPred;
      }

      return {addrElem,
              offsetX,
              /*offsetY=*/b.i32_val(0),
              adjustedBaseWidth,
              adjustedBaseHeight,
              pred};
    };

    // Disable the stride=0 broadcast-row special case for a row-limit
    // height, where height==1 means "only row 0 valid", not "broadcast".
    std::optional<int64_t> staticBaseHeight =
        isRowLimitHeight ? std::nullopt
                         : getConstantIntValue(op.getBaseHeight());
    return lowerBlockLoad2D(
        op, cfg, *llEncoding, pitch, computeAddress, otherElems,
        /*nanMaskElems=*/{},
        staticBaseHeight ? std::optional<int>(*staticBaseHeight) : std::nullopt,
        targetInfo, getTypeConverter(), loc, rewriter);
  }
};

// -----------------------------------------------------------------------
// LocalAtomicScatterRMWOp lowering
// -----------------------------------------------------------------------

struct LocalAtomicScatterRMWInfo {
  RankedTensorType valuesTy;
  Type llvmElemTy;
  LinearLayout regLayout;
  ColumnAction removeBroadcast;
  Value threadPred;
  SmallVector<Value> values;
  SmallVector<Value> maskValues;
  SmallVector<Value> ptrs;
};

// Ported from NVIDIA backend
static FailureOr<LocalAtomicScatterRMWInfo>
prepareLocalAtomicScatterRMW(triton::gpu::LocalAtomicScatterRMWOp op, Value dst,
                             Value indices, Value inputValues, Value mask,
                             ConversionPatternRewriter &rewriter,
                             const triton::intel::TargetInfo &targetInfo,
                             const LLVMTypeConverter *typeConverter) {
  auto loc = op.getLoc();
  auto valuesTy = cast<RankedTensorType>(op.getValues().getType());
  auto memDescTy = cast<MemDescType>(op.getDst().getType());
  if (isa<triton::gpu::PartitionedSharedEncodingAttr>(
          memDescTy.getEncoding())) {
    return failure();
  }

  auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
  auto smemObj =
      LLVM::getSharedMemoryObjectFromStruct(loc, dst, llvmElemTy, rewriter);
  SmallVector<Value> idxValues =
      unpackUniqueTensorElements(loc, indices, rewriter);
  SmallVector<Value> values =
      unpackUniqueTensorElements(loc, inputValues, rewriter);
  SmallVector<Value> maskValues;
  if (mask)
    maskValues = unpackUniqueTensorElements(loc, mask, rewriter);

  LinearLayout regLayout = toLinearLayout(valuesTy);
  auto freeVarMasks = regLayout.getFreeVariableMasks();
  auto removeBroadcast = actionRemoveBroadcastedRegs(regLayout);
  Value threadPred =
      emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
  LinearLayout activeRegLayout = regLayout.removeZeroBasesAlongDim(
      StringAttr::get(rewriter.getContext(), "register"));
  auto offsetAndBlock =
      computeBlockLocalOffsets(loc, memDescTy, activeRegLayout, idxValues,
                               op.getAxis(), rewriter, targetInfo);
  SmallVector<Value> ptrs = llvm::map_to_vector(
      materializeLocalAddrs(loc, memDescTy, smemObj, llvmElemTy, offsetAndBlock,
                            rewriter),
      [](const LocalSharedMemoryAddress &addr) { return addr.ptr; });

  return LocalAtomicScatterRMWInfo{valuesTy,        llvmElemTy, regLayout,
                                   removeBroadcast, threadPred, values,
                                   maskValues,      ptrs};
}

struct LocalAtomicScatterRMWOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<
          triton::gpu::LocalAtomicScatterRMWOp> {

  LocalAtomicScatterRMWOpConversion(const LLVMTypeConverter &converter,
                                    const triton::intel::TargetInfo &targetInfo,
                                    PatternBenefit benefit)
      : ConvertTritonGPUOpToLLVMPattern<triton::gpu::LocalAtomicScatterRMWOp>(
            converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAtomicScatterRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RMWOp rmwOp = op.getAtomicRmwOp();
    std::optional<LLVM::AtomicBinOp> atomicBinOp = matchAtomicOp(rmwOp);
    if (!atomicBinOp)
      return op.emitError("unsupported atomic RMW operation for XPU backend");

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto lowering = prepareLocalAtomicScatterRMW(
        op, adaptor.getDst(), adaptor.getIndices(), adaptor.getValues(),
        op.getMask() ? adaptor.getMask() : Value(), rewriter, targetInfo,
        getTypeConverter());

    if (failed(lowering))
      return failure();

    LocalAtomicScatterRMWInfo &info = *lowering;
    bool returnOld = !op.getResult().use_empty();

    bool needs16BitEmulation = requires16BitEmulation(op, info.llvmElemTy);
    if (needs16BitEmulation &&
        !AtomicRMWOpConversion::supports16BitEmulation(rmwOp, info.llvmElemTy))
      return op.emitError(
          "16-bit atomic RMW is only emulated for fp16/bf16 with "
          "FADD/MAX/MIN/XCHG when the target lacks native 16-bit atomics; "
          "this operation or element type is not supported");

    Value zero = emitZeroConstant(b, info.llvmElemTy);

    SmallVector<Value> results;
    if (returnOld)
      results.reserve(info.ptrs.size());

    for (auto [i, ptrAndValue] :
         llvm::enumerate(llvm::zip(info.ptrs, info.values))) {
      auto [elemPtr, packedVal] = ptrAndValue;
      Value elemVal = b.bitcast(packedVal, info.llvmElemTy);
      Value pred =
          maybeAnd(rewriter, loc, info.threadPred,
                   info.maskValues.empty() ? Value() : info.maskValues[i]);

      Value ret = emitOneAtomicRMW(b, rewriter, loc, info.llvmElemTy, rmwOp,
                                   *atomicBinOp, elemPtr, elemVal, pred, zero,
                                   needs16BitEmulation);
      if (returnOld)
        results.push_back(ret);
    }

    if (!returnOld) {
      rewriter.eraseOp(op);
      return success();
    }

    finalizeAtomicResults(op, rewriter, results, info.threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }

private:
  bool requires16BitEmulation(Operation *op, Type llvmElemTy) const {
    bool support16BitAtomics = op->getParentOfType<ModuleOp>()->hasAttr(
        TritonIntelGPUDialect::getSupport16BitAtomicsAttrName());
    return llvmElemTy.getIntOrFloatBitWidth() == 16 && !support16BitAtomics;
  }

  Value emitZeroConstant(TritonLLVMOpBuilder &b, Type llvmElemTy) const {
    return TypeSwitch<mlir::Type, Value>(llvmElemTy)
        .Case<mlir::IntegerType>(
            [&](auto ty) { return b.int_val(ty.getWidth(), 0); })
        .Case<mlir::Float16Type>([&](auto) { return b.f16_val(0); })
        .Case<mlir::BFloat16Type>([&](auto) { return b.bf16_val(0); })
        .Case<mlir::Float32Type>([&](auto) { return b.f32_val(0); })
        .Case<mlir::Float64Type>([&](auto) { return b.f64_val(0); });
  }

  // Emit one atomic RMW for a single element pointer, returning the old value.
  // 16-bit types without native HW support use CAS-loop emulation.
  Value emitOneAtomicRMW(TritonLLVMOpBuilder &b,
                         ConversionPatternRewriter &rewriter, Location loc,
                         Type llvmElemTy, RMWOp rmwOp,
                         LLVM::AtomicBinOp atomicBinOp, Value elemPtr,
                         Value elemVal, Value pred, Value zero,
                         bool needs16BitEmulation) const {
    if (needs16BitEmulation) {
      Value casGuard = pred ? pred : b.true_val();
      Block *endBlock = AtomicRMWOpConversion::emulate16BitsAtomicRmw(
          rewriter, loc, rmwOp, llvmElemTy, elemPtr, elemVal, casGuard, {zero});
      return endBlock->getArgument(0);
    }

    auto createAtomicOp = [&]() -> SmallVector<Value, 1> {
      auto atomRMW =
          LLVM::AtomicRMWOp::create(rewriter, loc, atomicBinOp, elemPtr,
                                    elemVal, LLVM::AtomicOrdering::monotonic);
      return {atomRMW.getRes()};
    };

    if (pred) {
      Block *endBlock = &LLVM::intel::createPredicatedBlock(
          rewriter, loc, pred, {zero}, createAtomicOp);
      return endBlock->getArgument(0);
    }
    return createAtomicOp()[0];
  }

  const triton::intel::TargetInfo &targetInfo;
};

} // namespace

void mlir::triton::intel::populateLoadStoreOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns,
    const intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
    intel::ModuleStrideAnalysis &strideAnalysis,
    const PackedDescriptorStoreAlignmentAnalysis &packedAlignment,
    PatternBenefit benefit) {

  patterns.add<AtomicCASOpConversion, AtomicRMWOpConversion, LoadOpConversion,
               DescriptorLoadOpConversion, StoreOpConversion,
               DescriptorStoreOpConversion, PrefetchOpConversion,
               DescriptorPrefetchOpConversion,
               DescriptorGatherPrefetchOpConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, strideAnalysis, benefit);
  // Local atomic scatter RMW (shared memory atomics via indices).
  patterns.add<LocalAtomicScatterRMWOpConversion>(typeConverter, targetInfo,
                                                  benefit);
  // Block IO store patterns (loads are handled via ttig.2d_block_load path).
  patterns.add<StoreOpToBlockIOConversion, DescriptorGatherOpConversion,
               DescriptorScatterOpConversion>(typeConverter, targetInfo,
                                              axisInfoAnalysis, strideAnalysis,
                                              benefit.getBenefit() + 2);
  patterns.add<DescriptorStoreOpToBlockIOConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, strideAnalysis,
      packedAlignment, benefit.getBenefit() + 2);
  // TTIG ops from LowerTo2DBlockLoad TTGIR pass.
  patterns.add<ExtractDescOpConversion>(typeConverter, benefit);
  patterns.add<Subgroup2DBlockLoadOpConversion,
               Subgroup2DBlockLoadFromPtrOpConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, strideAnalysis, benefit);
}
