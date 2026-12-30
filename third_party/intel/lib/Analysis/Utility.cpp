#include "intel/include/Analysis/Utility.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Attributes.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::triton::gpu::intel {
namespace {
constexpr inline unsigned minSubGroupTransposeWidth = 8;

bool canTypeBeConvertedForSubGroupTranspose(Type type) {
  return TypeSwitch<Type, bool>(type)
      .Case([](FloatType floatTy) {
        // Support via bitcasting to integer type.
        return isValidElementTypeForSubGroupTranspose(
            IntegerType::get(floatTy.getContext(), floatTy.getWidth()));
      })
      .Case([](IntegerType intTy) {
        // Support via extending to supported type.
        return isValidElementTypeForSubGroupTranspose(intTy) ||
               intTy.getWidth() < minSubGroupTransposeWidth;
      })
      .Case([](PointerType) {
        // Support via ptrtoint
        return true;
      })
      .Default(false);
}

// Return a vector such as:
// [[0, 1], [0, 2], [0, 4], ..., [0, laneSize / 2], [laneSize, 0], ...,
// [registerSize / 2, 0]],
// i.e., mapping registers to lanes till laneSize and performing an ID
// conversion afterwards.
std::vector<std::vector<int32_t>>
buildSubGroupTransposeRegisterBases(int32_t registerSize, int32_t laneSize) {
  std::vector<std::vector<int32_t>> bases;
  std::vector<int32_t> curr(2);
  for (int32_t i = 1; i < laneSize; i *= 2) {
    curr[1] = i;
    bases.push_back(curr);
  }
  curr[1] = 0;
  for (int32_t i = laneSize; i < registerSize; i *= 2) {
    curr[0] = i;
    bases.push_back(curr);
  }
  return bases;
}

// Return a vector such as:
// [[0, 1], [0, 2], [0, 4], ..., [0, laneSize / 2], [1, 0], ...,
// [registerSize / (laneSize * 2), 0]],
// i.e., mapping registers to lanes till laneSize and performing an ID
// conversion afterwards.
std::vector<std::vector<int32_t>>
buildContiguousSubGroupTransposeRegisterBases(int32_t registerSize,
                                              int32_t laneSize) {
  std::vector<std::vector<int32_t>> bases;
  std::vector<int32_t> curr(2);
  int32_t i = 1;
  for (; i < laneSize; i *= 2) {
    curr[1] = i;
    bases.push_back(curr);
  }
  curr[1] = 0;
  for (int32_t j = 1; i < registerSize; i *= 2, j *= 2) {
    curr[0] = j;
    bases.push_back(curr);
  }
  return bases;
}

// Return a vector such as:
// [[registerSize / laneSize, 0], [registerSize / laneSize * 2, 0], ...,
// [registerSize / 2, 0]]
// i.e., mapping registers to lanes till laneSize and performing an ID
// conversion afterwards.
std::vector<std::vector<int32_t>>
buildContiguousSubGroupTransposeLaneBases(int32_t registerSize,
                                          int32_t laneSize) {
  std::vector<std::vector<int32_t>> bases;
  std::vector<int32_t> curr(2);
  for (int32_t i = registerSize / laneSize; i < registerSize; i *= 2) {
    curr[0] = i;
    bases.push_back(curr);
  }
  return bases;
}

// Return a vector such as:
// [[0, 1], [0, 2], [0, 4], ..., [0, laneSize / 2], [1, 0], ...,
// [registerSize / (2 * laneSize), 0]]
// i.e., mapping registers to lanes till laneSize and repeating the pattern
// afterwards.
std::vector<std::vector<int32_t>>
buildSubGroupShuffleRegisterBases(int32_t registerSize, int32_t laneSize) {
  std::vector<std::vector<int32_t>> bases;
  std::vector<int32_t> curr(2);
  for (int32_t i = 1; i < laneSize; i *= 2) {
    curr[1] = i;
    bases.push_back(curr);
  }
  curr[1] = 0;
  for (int32_t i = laneSize, val = 1; i < registerSize; i *= 2, val *= 2) {
    curr[0] = val;
    bases.push_back(curr);
  }
  return bases;
}

// Return a vector such as:
// [[1, 0], [2, 0], [4, 0], ..., [registerSize / laneSize, 0], [0, 1], ...,
// [0, laneSize/2]]
// i.e., mapping registers to registers till registerSize / laneSize (all
// contiguous registers) and then to lanes.
std::vector<std::vector<int32_t>>
buildContiguousSubGroupShuffleRegisterBases(int32_t registerSize,
                                            int32_t laneSize) {
  std::vector<std::vector<int32_t>> bases;
  std::vector<int32_t> curr(2);
  int i = 1;
  for (; i < registerSize / laneSize; i *= 2) {
    curr[0] = i;
    bases.push_back(curr);
  }
  curr[0] = 0;
  for (int32_t val = 1; i < registerSize; i *= 2, val *= 2) {
    curr[1] = val;
    bases.push_back(curr);
  }
  return bases;
}

// Return a vector such as:
// [[1, 0], [2, 0], [4, 0], ..., [laneSize / 2, 0]],
// i.e., mapping lanes to registers.
std::vector<std::vector<int32_t>>
buildSubGroupTransposeLaneBases(int32_t laneSize) {
  std::vector<std::vector<int32_t>> bases;
  std::vector<int32_t> curr(2);
  for (int32_t i = 1; i < laneSize; i *= 2) {
    curr[0] = i;
    bases.push_back(curr);
  }
  return bases;
}

} // namespace

bool isLTS(Operation *op) {
  auto mod = dyn_cast<ModuleOp>(op);
  if (!mod)
    mod = op->getParentOfType<ModuleOp>();
  return mod && mod->hasAttr(TritonIntelGPUDialect::getIsLTSAttrName());
}

bool cvtIsSubGroupShuffle(RankedTensorType srcTy, RankedTensorType dstTy,
                          bool targetsLTS) {
  MLIRContext *ctx = srcTy.getContext();
  StringAttr kRegister = str_attr("register");
  StringAttr kLane = str_attr("lane");
  StringAttr kWarp = str_attr("warp");
  StringAttr kBlock = str_attr("block");

  std::optional<LinearLayout> srcLayout = toLinearLayout(srcTy);
  if (!srcLayout)
    return false;

  std::optional<LinearLayout> dstLayout = toLinearLayout(dstTy);
  if (!dstLayout)
    return false;

  LinearLayout comp = dstLayout->invertAndCompose(*srcLayout);
  std::optional<LinearLayout> conversion = comp.quotient(kBlock);
  if (!conversion)
    return false;
  conversion = conversion->quotient(kWarp);
  if (!conversion)
    return false;

  // TODO: Support more kind of shuffles.
  // Expected conversion is:
  // - register=1 -> (0, 1)
  // ...
  // - register=2**i -> (0, 2**i)
  // ...
  // - register=M -> (0, 2**(M-1))
  // - register=M+1 -> (1, 0)
  // ...
  // - register=2**k -> (2**(K-M), 0)
  // ...
  // - register=2**N -> (2**(N-M), 0)
  // - lane=1 -> (0, 0)
  // ...
  // - lane=2**j -> (0, 0)
  // ...
  //   lane=2**M -> (0, 0)
  // where out dims are: [register (size 2**N), lane (size 2**M)]
  //
  // With N >= M.
  //
  // Or, when the elements managed by a given work-item are in contiguous
  // positions:
  // - register=1 -> (1, 0)
  // ...
  // - register=2**i -> (2**i, 0)
  // ...
  // - register=M -> (2**(N - M), 0)
  // ...
  // - register=2**k -> (0, 1)
  // ...
  // - register=2**N -> (0, 2**(M-1))
  // - lane=1 -> (0, 0)
  // ...
  // - lane=2**j -> (0, 0)
  // ...
  //   lane=2**M -> (0, 0)
  // where out dims are: [register (size 2**(N - M)), lane (size 2**(M + 1))]
  //
  // With N >= M.
  int32_t registerInDimSize = conversion->getInDimSize(kRegister);
  int32_t laneOutDimSize = conversion->getOutDimSize(kLane);
  // The contiguous pattern also matches fewer registers than lanes (e.g. 16x1
  // at sub-group size 32). The LTS IGC (2.11.43) miscompiles that shuffle
  // (#8970), so on LTS it goes through shared memory.
  if (targetsLTS && registerInDimSize < laneOutDimSize)
    return false;
  return conversion->sublayoutIsZero({kLane}, {kRegister, kLane}) &&
         (conversion->getBases().lookup(kRegister) ==
              buildSubGroupShuffleRegisterBases(registerInDimSize,
                                                laneOutDimSize) ||
          conversion->getBases().lookup(kRegister) ==
              buildContiguousSubGroupShuffleRegisterBases(registerInDimSize,
                                                          laneOutDimSize));
}

bool isValidElementTypeForSubGroupTranspose(Type type) {
  return TypeSwitch<Type, bool>(type)
      .Case([](IntegerType intTy) {
        unsigned width = intTy.getWidth();
        return width == 8 || width == 16 || width == 32 || width == 64;
      })
      .Default(false);
}

unsigned getGRFRegisterSizeBytes(ModuleOp mod) {
  constexpr unsigned defaultSizeBytes = 32;
  if (auto sizeAttr = mod->getAttrOfType<IntegerAttr>(
          TritonIntelGPUDialect::getGRFRegisterSizeAttrName())) {
    uint64_t size = sizeAttr.getValue().getLimitedValue();
    if (size == 32 || size == 64)
      return size;
  }
  return defaultSizeBytes;
}

bool supportsSubGroupBlockIO(ModuleOp mod) {
  return TritonGPUDialect::getThreadsPerWarp(mod) < 32 ||
         getGRFRegisterSizeBytes(mod) == 64;
}

bool supportsSubGroupBitcastShuffle(ModuleOp mod) {
  // The sub-group bitcast shuffle operation is lowered to a GenISA intrinsic
  // not implemented by the LTS driver.
  if (isLTS(mod))
    return false;

  return TritonGPUDialect::getThreadsPerWarp(mod) < 32 ||
         getGRFRegisterSizeBytes(mod) == 64;
}

unsigned getSubGroupTransposeRowLength(unsigned threadsPerWarp,
                                       unsigned bytesPerElement) {
  // Rows start 16-byte aligned: sub-group block writes require it (#9244), and
  // each lane loads its row as vectors whose LLVM loads carry the row's
  // alignment (#8749: with a 17-byte pitch the i8 vectors came back shifted by
  // `address % 4`). A row of 16 or 32 elements is already a multiple of 16
  // bytes, so it is not padded: with the lanes' rows contiguous, the transpose
  // was as fast as or faster than with rows padded against bank conflicts, for
  // every element size on BMG.
  return llvm::alignTo(threadsPerWarp * bytesPerElement,
                       subGroupTransposeRowAlignment) /
         bytesPerElement;
}

bool cvtIsSubGroupTranspose(RankedTensorType srcTy, RankedTensorType dstTy) {
  if (!canTypeBeConvertedForSubGroupTranspose(srcTy.getElementType()))
    return false;

  MLIRContext *ctx = srcTy.getContext();
  StringAttr kRegister = str_attr("register");
  StringAttr kLane = str_attr("lane");
  StringAttr kWarp = str_attr("warp");
  StringAttr kBlock = str_attr("block");

  std::optional<LinearLayout> srcLayout = toLinearLayout(srcTy);
  if (!srcLayout)
    return false;

  std::optional<LinearLayout> dstLayout = toLinearLayout(dstTy);
  if (!dstLayout)
    return false;

  LinearLayout comp = dstLayout->invertAndCompose(*srcLayout);
  std::optional<LinearLayout> conversion = comp.quotient(kBlock);
  if (!conversion)
    return false;
  conversion = conversion->quotient(kWarp);
  if (!conversion)
    return false;

  // Expected conversion is:
  // - register=1 -> (0, 1)
  // ...
  // - register=2**i -> (0, 2**i)
  // ...
  // - register=M -> (0, 2**M)
  // ...
  // - register=2**k -> (2**k, 0)
  // ...
  // - register=N -> (2**N, 0)
  // - lane=1 -> (1, 0)
  // ...
  // - lane=2**j -> (2**j, 0)
  // ...
  //   lane=2**M -> (2**M, 0)
  // where out dims are: [register (size 2**(N + 1)), lane (size 2**(M + 1))]
  //
  // With N >= M.
  //
  // Alternatively, we can also lower transpositions in which the output matrix
  // has more than one contiguous row owned by the same thread, resulting in:
  //
  // - register=1 -> (0, 1)
  // ...
  // - register=2**i -> (0, 2**i)
  // ...
  // - register=M -> (0, 2**M)
  // ...
  // - register=2**k -> (1, 0)
  // ...
  // - register=N -> (2**(N-k), 0)
  // - lane=1 -> (2**(N-k+1), 0)
  // ...
  // - lane=2**j -> (2**(N-k+j), 0)
  // ...
  //   lane=2**M -> (2**(N-k+M), 0)
  // where out dims are: [register (size 2**(N + 1)), lane (size 2**(M + 1))]
  //
  // With N >= M.
  //
  // This is what we call the "contiguous" case.
  int32_t registerInDimSize = conversion->getInDimSize(kRegister);
  int32_t laneInDimSize = conversion->getInDimSize(kLane);
  return (conversion->getBases().lookup(kRegister) ==
              buildSubGroupTransposeRegisterBases(registerInDimSize,
                                                  laneInDimSize) &&
          conversion->getBases().lookup(kLane) ==
              buildSubGroupTransposeLaneBases(laneInDimSize)) ||
         (conversion->getBases().lookup(kRegister) ==
              buildContiguousSubGroupTransposeRegisterBases(registerInDimSize,
                                                            laneInDimSize) &&
          conversion->getBases().lookup(kLane) ==
              buildContiguousSubGroupTransposeLaneBases(registerInDimSize,
                                                        laneInDimSize));
}

std::optional<LinearLayout>
getReinterpretCastMapping(MLIRContext *ctx, const LinearLayout &srcLayout,
                          const LinearLayout &dstLayout) {
  StringAttr kWarp = str_attr("warp");
  StringAttr kBlock = str_attr("block");
  // The reinterpret layout casting need to get the map layout from:
  // dst = DtoSMap.compose(src)
  // StoDMap = (dst.invertAndCompose(src)).invert() = src.invertAndCompose(dst)
  auto comp = srcLayout.invertAndCompose(dstLayout).quotient({kWarp, kBlock});
  // Base on the reinterpret cast semantic, the mapping has to be invertible.
  if (comp && !comp->isInvertible())
    return std::nullopt;
  return comp;
}

std::optional<SubGroupReinterpretPackInfo>
getSubGroupReinterpretPackInfo(MLIRContext *ctx,
                               const LinearLayout &conversion) {
  StringAttr kLane = str_attr("lane");

  if (!conversion.hasInDim(kLane) || !conversion.hasOutDim(kLane))
    return std::nullopt;

  auto laneBases = conversion.getBases().lookup(kLane);
  for (size_t i = 0; i < conversion.getInDimSizeLog2(kLane); ++i) {
    unsigned lane2Lane = laneBases[i][conversion.getOutDimIndex(kLane)];
    if (!lane2Lane)
      continue;

    bool isPack = i != 0;
    unsigned curLaneBase = 1 << i;
    unsigned packedRegisterSize = isPack ? curLaneBase : lane2Lane;
    // Reinterpret cast only support shuffle value contiguously.
    unsigned expectedLane = isPack ? curLaneBase / packedRegisterSize
                                   : curLaneBase * packedRegisterSize;
    if (lane2Lane != expectedLane) {
      break;
    }
    return SubGroupReinterpretPackInfo{isPack, packedRegisterSize};
  }

  return std::nullopt;
}

bool cvtIsSubGroupReinterpret(ConvertLayoutOp op) {  
  if (!supportsSubGroupBitcastShuffle(op->getParentOfType<ModuleOp>()))
    return false;

  RankedTensorType srcTy = op.getSrc().getType();
  RankedTensorType dstTy = op.getType();
  MLIRContext *ctx = srcTy.getContext();
  StringAttr kRegister = str_attr("register");
  StringAttr kLane = str_attr("lane");

  std::optional<LinearLayout> srcLayout = toLinearLayout(srcTy);
  if (!srcLayout)
    return false;

  std::optional<LinearLayout> dstLayout = toLinearLayout(dstTy);
  if (!dstLayout)
    return false;

  std::optional<LinearLayout> conversion =
      getReinterpretCastMapping(ctx, *srcLayout, *dstLayout);
  if (!conversion)
    return false;

  // The conversion which can be used for reinterpret cast has to be a mapping
  // from lanes to registers/lanes, i.e.,:
  // For 2xi16 -> i32, the conversion is:
  // - register=1 -> (0, 16)
  // - lane=1 -> (1, 0)
  //   lane=2 -> (0, 1)
  //   lane=4 -> (0, 2)
  //   lane=8 -> (0, 4)
  //   lane=16 -> (0, 8)
  // where out dims are: [register (size 2), lane (size 32)]
  //
  // The reverse convert for i32 -> 2xi16, the conversion is:
  // - register=1 -> (0, 1)
  // - lane=1 -> (0, 2)
  //   lane=2 -> (0, 4)
  //   lane=4 -> (0, 8)
  //   lane=8 -> (0, 16)
  //   lane=16 -> (1, 0)
  // where out dims are: [register (size 2), lane (size 32)]
  auto laneBases = conversion->getBases().lookup(kLane);

  // Check whether the mapping is valid for reinterpret cast.
  for (size_t i = 0; i < conversion->getInDimSizeLog2(kLane); i++) {
    auto lane2Reg = laneBases[i][conversion->getOutDimIndex(kRegister)];
    auto lane2Lane = laneBases[i][conversion->getOutDimIndex(kLane)];
    if (lane2Reg && lane2Lane) // invalid.
      return false;
    if (!lane2Reg && !lane2Lane) // invalid.
      return false;
  }

  std::optional<SubGroupReinterpretPackInfo> packInfo =
      getSubGroupReinterpretPackInfo(ctx, *conversion);
  if (!packInfo)
    return false;

  bool packOrUnpack = packInfo->isPack;
  unsigned packedRegisterSize = packInfo->packedRegisterSize;
  if (packedRegisterSize == 1)
    return false;

  // Reinterpret-cast lane mapping can be viewed as follows.
  // Pack case: lane base is shifted right by log2(packedElems) (example: 1).
  //   lane  1 >> 1 = 0  (lanes 0 and 1 are combined; map to a register base)
  //         2 >> 1 = 1
  //         4 >> 1 = 2
  //         8 >> 1 = 4
  //        16 >> 1 = 8
  // register=1 = 16     shuffle the register value to the lane 16.
  // Unpack case: lane base is shifted left by log2(packedElems) (example: 1).
  //   lane  1 << 1 = 2
  //         2 << 1 = 4
  //         4 << 1 = 8
  //         8 << 1 = 16
  //        16 << 1 = 0 (32 % 32 - exceeds lane-base range; map to a register
  //        base)
  //  register=1 = 1     shuffle the register value to the lane 1.
  unsigned shiftedOutLaneNum = llvm::Log2_32(packedRegisterSize);
  unsigned threadsPerWarp = conversion->getInDimSize(kLane);
  for (size_t i = 0; i < conversion->getInDimSizeLog2(kLane); i++) {
    int lane2Lane = laneBases[i][conversion->getOutDimIndex(kLane)];
    int curLaneBase = 1 << i;
    unsigned expectedMappedLane =
        (packOrUnpack ? curLaneBase >> shiftedOutLaneNum
                      : curLaneBase << shiftedOutLaneNum) %
        threadsPerWarp;
    if (lane2Lane != expectedMappedLane)
      return false;
  }

  // IGC doesn't support bitcast >= i128. Fallback to shared memory in this
  // case.
  Type elemType = srcTy.getElementType();
  unsigned bitsPerElement =
      std::max<int>(8, getIntOrFloatOrPtrBitWidth(elemType));
  if (packedRegisterSize * bitsPerElement >= 128)
    return false;

  // Check the register base mapped to the lane base to complement the shuffled
  // elements out from lane base.
  unsigned reg2LaneBitMap = 0;
  for (size_t i = 0; i < conversion->getInDimSizeLog2(kRegister); ++i) {
    auto reg2Lane = conversion->getBases().lookup(
        kRegister)[i][conversion->getOutDimIndex(kLane)];
    if (reg2Lane) {
      reg2LaneBitMap |= reg2Lane;
    }
  }
  unsigned expectedComlementLaneBitMap = (1 << shiftedOutLaneNum) - 1;
  unsigned remainedLaneNum = threadsPerWarp / packedRegisterSize;
  expectedComlementLaneBitMap = packOrUnpack
                                    ? expectedComlementLaneBitMap
                                          << llvm::Log2_32(remainedLaneNum)
                                    : expectedComlementLaneBitMap;
  return reg2LaneBitMap == expectedComlementLaneBitMap;
}

bool isWarpSynchronous(ReduceOpHelper &helper, triton::ReduceOp op) {
  RankedTensorType srcTy = helper.getSrcTy();
  return getWarpsPerCTA(srcTy.getEncoding(), srcTy.getShape())[op.getAxis()] ==
         1;
}

SmallVector<unsigned> getScratchRepShape(ReduceOpHelper &helper,
                                         triton::ReduceOp op) {
  SmallVector<unsigned> smemShape;
  // This case doesn't need inter-warp communication
  if (isWarpSynchronous(helper, op))
    return {0, 0};

  smemShape = convertType<unsigned>(helper.getSrcTy().getShape());
  smemShape[op.getAxis()] = helper.getInterWarpSizeWithUniqueData();

  return smemShape;
}

SmallVector<unsigned> getOrderWithAxisAtBeginning(ReduceOpHelper &helper,
                                                  triton::ReduceOp op) {
  unsigned axis = op.getAxis();
  auto order = toLinearEncoding(helper.getSrcTy()).getOrder();
  auto it = std::find(order.begin(), order.end(), axis);
  // delete the axis from order
  order.erase(it);
  // insert axis at the beginning of order
  order.insert(order.begin(), axis);
  return order;
}

unsigned getScratchSizeInBytesOld(ReduceOpHelper &helper, triton::ReduceOp op) {
  auto smemShape = getScratchRepShape(helper, op);
  auto elems = product<unsigned>(smemShape);

  unsigned bytesPerElem = 0;
  for (const auto &ty : op.getElementTypes()) {
    bytesPerElem += ceil<unsigned>(getIntOrFloatOrPtrBitWidth(ty), 8);
  }
  return bytesPerElem * elems;
}

std::optional<BlockedScanLayout> BlockedScanLayout::get(triton::ScanOp op) {
  // All operands share their shape and encoding (SameOperandsAndResult*).
  auto srcTy = cast<RankedTensorType>(op.getOperands()[0].getType());
  auto blocked = dyn_cast_or_null<BlockedEncodingAttr>(srcTy.getEncoding());
  if (!blocked)
    return std::nullopt;
  LinearLayout layout = toLinearLayout(srcTy);
  layout = actionRemoveBroadcastedRegs(layout).apply(layout);
  BlockedScanLayout s;
  s.encoding = LinearEncodingAttr::get(op.getContext(), layout);
  s.order = llvm::to_vector(blocked.getOrder());
  s.shape = llvm::to_vector(srcTy.getShape());
  s.axis = op.getAxis();
  if (getCTASplitNum(s.encoding, s.shape)[s.axis] != 1)
    return std::nullopt;

  SmallVector<unsigned> contig = s.encoding.getContigPerThread();
  SmallVector<unsigned> lanes = s.encoding.getThreadsPerWarp();
  SmallVector<unsigned> warps = s.encoding.getWarpsPerCTA();
  SmallVector<int64_t> shapePerCTA = getShapePerCTA(s.encoding, s.shape);
  SmallVector<unsigned> reps;
  for (auto [dim, size] : llvm::enumerate(shapePerCTA))
    reps.push_back(ceil<unsigned>(size, contig[dim] * lanes[dim] * warps[dim]));
  // The product of `values` over the dimensions ahead of the axis in `order`.
  auto strideOf = [&](ArrayRef<unsigned> order, ArrayRef<unsigned> values) {
    unsigned stride = 1;
    for (unsigned dim : order) {
      if (dim == s.axis)
        break;
      stride *= values[dim];
    }
    return stride;
  };
  s.elemsPerThread = contig[s.axis];
  s.lanes = lanes[s.axis];
  s.warps = warps[s.axis];
  s.blocks = reps[s.axis];
  s.parallelElemsPerThread = product(contig) / s.elemsPerThread;
  s.parallelLanesPerWarp = product(lanes) / s.lanes;
  s.parallelThreads = product(warps) / s.warps * s.parallelLanesPerWarp;
  s.parallelBlocks = product(reps) / s.blocks;
  s.elemStride = strideOf(s.encoding.getOrder(), contig);
  s.blockStride = strideOf(s.order, reps);
  uint64_t laneBases =
      getInputBasisMask(layout, StringAttr::get(op.getContext(), "lane"),
                        {*std::next(layout.getOutDimNames().begin(), s.axis)});
  s.laneStride = laneBases ? 1u << llvm::countr_zero(laneBases) : 1;
  s.scratchElems = product(warps) * s.parallelLanesPerWarp *
                   s.parallelElemsPerThread * s.blocks * s.parallelBlocks;
  s.scratchBytes = 0;
  if (s.warps > 1)
    for (Type ty : op.getElementTypes())
      s.scratchBytes +=
          ceil<unsigned>(getIntOrFloatOrPtrBitWidth(ty), 8) * s.scratchElems;
  return s;
}

} // namespace mlir::triton::gpu::intel
