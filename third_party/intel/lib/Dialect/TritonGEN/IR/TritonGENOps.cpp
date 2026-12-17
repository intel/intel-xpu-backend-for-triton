//===- TritonGENOps.cpp - TritonGEN dialect operations --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include <cstdint>
#include <type_traits>

using namespace mlir;

namespace tt = mlir::triton;
namespace ttgi = mlir::triton::gpu::intel;

//===----------------------------------------------------------------------===//
// Utility functions
//===----------------------------------------------------------------------===//

#define CEIL(A, B) (((A) + (B) - 1) / (B))

// A row of a 2D block load or store holds at most 64 bytes over all its blocks
// (a prefetch at most 256 bytes with ttig.support_prefetch_256b), and a 2D
// block message holds at most 4 blocks.
constexpr unsigned kMax2DBlockBytesPerRow = 64;
constexpr unsigned kMax2DBlockVBlocks = 4;

unsigned tt::TritonGEN::getMax2DBlockLoadVBlocks(unsigned elemSizeInBits,
                                                 unsigned tileWidth) {
  constexpr unsigned maxBitsPerRow = kMax2DBlockBytesPerRow * 8;
  unsigned maxVBlocks = kMax2DBlockVBlocks;
  if (unsigned bitsPerBlockRow = elemSizeInBits * tileWidth)
    maxVBlocks = std::min(maxVBlocks, maxBitsPerRow / bitsPerBlockRow);
  if (elemSizeInBits == 32)
    return std::min(maxVBlocks, 2u);
  if (elemSizeInBits == 64)
    return std::min(maxVBlocks, 1u);
  return maxVBlocks;
}

template <typename OpTy, typename = std::enable_if_t<llvm::is_one_of<
                             OpTy, tt::TritonGEN::Matrix2DBlockLoadOp,
                             tt::TritonGEN::Matrix2DBlockStoreOp,
                             tt::TritonGEN::Matrix2DBlockPrefetchOp>::value>>
static LogicalResult verify2DBlockAddressPayloadRestriction(OpTy op) {
  unsigned elemSize = op.getElemSizeInBits() / 8;
  std::optional<int64_t> width = getConstantIntValue(op.getBaseWidth());
  if (width) {
    if (*width > (1 << 24))
      return op->emitOpError("2nd operand (base width) should be <= 24 bits");
    if (*width < 64)
      return op->emitOpError("2nd operand (base width) should be >= 64");
    if (*width % std::max(4u, elemSize) != 0)
      return op->emitOpError(
          "2nd operand (base width) should be aligned to MAX(4, element_size)");
  }

  std::optional<int64_t> height = getConstantIntValue(op.getBaseHeight());
  if (height)
    if (*height > (1 << 24))
      return op->emitOpError("3rd operand (base height) should be <= 24 bits");

  std::optional<int64_t> pitch = getConstantIntValue(op.getBasePitch());
  if (pitch) {
    if (*pitch > (1 << 24))
      return op->emitOpError("4th operand (base pitch) should be <= 24 bits");
    if (*pitch < 64)
      return op->emitOpError("4th operand (base pitch) should be >= 64");
    if (*pitch % 16 != 0)
      return op->emitOpError(
          "4th operand (base pitch) should be a multiple of 16 bytes");
  }

  if (pitch && width && *pitch < *width)
    return op->emitOpError(
        "4th operand (base pitch) should be >= 2nd operand (base width)");

  std::optional<int64_t> x = getConstantIntValue(op.getX());
  if (x) {
    if (elemSize == 1 && (*x % 4 != 0))
      return op->emitOpError(
          "5th operand (x) should be a multiple of 4 for 8 bit elements");
    else if (elemSize == 2 && (*x % 2 != 0))
      return op->emitOpError(
          "5th operand (x) should be a multiple of 2 for 16 bit elements");
  }

  unsigned tileWidth = op.getTileWidth();
  unsigned tileHeight = op.getTileHeight();
  unsigned vBlocks = op.getVBlocks();
  auto isPowerOfTwo = [](unsigned x) { return x && !(x & (x - 1)); };
  if (!isPowerOfTwo(tileWidth) || !isPowerOfTwo(tileHeight) ||
      !isPowerOfTwo(vBlocks))
    return op->emitOpError("expecting tile shape to be power of two");

  auto m = op->template getParentOfType<mlir::ModuleOp>();
  bool isPrefetch256BSupported =
      m->hasAttr(ttgi::TritonIntelGPUDialect::getSupportPrefetch256BAttrName());
  unsigned maxTileWidth =
      (std::is_same_v<OpTy, tt::TritonGEN::Matrix2DBlockPrefetchOp> &&
       isPrefetch256BSupported)
          ? 256
          : 64;
  if (tileWidth > maxTileWidth)
    return op->emitOpError("expecting tile_width to be between 1 and " +
                           std::to_string(maxTileWidth));
  if (tileHeight > 32)
    return op->emitOpError("expecting tile_height to be between 1 and 32");
  if (vBlocks > kMax2DBlockVBlocks)
    return op->emitOpError("expecting v_blocks to be between 1 and " +
                           std::to_string(kMax2DBlockVBlocks));

  return success();
}

template <typename OpTy, typename = std::enable_if_t<llvm::is_one_of<
                             OpTy, tt::TritonGEN::Matrix2DBlockLoadOp,
                             tt::TritonGEN::Matrix2DBlockStoreOp,
                             tt::TritonGEN::Matrix2DBlockPrefetchOp>::value>>
static LogicalResult verify2DBlockHWRestriction(OpTy op) {
  if (verify2DBlockAddressPayloadRestriction(op).failed())
    return failure();

  unsigned elemSizeInBits = op.getElemSizeInBits();
  if (elemSizeInBits != 8 && elemSizeInBits != 16 && elemSizeInBits != 32 &&
      elemSizeInBits != 64)
    return op->emitOpError(
        "expecting 'elem_size_in_bits' to be 8, 16, 32, or 64");

  unsigned tileWidth = op.getTileWidth();
  unsigned vBlocks = op.getVBlocks();

  assert(tileWidth >= 1 && tileWidth <= 256 &&
         "tile_width should be between 1 and 256");

  // The maximum bytes per operation per row supported by hardware:
  //  - load/store: 64 bytes.
  //  - prefetch: 64-256 bytes (depending on module attribute).
  auto m = op->template getParentOfType<mlir::ModuleOp>();
  bool isPrefetch256BSupported =
      m->hasAttr(ttgi::TritonIntelGPUDialect::getSupportPrefetch256BAttrName());
  unsigned maxBitsPerOpPerRow =
      (std::is_same_v<OpTy, tt::TritonGEN::Matrix2DBlockPrefetchOp> &&
       isPrefetch256BSupported)
          ? (256 * 8)
          : (kMax2DBlockBytesPerRow * 8);

  if (elemSizeInBits * tileWidth * vBlocks > maxBitsPerOpPerRow)
    return op->emitOpError(
        "expecting elem_size_in_bits * tile_width * v_blocks <= " +
        std::to_string(maxBitsPerOpPerRow));

  unsigned maxTileWidth = maxBitsPerOpPerRow / elemSizeInBits;
  unsigned minTileWidth = 1;
  switch (elemSizeInBits) {
  case 8:
    minTileWidth = 4;
    break;
  case 16:
    minTileWidth = 2;
    break;
  case 32:
  case 64:
    break;
  default:
    llvm_unreachable("unexpected element size");
  }

  if (!(tileWidth >= minTileWidth && tileWidth <= maxTileWidth))
    return op->emitOpError("expecting tile_width to be between " +
                           std::to_string(minTileWidth) + " and " +
                           std::to_string(maxTileWidth));

  return success();
}

template <typename OpTy, typename = std::enable_if<llvm::is_one_of<
                             OpTy, tt::TritonGEN::MatrixDPASOp,
                             tt::TritonGEN::MatrixBlockScaleDPASOp>::value>>
static LogicalResult verifyDPASCommonRestriction(OpTy op) {
  if (op.getRc() != 1 && op.getRc() != 2 && op.getRc() != 4 && op.getRc() != 8)
    return op->emitOpError("expecting repeat count to be 1, 2, 4, or 8");

  tt::TritonGEN::PrecisionType precision = op.getPa();
  tt::TritonGEN::PrecisionType bPrecision = op.getPb();
  bool isBothFP8 = (precision == tt::TritonGEN::PrecisionType::F8E5M2 ||
                    precision == tt::TritonGEN::PrecisionType::F8E4M3FN) &&
                   (op.getPb() == tt::TritonGEN::PrecisionType::F8E5M2 ||
                    op.getPb() == tt::TritonGEN::PrecisionType::F8E4M3FN);
  // The signedness of A and B is independent for int8 DPAS.
  bool isBothInt8 = (precision == tt::TritonGEN::PrecisionType::U8 ||
                     precision == tt::TritonGEN::PrecisionType::S8) &&
                    (bPrecision == tt::TritonGEN::PrecisionType::U8 ||
                     bPrecision == tt::TritonGEN::PrecisionType::S8);
  if (!isBothFP8 && !isBothInt8 && op.getPa() != op.getPb())
    return op->emitOpError(
        "expecting precision of matrix A and B to be the same");

  VectorType ATy = op.getA().getType();
  VectorType BTy = op.getB().getType();
  VectorType CTy = op.getC().getType();
  VectorType DTy = op.getD().getType();
  if (CTy != DTy)
    return op->emitOpError(
        "1st operand (C) and result (D) should have the same type");

  if ((CTy.getNumElements() != op.getRc() &&
       CTy.getNumElements() != CEIL(op.getRc(), 2)) ||
      (DTy.getNumElements() != op.getRc() &&
       DTy.getNumElements() != CEIL(op.getRc(), 2)))
    return op->emitOpError("the dimension for 1st operand (C) and "
                           "result (D) should match repeat count");

  constexpr unsigned SD = 8;
  if (BTy.getNumElements() != SD && BTy.getNumElements() != CEIL(SD, 2))
    return op->emitOpError("the dimension for the 3rd operand (B) should "
                           "match the systolic depth");

  Type AElemTy = ATy.getElementType();
  Type BElemTy = BTy.getElementType();
  Type CElemTy = CTy.getElementType();

  switch (precision) {
  case tt::TritonGEN::PrecisionType::U8:
  case tt::TritonGEN::PrecisionType::S8:
    if (!CElemTy.isInteger(32))
      return op->emitOpError(
          "the element type for 1st operand (C) and the result should be i32");
    break;
  case tt::TritonGEN::PrecisionType::FP16:
    if (!(CElemTy.isF16() || CElemTy.isF32()))
      return op->emitOpError("the element type for 1st operand (C) and the "
                             "result should be f16 or f32");
    break;
  case tt::TritonGEN::PrecisionType::BF16:
    if (!(CElemTy.isBF16() || CElemTy.isF32()))
      return op->emitOpError("the element type for 1st operand (C) and the "
                             "result should be bf16 or f32");
    break;
  case tt::TritonGEN::PrecisionType::TF32:
    if (!CElemTy.isF32())
      return op->emitOpError(
          "the element type for 1st operand (C) and the result should be f32");
    break;
  case tt::TritonGEN::PrecisionType::F8E5M2:
  case tt::TritonGEN::PrecisionType::F8E4M3FN:
    if (!(CElemTy.isBF16() || CElemTy.isF32()))
      return op->emitOpError("the element type for 1st operand (C) and the "
                             "result should be bf16 or f32");
    break;
  case tt::TritonGEN::PrecisionType::F4E2M1:
    if (!(CElemTy.isBF16() || CElemTy.isF32()))
      return op->emitOpError("the element type for 1st operand (C) and the "
                             "result should be bf16 or f32");
    break;
  default:
    return op->emitOpError(
        "expecting precision type to be tf32, bf16, fp16, bf8, hf8, u8, or s8");
  }

  switch (precision) {
  case tt::TritonGEN::PrecisionType::TF32:
    if (ATy.getNumElements() != CEIL(op.getRc(), 2) &&
        ATy.getNumElements() != CEIL(op.getRc(), 4))
      return op->emitOpError("the dimension for the 2nd operand (A) should "
                             "match the repeat count");
    if (!isa<Float32Type>(AElemTy) && !AElemTy.isInteger(32))
      return op->emitOpError("2nd operand (A) element type should be f32 or "
                             "i32 when the precision type is tf32");
    if (!isa<Float32Type>(BElemTy) && !BElemTy.isInteger(32))
      return op->emitOpError("3rd operand (B) element type should be f32 or "
                             "i32 when the precision type is tf32");
    break;
  case tt::TritonGEN::PrecisionType::BF16:
  case tt::TritonGEN::PrecisionType::FP16:
  case tt::TritonGEN::PrecisionType::U8:
  case tt::TritonGEN::PrecisionType::S8:
  case tt::TritonGEN::PrecisionType::F8E5M2:
  case tt::TritonGEN::PrecisionType::F8E4M3FN:
  case tt::TritonGEN::PrecisionType::F4E2M1:
    if (ATy.getNumElements() != op.getRc() &&
        ATy.getNumElements() != CEIL(op.getRc(), 2))
      return op->emitOpError("the dimension for the 2nd operand (A) should "
                             "match the repeat count");
    if (!AElemTy.isInteger(16))
      return op->emitOpError("2nd operand (A) element type should be i16 when "
                             "the precision type is not tf32");
    if (!BElemTy.isInteger(32))
      return op->emitOpError("3rd operand (B) element type should be i32 when "
                             "the precision type is not tf32");
    break;
  default:
    llvm_unreachable("unhandled precision type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// gen.matrix.dpas
//===----------------------------------------------------------------------===//

LogicalResult tt::TritonGEN::MatrixDPASOp::verify() {
  return verifyDPASCommonRestriction(*this);
}

//===----------------------------------------------------------------------===//
// gen.matrix.bdpas
//===----------------------------------------------------------------------===//

LogicalResult tt::TritonGEN::MatrixBlockScaleDPASOp::verify() {
  LogicalResult res = verifyDPASCommonRestriction(*this);
  if (res.failed())
    return res;

  // BDPAS only supports repeat count of 8.
  if (getRc() != 8)
    return this->emitOpError("expecting repeat count to be 8");

  TritonGEN::PrecisionType precision = this->getPa();
  Type ScaleATy = getScaleA() ? getScaleA().getType() : nullptr;
  Type ScaleBTy = getScaleB() ? getScaleB().getType() : nullptr;

  switch (precision) {
  case TritonGEN::PrecisionType::BF16:
  case TritonGEN::PrecisionType::FP16:
  case TritonGEN::PrecisionType::F8E5M2:
  case TritonGEN::PrecisionType::F8E4M3FN:
    if (ScaleATy && !ScaleATy.isInteger(8))
      return this->emitOpError("4th operand (Scale A) should be i8 when "
                               "precision is bf16, fp16, bf8, or hf8");
    if (ScaleBTy && !ScaleBTy.isInteger(8))
      return this->emitOpError("5th operand (Scale B) should be i8 when "
                               "precision is bf16, fp16, bf8, or hf8");
    break;
  case TritonGEN::PrecisionType::F4E2M1:
    if (ScaleATy &&
        !(isa<VectorType>(ScaleATy) &&
          cast<VectorType>(ScaleATy).getElementType().isInteger(8) &&
          cast<VectorType>(ScaleATy).getNumElements() == 2))
      return this->emitOpError(
          "4th operand (Scale A) should be 2xi8 when precision is e2m1");
    if (ScaleBTy &&
        !(isa<VectorType>(ScaleBTy) &&
          cast<VectorType>(ScaleBTy).getElementType().isInteger(8) &&
          cast<VectorType>(ScaleBTy).getNumElements() == 2))
      return this->emitOpError(
          "5th operand (Scale B) should be 2xi8 when precision is e2m1");
    break;
  default:
    return this->emitOpError(
        "expecting precision type to be bf16, fp16, bf8, hf8, or u8");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// gen.2Dblockload
//===----------------------------------------------------------------------===//

static LogicalResult
verify2DBlockLoadHWRestriction(tt::TritonGEN::Matrix2DBlockLoadOp op) {
  unsigned maxVBlocks = tt::TritonGEN::getMax2DBlockLoadVBlocks(
      op.getElemSizeInBits(), op.getTileWidth());
  if (op.getVBlocks() > maxVBlocks)
    return op->emitOpError()
           << "v_blocks for " << op.getElemSizeInBits()
           << " bit elements should be at most " << maxVBlocks;

  VectorType resTy = op.getRes().getType();
  unsigned resElemTySize = resTy.getElementType().getIntOrFloatBitWidth();
  unsigned resSize = resTy.getNumElements() * resElemTySize;
  unsigned subgroupSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
      op->getParentOfType<mlir::ModuleOp>());
  unsigned expectedSize = op.getElemSizeInBits() * op.getTileHeight() *
                          op.getTileWidth() * op.getVBlocks() / subgroupSize;
  if (resSize != expectedSize)
    return op->emitOpError() << "result size of " << resSize
                             << " bits does not match the expected size of "
                             << expectedSize << " bits";

  if (op.getTranspose() && op.getVnniTransform())
    return op->emitOpError(
        "transpose and vnni_transform are mutually exclusive");

  if (op.getTranspose()) {
    assert(!op.getVnniTransform() &&
           "Expecting vnni_transform should be false");

    unsigned vBlocks = op.getVBlocks();
    if (vBlocks != 1)
      return op->emitOpError("expecting v_blocks to be 1");

    unsigned tileHeight = op.getTileHeight();
    unsigned tileWidth = op.getTileWidth();
    switch (op.getElemSizeInBits()) {
    case 32:
      assert(tileWidth >= 1 &&
             "tile_width should be greater than or equal to 1");
      if (tileWidth > 8)
        return op->emitOpError("expecting tile_width to be between 1 and 8");
      break;
    case 64:
      if (tileHeight != 8)
        return op->emitOpError(
            "expecting tile_height to be 8 for 64 bit elements");
      if (tileWidth != 1 && tileWidth != 2 && tileWidth != 4)
        return op->emitOpError("expecting tile_width to be 1, 2, or 4");
      break;
    default:
      return op->emitOpError(
          "transpose is only supported for 32 and 64 bit elements");
    }

    return success();
  }

  if (op.getVnniTransform()) {
    assert(!op.getTranspose() && "Expecting transpose should be false");

    unsigned tileHeight = op.getTileHeight();
    assert(tileHeight <= 32 &&
           "tile_height should be less than or equal to 32");
    switch (op.getElemSizeInBits()) {
    case 8:
      if (tileHeight < 4)
        return op->emitOpError("expecting tile_height to be between 4 and 32");
      break;
    case 16:
      if (tileHeight < 2)
        return op->emitOpError("expecting tile_height to be between 2 and 32");
      break;
    default:
      return op->emitOpError(
          "vnni_transform is only supported for 8 and 16 bit elements");
    }

    return success();
  }

  return success();
}

LogicalResult tt::TritonGEN::Matrix2DBlockLoadOp::verify() {
  if (verify2DBlockHWRestriction(*this).failed())
    return failure();

  if (verify2DBlockLoadHWRestriction(*this).failed())
    return failure();

  VectorType resTy = getRes().getType();
  unsigned resElemTySize = resTy.getElementType().getIntOrFloatBitWidth();
  if (getElemSizeInBits() == 32 || getVnniTransform()) {
    if (resElemTySize != 32)
      return emitOpError() << "expecting result element type to be 32 bits";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// gen.2Dblockstore
//===----------------------------------------------------------------------===//

LogicalResult tt::TritonGEN::Matrix2DBlockStoreOp::verify() {
  if (verify2DBlockHWRestriction(*this).failed())
    return failure();

  unsigned tileHeight = getTileHeight();
  assert(tileHeight >= 1 && "tile_height should be greater than or equal to 1");
  if (tileHeight > 8)
    return emitOpError("expecting tile_height to be between 1 and 8");

  unsigned vBlocks = getVBlocks();
  if (vBlocks != 1)
    return emitOpError("expecting v_blocks to be 1");

  if (Attribute layout = (*this)->getAttr("triton_gen.genisa_row_layout")) {
    auto module = (*this)->getParentOfType<ModuleOp>();
    auto threadsPerWarp =
        module->getAttrOfType<IntegerAttr>("ttg.threads-per-warp");
    VectorType payloadType = getStoredVal().getType();
    if (!isa<UnitAttr>(layout) || getElemSizeInBits() != 16 ||
        getTileWidth() != 32 || !threadsPerWarp ||
        threadsPerWarp.getInt() != 16 ||
        !payloadType.getElementType().isInteger(16) ||
        payloadType.getNumElements() != 2 * tileHeight)
      return emitOpError("invalid GenISA row-oriented store payload");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// triton_gen.sub_group_bitcast_shuffle
//===----------------------------------------------------------------------===//

LogicalResult tt::TritonGEN::SubGroupBitcastShuffleOp::verify() {
  VectorType inputType = getValue().getType();
  VectorType resultType = getResult().getType();
  unsigned inputBits = inputType.getNumElements() *
                       inputType.getElementType().getIntOrFloatBitWidth();
  unsigned resultBits = resultType.getNumElements() *
                        resultType.getElementType().getIntOrFloatBitWidth();
  if (inputBits != resultBits)
    return emitOpError(
        "input and result must have the same total number of bits");
  return success();
}

//===----------------------------------------------------------------------===//
// gen.2Dblockprefetch
//===----------------------------------------------------------------------===//

LogicalResult tt::TritonGEN::Matrix2DBlockPrefetchOp::verify() {
  if (verify2DBlockHWRestriction(*this).failed())
    return failure();

  auto m = this->getOperation()->getParentOfType<ModuleOp>();
  bool isPrefetch256BSupported =
      m->hasAttr(ttgi::TritonIntelGPUDialect::getSupportPrefetch256BAttrName());
  unsigned maxBitsPerOpPerRow =
      isPrefetch256BSupported ? (256 * 8) : (kMax2DBlockBytesPerRow * 8);

  unsigned tileWidth = getTileWidth();
  unsigned vBlocks = getVBlocks();
  unsigned elemSizeInBits = getElemSizeInBits();
  unsigned bitsPerRow = elemSizeInBits * tileWidth * vBlocks;

  if (bitsPerRow > maxBitsPerOpPerRow)
    return emitOpError("expecting bytes per row <= " +
                       std::to_string(maxBitsPerOpPerRow / 8));

  return success();
}

//===----------------------------------------------------------------------===//
// triton_gen.sub_group_gather_load
//===----------------------------------------------------------------------===//

LogicalResult tt::TritonGEN::SubGroupGatherLoadOp::verify() {
  auto addrsTy = dyn_cast<VectorType>(getAddrs().getType());
  if (!addrsTy || addrsTy.getNumElements() != 32 ||
      !addrsTy.getElementType().isInteger(64)) {
    return emitOpError("expects addrs to be vector<32xi64>");
  }

  auto predsTy = dyn_cast<VectorType>(getPreds().getType());
  if (!predsTy || predsTy.getNumElements() != 32 ||
      !predsTy.getElementType().isInteger(1)) {
    return emitOpError("expects preds to be vector<32xi1>");
  }

  auto resTy = cast<VectorType>(getRes().getType());

  Type elemType = resTy.getElementType();
  unsigned elemBitWidth = elemType.getIntOrFloatBitWidth();
  bool isSupportedElemBitWidth = elemBitWidth == 8 || elemBitWidth == 16 ||
                                 elemBitWidth == 32 || elemBitWidth == 64;
  if (!isSupportedElemBitWidth)
    return emitOpError(
        "expects result element bit width to be 8, 16, 32, or 64");

  auto module = getOperation()->getParentOfType<ModuleOp>();
  unsigned subgroupSize =
      triton::gpu::TritonGPUDialect::getThreadsPerWarp(module);

  uint64_t resultBits = static_cast<uint64_t>(resTy.getNumElements()) *
                        resTy.getElementType().getIntOrFloatBitWidth();
  uint64_t totalBits = resultBits * subgroupSize;

  constexpr uint64_t kGatherSlots = 32;
  constexpr uint64_t kMaxBytesPerAddress = 8;
  constexpr uint64_t kBitsPerByte = 8;

  // Address payload is split across 32 uniform gather slots.
  if (totalBits % (kGatherSlots * kBitsPerByte) != 0)
    return emitOpError(
        "expects result_bits * subgroup_size to be divisible by 256");

  uint64_t bytesPerAddress = totalBits / (kGatherSlots * kBitsPerByte);
  if (bytesPerAddress > kMaxBytesPerAddress)
    return emitOpError("expects each gather address to load at most 8 bytes");

  return success();
}
