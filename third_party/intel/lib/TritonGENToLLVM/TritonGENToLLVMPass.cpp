//===- TritonGENToLLVMPass.cpp - TritonGEN to LLVM dialect conversion -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Attributes.h"
#include "Utils/LLVMIntr.h"
#include "Utils/LibCallEmitter.h"
#include "Utils/Mangling.h"
#include "intel/include/Utils/GetEnv.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/SPIRVToLLVM/SPIRVToLLVM.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"

#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"

#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/TritonGENToLLVM/TritonGENToLLVMPass.h"

#include "intel/include/TritonIntelGPUToLLVM/XeAsmFormat.h"
#include <llvm/Support/FormatVariadic.h>

#include "intel/include/TritonGENToSPIRV/TritonGENToSPIRVPass.h"

#include <triton/Tools/Sys/GetEnv.h>

#include "GenIntrinsicHelper.h"

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONGENTOLLVM
#include "intel/include/TritonGENToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton::gpu;

//===----------------------------------------------------------------------===//
// Helper Functions
//===----------------------------------------------------------------------===//

static std::string getGenISATypeMangling(Type ty) {
  if (auto vecTy = dyn_cast<VectorType>(ty))
    return "v" + std::to_string(vecTy.getNumElements()) +
           getGenISATypeMangling(vecTy.getElementType());
  return (ty.isInteger() ? "i" : "f") +
         std::to_string(ty.getIntOrFloatBitWidth());
}

static std::string getGenISATypeMangling(ArrayRef<Type> tys) {
  std::string name;
  for (int i = 0; i < tys.size(); i++) {
    name += getGenISATypeMangling(tys[i]);
    if (i != tys.size() - 1)
      name += ".";
  }
  return name;
}

static SmallVector<Attribute>
loadCacheControlToDecoration(Builder &builder, uint32_t operandNum,
                             TritonGEN::LoadCacheControl orig) {
  const auto build = [&builder,
                      operandNum](TritonGEN::LoadCacheControlDecorationEnum l1,
                                  TritonGEN::LoadCacheControlDecorationEnum l3)
      -> SmallVector<Attribute> {
    return {builder.getAttr<TritonGEN::LoadCacheControlDecorationAttr>(
                0, l1, operandNum),
            builder.getAttr<TritonGEN::LoadCacheControlDecorationAttr>(
                1, l3, operandNum)};
  };

  switch (orig) {
  case TritonGEN::LoadCacheControl::DEFAULT:
    return {};
  case TritonGEN::LoadCacheControl::L1UC_L3UC:
    return build(TritonGEN::LoadCacheControlDecorationEnum::Uncached,
                 TritonGEN::LoadCacheControlDecorationEnum::Uncached);
  case TritonGEN::LoadCacheControl::L1UC_L3C:
    return build(TritonGEN::LoadCacheControlDecorationEnum::Uncached,
                 TritonGEN::LoadCacheControlDecorationEnum::Cached);
  case TritonGEN::LoadCacheControl::L1C_L3UC:
    return build(TritonGEN::LoadCacheControlDecorationEnum::Cached,
                 TritonGEN::LoadCacheControlDecorationEnum::Uncached);
  case TritonGEN::LoadCacheControl::L1C_L3C:
    return build(TritonGEN::LoadCacheControlDecorationEnum::Cached,
                 TritonGEN::LoadCacheControlDecorationEnum::Cached);
  case TritonGEN::LoadCacheControl::L1S_L3UC:
    return build(TritonGEN::LoadCacheControlDecorationEnum::Streaming,
                 TritonGEN::LoadCacheControlDecorationEnum::Uncached);
  case TritonGEN::LoadCacheControl::L1S_L3C:
    return build(TritonGEN::LoadCacheControlDecorationEnum::Streaming,
                 TritonGEN::LoadCacheControlDecorationEnum::Cached);
  case TritonGEN::LoadCacheControl::L1IAR_L3C:
    return build(TritonGEN::LoadCacheControlDecorationEnum::InvalidateAfterRead,
                 TritonGEN::LoadCacheControlDecorationEnum::Cached);
  }
  llvm_unreachable("Unhandled case");
}

static std::optional<TritonGEN::DecorationCacheControlAttr>
loadCacheControlToCacheControls(Builder &builder,
                                TritonGEN::LoadCacheControl orig,
                                uint32_t operandNum) {
  SmallVector<Attribute> decorations =
      loadCacheControlToDecoration(builder, operandNum, orig);
  if (decorations.empty())
    return {};
  return builder.getAttr<TritonGEN::DecorationCacheControlAttr>(decorations);
}

template <
    typename OpTy,
    typename = std::enable_if<llvm::is_one_of<
        OpTy, TritonGEN::Matrix2DBlockLoadOp, TritonGEN::Matrix2DBlockStoreOp,
        TritonGEN::Matrix2DBlockPrefetchOp>::value>>
static bool isSPVBuiltinAvailable(OpTy op) {
  // Use GenISA for LTS driver.
  auto m = op->template getParentOfType<mlir::ModuleOp>();
  if (m->hasAttr(intel::TritonIntelGPUDialect::getIsLTSAttrName()))
    return false;

  // IGC < 2.38 cannot build every SPIR-V 2D block shape (issue #8858).
  if (m->hasAttr(intel::TritonIntelGPUDialect::getUseGenISA2DBlockIOAttrName()))
    return false;

  return true;
}

// HW requires base address to be 64-byte aligned. Compensate the non-64-byte
// alignment base address by adjusting the base width and x-coordinate offset.
/// The <2 x i32> byte coordinate (x, y) of a 2D block load, store or prefetch.
/// No call takes more than one argument that creates an op, so that the order
/// of the ops does not depend on the order in which C++ evaluates arguments.
static Value createByteCoord(TritonLLVMOpBuilder &b, VectorType vecType,
                             Value x, Value y) {
  Value one = b.i32_val(1);
  Value zero = b.i32_val(0);
  Value undef = b.undef(vecType);
  Value withX = b.insert_element(vecType, undef, x, zero);
  return b.insert_element(vecType, withX, y, one);
}

template <
    typename OpTy,
    std::enable_if_t<llvm::is_one_of<OpTy, TritonGEN::Matrix2DBlockLoadOp,
                                     TritonGEN::Matrix2DBlockStoreOp,
                                     TritonGEN::Matrix2DBlockPrefetchOp>::value,
                     bool> = true>
static std::tuple<Value, Value, Value>
computeAlignedBasePtrWidthAndOffset(OpTy op,
                                    ConversionPatternRewriter &rewriter) {
  // Skip compensation when the base address already satisfies the HW alignment
  // requirement.
  if (!intel::needs2DBlockIOAlignmentCompensation(op))
    return {op.getPtr(), op.getBaseWidth(), op.getX()};

  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value baseAddr = b.ptrtoint(int_ty(64), op.getPtr());
  // A mask for 64-byte alignment (0x3f = 63).
  constexpr int64_t ALIGNMENT_MASK = 0x3f;
  // Clear the lower 6 bits to make the base address 64-byte align.
  Value adjustedBasePtr = b.and_(baseAddr, b.i64_val(~ALIGNMENT_MASK));
  adjustedBasePtr = b.inttoptr(op.getPtr().getType(), adjustedBasePtr);
  // Calculate the byte offset of the base address from a 64-byte alignment.
  Value offsetInBytes =
      b.trunc(i32_ty, b.and_(baseAddr, b.i64_val(ALIGNMENT_MASK)));
  // Adjust the base width to account for the byte offset.
  Value adjustedBaseWidth = b.add(op.getBaseWidth(), offsetInBytes);
  // Adjust the x-coordinate offset based on the number of scalar elements.
  Value elemSizeInBytes = b.i32_val(op.getElemSizeInBits() / 8);
  Value adjustedXOffset =
      b.add(op.getX(), b.udiv(offsetInBytes, elemSizeInBytes));
  return {adjustedBasePtr, adjustedBaseWidth, adjustedXOffset};
}

[[maybe_unused]] static Value
createGenISA2DBlockRead(TritonGEN::Matrix2DBlockLoadOp op,
                        ConversionPatternRewriter &rewriter) {
  MLIRContext *ctx = rewriter.getContext();
  VectorType resType = op.getRes().getType();
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  Value baseHeight = op.getBaseHeight();
  Value basePitch = op.getBasePitch();
  Value y = op.getY();

  std::string funcName =
      "llvm.genx.GenISA.LSC2DBlockRead." + getGenISATypeMangling(resType);
  IntegerType int1Ty = rewriter.getIntegerType(1);
  IntegerType int32Ty = rewriter.getIntegerType(32);
  IntegerType int64Ty = rewriter.getIntegerType(64);

  Value one = b.i32_val(1);
  auto [ptr, baseWidth, x] = computeAlignedBasePtrWidthAndOffset(op, rewriter);

  // The IGC intrinsic requires the first argument be int64
  ptr = LLVM::PtrToIntOp::create(rewriter, loc, int64Ty, ptr);

  SmallVector<Type> argTypes{int64Ty,
                             baseWidth.getType(),
                             baseHeight.getType(),
                             basePitch.getType(),
                             x.getType(),
                             y.getType(),
                             int32Ty,
                             int32Ty,
                             int32Ty,
                             int32Ty,
                             int1Ty,
                             int1Ty,
                             int32Ty};

  SmallVector<Value> args{ptr,
                          b.sub(baseWidth, one),
                          b.sub(baseHeight, one),
                          b.sub(basePitch, one),
                          x,
                          y,
                          b.i32_val(op.getElemSizeInBits()),
                          b.i32_val(op.getTileWidth()),
                          b.i32_val(op.getTileHeight()),
                          b.i32_val(op.getVBlocks()),
                          b.i1_val(op.getTranspose()),
                          b.i1_val(op.getVnniTransform()),
                          b.i32_val(static_cast<int>(op.getCacheControl()))};

  LLVM::CallOp call =
      intel::createDeviceFunctionCall(rewriter, funcName, resType, argTypes,
                                      args, {}, intel::noUnwindWillReturnAttrs);
  return call.getResult();
}

static SmallVector<Attribute>
storeCacheControlToDecoration(Builder &builder, uint32_t operandNum,
                              TritonGEN::StoreCacheControl orig) {
  const auto build = [&builder,
                      operandNum](TritonGEN::StoreCacheControlDecorationEnum l1,
                                  TritonGEN::StoreCacheControlDecorationEnum l3)
      -> SmallVector<Attribute> {
    return {builder.getAttr<TritonGEN::StoreCacheControlDecorationAttr>(
                0, l1, operandNum),
            builder.getAttr<TritonGEN::StoreCacheControlDecorationAttr>(
                1, l3, operandNum)};
  };

  switch (orig) {
  case TritonGEN::StoreCacheControl::DEFAULT:
    return {};
  case TritonGEN::StoreCacheControl::L1UC_L3UC:
    return build(TritonGEN::StoreCacheControlDecorationEnum::Uncached,
                 TritonGEN::StoreCacheControlDecorationEnum::Uncached);
  case TritonGEN::StoreCacheControl::L1UC_L3WB:
    return build(TritonGEN::StoreCacheControlDecorationEnum::Uncached,
                 TritonGEN::StoreCacheControlDecorationEnum::WriteBack);
  case TritonGEN::StoreCacheControl::L1WT_L3UC:
    return build(TritonGEN::StoreCacheControlDecorationEnum::WriteThrough,
                 TritonGEN::StoreCacheControlDecorationEnum::Uncached);
  case TritonGEN::StoreCacheControl::L1WT_L3WB:
    return build(TritonGEN::StoreCacheControlDecorationEnum::WriteThrough,
                 TritonGEN::StoreCacheControlDecorationEnum::WriteBack);
  case TritonGEN::StoreCacheControl::L1S_L3UC:
    return build(TritonGEN::StoreCacheControlDecorationEnum::Streaming,
                 TritonGEN::StoreCacheControlDecorationEnum::Uncached);
  case TritonGEN::StoreCacheControl::L1S_L3WB:
    return build(TritonGEN::StoreCacheControlDecorationEnum::Streaming,
                 TritonGEN::StoreCacheControlDecorationEnum::WriteBack);
  case TritonGEN::StoreCacheControl::L1WB_L3WB:
    return build(TritonGEN::StoreCacheControlDecorationEnum::WriteBack,
                 TritonGEN::StoreCacheControlDecorationEnum::WriteBack);
  case TritonGEN::StoreCacheControl::L1S_L3S:
    return build(TritonGEN::StoreCacheControlDecorationEnum::Streaming,
                 TritonGEN::StoreCacheControlDecorationEnum::Streaming);
  case TritonGEN::StoreCacheControl::L1WT_L3WT:
    return build(TritonGEN::StoreCacheControlDecorationEnum::WriteThrough,
                 TritonGEN::StoreCacheControlDecorationEnum::WriteThrough);
  }
  llvm_unreachable("Unhandled case");
}

static std::optional<TritonGEN::DecorationCacheControlAttr>
storeCacheControlToCacheControls(Builder &builder,
                                 TritonGEN::StoreCacheControl orig,
                                 uint32_t operandNum) {
  SmallVector<Attribute> decorations =
      storeCacheControlToDecoration(builder, operandNum, orig);
  if (decorations.empty())
    return {};
  return builder.getAttr<TritonGEN::DecorationCacheControlAttr>(decorations);
}

[[maybe_unused]] static LLVM::CallOp
createGenISA2DBlockWrite(TritonGEN::Matrix2DBlockStoreOp op,
                         ConversionPatternRewriter &rewriter) {
  MLIRContext *ctx = rewriter.getContext();
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  Value baseHeight = op.getBaseHeight();
  Value basePitch = op.getBasePitch();
  Value y = op.getY();
  Value storeVal = op.getStoredVal();

  VectorType storeValType = op.getStoredVal().getType();
  std::string funcName =
      "llvm.genx.GenISA.LSC2DBlockWrite." + getGenISATypeMangling(storeValType);
  Value one = b.i32_val(1);
  auto [ptr, baseWidth, x] = computeAlignedBasePtrWidthAndOffset(op, rewriter);

  // The IGC intrinsic requires the first argument be int64
  ptr = LLVM::PtrToIntOp::create(rewriter, loc, int_ty(64), ptr);

  SmallVector<Type> argTypes{
      int_ty(64),          baseWidth.getType(), baseHeight.getType(),
      basePitch.getType(), x.getType(),         y.getType(),
      int_ty(32),          int_ty(32),          int_ty(32),
      int_ty(32),          int_ty(1),           int_ty(1),
      int_ty(32),          storeVal.getType()};
  SmallVector<Value> args{ptr,
                          b.sub(baseWidth, one),
                          b.sub(baseHeight, one),
                          b.sub(basePitch, one),
                          x,
                          y,
                          b.i32_val(op.getElemSizeInBits()),
                          b.i32_val(op.getTileWidth()),
                          b.i32_val(op.getTileHeight()),
                          b.i32_val(op.getVBlocks()),
                          b.i1_val(false), // transpose
                          b.i1_val(false), // vnniTransform
                          b.i32_val(static_cast<int>(op.getCacheControl())),
                          storeVal};

  LLVM::CallOp call = intel::createDeviceFunctionCall(
      rewriter, funcName, void_ty(ctx), argTypes, args, {},
      intel::noUnwindWillReturnAttrs);
  return call;
}

[[maybe_unused]] static LLVM::CallOp
createGenISA2DBlockPrefetch(TritonGEN::Matrix2DBlockPrefetchOp op,
                            ConversionPatternRewriter &rewriter) {
  MLIRContext *ctx = rewriter.getContext();
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  Value baseHeight = op.getBaseHeight();
  Value basePitch = op.getBasePitch();
  Value y = op.getY();
  Value one = b.i32_val(1);
  auto [ptr, baseWidth, x] = computeAlignedBasePtrWidthAndOffset(op, rewriter);

  // The IGC intrinsic requires the first argument be int64
  ptr = LLVM::PtrToIntOp::create(rewriter, loc, int_ty(64), ptr);

  SmallVector<Type> argTypes{
      int_ty(64),          baseWidth.getType(), baseHeight.getType(),
      basePitch.getType(), x.getType(),         y.getType(),
      int_ty(32),          int_ty(32),          int_ty(32),
      int_ty(32),          int_ty(1),           int_ty(1),
      int_ty(32)};
  SmallVector<Value> args{ptr,
                          b.sub(baseWidth, one),
                          b.sub(baseHeight, one),
                          b.sub(basePitch, one),
                          x,
                          y,
                          b.i32_val(op.getElemSizeInBits()),
                          b.i32_val(op.getTileWidth()),
                          b.i32_val(op.getTileHeight()),
                          b.i32_val(op.getVBlocks()),
                          b.i1_val(false), // transpose
                          b.i1_val(false), // vnniTransform
                          b.i32_val(static_cast<int>(op.getCacheControl()))};

  const StringLiteral funcName = "llvm.genx.GenISA.LSC2DBlockPrefetch.isVoid";
  return intel::createDeviceFunctionCall(rewriter, funcName, void_ty(ctx),
                                         {argTypes}, {args}, {},
                                         intel::noUnwindWillReturnAttrs);
}

[[maybe_unused]] static Value
createGenISADPAS(TritonGEN::MatrixDPASOp op,
                 ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  constexpr int sysDepth = 8;

  IntegerType int32Ty = rewriter.getIntegerType(32);
  IntegerType int1Ty = rewriter.getIntegerType(1);

  FloatType fp32Ty = rewriter.getF32Type();
  IntegerType int16Ty = rewriter.getIntegerType(16);
  TritonGEN::PrecisionType precisionA = op.getPa();
  Type packedAType = (precisionA == TritonGEN::PrecisionType::TF32)
                         ? cast<Type>(fp32Ty)
                         : cast<Type>(int16Ty);
  Type packedBType = (precisionA == TritonGEN::PrecisionType::TF32)
                         ? cast<Type>(fp32Ty)
                         : cast<Type>(int32Ty);

  Value a = op.getA();
  VectorType aOrigTy = cast<VectorType>(a.getType());
  unsigned bitWidth = aOrigTy.getNumElements() *
                      aOrigTy.getElementType().getIntOrFloatBitWidth();
  VectorType aTy = VectorType::get(
      bitWidth / packedAType.getIntOrFloatBitWidth(), packedAType);
  if (aOrigTy != aTy)
    a = LLVM::BitcastOp::create(rewriter, loc, aTy, a);

  Value bVal = op.getB();
  VectorType bOrigTy = cast<VectorType>(bVal.getType());
  bitWidth = bOrigTy.getNumElements() *
             bOrigTy.getElementType().getIntOrFloatBitWidth();
  VectorType bTy = VectorType::get(
      bitWidth / packedBType.getIntOrFloatBitWidth(), packedBType);
  if (bOrigTy != bTy)
    bVal = LLVM::BitcastOp::create(rewriter, loc, bTy, bVal);

  Value c = op.getC();
  VectorType cOrigTy = cast<VectorType>(c.getType());
  VectorType cTy = cOrigTy.getElementType().isBF16()
                       ? VectorType::get(cOrigTy.getShape(), int16Ty)
                       : cOrigTy;
  if (cOrigTy != cTy)
    c = LLVM::BitcastOp::create(rewriter, loc, cTy, c);

  SmallVector<Type> funcTypes{cTy, cTy, aTy, bTy};
  std::string funcName =
      "llvm.genx.GenISA.sub.group.dpas." + getGenISATypeMangling(funcTypes);

  SmallVector<Type> argTypes{cTy,     aTy,     bTy,     int32Ty,
                             int32Ty, int32Ty, int32Ty, int1Ty};

  SmallVector<Value> args{c,
                          a,
                          bVal,
                          b.i32_val(static_cast<unsigned>(op.getPa())),
                          b.i32_val(static_cast<unsigned>(op.getPb())),
                          b.i32_val(sysDepth),
                          b.i32_val(op.getRc()),
                          b.i1_val(false)};

  LLVM::CallOp call = intel::createDeviceFunctionCall(
      rewriter, funcName, cTy, argTypes, args, {},
      intel::convergentNoUnwindWillReturnAttrs);

  Value result = call.getResult();
  if (cOrigTy != cTy)
    result = LLVM::BitcastOp::create(rewriter, loc, cOrigTy, result);
  return result;
}

static void
createAssertNot(ConversionPatternRewriter &rewriter,
                const mlir::triton::gpu::intel::LibCallEmitter &emitter,
                Value condition, StringRef message) {

  auto *ctx = rewriter.getContext();
  auto loc = rewriter.getInsertionPoint() != rewriter.getBlock()->end()
                 ? rewriter.getInsertionPoint()->getLoc()
                 : UnknownLoc::get(ctx);

  StringRef file = "unknown";
  StringRef func = "unknown";
  int line = 0;

  while (auto callLoc = dyn_cast<CallSiteLoc>(loc))
    loc = callLoc.getCallee();

  while (auto nameLoc = dyn_cast<NameLoc>(loc))
    loc = nameLoc.getChildLoc();

  if (auto fileLineColLoc = dyn_cast<FileLineColLoc>(loc)) {
    file = fileLineColLoc.getFilename();
    line = fileLineColLoc.getLine();
  }

  Block *prevBlock = rewriter.getBlock();
  auto insertPt = rewriter.getInsertionPoint();

  Block *thenBlock = rewriter.splitBlock(prevBlock, insertPt);

  Block *ifBlock = rewriter.createBlock(prevBlock->getParent());
  rewriter.setInsertionPointToStart(ifBlock);
  emitter.assertFail(rewriter, loc, message, file, func, line);
  LLVM::BrOp::create(rewriter, loc, thenBlock);

  rewriter.setInsertionPointToEnd(prevBlock);
  LLVM::CondBrOp::create(rewriter, loc, condition, ifBlock, thenBlock);

  rewriter.setInsertionPointToStart(thenBlock);
}

static void create2DBlockAssertsImpl(
    const mlir::Value &baseWidth, const mlir::Value &baseHeight,
    const mlir::Value &basePitch, const mlir::Value &x, unsigned int elemSize,
    const mlir::Location &loc, mlir::ConversionPatternRewriter &rewriter,
    const mlir::triton::gpu::intel::LibCallEmitter &emitter) {
  using namespace mlir;
  using namespace mlir::LLVM;

  auto b = TritonLLVMOpBuilder(loc, rewriter);

  Value c0 = b.i32_val(0);
  Value c4 = b.i32_val(4);
  Value c64 = b.i32_val(64);
  Value c16 = b.i32_val(16);
  Value c24m1 = b.i32_val((1u << 24) - 1);
  Value cElemSize = b.i32_val(elemSize);
  Value cMaxAlign = b.i32_val(std::max(4u, elemSize));

  Value wTooLarge =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ugt, baseWidth, c24m1);
  createAssertNot(rewriter, emitter, wTooLarge,
                  "2nd operand (base width) should be <= 24 bits");

  Value wTooSmall =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ult, baseWidth, c64);
  createAssertNot(rewriter, emitter, wTooSmall,
                  "2nd operand (base width) should be >= 64");

  Value wRem = URemOp::create(rewriter, loc, baseWidth, cMaxAlign);
  Value wNotAligned =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ne, wRem, c0);
  createAssertNot(
      rewriter, emitter, wNotAligned,
      "2nd operand (base width) should be aligned to MAX(4, element_size)");

  Value hTooLarge =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ugt, baseHeight, c24m1);
  createAssertNot(rewriter, emitter, hTooLarge,
                  "3rd operand (base height) should be <= 24 bits");

  Value pTooLarge =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ugt, basePitch, c24m1);
  createAssertNot(rewriter, emitter, pTooLarge,
                  "4th operand (base pitch) should be <= 24 bits");

  Value pTooSmall =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ult, basePitch, c64);
  createAssertNot(rewriter, emitter, pTooSmall,
                  "4th operand (base pitch) should be >= 64");

  Value pRem = URemOp::create(rewriter, loc, basePitch, c16);
  Value pNotAligned =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ne, pRem, c0);
  createAssertNot(rewriter, emitter, pNotAligned,
                  "4th operand (base pitch) should be a multiple of 16 bytes");

  Value pLessThanWidth =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ult, basePitch, baseWidth);
  createAssertNot(
      rewriter, emitter, pLessThanWidth,
      "4th operand (base pitch) should be >= 2nd operand (base width)");

  Value offsetBytes = MulOp::create(rewriter, loc, x, cElemSize);
  Value offsetRem = URemOp::create(rewriter, loc, offsetBytes, c4);
  Value badOffset =
      ICmpOp::create(rewriter, loc, ICmpPredicate::ne, offsetRem, c0);
  createAssertNot(
      rewriter, emitter, badOffset,
      "5th operand (x) should be properly aligned for the element size");
}

template <typename OpTy>
static void
create2DBlockAsserts(OpTy op, mlir::ConversionPatternRewriter &rewriter,
                     const mlir::triton::gpu::intel::LibCallEmitter &emitter) {

  if (!mlir::triton::intel_env::getBoolEnv("TRITON_INTEL_2DBLOCK_ASSERT")) {
    return;
  }

  // put implementation in a separate function to avoid template bloat
  create2DBlockAssertsImpl(
      op.getBaseWidth(), op.getBaseHeight(), op.getBasePitch(), op.getX(),
      op.getElemSizeInBits() / 8, op->getLoc(), rewriter, emitter);
}

namespace {

//===----------------------------------------------------------------------===//
// Synchronization
//===----------------------------------------------------------------------===//

struct TritonSplitBarrierArriveLowering
    : public ConvertOpToLLVMPattern<TritonGEN::SplitBarrierArriveOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::SplitBarrierArriveOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::SplitBarrierArriveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    Type smemPtrTy = ptr_ty(ctx, 3);
    std::string fnName = "intel_manageable_barrier_init";
    SmallVector<Type> initArgTypes{i32_ty, i32_ty};
    Value count = b.i32_val(lookupNumWarps(op));
    LLVM::CallOp initOp =
        createDeviceFunctionCall(rewriter, fnName, smemPtrTy, initArgTypes,
                                 {count, count}, {}, intel::noUnwindAttrs);

    fnName = "intel_manageable_barrier_arrive";
    SmallVector<Type> argTypes{smemPtrTy};
    LLVM::CallOp arriveOp = createDeviceFunctionCall(
        rewriter, fnName, void_ty(ctx), argTypes, {initOp.getResult()}, {},
        intel::noUnwindAttrs);
    rewriter.replaceOp(op, initOp);
    return success();
  }
};

struct TritonSplitBarrierWaitLowering
    : public ConvertOpToLLVMPattern<TritonGEN::SplitBarrierWaitOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::SplitBarrierWaitOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::SplitBarrierWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    Type smemPtrTy = ptr_ty(ctx, 3);
    std::string fnName = "intel_manageable_barrier_wait";
    SmallVector<Type> argTypes{smemPtrTy};
    LLVM::CallOp waitOp =
        createDeviceFunctionCall(rewriter, fnName, void_ty(ctx), argTypes,
                                 {op.getBData()}, {}, intel::noUnwindAttrs);

    fnName = "intel_manageable_barrier_release";
    LLVM::CallOp releaseOp =
        createDeviceFunctionCall(rewriter, fnName, void_ty(ctx), argTypes,
                                 {op.getBData()}, {}, intel::noUnwindAttrs);
    rewriter.replaceOp(op, releaseOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Matrix operations
//===----------------------------------------------------------------------===//

static unsigned getNumOperandsPerDword(TritonGEN::PrecisionType pTy) {
  switch (pTy) {
  case TritonGEN::PrecisionType::TF32:
    return 1;
  case TritonGEN::PrecisionType::BF16:
  case TritonGEN::PrecisionType::FP16:
    return 2;
  case TritonGEN::PrecisionType::U8:
  case TritonGEN::PrecisionType::S8:
  case TritonGEN::PrecisionType::F8E5M2:
  case TritonGEN::PrecisionType::F8E4M3FN:
    return 4;
  case TritonGEN::PrecisionType::F4E2M1:
    return 8;
  default:
    llvm_unreachable("unsupported TritonGEN::PrecisionType");
  }
}

// Values are defined in
// https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_matrix_multiply_accumulate.html.
// Only the matrix A bits are listed, the bit for matrix B is always the
// corresponding matrix A bit shifted left by one.
static unsigned getMatrixAOperandsVal(TritonGEN::PrecisionType pTy) {
  switch (pTy) {
  case TritonGEN::PrecisionType::TF32:
    return 0x100;
  case TritonGEN::PrecisionType::BF16:
    return 0x1000;
  case TritonGEN::PrecisionType::FP16:
    return 0x400;
  case TritonGEN::PrecisionType::U8:
    return 0x10;
  case TritonGEN::PrecisionType::S8:
    return 0x1 | 0x10;
  case TritonGEN::PrecisionType::F8E5M2:
    return 0x10000;
  case TritonGEN::PrecisionType::F8E4M3FN:
    return 0x4000;
  case TritonGEN::PrecisionType::F4E2M1:
    return 0x40000;
  default:
    llvm_unreachable("unsupported TritonGEN::PrecisionType");
  }
}

static unsigned
getMatrixMultiplyAccumulateOperandsVal(Type cTy, TritonGEN::PrecisionType pA,
                                       TritonGEN::PrecisionType pB) {
  unsigned res = 0;
  if (cTy.isBF16())
    res |= 0x4 | 0x8;
  return res | getMatrixAOperandsVal(pA) | (getMatrixAOperandsVal(pB) << 1);
}

// Values are defined in
// https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_scaled_matrix_multiply_accumulate.html.
// The scale factors are always in the E8M0 format and both of them must be
// described, even when the corresponding scale operand is defaulted.
static unsigned getScaledMatrixMultiplyAccumulateOperandsVal(
    Type cTy, TritonGEN::PrecisionType pA, TritonGEN::PrecisionType pB) {
  constexpr unsigned ScaleAFloat8E8M0 = 0x100000;
  constexpr unsigned ScaleBFloat8E8M0 = 0x200000;
  return getMatrixMultiplyAccumulateOperandsVal(cTy, pA, pB) |
         ScaleAFloat8E8M0 | ScaleBFloat8E8M0;
}

struct TritonMatrixDPASLowering
    : public ConvertOpToLLVMPattern<TritonGEN::MatrixDPASOp> {
  using ConvertOpToLLVMPattern<TritonGEN::MatrixDPASOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::MatrixDPASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Use GenISA for LTS driver.
    auto mod = op->getParentOfType<mlir::ModuleOp>();
    if (mod->hasAttr(intel::TritonIntelGPUDialect::getIsLTSAttrName())) {
      rewriter.replaceOp(op, createGenISADPAS(op, rewriter));
      return success();
    }

    Location loc = op->getLoc();

    FloatType fp32Ty = f32_ty;
    IntegerType int16Ty = int_ty(16);
    IntegerType int32Ty = int_ty(32);

    TritonGEN::PrecisionType precisionA = op.getPa();
    Type packedAType = (precisionA == TritonGEN::PrecisionType::TF32)
                           ? cast<Type>(fp32Ty)
                           : int16Ty;
    Type packedBType = (precisionA == TritonGEN::PrecisionType::TF32)
                           ? cast<Type>(fp32Ty)
                           : int32Ty;

    Value a = op.getA();
    VectorType aOrigTy = cast<VectorType>(a.getType());
    unsigned bitWidth = aOrigTy.getNumElements() *
                        aOrigTy.getElementType().getIntOrFloatBitWidth();
    VectorType aTy = VectorType::get(
        bitWidth / packedAType.getIntOrFloatBitWidth(), packedAType);
    if (aOrigTy != aTy)
      a = LLVM::BitcastOp::create(rewriter, loc, aTy, a);

    Value b = op.getB();
    VectorType bOrigTy = cast<VectorType>(b.getType());
    bitWidth = bOrigTy.getNumElements() *
               bOrigTy.getElementType().getIntOrFloatBitWidth();
    VectorType bTy = VectorType::get(
        bitWidth / packedBType.getIntOrFloatBitWidth(), packedBType);
    if (bOrigTy != bTy)
      b = LLVM::BitcastOp::create(rewriter, loc, bTy, b);

    Value c = op.getC();
    VectorType cOrigTy = cast<VectorType>(c.getType());
    assert(cOrigTy == op->getResultTypes()[0] &&
           "Accumulator and result type mismatch");
    // OCL builtins encode bfloat16 as int16
    VectorType cTy = cOrigTy.getElementType().isBF16()
                         ? VectorType::get(cOrigTy.getShape(), int16Ty)
                         : cOrigTy;
    if (cOrigTy != cTy)
      c = LLVM::BitcastOp::create(rewriter, loc, cTy, c);

    Value result;
    if (tools::getBoolEnv("TRITONGEN_FORCE_GENISA")) {
      constexpr int execSize = 16;
      constexpr int sysDepth = 8;
      MLIRContext *ctx = rewriter.getContext();
      auto builder = TritonLLVMOpBuilder(loc, rewriter);
      mlir::triton::gpu::intel::GenISA_Dpas dpasOp(rewriter, cTy, cTy, aTy,
                                                   bTy);
      int subGroupSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
          op->getParentOfType<mlir::ModuleOp>());
      int numElems = cOrigTy.getNumElements();
      int rc = numElems * subGroupSize / execSize;

      // refer the call signature in GenISA
      result =
          dpasOp(rewriter, loc, c, a, b,
                 builder.i32_val(
                     static_cast<unsigned>(precisionA)), /*src0's precision*/
                 builder.i32_val(
                     static_cast<unsigned>(op.getPb())), /*src1's precision*/
                 builder.i32_val(sysDepth),              /*systolic depth*/
                 builder.i32_val(rc),                    /*repeate count*/
                 builder.int_val(1, 0) /*is double = false*/)
              ->getResult(0);
    } else {
      std::string fnName = "__spirv_SubgroupMatrixMultiplyAccumulateINTEL";
      SmallVector<Type> argTypes{int32Ty, aTy, bTy, cTy, int32Ty};
      fnName = intel::mangle(fnName, argTypes);

    TritonLLVMOpBuilder builder(loc, rewriter);
    Value kDim = builder.i32_val(8 /*systolic depth*/ *
                                 getNumOperandsPerDword(precisionA));
    SmallVector<Value> args{
        kDim, a, b, c,
        builder.i32_val(getMatrixMultiplyAccumulateOperandsVal(
            cOrigTy.getElementType(), precisionA, op.getPb()))};
    auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
        /*other=*/LLVM::ModRefInfo::NoModRef,
        /*argMem=*/LLVM::ModRefInfo::NoModRef,
        /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
        /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
    auto funcAttrs = intel::convergentNoUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = memAttr;

      result = intel::createDeviceFunctionCall(rewriter, fnName, cTy, argTypes,
                                               args, {}, funcAttrs)
                   ->getResult(0);
    }

    if (cOrigTy != cTy)
      result = LLVM::BitcastOp::create(rewriter, loc, cOrigTy, result);

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct TritonMatrixBlockScaleDPASLowering
    : public ConvertOpToLLVMPattern<TritonGEN::MatrixBlockScaleDPASOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::MatrixBlockScaleDPASOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::MatrixBlockScaleDPASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();

    IntegerType int16Ty = int_ty(16);
    IntegerType int32Ty = int_ty(32);

    Type packedAType = int16Ty;
    Type packedBType = int32Ty;

    Value a = op.getA();
    VectorType aOrigTy = cast<VectorType>(a.getType());
    unsigned bitWidth = aOrigTy.getNumElements() *
                        aOrigTy.getElementType().getIntOrFloatBitWidth();
    VectorType aTy = VectorType::get(
        bitWidth / packedAType.getIntOrFloatBitWidth(), packedAType);
    if (aOrigTy != aTy)
      a = LLVM::BitcastOp::create(rewriter, loc, aTy, a);

    Value b = op.getB();
    VectorType bOrigTy = cast<VectorType>(b.getType());
    bitWidth = bOrigTy.getNumElements() *
               bOrigTy.getElementType().getIntOrFloatBitWidth();
    VectorType bTy = VectorType::get(
        bitWidth / packedBType.getIntOrFloatBitWidth(), packedBType);
    if (bOrigTy != bTy)
      b = LLVM::BitcastOp::create(rewriter, loc, bTy, b);

    Value c = op.getC();
    VectorType cOrigTy = cast<VectorType>(c.getType());
    assert(cOrigTy == op->getResultTypes()[0] &&
           "Accumulator and result type mismatch");
    VectorType cTy = cOrigTy;

    TritonGEN::PrecisionType precisionA = op.getPa();
    TritonGEN::PrecisionType precisionB = op.getPb();
    Type scaleTy = getScaleType(rewriter, precisionA);

    Value scaleA = op.getScaleA();
    Value scaleB = op.getScaleB();

    // When either scale operand is missing, set it to the value 1.0 in E8M0
    // format (encoded as 0x7f).
    if (!scaleA)
      scaleA = defineScale(rewriter, loc, 0x7f, scaleTy);
    if (!scaleB)
      scaleB = defineScale(rewriter, loc, 0x7f, scaleTy);

    std::string fnName = "__spirv_SubgroupScaledMatrixMultiplyAccumulateINTEL";
    SmallVector<Type> argTypes{int32Ty, aTy,     bTy,    cTy,
                               scaleTy, scaleTy, int32Ty};
    fnName = intel::mangle(fnName, argTypes);

    TritonLLVMOpBuilder builder(loc, rewriter);
    Value kDim = builder.i32_val(8 /*systolic depth*/ *
                                 getNumOperandsPerDword(precisionA));
    SmallVector<Value> args{
        kDim,
        a,
        b,
        c,
        scaleA,
        scaleB,
        builder.i32_val(getScaledMatrixMultiplyAccumulateOperandsVal(
            cOrigTy.getElementType(), precisionA, precisionB))};
    auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
        /*other=*/LLVM::ModRefInfo::NoModRef,
        /*argMem=*/LLVM::ModRefInfo::NoModRef,
        /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
        /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
    auto funcAttrs = intel::convergentNoUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = memAttr;

    Value result = intel::createDeviceFunctionCall(
                       rewriter, fnName, cTy, argTypes, args, {}, funcAttrs)
                       ->getResult(0);

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  Value defineScale(ConversionPatternRewriter &rewriter, Location loc,
                    unsigned val, Type scaleTy) const {
    Value scale;
    if (auto vecTy = dyn_cast<VectorType>(scaleTy)) {
      scale = LLVM::ConstantOp::create(
          rewriter, loc, vecTy,
          DenseElementsAttr::get(vecTy, rewriter.getI8IntegerAttr(val)));
    } else {
      assert(isa<IntegerType>(scaleTy) &&
             (scaleTy.getIntOrFloatBitWidth() == 8) && "unexpected scaleTy");
      scale = LLVM::ConstantOp::create(rewriter, loc, scaleTy,
                                       rewriter.getI8IntegerAttr(val));
    }
    return scale;
  }

  Type getScaleType(ConversionPatternRewriter &rewriter,
                    TritonGEN::PrecisionType precision) const {
    Type scaleTy;

    switch (precision) {
    case TritonGEN::PrecisionType::BF16:
    case TritonGEN::PrecisionType::FP16:
    case TritonGEN::PrecisionType::F8E5M2:
    case TritonGEN::PrecisionType::F8E4M3FN:
      scaleTy = int_ty(8);
      break;
    case TritonGEN::PrecisionType::F4E2M1:
      scaleTy = vec_ty(int_ty(8), 2);
      break;
    default:
      assert(false && "unsupported precision type");
    }
    return scaleTy;
  }
};

struct TritonMatrix2DBlockLoadLowering
    : public ConvertOpToLLVMPattern<TritonGEN::Matrix2DBlockLoadOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::Matrix2DBlockLoadOp>::ConvertOpToLLVMPattern;

  explicit TritonMatrix2DBlockLoadLowering(
      LLVMTypeConverter &typeConverter,
      const mlir::triton::gpu::intel::LibCallEmitter &emitter)
      : ConvertOpToLLVMPattern<TritonGEN::Matrix2DBlockLoadOp>(typeConverter),
        emitter(emitter) {}

  LogicalResult
  matchAndRewrite(TritonGEN::Matrix2DBlockLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    create2DBlockAsserts(op, rewriter, emitter);

    if (tools::getBoolEnv("TRITONGEN_FORCE_GENISA") ||
        !isSPVBuiltinAvailable(op)) {
      // Fallback to GenISA interface.
      rewriter.replaceOp(op, createGenISA2DBlockRead(op, rewriter));
      return success();
    }

    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    VectorType resType = op.getRes().getType();

    auto dest = LLVM::AllocaOp::create(rewriter, loc, ptr_ty(ctx),
                                       resType.getElementType(),
                                       b.i32_val(resType.getNumElements()));
    std::string fnName = "__spirv_Subgroup2DBlockLoad";
    if (op.getVnniTransform())
      fnName += "Transform";
    else if (op.getTranspose())
      fnName += "Transpose";
    fnName += "INTEL";
    VectorType vecType = vec_ty(i32_ty, 2);
    SmallVector<Type> argTypes{i32_ty, i32_ty, i32_ty, i32_ty,  ptr_ty(ctx, 1),
                               i32_ty, i32_ty, i32_ty, vecType, ptr_ty(ctx)};
    fnName = intel::mangle(fnName, argTypes);

    auto [ptr, baseWidth, offsetX] =
        computeAlignedBasePtrWidthAndOffset(op, rewriter);

    Value byteCoord = createByteCoord(b, vecType, offsetX, op.getY());

    SmallVector<Value> args{b.i32_val(op.getElemSizeInBits() / 8),
                            b.i32_val(op.getTileWidth()),
                            b.i32_val(op.getTileHeight()),
                            b.i32_val(op.getVBlocks()),
                            ptr,
                            baseWidth,
                            op.getBaseHeight(),
                            op.getBasePitch(),
                            byteCoord,
                            dest};

    std::array<std::pair<unsigned, mlir::StringRef>, 4> paramAttrs{
        std::make_pair(4, LLVM::LLVMDialect::getNonNullAttrName()),
        std::make_pair(4, LLVM::LLVMDialect::getReadonlyAttrName()),
        std::make_pair(9, LLVM::LLVMDialect::getNonNullAttrName()),
        std::make_pair(9, LLVM::LLVMDialect::getWriteOnlyAttrName()),
    };

    LLVM::CallOp call = intel::createDeviceFunctionCall(
        rewriter, fnName, void_ty(ctx), argTypes, args, paramAttrs,
        intel::noUnwindWillReturnAttrs);
    constexpr uint32_t ptrOperandIndex = 4;
    if (std::optional<TritonGEN::DecorationCacheControlAttr> optCacheControls =
            loadCacheControlToCacheControls(rewriter, op.getCacheControl(),
                                            ptrOperandIndex)) {
      call->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                    *optCacheControls);
    }

    rewriter.replaceOp(op, LLVM::LoadOp::create(rewriter, loc, resType, dest));
    return success();
  }

private:
  const mlir::triton::gpu::intel::LibCallEmitter &emitter;
};

struct TritonMatrix2DBlockStoreLowering
    : public ConvertOpToLLVMPattern<TritonGEN::Matrix2DBlockStoreOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::Matrix2DBlockStoreOp>::ConvertOpToLLVMPattern;

  explicit TritonMatrix2DBlockStoreLowering(
      LLVMTypeConverter &typeConverter,
      const mlir::triton::gpu::intel::LibCallEmitter &emitter)
      : ConvertOpToLLVMPattern<TritonGEN::Matrix2DBlockStoreOp>(typeConverter),
        emitter(emitter) {}

  LogicalResult
  matchAndRewrite(TritonGEN::Matrix2DBlockStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    create2DBlockAsserts(op, rewriter, emitter);

    bool useGenISA = tools::getBoolEnv("TRITONGEN_FORCE_GENISA");
    if (useGenISA || op->hasAttr("triton_gen.genisa_row_layout") ||
        !isSPVBuiltinAvailable(op)) {
      // Row-oriented payloads and LTS use the GenISA interface.
      rewriter.replaceOp(op, createGenISA2DBlockWrite(op, rewriter));
      return success();
    }

    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    VectorType storeValType = op.getStoredVal().getType();
    auto storeValPtr = LLVM::AllocaOp::create(
        rewriter, loc, ptr_ty(ctx), storeValType.getElementType(),
        b.i32_val(storeValType.getNumElements()));
    LLVM::StoreOp::create(rewriter, loc, op.getStoredVal(), storeValPtr);

    std::string fnName = "__spirv_Subgroup2DBlockStoreINTEL";

    auto [ptr, baseWidth, offsetX] =
        computeAlignedBasePtrWidthAndOffset(op, rewriter);

    VectorType vecType = vec_ty(i32_ty, 2);
    SmallVector<Type> argTypes{i32_ty,      i32_ty,         i32_ty, i32_ty,
                               ptr_ty(ctx), ptr_ty(ctx, 1), i32_ty, i32_ty,
                               i32_ty,      vecType};
    fnName = intel::mangle(fnName, argTypes);

    Value byteCoord = createByteCoord(b, vecType, offsetX, op.getY());

    SmallVector<Value> args{b.i32_val(op.getElemSizeInBits() / 8),
                            b.i32_val(op.getTileWidth()),
                            b.i32_val(op.getTileHeight()),
                            b.i32_val(op.getVBlocks()),
                            storeValPtr,
                            ptr,
                            baseWidth,
                            op.getBaseHeight(),
                            op.getBasePitch(),
                            byteCoord};

    std::array<std::pair<unsigned, mlir::StringRef>, 4> paramAttrs{
        std::make_pair(5, LLVM::LLVMDialect::getNonNullAttrName()),
        std::make_pair(5, LLVM::LLVMDialect::getWriteOnlyAttrName()),
        std::make_pair(4, LLVM::LLVMDialect::getNonNullAttrName()),
        std::make_pair(4, LLVM::LLVMDialect::getReadonlyAttrName()),
    };

    LLVM::CallOp call = intel::createDeviceFunctionCall(
        rewriter, fnName, void_ty(ctx), argTypes, args, paramAttrs,
        intel::noUnwindWillReturnAttrs);
    constexpr uint32_t ptrOperandIndex = 5;
    if (std::optional<TritonGEN::DecorationCacheControlAttr> optCacheControls =
            storeCacheControlToCacheControls(rewriter, op.getCacheControl(),
                                             ptrOperandIndex)) {
      call->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                    *optCacheControls);
    }

    rewriter.replaceOp(op, call);
    return success();
  }

protected:
  const mlir::triton::gpu::intel::LibCallEmitter &emitter;
};

struct TritonMatrix2DBlockPrefetchLowering
    : public ConvertOpToLLVMPattern<TritonGEN::Matrix2DBlockPrefetchOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::Matrix2DBlockPrefetchOp>::ConvertOpToLLVMPattern;

  explicit TritonMatrix2DBlockPrefetchLowering(
      LLVMTypeConverter &typeConverter,
      const mlir::triton::gpu::intel::LibCallEmitter &emitter)
      : ConvertOpToLLVMPattern<TritonGEN::Matrix2DBlockPrefetchOp>(
            typeConverter),
        emitter(emitter) {}

  LogicalResult
  matchAndRewrite(TritonGEN::Matrix2DBlockPrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    create2DBlockAsserts(op, rewriter, emitter);

    bool useGenISA = tools::getBoolEnv("TRITONGEN_FORCE_GENISA");
    if (useGenISA || !isSPVBuiltinAvailable(op)) {
      // Fallback to GenISA interface.
      rewriter.replaceOp(op, createGenISA2DBlockPrefetch(op, rewriter));
      return success();
    }

    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    std::string fnName = "__spirv_Subgroup2DBlockPrefetchINTEL";
    auto [ptr, baseWidth, offsetX] =
        computeAlignedBasePtrWidthAndOffset(op, rewriter);
    VectorType vecType = vec_ty(i32_ty, 2);
    SmallVector<Type> argTypes{i32_ty, i32_ty, i32_ty, i32_ty, ptr_ty(ctx, 1),
                               i32_ty, i32_ty, i32_ty, vecType};
    fnName = intel::mangle(fnName, argTypes);

    Value byteCoord = createByteCoord(b, vecType, offsetX, op.getY());

    SmallVector<Value> args{b.i32_val(op.getElemSizeInBits() / 8),
                            b.i32_val(op.getTileWidth()),
                            b.i32_val(op.getTileHeight()),
                            b.i32_val(op.getVBlocks()),
                            ptr,
                            baseWidth,
                            op.getBaseHeight(),
                            op.getBasePitch(),
                            byteCoord};

    std::array<std::pair<unsigned, mlir::StringRef>, 1> paramAttrs{
        std::make_pair(4, LLVM::LLVMDialect::getNonNullAttrName()),
    };

    auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
        /*other=*/LLVM::ModRefInfo::NoModRef,
        /*argMem=*/LLVM::ModRefInfo::Ref,
        /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
        /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
    auto funcAttrs = intel::noUnwindAttrs;
    funcAttrs.memEffectsAttr = memAttr;

    LLVM::CallOp call = intel::createDeviceFunctionCall(
        rewriter, fnName, void_ty(ctx), argTypes, args, paramAttrs, funcAttrs);
    constexpr uint32_t ptrOperandIndex = 4;
    if (std::optional<TritonGEN::DecorationCacheControlAttr> optCacheControls =
            loadCacheControlToCacheControls(rewriter, op.getCacheControl(),
                                            ptrOperandIndex)) {
      call->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                    *optCacheControls);
    }

    rewriter.replaceOp(op, call);
    return success();
  }

private:
  const mlir::triton::gpu::intel::LibCallEmitter &emitter;
};

template <typename OpType, typename = std::enable_if_t<llvm::is_one_of<
                               OpType, TritonGEN::SubGroupBlockReadOp,
                               TritonGEN::SubGroupBlockWriteOp>::value>>
static std::string getSubGroupBlockManglingName(OpType op, Type type) {
  constexpr bool isWrite =
      std::is_same<OpType, TritonGEN::SubGroupBlockWriteOp>::value;
  const LLVM::LLVMPointerType ptrTy = op.getPtr().getType();
  // Note: OCL builtin name here differs from regular mangling.
  std::string funcName = "intel_sub_group_block_";
  if constexpr (isWrite)
    funcName += "write";
  else
    funcName += "read";
  Type elementType =
      TypeSwitch<Type, Type>(type)
          .Case([](VectorType vecType) { return vecType.getElementType(); })
          // Scalar case
          .Default([](Type t) { return t; });
  const unsigned numElems =
      TypeSwitch<Type, unsigned>(type)
          .Case([](VectorType vecType) { return vecType.getNumElements(); })
          // Scalar case
          .Default(0u);
  funcName += "_u" + intel::getTypeMangling(elementType) +
              (numElems ? std::to_string(numElems) : "");
  funcName = "_Z" + std::to_string(funcName.size()) + funcName + "PU3AS" +
             std::to_string(ptrTy.getAddressSpace()) +
             intel::getTypeMangling(elementType, /*isUnsigned=*/true);
  if constexpr (isWrite)
    funcName += intel::getTypeMangling(type, /*isUnsigned=*/true);
  return funcName;
}

struct TritonSubGroupBlockReadLowering
    : public ConvertOpToLLVMPattern<TritonGEN::SubGroupBlockReadOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::SubGroupBlockReadOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::SubGroupBlockReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LLVM::LLVMPointerType ptrTy = op.getPtr().getType();
    Type type = op.getRes().getType();

    std::string funcName = getSubGroupBlockManglingName(op, type);
    auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
        /*other=*/LLVM::ModRefInfo::NoModRef,
        /*argMem=*/LLVM::ModRefInfo::Ref,
        /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
        /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
    // A sub-group collective: LLVM must not move it into divergent code.
    auto funcAttrs = intel::convergentNoUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = memAttr;
    LLVM::CallOp call = intel::createDeviceFunctionCall(
        rewriter, funcName, type, {ptrTy}, {op.getPtr()}, {}, funcAttrs, {});
    if (std::optional<TritonGEN::DecorationCacheControlAttr> optCacheControls =
            loadCacheControlToCacheControls(rewriter, op.getCacheControl(),
                                            /*ptrOperandIndex=*/0)) {
      call->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                    *optCacheControls);
    }

    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct TritonSubGroupBlockWriteLowering
    : public ConvertOpToLLVMPattern<TritonGEN::SubGroupBlockWriteOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::SubGroupBlockWriteOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::SubGroupBlockWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = rewriter.getContext();
    LLVM::LLVMPointerType ptrTy = op.getPtr().getType();
    Type type = op.getVal().getType();

    std::string funcName = getSubGroupBlockManglingName(op, type);

    auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
        /*other=*/LLVM::ModRefInfo::NoModRef,
        /*argMem=*/LLVM::ModRefInfo::ModRef,
        /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
        /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
    // A sub-group collective: LLVM must not move it into divergent code.
    auto funcAttrs = intel::convergentNoUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = memAttr;
    LLVM::CallOp call = intel::createDeviceFunctionCall(
        rewriter, funcName, void_ty(ctx), {ptrTy, type},
        {op.getPtr(), op.getVal()}, {}, funcAttrs);

    rewriter.replaceOp(op, call);
    return success();
  }
};

struct TritonPredicatedLoadOpLowering
    : public ConvertOpToLLVMPattern<TritonGEN::PredicatedLoadOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::PredicatedLoadOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::PredicatedLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type resType = op.getRes().getType();

    // Create a call to the SPIR-V builtin for predicated load.
    SmallVector<Type> argTypes{ptr_ty(ctx, 1), int_ty(1), resType};
    std::string fnName = "__spirv_PredicatedLoadINTEL";
    fnName = intel::mangle(fnName, argTypes);
    SmallVector<Value> args{op.getPtr(), op.getPredicate(),
                            op.getDefaultValue()};

    // A predicated load only reads memory reachable through its pointer
    // argument. Declare that explicitly: defaulting to `memory(readwrite)`
    // prevents LLVM and IGC from redundancy-eliminating, hoisting and
    // reordering these calls the way they do for plain loads.
    auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
        /*other=*/LLVM::ModRefInfo::NoModRef,
        /*argMem=*/LLVM::ModRefInfo::Ref,
        /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
        /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
        /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
    auto funcAttrs = intel::noUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = memAttr;

    LLVM::CallOp callOp = intel::createDeviceFunctionCall(
        rewriter, fnName, resType, argTypes, args, {}, funcAttrs);

    if (std::optional<TritonGEN::DecorationCacheControlAttr> optCacheControls =
            loadCacheControlToCacheControls(rewriter, op.getCacheControl(),
                                            /*ptrOperandIndex=*/0)) {
      callOp->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                      *optCacheControls);
    }

    rewriter.replaceOp(op, callOp);
    return success();
  }
};

struct TritonSubGroupGatherLoadLowering
    : public ConvertOpToLLVMPattern<TritonGEN::SubGroupGatherLoadOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::SubGroupGatherLoadOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::SubGroupGatherLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();

    auto resultType = dyn_cast<VectorType>(op.getResult().getType());
    assert(resultType && "Unexpected result type");
    auto module = op->getParentOfType<ModuleOp>();
    unsigned subgroupSize =
        triton::gpu::TritonGPUDialect::getThreadsPerWarp(module);
    uint64_t resultBits = static_cast<uint64_t>(resultType.getNumElements()) *
                          resultType.getElementType().getIntOrFloatBitWidth();
    uint64_t totalBits = resultBits * subgroupSize;
    uint64_t loadBits = totalBits / 32;
    Type opaqueResultType = IntegerType::get(ctx, loadBits);
    auto typeSyntax = XeVISAInstr::getTypeName(opaqueResultType);
    if (!typeSyntax)
      llvm_unreachable("Unsupported scalar type");

    // Predicated-off channels are zeroed after the load: `RET` has no
    // early-clobber, so it must not be written before the inputs are read.
    constexpr StringLiteral asmFormat = R"({
  .decl RET v_type=G type={0} num_elts=32 align=wordx32 alias=<$0, 0>
  .decl ADDR v_type=G type=uq num_elts=32 align=wordx32 alias=<$1, 0>
  .decl PRED v_type=P num_elts=32
  .decl NPRED v_type=P num_elts=32
  cmp.eq (M1_NM, 32) PRED 0x1:b $2(0, 0)<1;1,0>
  cmp.ne (M1_NM, 32) NPRED 0x1:b $2(0, 0)<1;1,0>
  (PRED) lsc_load.ugm (M1_NM, 32)  RET:d{1}  flat[ADDR]:a64
  (NPRED) mov (M1_NM, 32) RET(0, 0)<1> 0x0:{0}
})";
    std::string asmText =
        llvm::formatv(asmFormat.data(), *typeSyntax, loadBits).str();

    LLVM::InlineAsmOp inlineAsm = LLVM::InlineAsmOp::create(
        rewriter, loc, op.getRes().getType(),
        ValueRange{adaptor.getAddrs(), adaptor.getPreds()}, asmText,
        "=rw,rw.u,rw.u",
        /*has_side_effects=*/false,
        /*is_align_stack=*/false, LLVM::TailCallKind::None,
        /*convergent=*/false,
        LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
        ArrayAttr::get(ctx, {}));

    rewriter.replaceOp(op, inlineAsm.getRes());
    return success();
  }
};

struct TritonPredicatedStoreOpLowering
    : public ConvertOpToLLVMPattern<TritonGEN::PredicatedStoreOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::PredicatedStoreOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::PredicatedStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type valType = op.getValue().getType();
    // Create a call to the SPIR-V builtin for predicated store.
    SmallVector<Type> argTypes{ptr_ty(ctx, 1), valType, int_ty(1)};
    std::string fnName = "__spirv_PredicatedStoreINTEL";
    fnName = intel::mangle(fnName, argTypes);
    SmallVector<Value> args{op.getPtr(), op.getValue(), op.getPredicate()};

    LLVM::CallOp callOp = intel::createDeviceFunctionCall(
        rewriter, fnName, void_ty(ctx), argTypes, args, {},
        intel::noUnwindWillReturnAttrs);

    if (std::optional<TritonGEN::DecorationCacheControlAttr> optCacheControls =
            storeCacheControlToCacheControls(rewriter, op.getCacheControl(),
                                             /*ptrOperandIndex=*/0)) {
      callOp->setAttr(TritonGEN::TritonGENDialect::getCacheControlsAttrName(),
                      *optCacheControls);
    }

    rewriter.replaceOp(op, callOp);
    return success();
  }
};

struct TritonFToTf32OpLowering
    : public ConvertOpToLLVMPattern<TritonGEN::FToTf32Op> {
  using ConvertOpToLLVMPattern<TritonGEN::FToTf32Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::FToTf32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = rewriter.getContext();
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    Value value = op->getOperand(0);
    Type valueType = value.getType();

    SmallVector<Type> argTypes{valueType};
    SmallVector<Value> args{value};

    std::string fnName = "__spirv_RoundFToTF32INTEL";
    fnName = intel::mangle(fnName, argTypes);
    auto retType = valueType;
    auto callOp = intel::createDeviceFunctionCall(
        rewriter, fnName, retType, {argTypes}, {args}, {},
        intel::noUnwindWillReturnAttrs);
    rewriter.replaceOp(op, callOp);
    return success();
  }
};

struct TritonSubGroupBitcastShuffleLowering
    : public ConvertOpToLLVMPattern<TritonGEN::SubGroupBitcastShuffleOp> {
  using ConvertOpToLLVMPattern<
      TritonGEN::SubGroupBitcastShuffleOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TritonGEN::SubGroupBitcastShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mod = op->getParentOfType<mlir::ModuleOp>();
    if (mod->hasAttr(intel::TritonIntelGPUDialect::
                         getSupportSubgroupBitcastShuffleAttrName())) {
      if (unsigned numChunks = getNumSPIRVChunks(op.getValue().getType(),
                                                 op.getResult().getType())) {
        rewriter.replaceOp(op, createSPIRVBuiltin(op, numChunks, rewriter));
        return success();
      }
    }

    Type inputType = op.getValue().getType();
    Type resultType = op.getResult().getType();

    std::string funcName = "llvm.genx.GenISA.SubgroupBitcastShuffle." +
                           getGenISATypeMangling(resultType) + "." +
                           getGenISATypeMangling(inputType);

    LLVM::CallOp call = intel::createDeviceFunctionCall(
        rewriter, funcName, resultType, {inputType}, {op.getValue()}, {},
        intel::convergentNoUnwindWillReturnAttrs);
    rewriter.replaceOp(op, call.getResult());
    return success();
  }

private:
  // The extension takes integer scalars or vectors of 2, 4, 8 or 16 elements,
  // so a single-element vector is passed as a scalar.
  static Type getSPIRVType(VectorType type) {
    return type.getNumElements() == 1 ? type.getElementType() : Type(type);
  }

  static constexpr unsigned maxSPIRVVectorSize = 16;

  // The op concatenates component k of every lane before component k + 1, so
  // the n-th input chunk holds exactly the bits of the n-th result chunk when
  // the chunks have the same number of bits. Both vectors can therefore be
  // split into equal consecutive chunks. Returns the number of chunks that fit
  // the builtin (a power of two, as packLLVector requires), or
  // 0 if there is none.
  static unsigned getNumSPIRVChunks(VectorType inputType,
                                    VectorType resultType) {
    auto hasSupportedWidth = [](VectorType type) {
      return llvm::is_contained({8u, 16u, 32u, 64u},
                                type.getElementTypeBitWidth());
    };
    if (!hasSupportedWidth(inputType) || !hasSupportedWidth(resultType))
      return 0;
    int64_t numIn = inputType.getNumElements();
    int64_t numRes = resultType.getNumElements();
    int64_t numChunks =
        llvm::divideCeil(std::max(numIn, numRes), maxSPIRVVectorSize);
    if (!llvm::isPowerOf2_64(numChunks) || numIn % numChunks ||
        numRes % numChunks || !llvm::isPowerOf2_64(numIn / numChunks) ||
        !llvm::isPowerOf2_64(numRes / numChunks))
      return 0;
    return numChunks;
  }

  static Value createSPIRVBuiltin(TritonGEN::SubGroupBitcastShuffleOp op,
                                  unsigned numChunks,
                                  ConversionPatternRewriter &rewriter) {
    Location loc = op.getLoc();
    Value input = op.getValue();
    VectorType resultType = op.getResult().getType();
    if (numChunks == 1)
      return createSPIRVCall(loc, input, resultType, rewriter);

    int32_t inChunkSize = op.getValue().getType().getNumElements() / numChunks;
    auto resChunkType = VectorType::get(resultType.getNumElements() / numChunks,
                                        resultType.getElementType());
    SmallVector<Value> resultElems;
    for (unsigned i = 0; i < numChunks; ++i) {
      auto mask = llvm::to_vector(
          llvm::seq<int32_t>(i * inChunkSize, (i + 1) * inChunkSize));
      Value chunk =
          LLVM::ShuffleVectorOp::create(rewriter, loc, input, input, mask);
      llvm::append_range(
          resultElems,
          unpackLLVector(loc,
                         createSPIRVCall(loc, chunk, resChunkType, rewriter),
                         rewriter));
    }
    return packLLVector(loc, resultElems, rewriter);
  }

  static Value createSPIRVCall(Location loc, Value input, VectorType resultType,
                               ConversionPatternRewriter &rewriter) {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type spvInputType = getSPIRVType(cast<VectorType>(input.getType()));
    Type spvResultType = getSPIRVType(resultType);

    if (spvInputType != input.getType())
      input = b.bitcast(input, spvInputType);

    // The mangled name only encodes the input type, so the result type postfix
    // keeps shuffles with the same input type and different result types apart.
    std::string fnName =
        intel::mangle("__spirv_SubgroupBitcastShuffleINTEL" +
                          intel::getResultTypePostfix(spvResultType),
                      {spvInputType});
    Value result = intel::createDeviceFunctionCall(
                       rewriter, fnName, spvResultType, {spvInputType}, {input},
                       {}, intel::convergentNoUnwindWillReturnAttrs)
                       .getResult();
    if (spvResultType != resultType)
      result = b.bitcast(result, resultType);
    return result;
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace {
struct ConvertTritonGENToLLVM
    : public triton::impl::ConvertTritonGENToLLVMBase<ConvertTritonGENToLLVM> {
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    LowerToLLVMOptions options(ctx);
    LLVMTypeConverter typeConverter(ctx, options);
    LLVMConversionTarget target(*ctx);

    mlir::triton::gpu::intel::LibCallEmitter emitter;

    populateTritonGENToLLVMConversionPatterns(typeConverter, patterns, emitter);

    populateTritonGENToSPIRVConversionPatterns(patterns);
    populateSPIRVToLLVMConversionPatterns(typeConverter, patterns,
                                          spirv::ClientAPI::OpenCL);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population and Registration
//===----------------------------------------------------------------------===//

void mlir::triton::populateTritonGENToLLVMConversionPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const mlir::triton::gpu::intel::LibCallEmitter &emitter) {
  patterns
      .add<TritonMatrix2DBlockLoadLowering, TritonMatrix2DBlockStoreLowering,
           TritonMatrix2DBlockPrefetchLowering>(converter, emitter);

  patterns
      .add<TritonSplitBarrierArriveLowering, TritonSplitBarrierWaitLowering,
           TritonMatrixDPASLowering, TritonMatrixBlockScaleDPASLowering,
           TritonSubGroupBlockReadLowering, TritonSubGroupBlockWriteLowering,
           TritonPredicatedLoadOpLowering, TritonPredicatedStoreOpLowering,
           TritonSubGroupGatherLoadLowering, TritonFToTf32OpLowering,
           TritonSubGroupBitcastShuffleLowering>(converter);
}
