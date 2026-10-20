//===- Utility.cpp - Code generation utilities ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Utility.h"
#include "Utils/LLVMIntr.h"
#include "Utils/Mangling.h"

#include "llvm/ADT/TypeSwitch.h"

#include "mlir/Conversion/ArithAttrToLLVM/AttrToLLVMConverter.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"

#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Utils.h"

#include <algorithm>
#include <numeric>

using namespace mlir;
using namespace mlir::triton;

namespace mlir::LLVM::intel {

static Type findShuffleType(RewriterBase &rewriter, Type valType) {
  if (valType.isBF16())
    return rewriter.getI16Type();

  unsigned bitWidth = valType.getIntOrFloatBitWidth();
  if (bitWidth < 8)
    return rewriter.getI8Type();

  assert((valType.isInteger(8) || valType.isInteger(16) ||
          valType.isInteger(32) || valType.isInteger(64) || valType.isF16() ||
          valType.isF32() || valType.isF64()) &&
         "Invalid Shuffle Type");
  return valType;
}

static Value shuffleCommonImpl(Location loc, RewriterBase &rewriter, Value val,
                               Value i, mlir::gpu::ShuffleMode mode) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type valType = val.getType();
  Type shuffleType = findShuffleType(rewriter, valType);

  const unsigned bitWidth = valType.getIntOrFloatBitWidth();
  if (shuffleType != valType) {
    assert(shuffleType.isInteger() &&
           "expected to bitcast to an integer for unsupported shuffles");
    if (!valType.isInteger()) {
      val = b.bitcast(val, int_ty(bitWidth));
    }
    if (bitWidth < shuffleType.getIntOrFloatBitWidth()) {
      val = b.zext(shuffleType, val);
    }
  }

  int width = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
      i.getDefiningOp()->getParentOfType<ModuleOp>());
  Value widthConstant = b.i32_val(width);
  Value result =
      mlir::gpu::ShuffleOp::create(rewriter, loc, val, i, widthConstant, mode)
          .getShuffleResult();

  if (shuffleType != valType) {
    if (bitWidth < shuffleType.getIntOrFloatBitWidth()) {
      result = b.trunc(int_ty(bitWidth), result);
    }
    if (!valType.isInteger()) {
      result = b.bitcast(result, valType);
    }
  }

  return result;
}

static Value shuffleCommon(Location loc, RewriterBase &rewriter, Value val,
                           Value i, mlir::gpu::ShuffleMode mode) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // To shuffle pointers, convert them to i64.
  Type valTy = val.getType();
  if (isa<LLVM::LLVMPointerType>(valTy))
    val = b.ptrtoint(i64_ty, val);
  Value result = shuffleCommonImpl(loc, rewriter, val, i, mode);
  if (isa<LLVM::LLVMPointerType>(valTy))
    result = b.inttoptr(valTy, result);
  return result;
}

Value shuffleXor(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon(loc, rewriter, val, b.i32_val(i),
                       mlir::gpu::ShuffleMode::XOR);
}

Value shuffleUp(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon(loc, rewriter, val, b.i32_val(i),
                       mlir::gpu::ShuffleMode::UP);
}

Value shuffleDown(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon(loc, rewriter, val, b.i32_val(i),
                       mlir::gpu::ShuffleMode::DOWN);
}

SmallVector<Value> getSmemBases(Operation *op, TypeRange elemTypes,
                                unsigned elems,
                                const TypeConverter &typeConverter,
                                RewriterBase &rewriter,
                                const TargetInfoBase &targetInfo) {
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  std::vector<unsigned> indices(elemTypes.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [&](unsigned i, unsigned j) {
    return getIntOrFloatOrPtrBitWidth(elemTypes[i]) >
           getIntOrFloatOrPtrBitWidth(elemTypes[j]);
  });
  SmallVector<Value> smemBases(elemTypes.size());
  Value basePtr = LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op);
  smemBases[indices[0]] = basePtr;
  for (unsigned i = 1; i < elemTypes.size(); ++i)
    smemBases[indices[i]] = b.gep(
        basePtr.getType(), typeConverter.convertType(elemTypes[indices[i - 1]]),
        smemBases[indices[i - 1]], b.i32_val(elems));
  return smemBases;
}

Value shuffleIdx(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleIdx(loc, rewriter, val, b.i32_val(i));
}

Value shuffleIdx(Location loc, RewriterBase &rewriter, Value val, Value i) {
  return shuffleCommon(loc, rewriter, val, i, mlir::gpu::ShuffleMode::IDX);
}

Value permute(Location loc, RewriterBase &rewriter, Value x, Value y,
              Value selector) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  x = b.bitcast(x, int_ty(32));
  y = b.bitcast(y, int_ty(32));
  selector = b.bitcast(selector, int_ty(32));

  Value result = b.i32_val(0);

  for (int i = 0; i < 4; ++i) {
    Value shiftAmount = b.i32_val(4 * i);
    Value nibble = b.and_(b.lshr(selector, shiftAmount), b.i32_val(0xF));

    Value sourceIsY = b.and_(b.lshr(nibble, b.i32_val(2)), b.i32_val(1));
    Value byteIdx = b.and_(nibble, b.i32_val(0x3));
    Value replicate = b.and_(nibble, b.i32_val(0x8));

    Value extractedX = b.i32_val(0);
    Value extractedY = b.i32_val(0);

    for (int j = 0; j < 4; ++j) {
      Value isThisByte = b.icmp_eq(byteIdx, b.i32_val(j));

      Value xByte = b.and_(b.lshr(x, b.i32_val(8 * j)), b.i32_val(0xFF));
      Value yByte = b.and_(b.lshr(y, b.i32_val(8 * j)), b.i32_val(0xFF));

      extractedX = b.select(isThisByte, xByte, extractedX);
      extractedY = b.select(isThisByte, yByte, extractedY);
    }

    Value selectedByte =
        b.select(b.icmp_ne(sourceIsY, b.i32_val(0)), extractedY, extractedX);

    // Handle replication of MSB if bit 3 is set. It is not required
    // by Triton's permute, but other backends do it this way.
    Value msb = b.and_(b.lshr(selectedByte, b.i32_val(7)), b.i32_val(1));
    Value replicated = b.select(b.icmp_ne(msb, b.i32_val(0)), b.i32_val(0xFF),
                                b.i32_val(0x00));

    Value finalByte =
        b.select(b.icmp_ne(replicate, b.i32_val(0)), replicated, selectedByte);

    Value shiftedByte = b.shl(finalByte, b.i32_val(8 * i));
    result = b.or_(result, shiftedByte);
  }

  return result;
}

LLVM::RoundingMode
convertTritonRoundingModeToLLVM(const triton::RoundingMode rounding) {
  LLVM::RoundingMode roundingMode;
  switch (rounding) {
  case triton::RoundingMode::RTNE:
    return LLVM::RoundingMode::NearestTiesToEven;
  case triton::RoundingMode::RTZ:
    return LLVM::RoundingMode::TowardZero;
  default:
    llvm_unreachable(("WARNING: unsupported rounding mode for f32->f16 "
                      "conversion: " +
                      stringifyRoundingMode(rounding))
                         .str()
                         .c_str());
  }
}

Type getTypeWithSameShape(Type type, Type elementType) {
  return TypeSwitch<Type, Type>(type)
      .Case([elementType](VectorType type) {
        return VectorType::get(type.getShape(), elementType,
                               type.getScalableDims());
      })
      .Default(elementType);
}

bool hasModuleAttr(Operation *op, StringRef attrName) {
  auto mod = op->getParentOfType<ModuleOp>();
  return mod && mod->hasAttr(attrName);
}

Value keepFPMath(Value v) {
  Operation *op = v.getDefiningOp();
  op->setAttr(triton::TritonGEN::TritonGENDialect::getKeepFPMathAttrName(),
              UnitAttr::get(op->getContext()));
  return v;
}

SmallVector<Value>
vectorize(std::function<Value(TritonLLVMIRRewriter &, Value)> func,
          Location loc, ConversionPatternRewriter &rewriter,
          const SmallVector<Value> &values, size_t maxVecSize) {
  assert(llvm::isPowerOf2_64(maxVecSize) && "maxVecSize must be power of 2");
  size_t size = values.size();
  TritonLLVMIRRewriter b(loc, rewriter);
  SmallVector<Value> result;
  result.reserve(size);

  for (size_t i = 0; i < size;) {
    size_t vecSize = std::min(maxVecSize, size - i);
    vecSize = (vecSize > 1) ? 1ULL << llvm::Log2_64(vecSize) : 1;
    Value res;

    if (vecSize == 1) {
      res = func(b, values[i]);
    } else {
      auto vecTy = vec_ty(values[i].getType(), vecSize);
      Value vec = b.undef(vecTy);
      for (size_t j = 0; j < vecSize; ++j)
        vec = b.insert_element(vecTy, vec, values[i + j], b.i32_val(j));
      res = func(b, vec);
    }

    if (!res) // Null value returned
      return {};

    if (auto vecTy = dyn_cast<mlir::VectorType>(res.getType())) {
      Type elType = vecTy.getElementType();
      for (size_t j = 0, n = vecTy.getNumElements(); j < n; ++j)
        result.push_back(b.extract_element(elType, res, b.i32_val(j)));
    } else {
      result.push_back(res);
    }

    i += vecSize;
  }

  return result;
}
} // namespace mlir::LLVM::intel

namespace mlir::triton::intel {
Value convertWithFunctionCall(TritonLLVMIRRewriter &rewriter, Value value,
                              StringRef baseName, Type inType, Type outType,
                              StringRef hasAttrName) {
  // `value` may be a block argument, which has no defining op.
  Operation *op = rewriter.getInsertionBlock()->getParentOp();
  if (!gpu::intel::hasSpirvTargetArch(op))
    return {};
  if (!hasAttrName.empty() &&
      !mlir::LLVM::intel::hasModuleAttr(op, hasAttrName))
    return {};

  auto valueType = value.getType();
  Type inTy = mlir::LLVM::intel::getTypeWithSameShape(valueType, inType);
  Type outTy = mlir::LLVM::intel::getTypeWithSameShape(valueType, outType);
  std::string funcName = mlir::triton::gpu::intel::mangle(baseName, inTy);
  auto memAttr = rewriter.getAttr<LLVM::MemoryEffectsAttr>(
      /*other=*/LLVM::ModRefInfo::NoModRef,
      /*argMem=*/LLVM::ModRefInfo::NoModRef,
      /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
      /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
      /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
      /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
  auto funcAttrs = gpu::intel::noUnwindWillReturnAttrs;
  funcAttrs.memEffectsAttr = memAttr;
  return gpu::intel::createDeviceFunctionCall(rewriter, funcName, outTy, {inTy},
                                              {value}, {}, funcAttrs)
      .getResult();
}
} // namespace mlir::triton::intel
