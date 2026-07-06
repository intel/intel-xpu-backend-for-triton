#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"
#include "Utils/LLVMIntr.h"
#include "mlir/Conversion/ArithCommon/AttrToLLVMConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/MLIRContext.h"
#include "third_party/intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "third_party/intel/include/Dialect/TritonIntelGPU/IR/Utils.h"
#include "third_party/intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "third_party/intel/lib/Utils/Mangling.h"
#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "llvm/Support/FormatVariadic.h"
#include <TritonIntelGPUToLLVM/XeAsmFormat.h>
#include <cmath>
#include <numeric>

using mlir::triton::gpu::ElementwiseOpConversionBase;
using mlir::triton::gpu::MultipleOperandsRange;

namespace {

static LLVM::MemoryEffectsAttr
getReadNoneMemoryEffectsAttr(ConversionPatternRewriter &rewriter) {
  return rewriter.getAttr<LLVM::MemoryEffectsAttr>(
      /*other=*/LLVM::ModRefInfo::NoModRef,
      /*argMem=*/LLVM::ModRefInfo::NoModRef,
      /*inaccessibleMem=*/LLVM::ModRefInfo::NoModRef,
      /*errnoMem=*/LLVM::ModRefInfo::NoModRef,
      /*targetMem0=*/LLVM::ModRefInfo::NoModRef,
      /*targetMem1=*/LLVM::ModRefInfo::NoModRef);
}

/* ----- FP8E5M2 ------ */
// This data-type is the standard FP8E5M2 format
static SmallVector<Value>
Fp16_to_Fp8E5M2_RTZ(Location loc, ConversionPatternRewriter &rewriter,
                    const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  Value fp16x2Vec0 = b.undef(fp16x2VecTy);
  Value fp16x2Vec1 = b.undef(fp16x2VecTy);
  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[0], b.i32_val(0));
  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[1], b.i32_val(1));
  fp16x2Vec1 = b.insert_element(fp16x2VecTy, fp16x2Vec1, v[2], b.i32_val(0));
  fp16x2Vec1 = b.insert_element(fp16x2VecTy, fp16x2Vec1, v[3], b.i32_val(1));

  Value a0 = b.bitcast(fp16x2Vec0, i32_ty);
  Value a1 = b.bitcast(fp16x2Vec1, i32_ty);

  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  a0 = b.bitcast(a0, fp8x4VecTy);
  a1 = b.bitcast(a1, fp8x4VecTy);

  return {b.extract_element(i8_ty, a0, b.i32_val(1)),
          b.extract_element(i8_ty, a0, b.i32_val(3)),
          b.extract_element(i8_ty, a1, b.i32_val(1)),
          b.extract_element(i8_ty, a1, b.i32_val(3))};
}

// f8E5M2 → f16 conversion by bit expansion.
// Both formats use a 5-bit exponent, so we just shift left by 8:
// (uint16_t)fp8 << 8 preserves sign and exponent and pads mantissa with zeros.
static SmallVector<Value> Fp8E5M2_to_Fp16(Location loc,
                                          ConversionPatternRewriter &rewriter,
                                          const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value> result;
  result.reserve(v.size());
  for (auto &elem : v) {
    Value ext = b.zext(i16_ty, elem);
    Value shifted = b.shl(i16_ty, ext, b.i16_val(8));
    Value fp16 = b.bitcast(shifted, f16_ty);
    result.push_back(fp16);
  }
  return result;
}

static SmallVector<Value>
Fp8E5M2_to_Bf16Table(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  Value b0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  Value b1 = b.and_(i32_ty, a1, b.i32_val(0x7fff7fff));
  // In i32 original fp8 exponent is b0 >> 26
  // bf16's 5-bit exponent in the top 2 bytes of i32 is at b0 >> 23
  // 2^5-1 << 23 = 0xf800000
  b0 = b.lshr(i32_ty, b0, b.i32_val(3));
  b1 = b.lshr(i32_ty, b1, b.i32_val(3));

  Value c0 = b.and_(i32_ty, b0, b.i32_val(0xffff0000));
  Value c1 = b.shl(i32_ty, b0, b.i32_val(16));
  Value c2 = b.and_(i32_ty, b1, b.i32_val(0xffff0000));
  Value c3 = b.shl(i32_ty, b1, b.i32_val(16));

  auto i32x4VecTy = vec_ty(i32_ty, 4);
  Value predefined = b.undef(i32x4VecTy);
  predefined =
      b.insert_element(i32x4VecTy, predefined, b.i32_val(0x0), b.i32_val(0));
  predefined = b.insert_element(i32x4VecTy, predefined, b.i32_val(0x37800000),
                                b.i32_val(1));
  predefined = b.insert_element(i32x4VecTy, predefined, b.i32_val(0x38000000),
                                b.i32_val(2));
  predefined = b.insert_element(i32x4VecTy, predefined, b.i32_val(0x38400000),
                                b.i32_val(3));
  // Check if the exponent is zero, i.e. subnormal number.
  // depending on the significand value normalization goes like:
  //  [00] -> 0x0
  //  [01] -> exp=127-16, sig=0x0
  //  [10] -> exp=127-15, sig=0x0
  //  [11] -> exp=127-15, sig=b1000...
  Value cmp0 = b.icmp_eq(b.and_(c0, b.i32_val(0xf800000)), b.i32_val(0));
  Value cmp1 = b.icmp_eq(b.and_(c1, b.i32_val(0xf800000)), b.i32_val(0));
  Value cmp2 = b.icmp_eq(b.and_(c2, b.i32_val(0xf800000)), b.i32_val(0));
  Value cmp3 = b.icmp_eq(b.and_(c3, b.i32_val(0xf800000)), b.i32_val(0));

  Value predef_idx0 = b.lshr(b.and_(c0, b.i32_val(3 << 21)), b.i32_val(21));
  Value predef_idx1 = b.lshr(b.and_(c1, b.i32_val(3 << 21)), b.i32_val(21));
  Value predef_idx2 = b.lshr(b.and_(c2, b.i32_val(3 << 21)), b.i32_val(21));
  Value predef_idx3 = b.lshr(b.and_(c3, b.i32_val(3 << 21)), b.i32_val(21));

  Value normalized0 = b.extract_element(i32_ty, predefined, predef_idx0);
  Value normalized1 = b.extract_element(i32_ty, predefined, predef_idx1);
  Value normalized2 = b.extract_element(i32_ty, predefined, predef_idx2);
  Value normalized3 = b.extract_element(i32_ty, predefined, predef_idx3);

  Value d0 = b.add(i32_ty, c0, b.i32_val(0x38000000));
  Value d1 = b.add(i32_ty, c1, b.i32_val(0x38000000));
  Value d2 = b.add(i32_ty, c2, b.i32_val(0x38000000));
  Value d3 = b.add(i32_ty, c3, b.i32_val(0x38000000));

  Value res0 = b.select(cmp0, normalized0, d0);
  Value res1 = b.select(cmp1, normalized1, d1);
  Value res2 = b.select(cmp2, normalized2, d2);
  Value res3 = b.select(cmp3, normalized3, d3);

  // FP8E5M2 reserves exponent all-ones for Inf (mantissa 0) and NaN (mantissa
  // != 0). In each `cN` lane the bf16-shaped value sits in bits [31:16], with
  // the fp8 5-bit exponent at bits [27:23] (mask 0x0F800000, same field the
  // subnormal test above uses) and the 2-bit mantissa at bits [22:21] (mask
  // 0x00600000). The rebias `dN` above would otherwise decode these to finite
  // values, so substitute the IEEE special bf16 patterns (+-Inf 0x7F800000,
  // canonical quiet NaN 0x7FC00000); the sign OR below preserves the sign.
  auto fixupReserved = [&](Value c, Value res) {
    Value isRsvd =
        b.icmp_eq(b.and_(c, b.i32_val(0x0F800000)), b.i32_val(0x0F800000));
    Value isNan = b.icmp_ne(b.and_(c, b.i32_val(0x00600000)), b.i32_val(0));
    Value special =
        b.select(isNan, b.i32_val(0x7FC00000), b.i32_val(0x7F800000));
    return b.select(isRsvd, special, res);
  };
  res0 = fixupReserved(c0, res0);
  res1 = fixupReserved(c1, res1);
  res2 = fixupReserved(c2, res2);
  res3 = fixupReserved(c3, res3);

  Value f0 = b.or_(i32_ty, res0, b.lshr(i32_ty, res1, b.i32_val(16)));
  Value f1 = b.or_(i32_ty, res2, b.lshr(i32_ty, res3, b.i32_val(16)));

  Value sign0 = b.and_(i32_ty, a0, b.i32_val(0x80008000));
  Value sign1 = b.and_(i32_ty, a1, b.i32_val(0x80008000));

  auto bf16x2VecTy = vec_ty(bf16_ty, 2);
  Value bf16x2Vec0 = b.or_(i32_ty, sign0, f0);
  Value bf16x2Vec1 = b.or_(i32_ty, sign1, f1);
  bf16x2Vec0 = b.bitcast(bf16x2Vec0, bf16x2VecTy);
  bf16x2Vec1 = b.bitcast(bf16x2Vec1, bf16x2VecTy);

  return {b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(0)),
          b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(1)),
          b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(0)),
          b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(1))};
}

static SmallVector<Value> Fp8E5M2_to_Bf16(Location loc,
                                          ConversionPatternRewriter &rewriter,
                                          const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  // FP8E5M2 -> BF16 via mask-free i32-domain fmul rebias. This path is
  // selected when native bf16 arithmetic is available (non-LTS drivers);
  // Fp8E5M2_to_Bf16Table provides the LTS fallback using pure-integer logic.
  //
  // Algorithm (per pack `a` holding 2 FP8 bytes in bits [15:8] of each i16
  // half, i.e. byte i sits in the high byte of i32 lane i):
  //   1. Strip the sign bits with `and 0x7fff7fff`.
  //   2. Shift the magnitude right by 3. This relocates the 5-bit fp8
  //      exponent + 2-bit mantissa into the bf16 [exponent | mantissa]
  //      positions, treating the bf16 bit pattern as `magnitude * 2^-112`.
  //   3. OR the original sign bits back in. The resulting i32 holds two
  //      bf16-shaped lanes.
  //   4. Bitcast to <2 x bfloat> and multiply by the bf16x2 splat 2^112
  //      (raw 0x7780). One fmul lifts the magnitude back to bf16 range and
  //      handles fp8 subnormals -> bf16 normals in the same step.
  //
  // The i32-domain shape (no trunc/mask immediately upstream of the bf16
  // multiply) avoids the IGC FTZ bug that motivated the i16-domain shape in
  // the sibling Fp8E4M3Nv_to_Bf16 path. The rebias handles the 248 finite
  // byte values; the 8 reserved Inf/NaN encodings are fixed up after the fmul
  // below.
  auto rescalePack = [&](Value pack) {
    Value nosign = b.and_(i32_ty, pack, b.i32_val(0x7fff7fff));
    Value shifted = b.lshr(i32_ty, nosign, b.i32_val(3));
    Value sign = b.and_(i32_ty, pack, b.i32_val(0x80008000));
    Value withSign = b.or_(i32_ty, shifted, sign);

    auto bf16x2VecTy = vec_ty(bf16_ty, 2);
    Value asBf16x2 = b.bitcast(withSign, bf16x2VecTy);

    Value bf16Mul = b.bf16_val(std::ldexp(1.0f, 112));
    Value mulBf16 = b.undef(bf16x2VecTy);
    mulBf16 = b.insert_element(bf16x2VecTy, mulBf16, bf16Mul, b.i32_val(0));
    mulBf16 = b.insert_element(bf16x2VecTy, mulBf16, bf16Mul, b.i32_val(1));

    return b.fmul(bf16x2VecTy, asBf16x2, mulBf16);
  };

  Value bf16x2Vec0 = rescalePack(a0);
  Value bf16x2Vec1 = rescalePack(a1);

  SmallVector<Value> out = {
      b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(0)),
      b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(1)),
      b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(0)),
      b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(1))};

  // FP8E5M2 reserves exponent all-ones for Inf (mantissa 0) and NaN (mantissa
  // != 0): bytes 0x7C/0xFC decode to +-Inf and 0x7D-0x7F / 0xFD-0xFF to NaN.
  // The rebias fmul above turns these into finite bf16 values, so substitute
  // the IEEE special bf16 patterns (+-Inf 0x7F80, canonical quiet NaN 0x7FC0),
  // sign-preserved. Detection reads the raw fp8 byte and the substitution is
  // applied to the extracted scalar lanes -- strictly downstream of the fmul --
  // so the i32-domain fmul shape that dodges the IGC FTZ bug is untouched.
  Value posInf = b.bitcast(b.i16_val(0x7F80), bf16_ty);
  Value quietNan = LLVM::createNaNConstant(loc, rewriter, bf16_ty); // 0x7FC0
  for (int i = 0; i < 4; ++i) {
    Value byte = v[i];
    Value isRsvd =
        b.icmp_eq(b.and_(i8_ty, byte, b.int_val(8, 0x7C)), b.int_val(8, 0x7C));
    Value isNan =
        b.icmp_ne(b.and_(i8_ty, byte, b.int_val(8, 0x03)), b.int_val(8, 0));
    // Re-attach the fp8 sign bit (bit 7) as the bf16 sign bit (bit 15).
    Value sign16 =
        b.shl(i16_ty, b.zext(i16_ty, b.and_(i8_ty, byte, b.int_val(8, 0x80))),
              b.i16_val(8));
    Value special = b.select(isNan, quietNan, posInf);
    special =
        b.bitcast(b.or_(i16_ty, b.bitcast(special, i16_ty), sign16), bf16_ty);
    out[i] = b.select(isRsvd, special, out[i]);
  }
  return out;
}

static SmallVector<Value> Bf16_to_Fp8E5M2(Location loc,
                                          ConversionPatternRewriter &rewriter,
                                          const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto bf16x2VecTy = vec_ty(bf16_ty, 2);
  Value bf16x2Vec0 = b.undef(bf16x2VecTy);
  Value bf16x2Vec1 = b.undef(bf16x2VecTy);
  bf16x2Vec0 = b.insert_element(bf16x2VecTy, bf16x2Vec0, v[0], b.i32_val(0));
  bf16x2Vec0 = b.insert_element(bf16x2VecTy, bf16x2Vec0, v[1], b.i32_val(1));
  bf16x2Vec1 = b.insert_element(bf16x2VecTy, bf16x2Vec1, v[2], b.i32_val(0));
  bf16x2Vec1 = b.insert_element(bf16x2VecTy, bf16x2Vec1, v[3], b.i32_val(1));
  bf16x2Vec0 = b.bitcast(bf16x2Vec0, i32_ty);
  bf16x2Vec1 = b.bitcast(bf16x2Vec1, i32_ty);

  Value sign0 = b.and_(i32_ty, bf16x2Vec0, b.i32_val(0x80008000));
  Value sign1 = b.and_(i32_ty, bf16x2Vec1, b.i32_val(0x80008000));
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value sign = b.undef(fp8x4VecTy);
  sign0 = b.bitcast(sign0, fp8x4VecTy);
  sign1 = b.bitcast(sign1, fp8x4VecTy);
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign0, b.i32_val(1)),
                          b.i32_val(0));
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign0, b.i32_val(3)),
                          b.i32_val(1));
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign1, b.i32_val(1)),
                          b.i32_val(2));
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign1, b.i32_val(3)),
                          b.i32_val(3));
  sign = b.bitcast(sign, i32_ty);

  Value nosign0 = b.and_(i32_ty, bf16x2Vec0, b.i32_val(0x7fff7fff));
  Value nosign1 = b.and_(i32_ty, bf16x2Vec1, b.i32_val(0x7fff7fff));

  Value nosign_0_0 = b.and_(i32_ty, nosign0, b.i32_val(0xffff0000));
  nosign_0_0 = b.umax(i32_ty, nosign_0_0, b.i32_val(0x38000000));
  nosign_0_0 = b.umin(i32_ty, nosign_0_0, b.i32_val(0x57e00000));
  Value nosign_0_1 = b.and_(i32_ty, nosign0, b.i32_val(0x0000ffff));
  nosign_0_1 = b.umax(i32_ty, nosign_0_1, b.i32_val(0x3800));
  nosign_0_1 = b.umin(i32_ty, nosign_0_1, b.i32_val(0x57e0));
  nosign0 = b.or_(i32_ty, nosign_0_0, nosign_0_1);

  Value nosign_1_0 = b.and_(i32_ty, nosign1, b.i32_val(0xffff0000));
  nosign_1_0 = b.umax(i32_ty, nosign_1_0, b.i32_val(0x38000000));
  nosign_1_0 = b.umin(i32_ty, nosign_1_0, b.i32_val(0x57e00000));
  Value nosign_1_1 = b.and_(i32_ty, nosign1, b.i32_val(0x0000ffff));
  nosign_1_1 = b.umax(i32_ty, nosign_1_1, b.i32_val(0x3800));
  nosign_1_1 = b.umin(i32_ty, nosign_1_1, b.i32_val(0x57e0));
  nosign1 = b.or_(i32_ty, nosign_1_0, nosign_1_1);

  nosign0 = b.add(i32_ty, nosign0, b.i32_val(0x00100010));
  nosign1 = b.add(i32_ty, nosign1, b.i32_val(0x00100010));
  nosign0 = b.sub(i32_ty, nosign0, b.i32_val(0x38003800));
  nosign1 = b.sub(i32_ty, nosign1, b.i32_val(0x38003800));
  nosign0 = b.shl(i32_ty, nosign0, b.i32_val(3));
  nosign1 = b.shl(i32_ty, nosign1, b.i32_val(3));

  nosign0 = b.bitcast(nosign0, fp8x4VecTy);
  nosign1 = b.bitcast(nosign1, fp8x4VecTy);
  Value nosign = b.undef(fp8x4VecTy);
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign0, b.i32_val(1)),
                            b.i32_val(0));
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign0, b.i32_val(3)),
                            b.i32_val(1));
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign1, b.i32_val(1)),
                            b.i32_val(2));
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign1, b.i32_val(3)),
                            b.i32_val(3));
  nosign = b.bitcast(nosign, i32_ty);

  Value fp8x4Vec = b.or_(i32_ty, nosign, sign);
  fp8x4Vec = b.bitcast(fp8x4Vec, fp8x4VecTy);
  return {b.extract_element(i8_ty, fp8x4Vec, b.i32_val(0)),
          b.extract_element(i8_ty, fp8x4Vec, b.i32_val(1)),
          b.extract_element(i8_ty, fp8x4Vec, b.i32_val(2)),
          b.extract_element(i8_ty, fp8x4Vec, b.i32_val(3))};
}

/* ----- FP8E4M3B15 ------ */
// This data-type is a variant of the standard FP8E4M3 format.
// It was designed for fast software conversion to FP16 on GPUs that do not
// support it natively. Specifically, this data-type:
//    - has infinities
//    - has multiple nans (when all exponent bits are 1)
//    - has an exponent bias of 15 (vs. 7 for fp8e4m3)
static SmallVector<Value>
Fp8E4M3B15_to_Fp16(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  Value b0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  Value b1 = b.and_(i32_ty, a1, b.i32_val(0x7fff7fff));

  b0 = b.lshr(i32_ty, b0, b.i32_val(1));
  b1 = b.lshr(i32_ty, b1, b.i32_val(1));

  b0 = b.or_(i32_ty, b0, b.and_(i32_ty, a0, b.i32_val(0x80008000)));
  b1 = b.or_(i32_ty, b1, b.and_(i32_ty, a1, b.i32_val(0x80008000)));

  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  auto fp16x2Vec0 = b.bitcast(b0, fp16x2VecTy);
  auto fp16x2Vec1 = b.bitcast(b1, fp16x2VecTy);

  return {b.extract_element(f16_ty, fp16x2Vec0, b.i32_val(0)),
          b.extract_element(f16_ty, fp16x2Vec0, b.i32_val(1)),
          b.extract_element(f16_ty, fp16x2Vec1, b.i32_val(0)),
          b.extract_element(f16_ty, fp16x2Vec1, b.i32_val(1))};
}

static SmallVector<Value>
Fp16_to_Fp8E4M3B15(Location loc, ConversionPatternRewriter &rewriter,
                   const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  Value fp16x2Vec0 = b.undef(fp16x2VecTy);
  Value fp16x2Vec1 = b.undef(fp16x2VecTy);

  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[0], b.i32_val(0));
  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[1], b.i32_val(1));
  fp16x2Vec1 = b.insert_element(fp16x2VecTy, fp16x2Vec1, v[2], b.i32_val(0));
  fp16x2Vec1 = b.insert_element(fp16x2VecTy, fp16x2Vec1, v[3], b.i32_val(1));

  Value fp16x2VecMin = b.i32_val(0xBF80BF80);
  Value fp16x2VecMax = b.i32_val(0x3F803F80);
  fp16x2VecMin = b.bitcast(fp16x2VecMin, fp16x2VecTy);
  fp16x2VecMax = b.bitcast(fp16x2VecMax, fp16x2VecTy);
  fp16x2Vec0 = b.fmax(fp16x2VecTy, fp16x2Vec0, fp16x2VecMin);
  fp16x2Vec1 = b.fmax(fp16x2VecTy, fp16x2Vec1, fp16x2VecMin);
  fp16x2Vec0 = b.fmin(fp16x2VecTy, fp16x2Vec0, fp16x2VecMax);
  fp16x2Vec1 = b.fmin(fp16x2VecTy, fp16x2Vec1, fp16x2VecMax);

  fp16x2Vec0 = b.bitcast(fp16x2Vec0, i32_ty);
  fp16x2Vec1 = b.bitcast(fp16x2Vec1, i32_ty);

  Value a0 = b.shl(i32_ty, fp16x2Vec0, b.i32_val(1));
  Value a1 = b.shl(i32_ty, fp16x2Vec1, b.i32_val(1));
  a0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  a1 = b.and_(i32_ty, a1, b.i32_val(0x7fff7fff));
  a0 = b.add(i32_ty, a0, b.i32_val(0x00800080));
  a1 = b.add(i32_ty, a1, b.i32_val(0x00800080));
  Value b0 =
      b.or_(i32_ty, b.and_(i32_ty, fp16x2Vec0, b.i32_val(0x80008000)), a0);
  Value b1 =
      b.or_(i32_ty, b.and_(i32_ty, fp16x2Vec1, b.i32_val(0x80008000)), a1);

  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  b0 = b.bitcast(b0, fp8x4VecTy);
  b1 = b.bitcast(b1, fp8x4VecTy);

  return {b.extract_element(i8_ty, b0, b.i32_val(1)),
          b.extract_element(i8_ty, b0, b.i32_val(3)),
          b.extract_element(i8_ty, b1, b.i32_val(1)),
          b.extract_element(i8_ty, b1, b.i32_val(3))};
}

/// True if the fp8 -> fp16 upcast of \p op must keep its rebias multiply apart
/// from the multiplies that use its result. Under TRITON_INTEL_FAST_MATH=1
/// every floating-point instruction gets `fast`, and the multiply by 256.0
/// would then be reassociated with a multiply of the converted value:
/// `x.to(f16) * s` becomes `x * (256 * s)` (the NaN compare and select are
/// dropped under `nnan`), and `256 * s` overflows fp16 for s >= 256, turning
/// every result, zeros included, into inf or NaN. Which upcasts need it is
/// decided before the conversion, by tritonintelgpu-mark-fast-math-reassoc-
/// barriers: those whose result reaches anything other than a DPAS dot.
static bool needsFastMathReassocBarrier(Operation *op) {
  return op->hasAttr(triton::gpu::intel::TritonIntelGPUDialect::
                         getFastMathReassocBarrierAttrName());
}

/* ----- FP8E4M3 ------ */
// Note: when handled by software, this format
// has more than a single NaN values.

// Fp8E4M3 -> Fp16:
//
//   shl(sext i8 -> i16, 7)  reposition exp+mantissa; the sign extension also
//                           places the sign in bit 15, the fp16 sign position
//   and  i16, 0xBFFF        clear bit 14, which the extension duplicated
//   fmul 256.0              rebias: 2^8 = 2^(15 - 7), the fp16 / fp8 exponent
//                           bias difference
//   fcmp ogt |h|, 448.0     reserved bytes only: 480.0 is the one magnitude
//   select NaN              above the largest finite value
//
// The multiply by an exact power of two re-biases the normal and the
// subnormal paths at once and is exact for every input, so, unlike a
// split-multiply rebias, it does not depend on round-to-nearest-even. It maps
// the reserved bytes 0x7F/0xFF, the only encodings that are not finite
// numbers, to +-480.0; one compare of the magnitude (fabs is a source
// modifier) and one select turn them into the quiet NaN 0x7E00, with the sign
// DISCARDED.
//
// The cost of this sequence matters: a dot operand is upcast in its dot
// layout, where every warp upcasts its own copy of the slices it needs (the
// warps along N for A, the warps along M for B), so each lane upcasts several
// times its even share of the tile. fp8 GEMMs that load their operands
// straight into the dot layout with tensor descriptors pay for each op that
// many times; the previous sequence (x 36864.0 overflowing the reserved bytes
// to Inf, x 0.0069427490234375, then `h + h * 0.0` for Inf -> NaN) made them
// much slower than with pointer loads, see
// https://github.com/intel/intel-xpu-backend-for-triton/issues/8311.
//
// Under TRITON_INTEL_FAST_MATH=1 the compare and the select carry fast-math
// flags (including nnan), which license LLVM to drop them or to treat a NaN
// result as poison: what the reserved bytes decode to is then unspecified
// (+-480.0 is one possible outcome). Fast math waives NaN semantics.
//
// This file has a history of IGC flush-to-zero bugs that are sensitive to the
// integer domain (see Fp8E5M2_to_Bf16, which needs i32, and
// Fp8E4M3Nv_to_Bf16, which needs i16). If the <2 x i16> ashr ever trips one,
// the fallback is the i32 domain: `lshr i32, 1` + `and 0x3FFF3FFF` +
// `and 0x80008000` + `or`. That is 8 ops instead of 6 and was verified
// bit-identical on all 256 bytes.
//
// One element at a time: IGC runs each element of a vector op as its own
// instruction anyway, and the <4 x i8> to <2 x i16> bitcast of the pairs costs
// a mov per element.
//
// Not used on LTS drivers, where the previous float sequence triggered an IGC
// compile-time blowup; see Fp8E4M3Nv_to_Fp16Int below and the dispatch in
// getConverter().

// A copy of the bits of `v` (an integer) that neither LLVM nor IGC can look
// through: an inline-asm mov. A floating-point value passed through it cannot
// be reassociated with the operations on either side, whatever is known about
// it (see needsFastMathReassocBarrier); an integer operation that leaves the
// value unchanged would be folded away when LLVM can prove that it does.
//
// FIXME: a workaround for the reassociation of the fp16 rebias multiply under
// fast math, which IGC does from the flags of the outer multiply alone (so
// clearing the flags of the rebias multiply is not enough), and for the lack
// of an arithmetic fence in IGC (it rejects SPV_EXT_arithmetic_fence and
// SPV_INTEL_arithmetic_fence). Drop it, and the mark-fast-math-reassoc-barriers
// pass, once fast math no longer allows this reassociation or an arithmetic
// fence is available.
static Value opaqueCopy(Location loc, ConversionPatternRewriter &rewriter,
                        Value v) {
  auto mod =
      rewriter.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  unsigned simd = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  std::string asmText =
      llvm::formatv("mov (M1, {0}) $0(0,0)<1> $1(0,0)<1;1,0>", simd).str();
  MLIRContext *ctx = rewriter.getContext();
  return LLVM::InlineAsmOp::create(
             rewriter, loc, v.getType(), ValueRange{v}, asmText, "=rw,rw",
             /*has_side_effects=*/false, /*is_align_stack=*/false,
             LLVM::TailCallKind::None, /*convergent=*/false,
             LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
             ArrayAttr::get(ctx, {}))
      .getRes();
}

// With `reassocBarrier` (see needsFastMathReassocBarrier), the product goes
// through opaqueCopy before the reserved bytes are turned into NaN.
static Value rebiasFp8E4M3ToFp16(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 Value aligned, bool reassocBarrier) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value h = b.fmul(b.bitcast(aligned, f16_ty), b.f16_val(256.0f));
  if (reassocBarrier)
    h = b.bitcast(opaqueCopy(loc, rewriter, b.bitcast(h, i16_ty)), f16_ty);
  Value mag = LLVM::FAbsOp::create(rewriter, loc, f16_ty, h);
  Value isReserved = b.fcmp_ogt(mag, b.f16_val(448.0f));
  return b.select(isReserved, b.bitcast(b.i16_val(0x7E00), f16_ty), h);
}

template <bool ReassocBarrier>
static SmallVector<Value> Fp8E4M3Nv_to_Fp16(Location loc,
                                            ConversionPatternRewriter &rewriter,
                                            const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value> ret;
  for (Value fp8 : v) {
    Value shifted = b.shl(i16_ty, b.sext(i16_ty, fp8), b.i16_val(7));
    ret.push_back(rebiasFp8E4M3ToFp16(
        loc, rewriter, b.and_(i16_ty, shifted, b.i16_val(0xBFFF)),
        ReassocBarrier));
  }
  return ret;
}

// Fp8E4M3Nv_to_Fp16 in pairs, for dot operands with K < 64: the packing costs
// movs, but it keeps register pressure down.
template <bool ReassocBarrier>
static SmallVector<Value>
Fp8E4M3Nv_to_Fp16Pairs(Location loc, ConversionPatternRewriter &rewriter,
                       const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  // Pack into byte positions 1 and 3, putting each fp8 byte in the high half
  // of its 16-bit lane. Positions 0 and 2 MUST stay zero: `ashr` moves their
  // bits 1-7 into fp16 mantissa bits 0-6 of the same lane and `and 0xBFFF`
  // does not clear them.
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value pack4 = b.undef(fp8x4VecTy);
  pack4 = b.insert_element(fp8x4VecTy, pack4, b.int_val(8, 0), b.i32_val(0));
  pack4 = b.insert_element(fp8x4VecTy, pack4, v[0], b.i32_val(1));
  pack4 = b.insert_element(fp8x4VecTy, pack4, b.int_val(8, 0), b.i32_val(2));
  pack4 = b.insert_element(fp8x4VecTy, pack4, v[1], b.i32_val(3));

  auto i16x2VecTy = vec_ty(i16_ty, 2);
  auto fp16x2VecTy = vec_ty(f16_ty, 2);

  // undef + 2 inserts is how the sibling converters build vector constants;
  // LLVM folds it to a splat.
  auto splatI16 = [&](int64_t val) {
    Value c = b.i16_val(val);
    Value vec = b.undef(i16x2VecTy);
    vec = b.insert_element(i16x2VecTy, vec, c, b.i32_val(0));
    vec = b.insert_element(i16x2VecTy, vec, c, b.i32_val(1));
    return vec;
  };
  auto splatF16 = [&](float val) {
    Value c = b.f16_val(val);
    Value vec = b.undef(fp16x2VecTy);
    vec = b.insert_element(fp16x2VecTy, vec, c, b.i32_val(0));
    vec = b.insert_element(fp16x2VecTy, vec, c, b.i32_val(1));
    return vec;
  };

  Value lanes = b.bitcast(pack4, i16x2VecTy);
  Value shifted = b.ashr(i16x2VecTy, lanes, splatI16(1));
  Value aligned = b.and_(i16x2VecTy, shifted, splatI16(0xBFFF));

  // NaN: the reserved bytes 0x7F/0xFF are the only ones whose exponent and
  // mantissa bits (13..7 of `aligned`) are all ones, and adding 0x80 carries
  // through them into bit 14. OR-ing that carry into `aligned` makes the
  // exponent all ones with a nonzero mantissa, i.e. a signed quiet NaN before
  // the multiply (the sign and payload of the product are unspecified).
  // Nothing else carries, so every other byte is untouched.
  //
  // This is integer ops rather than the compare and select of
  // rebiasFp8E4M3ToFp16: a dot B operand held by every warp is converted
  // together with a lot of other live values, and with the compare the K loop
  // of the unified attention decode kernels has more than 100 moves of the
  // flag register to GRFs (5 without it) and runs slower; see
  // https://github.com/intel/intel-xpu-backend-for-triton/issues/8478. The
  // one-element-at-a-time path keeps the compare and select, as the GEMMs of
  // #8311 take it.
  Value carry = b.and_(i16x2VecTy, b.add(i16x2VecTy, aligned, splatI16(0x80)),
                       splatI16(0x4000));
  aligned = b.or_(i16x2VecTy, aligned, carry);
  Value h = b.fmul(b.bitcast(aligned, fp16x2VecTy), splatF16(256.0f));
  // See needsFastMathReassocBarrier and opaqueCopy.
  if constexpr (ReassocBarrier)
    h = b.bitcast(opaqueCopy(loc, rewriter, b.bitcast(h, i32_ty)), fp16x2VecTy);

  return {b.extract_element(f16_ty, h, b.i32_val(0)),
          b.extract_element(f16_ty, h, b.i32_val(1))};
}

// Fp8E4M3Nv_to_Fp16 for a single i16 lane that already holds the fp8 byte in
// its high byte: `ashr` by 1 gives what sext and shl by 7 give for the bare
// byte. The low byte may be anything: 0xBF80 also clears the bits `ashr` shifts
// in from it.
static Value Fp8E4M3Nv_to_Fp16FromHighByte(Location loc,
                                           ConversionPatternRewriter &rewriter,
                                           Value lane, bool reassocBarrier) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value shifted = b.ashr(i16_ty, lane, b.i16_val(1));
  return rebiasFp8E4M3ToFp16(loc, rewriter,
                             b.and_(i16_ty, shifted, b.i16_val(0xBF80)),
                             reassocBarrier);
}

// Fp8E4M3 -> Fp16 (packed), integer domain. Used only on LTS drivers.
//
// Slower at runtime than Fp8E4M3Nv_to_Fp16 above, but it is what LTS can
// compile in reasonable time.
// The LTS IGC (2.11) runs a LoopSink pass whose cost model treated the
// previous float sequence -- short, straight-line, unpredicated float
// arithmetic -- as free to rematerialize, and cloned it ~6x inside the
// already-unrolled loop body. On a 128x128 fp8 GEMM tile that was 22s of ocloc
// time and 1882 spill slots against 4.7s and 840. The `icmp`/`select` pair
// below is what makes this version ineligible or unprofitable to sink, so it is
// left alone. Newer IGC does not mispredict this, hence the gate rather than a
// blanket switch. See
// https://github.com/intel/intel-xpu-backend-for-triton/issues/8046.
//
// A single multiplication by 256.0 (= 2^8) re-biases BOTH the normal and the
// subnormal paths in one shot, so no predicate is needed for the rebias:
//   After stripping the sign and computing `(byte & 0x7F) << 7`, the fp8
//   byte's exponent (4 bits) lands at fp16 bit positions 10-13 (still
//   bias-7), and the fp8 mantissa (3 bits) lands at fp16 bit positions 7-9
//   (top 3 bits of the fp16 mantissa, low 7 bits zero).
//   * Normal path (fp8 exp != 0): the bit pattern is a normal fp16 with
//     exponent = fp8 exp (bias-7) and mantissa = mmm * 128, i.e. the value
//     (1 + mmm/8) * 2^(e-15). Multiplying by 2^8 increments the biased
//     exponent by 8 -> (1 + mmm/8) * 2^(e-7), exactly the fp8-defined value.
//   * Subnormal path (fp8 exp == 0): the bit pattern is an fp16 subnormal
//     with significand mmm * 128, i.e. mmm * 2^(-17). Multiplying by 2^8
//     yields mmm * 2^(-9), exactly the fp8 subnormal value.
// Being an exact power of two, the multiply is exact for every input, so
// unlike a split-multiply rebias this converter does not depend on RNE.
//
// NaN: reserved bytes 0x7F/0xFF decode to fp16 0x7E00/0xFE00, preserving the
// sign, matching the AMD and NVIDIA software converters. This differs from
// Fp8E4M3Nv_to_Fp16, which yields 0x7E00 for both -- both are NaN, and the
// payload is unspecified.
// With `ReassocBarrier` (see needsFastMathReassocBarrier), the product goes
// through opaqueCopy: the integer operations after it can be folded away when
// LLVM can prove that the input has no sign and is never a reserved byte.
template <bool ReassocBarrier>
static SmallVector<Value>
Fp8E4M3Nv_to_Fp16Int(Location loc, ConversionPatternRewriter &rewriter,
                     const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  // Pack two i8 inputs into byte positions 1 and 3 of an i32. Bytes 0 and 2
  // are zero, which is what keeps the shifts below lane-independent.
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value pack4 = b.undef(fp8x4VecTy);
  pack4 = b.insert_element(fp8x4VecTy, pack4, b.int_val(8, 0), b.i32_val(0));
  pack4 = b.insert_element(fp8x4VecTy, pack4, v[0], b.i32_val(1));
  pack4 = b.insert_element(fp8x4VecTy, pack4, b.int_val(8, 0), b.i32_val(2));
  pack4 = b.insert_element(fp8x4VecTy, pack4, v[1], b.i32_val(3));
  Value packi32 = b.bitcast(pack4, i32_ty);

  // Move bytes from positions 1,3 to positions 0,2 (so each fp8 byte sits at
  // the bottom of its 16-bit lane).
  Value shifted = b.lshr(i32_ty, packi32, b.i32_val(8));

  // Strip both signs in parallel.
  Value stripped = b.and_(i32_ty, shifted, b.i32_val(0x007F007F));

  // Align fp8 exp+mantissa into fp16 layout: exp at fp16 bits 10-13 (still
  // bias-7), mantissa at fp16 bits 7-9.
  Value aligned = b.shl(i32_ty, stripped, b.i32_val(7));

  // Reinterpret as <2 x half> and re-bias by multiplying by 256.0.
  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  Value hIn = b.bitcast(aligned, fp16x2VecTy);
  Value mul256 = b.undef(fp16x2VecTy);
  Value c256 = b.f16_val(256.0f);
  mul256 = b.insert_element(fp16x2VecTy, mul256, c256, b.i32_val(0));
  mul256 = b.insert_element(fp16x2VecTy, mul256, c256, b.i32_val(1));
  Value hOut = b.fmul(hIn, mul256);
  if constexpr (ReassocBarrier)
    hOut = b.bitcast(opaqueCopy(loc, rewriter, b.bitcast(hOut, i32_ty)),
                     fp16x2VecTy);

  // OR the sign bits back in (i32 positions 15 and 31, which is exactly
  // where the fp16 sign bits go).
  Value iOut = b.bitcast(hOut, i32_ty);
  Value signs = b.and_(i32_ty, packi32, b.i32_val(0x80008000));
  Value iSigned = b.or_(i32_ty, iOut, signs);

  // NaN fixup: a reserved fp8 byte (abs == 0x7F) must produce fp16 NaN
  // (0x7E00), not +-480.0. Check both 16-bit lanes in the packed i32 domain;
  // `stripped` holds abs(byte0) in bits [6:0] and abs(byte1) in bits [22:16].
  Value isNan0 = b.icmp_eq(b.and_(i32_ty, stripped, b.i32_val(0x0000007F)),
                           b.i32_val(0x0000007F));
  Value isNan1 = b.icmp_eq(b.and_(i32_ty, stripped, b.i32_val(0x007F0000)),
                           b.i32_val(0x007F0000));
  // fp16 0x7E00 with the lane's sign bit OR-ed in.
  Value nan0 = b.or_(i32_ty, b.i32_val(0x00007E00),
                     b.and_(i32_ty, signs, b.i32_val(0x00008000)));
  Value nan1 = b.or_(i32_ty, b.i32_val(0x7E000000),
                     b.and_(i32_ty, signs, b.i32_val(0x80000000)));
  // Splice nan0 into the low 16-bit lane of iSigned when lane 0 is NaN.
  iSigned = b.select(
      isNan0,
      b.or_(i32_ty, b.and_(i32_ty, iSigned, b.i32_val(0xFFFF0000)), nan0),
      iSigned);
  // Splice nan1 into the high 16-bit lane of iSigned when lane 1 is NaN.
  iSigned = b.select(
      isNan1,
      b.or_(i32_ty, b.and_(i32_ty, iSigned, b.i32_val(0x0000FFFF)), nan1),
      iSigned);

  Value result = b.bitcast(iSigned, fp16x2VecTy);
  return {b.extract_element(f16_ty, result, b.i32_val(0)),
          b.extract_element(f16_ty, result, b.i32_val(1))};
}

// Fp16 -> Fp8E4M3 (packed)
static SmallVector<Value> Fp16_to_Fp8E4M3Nv(Location loc,
                                            ConversionPatternRewriter &rewriter,
                                            const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  Value fp16x2Vec0 = b.undef(fp16x2VecTy);

  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[0], b.i32_val(0));
  fp16x2Vec0 = b.insert_element(fp16x2VecTy, fp16x2Vec0, v[1], b.i32_val(1));

  fp16x2Vec0 = b.bitcast(fp16x2Vec0, i32_ty);
  fp16x2Vec0 = b.sub(i32_ty, fp16x2Vec0, b.i32_val(0x20002000));

  Value a0 = b.shl(i32_ty, fp16x2Vec0, b.i32_val(1));
  a0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  a0 = b.add(i32_ty, a0, b.i32_val(0x00800080));
  Value b0 =
      b.or_(i32_ty, b.and_(i32_ty, fp16x2Vec0, b.i32_val(0x80008000)), a0);

  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  b0 = b.bitcast(b0, fp8x4VecTy);

  return {b.extract_element(i8_ty, b0, b.i32_val(1)),
          b.extract_element(i8_ty, b0, b.i32_val(3))};
}

template <typename SrcTy, typename DstTy,
          int64_t SrcBits = std::is_same_v<SrcTy, Float16Type> ? 16 : 32,
          int64_t SrcEBits = std::is_same_v<SrcTy, Float16Type> ? 5 : 8,
          int64_t DstEBits = std::is_same_v<DstTy, Float8E4M3Type> ? 4 : 5,
          int64_t SrcMBits = SrcBits - SrcEBits - 1,
          int64_t DstMBits = 8 - DstEBits - 1,
          int64_t SrcBias = (1L << (SrcEBits - 1)) - 1,
          int64_t DstBias = (1L << (DstEBits - 1)) - 1>
static SmallVector<Value> Fp_to_Fp8_RTNE(Location loc,
                                         ConversionPatternRewriter &rewriter,
                                         const SmallVector<Value> &v) {
  static_assert((std::is_same_v<SrcTy, Float16Type>) ||
                (std::is_same_v<SrcTy, Float32Type>) ||
                (std::is_same_v<SrcTy, BFloat16Type>));
  static_assert((std::is_same_v<DstTy, Float8E4M3Type>) ||
                (std::is_same_v<DstTy, Float8E5M2Type>));
  constexpr int64_t SRC_MASK = (1ULL << (SrcBits - 1)) - 1;
  constexpr int64_t SRC_MMASK = (1L << SrcMBits) - 1;
  constexpr int64_t DST_NAN = 0x7F;
  constexpr int64_t DST_MAX =
      std::is_same_v<DstTy, Float8E5M2Type> ? 0x7B : DST_NAN - 1;
  constexpr bool IS_FP16 = std::is_same_v<SrcTy, Float16Type>;
  TritonLLVMIRRewriter b(loc, rewriter);
  auto srcTy = IS_FP16 ? f16_ty : f32_ty; // BF16 is converted to FP32 below
  auto srcITy = rewriter.getIntegerType(SrcBits);
  auto fval = [&b](float v) { return IS_FP16 ? b.f16_val(v) : b.f32_val(v); };
  auto ival = [&](int64_t v) { return b.int_val(SrcBits, v); };
  auto zero = ival(0);

  Value val = v[0];
  if constexpr (std::is_same_v<SrcTy, BFloat16Type>) {
    // Convert to FP32 since the nearbyint intrinsic does not support BF16
    val = b.shl(b.zext(srcITy, b.bitcast(val, i16_ty)), ival(16));
  } else {
    val = b.bitcast(val, srcITy);
  }
  Value sign = b.and_(val, ival(1ULL << (SrcBits - 1)));
  Value nosign = b.and_(val, ival(SRC_MASK));
  Value exp = b.lshr(nosign, ival(SrcMBits));
  Value man = b.and_(nosign, ival(SRC_MMASK));
  // NaN if exp is all ones and man is all zeroes
  Value isNan = b.icmp_ugt(nosign, ival(SRC_MASK ^ SRC_MMASK));

  // dstExp = max(0, srcExp - SrcBias + DstBias)
  // if (dstExp) dstMan = srcMan * 2^(DstMBits - SrcMBits)
  // else dstMan = src * 2^(DstMBits + DstBias - 1)
  Value scale = fval(1.0 / static_cast<float>(1 << (SrcMBits - DstMBits)));
  man = LLVM::UIToFPOp::create(b, b.getLoc(), srcTy, man);
  if constexpr (SrcBias != DstBias) {
    exp = b.smax(b.sub(exp, ival(SrcBias - DstBias)), zero);
    Value isSubnorm = b.icmp_eq(exp, zero);
    man = b.select(isSubnorm, b.bitcast(nosign, srcTy), man);
    scale = b.select(isSubnorm,
                     fval(static_cast<float>(1 << (DstMBits + DstBias - 1))),
                     scale);
  }
  man = b.fmul(man, scale, LLVM::FastmathFlags::fast);
  man = LLVM::FPToUIOp::create(b, b.getLoc(), srcITy,
                               LLVM::NearbyintOp::create(b, b.getLoc(), man));

  val = b.add(b.shl(exp, ival(DstMBits)), man);
  val = b.umin(ival(DST_MAX), val);
  val = b.or_(b.lshr(sign, ival(SrcBits - 8)), val);
  return {b.select(isNan, b.i8_val(DST_NAN), b.trunc(i8_ty, val))};
}

static SmallVector<Value>
Fp8E4M3Nv_to_Bf16Table(Location loc, ConversionPatternRewriter &rewriter,
                       const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  Value b0 = b.and_(i32_ty, a0, b.i32_val(0x7fff7fff));
  Value b1 = b.and_(i32_ty, a1, b.i32_val(0x7fff7fff));
  b0 = b.lshr(i32_ty, b0, b.i32_val(4));
  b1 = b.lshr(i32_ty, b1, b.i32_val(4));

  Value c0 = b.and_(i32_ty, b0, b.i32_val(0xffff0000));
  Value c1 = b.shl(i32_ty, b0, b.i32_val(16));
  Value c2 = b.and_(i32_ty, b1, b.i32_val(0xffff0000));
  Value c3 = b.shl(i32_ty, b1, b.i32_val(16));

  // Check if the exponent is zero, i.e. subnormal number.
  // fp8e4 has a bias of 7
  // depending on the significand value normalization goes like:
  //  [000] -> 0x0
  //  [001] -> exp=127-9, sig=0x0
  //  [010] -> exp=127-8, sig=0x0
  //  [011] -> exp=127-8, sig=b1000...
  //  [100] -> exp=127-7, sig=0x0
  //  [101] -> exp=127-7, sig=b0100...
  //  [110] -> exp=127-7, sig=b1000...
  //  [111] -> exp=127-7, sig=b1100...
  Value cmp0 = b.icmp_eq(b.and_(c0, b.i32_val(0xf800000)), b.i32_val(0));
  Value cmp1 = b.icmp_eq(b.and_(c1, b.i32_val(0xf800000)), b.i32_val(0));
  Value cmp2 = b.icmp_eq(b.and_(c2, b.i32_val(0xf800000)), b.i32_val(0));
  Value cmp3 = b.icmp_eq(b.and_(c3, b.i32_val(0xf800000)), b.i32_val(0));

  auto i32x8VecTy = vec_ty(i32_ty, 8);
  Value predefined = b.undef(i32x8VecTy);
  predefined =
      b.insert_element(i32x8VecTy, predefined, b.i32_val(0x0), b.i32_val(0));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3B000000),
                                b.i32_val(1));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3B800000),
                                b.i32_val(2));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3BC00000),
                                b.i32_val(3));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3C000000),
                                b.i32_val(4));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3C200000),
                                b.i32_val(5));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3C400000),
                                b.i32_val(6));
  predefined = b.insert_element(i32x8VecTy, predefined, b.i32_val(0x3C600000),
                                b.i32_val(7));

  Value predef_idx0 = b.lshr(b.and_(c0, b.i32_val(7 << 20)), b.i32_val(20));
  Value predef_idx1 = b.lshr(b.and_(c1, b.i32_val(7 << 20)), b.i32_val(20));
  Value predef_idx2 = b.lshr(b.and_(c2, b.i32_val(7 << 20)), b.i32_val(20));
  Value predef_idx3 = b.lshr(b.and_(c3, b.i32_val(7 << 20)), b.i32_val(20));

  Value normalized0 = b.extract_element(i32_ty, predefined, predef_idx0);
  Value normalized1 = b.extract_element(i32_ty, predefined, predef_idx1);
  Value normalized2 = b.extract_element(i32_ty, predefined, predef_idx2);
  Value normalized3 = b.extract_element(i32_ty, predefined, predef_idx3);

  Value d0 = b.add(i32_ty, c0, b.i32_val(0x3c000000));
  Value d1 = b.add(i32_ty, c1, b.i32_val(0x3c000000));
  Value d2 = b.add(i32_ty, c2, b.i32_val(0x3c000000));
  Value d3 = b.add(i32_ty, c3, b.i32_val(0x3c000000));

  // Reserved fp8 bytes 0x7F/0xFF (exponent and mantissa both all-ones) must
  // decode to the canonical bf16 quiet NaN (0x7FC0), not to the +-480.0
  // that `d0`..`d3` above would otherwise produce (e.g. for byte 0x7F,
  // d = c + 0x3c000000 == 0x43F00000, i.e. bf16 0x43F0 == 480.0). `cN` holds
  // `(byte & 0x7F) << 20`, so the exponent (bits 23-26) and top 3 mantissa
  // bits (bits 20-22) together equal 0x07F00000 only for the reserved byte.
  Value isNan0 =
      b.icmp_eq(b.and_(c0, b.i32_val(0x07F00000)), b.i32_val(0x07F00000));
  Value isNan1 =
      b.icmp_eq(b.and_(c1, b.i32_val(0x07F00000)), b.i32_val(0x07F00000));
  Value isNan2 =
      b.icmp_eq(b.and_(c2, b.i32_val(0x07F00000)), b.i32_val(0x07F00000));
  Value isNan3 =
      b.icmp_eq(b.and_(c3, b.i32_val(0x07F00000)), b.i32_val(0x07F00000));

  Value res0 = b.select(cmp0, normalized0, d0);
  Value res1 = b.select(cmp1, normalized1, d1);
  Value res2 = b.select(cmp2, normalized2, d2);
  Value res3 = b.select(cmp3, normalized3, d3);
  res0 = b.select(isNan0, b.i32_val(0x7FC00000), res0);
  res1 = b.select(isNan1, b.i32_val(0x7FC00000), res1);
  res2 = b.select(isNan2, b.i32_val(0x7FC00000), res2);
  res3 = b.select(isNan3, b.i32_val(0x7FC00000), res3);

  Value f0 = b.or_(i32_ty, res0, b.lshr(i32_ty, res1, b.i32_val(16)));
  Value f1 = b.or_(i32_ty, res2, b.lshr(i32_ty, res3, b.i32_val(16)));

  Value sign0 = b.and_(i32_ty, a0, b.i32_val(0x80008000));
  Value sign1 = b.and_(i32_ty, a1, b.i32_val(0x80008000));

  // The sign OR below applies to the substituted NaN too, so the NaN sign is
  // preserved. A rebias multiply cannot be made to detect the reserved bytes
  // by overflowing to Inf the way it can for fp16, because bf16 shares fp32's
  // 8-bit exponent range -- hence the explicit select above.
  auto bf16x2VecTy = vec_ty(bf16_ty, 2);
  Value bf16x2Vec0 = b.or_(i32_ty, sign0, f0);
  Value bf16x2Vec1 = b.or_(i32_ty, sign1, f1);
  bf16x2Vec0 = b.bitcast(bf16x2Vec0, bf16x2VecTy);
  bf16x2Vec1 = b.bitcast(bf16x2Vec1, bf16x2VecTy);

  return {b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(0)),
          b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(1)),
          b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(0)),
          b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(1))};
}

static SmallVector<Value> Fp8E4M3Nv_to_Bf16(Location loc,
                                            ConversionPatternRewriter &rewriter,
                                            const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value a0 = b.undef(fp8x4VecTy);
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(0));
  a0 = b.insert_element(fp8x4VecTy, a0, v[0], b.i32_val(1));
  a0 = b.insert_element(fp8x4VecTy, a0, b.int_val(8, 0), b.i32_val(2));
  a0 = b.insert_element(fp8x4VecTy, a0, v[1], b.i32_val(3));
  a0 = b.bitcast(a0, i32_ty);

  Value a1 = b.undef(fp8x4VecTy);
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(0));
  a1 = b.insert_element(fp8x4VecTy, a1, v[2], b.i32_val(1));
  a1 = b.insert_element(fp8x4VecTy, a1, b.int_val(8, 0), b.i32_val(2));
  a1 = b.insert_element(fp8x4VecTy, a1, v[3], b.i32_val(3));
  a1 = b.bitcast(a1, i32_ty);

  // FP8E4M3FN -> BF16 via single fmul rebias. This path requires native bf16
  // arithmetic support and is selected only when
  // ttig.support_bfloat16_arithmetic is present (non-LTS drivers);
  // Fp8E4M3Nv_to_Bf16Table provides the LTS fallback.
  //
  // Algorithm (per pack `a` holding 2 FP8 bytes in upper half of each i16 lane,
  // i.e. byte i sits in bits [15:8] of i16 lane i):
  //   1. Drop the sign bit and shift the magnitude right by 4 so the fp8
  //      exp/mantissa fields land in the bf16 [3+4 mantissa | exp] positions.
  //      The result, masked to the 8 magnitude bits (0x07F0 in i16), is a bf16
  //      bit pattern whose value is `magnitude * 2^-120`.
  //   2. Multiply by the bf16 constant 2^120 (bf16 raw bits 0x7B80) to lift the
  //      magnitude back into normal bf16 range. Subnormal fp8 inputs become
  //      normal bf16 outputs through this single fmul (verified bit-exact for
  //      all 256 fp8 byte values vs NumPy and GPU reference).
  //   3. Re-pack two bf16 lanes back into i32 and OR in the original sign bits.
  //
  // i16-domain mask shape (lshr i16 + and i16 + bitcast) is required to dodge
  // an IGC FTZ bug on PVC: an i32-domain mask (and i32, 0x07F007F0) followed
  // by two `trunc i32 to i16` feeding bf16 fmul silently zeroes the low bf16
  // lane on that path.
  Value bf16Mul = b.bf16_val(std::ldexp(1.0f, 120));
  // Canonical bf16 quiet NaN (0x7FC0), substituted for the reserved fp8
  // bytes 0x7F/0xFF that the single-fmul rescale below would otherwise
  // decode to +-480.0. The sign OR at the end of this lambda applies to it
  // too, so the NaN sign is preserved. The rebias fmul cannot be made to
  // detect the reserved bytes by overflowing to Inf the way it can for fp16,
  // because bf16 shares fp32's 8-bit exponent range -- hence the explicit
  // isNanLo/isNanHi selects.
  Value bf16Nan = LLVM::createNaNConstant(loc, rewriter, bf16_ty);
  auto bf16x2VecTy = vec_ty(bf16_ty, 2);

  auto rescaleLane = [&](Value pack) {
    // Lo lane: low 16 bits of `pack`.
    auto lo16 = b.trunc(i16_ty, pack);
    auto loSh = b.lshr(i16_ty, lo16, b.i16_val(4));
    auto loM = b.and_(i16_ty, loSh, b.i16_val(0x07F0));
    // loM == 0x07F0 iff the source byte is the reserved NaN encoding
    // (0x7F/0xFF): exponent and mantissa are both all-ones.
    Value isNanLo = b.icmp_eq(loM, b.i16_val(0x07F0));
    auto loBf = b.bitcast(loM, bf16_ty);
    Value loX = b.fmul(bf16_ty, loBf, bf16Mul);
    loX = b.select(isNanLo, bf16Nan, loX);
    auto loO = b.bitcast(loX, i16_ty);

    // Hi lane: upper 16 bits of `pack`.
    auto hi32 = b.lshr(i32_ty, pack, b.i32_val(16));
    auto hi16 = b.trunc(i16_ty, hi32);
    auto hiSh = b.lshr(i16_ty, hi16, b.i16_val(4));
    auto hiM = b.and_(i16_ty, hiSh, b.i16_val(0x07F0));
    Value isNanHi = b.icmp_eq(hiM, b.i16_val(0x07F0));
    auto hiBf = b.bitcast(hiM, bf16_ty);
    Value hiX = b.fmul(bf16_ty, hiBf, bf16Mul);
    hiX = b.select(isNanHi, bf16Nan, hiX);
    auto hiO = b.bitcast(hiX, i16_ty);

    // Repack two i16 -> i32 and OR in the preserved sign bits of `pack`.
    auto loZ = b.zext(i32_ty, loO);
    auto hiZ = b.zext(i32_ty, hiO);
    auto hiSh2 = b.shl(i32_ty, hiZ, b.i32_val(16));
    auto packed = b.or_(i32_ty, hiSh2, loZ);
    auto signs = b.and_(i32_ty, pack, b.i32_val(0x80008000));
    auto bf16x2 = b.or_(i32_ty, packed, signs);
    return b.bitcast(bf16x2, bf16x2VecTy);
  };

  auto bf16x2Vec0 = rescaleLane(a0);
  auto bf16x2Vec1 = rescaleLane(a1);

  return {b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(0)),
          b.extract_element(bf16_ty, bf16x2Vec0, b.i32_val(1)),
          b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(0)),
          b.extract_element(bf16_ty, bf16x2Vec1, b.i32_val(1))};
}

static SmallVector<Value> Bf16_to_Fp8E4M3Nv(Location loc,
                                            ConversionPatternRewriter &rewriter,
                                            const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto bf16x2VecTy = vec_ty(bf16_ty, 2);
  Value bf16x2Vec0 = b.undef(bf16x2VecTy);
  Value bf16x2Vec1 = b.undef(bf16x2VecTy);
  bf16x2Vec0 = b.insert_element(bf16x2VecTy, bf16x2Vec0, v[0], b.i32_val(0));
  bf16x2Vec0 = b.insert_element(bf16x2VecTy, bf16x2Vec0, v[1], b.i32_val(1));
  bf16x2Vec1 = b.insert_element(bf16x2VecTy, bf16x2Vec1, v[2], b.i32_val(0));
  bf16x2Vec1 = b.insert_element(bf16x2VecTy, bf16x2Vec1, v[3], b.i32_val(1));
  bf16x2Vec0 = b.bitcast(bf16x2Vec0, i32_ty);
  bf16x2Vec1 = b.bitcast(bf16x2Vec1, i32_ty);

  Value sign0 = b.and_(i32_ty, bf16x2Vec0, b.i32_val(0x80008000));
  Value sign1 = b.and_(i32_ty, bf16x2Vec1, b.i32_val(0x80008000));
  auto fp8x4VecTy = vec_ty(i8_ty, 4);
  Value sign = b.undef(fp8x4VecTy);
  sign0 = b.bitcast(sign0, fp8x4VecTy);
  sign1 = b.bitcast(sign1, fp8x4VecTy);
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign0, b.i32_val(1)),
                          b.i32_val(0));
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign0, b.i32_val(3)),
                          b.i32_val(1));
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign1, b.i32_val(1)),
                          b.i32_val(2));
  sign = b.insert_element(fp8x4VecTy, sign,
                          b.extract_element(i8_ty, sign1, b.i32_val(3)),
                          b.i32_val(3));
  sign = b.bitcast(sign, i32_ty);

  Value nosign0 = b.and_(i32_ty, bf16x2Vec0, b.i32_val(0x7fff7fff));
  Value nosign1 = b.and_(i32_ty, bf16x2Vec1, b.i32_val(0x7fff7fff));

  Value nosign_0_0 = b.and_(i32_ty, nosign0, b.i32_val(0xffff0000));
  nosign_0_0 = b.umax(i32_ty, nosign_0_0, b.i32_val(0x3c000000));
  nosign_0_0 = b.umin(i32_ty, nosign_0_0, b.i32_val(0x43f00000));
  Value nosign_0_1 = b.and_(i32_ty, nosign0, b.i32_val(0x0000ffff));
  nosign_0_1 = b.umax(i32_ty, nosign_0_1, b.i32_val(0x3c00));
  nosign_0_1 = b.umin(i32_ty, nosign_0_1, b.i32_val(0x43f0));
  nosign0 = b.or_(i32_ty, nosign_0_0, nosign_0_1);

  Value nosign_1_0 = b.and_(i32_ty, nosign1, b.i32_val(0xffff0000));
  nosign_1_0 = b.umax(i32_ty, nosign_1_0, b.i32_val(0x3c000000));
  nosign_1_0 = b.umin(i32_ty, nosign_1_0, b.i32_val(0x43f00000));
  Value nosign_1_1 = b.and_(i32_ty, nosign1, b.i32_val(0x0000ffff));
  nosign_1_1 = b.umax(i32_ty, nosign_1_1, b.i32_val(0x3c00));
  nosign_1_1 = b.umin(i32_ty, nosign_1_1, b.i32_val(0x43f0));
  nosign1 = b.or_(i32_ty, nosign_1_0, nosign_1_1);

  nosign0 = b.add(i32_ty, nosign0, b.i32_val(0x80008));
  nosign1 = b.add(i32_ty, nosign1, b.i32_val(0x80008));
  nosign0 = b.sub(i32_ty, nosign0, b.i32_val(0x3c003c00));
  nosign1 = b.sub(i32_ty, nosign1, b.i32_val(0x3c003c00));
  nosign0 = b.lshr(i32_ty, nosign0, b.i32_val(4));
  nosign1 = b.lshr(i32_ty, nosign1, b.i32_val(4));

  nosign0 = b.bitcast(nosign0, fp8x4VecTy);
  nosign1 = b.bitcast(nosign1, fp8x4VecTy);
  Value nosign = b.undef(fp8x4VecTy);
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign0, b.i32_val(0)),
                            b.i32_val(0));
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign0, b.i32_val(2)),
                            b.i32_val(1));
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign1, b.i32_val(0)),
                            b.i32_val(2));
  nosign = b.insert_element(fp8x4VecTy, nosign,
                            b.extract_element(i8_ty, nosign1, b.i32_val(2)),
                            b.i32_val(3));
  nosign = b.bitcast(nosign, i32_ty);

  Value fp8x4Vec = b.or_(i32_ty, nosign, sign);
  fp8x4Vec = b.bitcast(fp8x4Vec, fp8x4VecTy);
  return {b.extract_element(i8_ty, fp8x4Vec, b.i32_val(0)),
          b.extract_element(i8_ty, fp8x4Vec, b.i32_val(1)),
          b.extract_element(i8_ty, fp8x4Vec, b.i32_val(2)),
          b.extract_element(i8_ty, fp8x4Vec, b.i32_val(3))};
}

// For undefRounding callers. Re-biases the packed exponent+mantissa bits
// directly; clamps rather than saturates, so BF16 Inf/NaN/overflow map to
// the wrong FP16 bit pattern. See Bf16_to_Fp16WithRounding for the fix.
static SmallVector<Value> Bf16_to_Fp16(Location loc,
                                       ConversionPatternRewriter &rewriter,
                                       const SmallVector<Value> &v) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto bf16x2VecTy = vec_ty(bf16_ty, 2);

  Value bf16x2Vec = b.undef(bf16x2VecTy);
  bf16x2Vec = b.insert_element(bf16x2VecTy, bf16x2Vec, v[0], b.i32_val(0));
  bf16x2Vec = b.insert_element(bf16x2VecTy, bf16x2Vec, v[1], b.i32_val(1));
  bf16x2Vec = b.bitcast(bf16x2Vec, i32_ty);

  Value sign = b.and_(i32_ty, bf16x2Vec, b.i32_val(0x80008000));
  Value nosign = b.and_(i32_ty, bf16x2Vec, b.i32_val(0x7fff7fff));

  // BF16 exp range is 0..255 with bias 127
  // FP16 exp range is 0..31 with bias 15
  // So, BF16 exp values has to be adjusted by subtracting 112.
  // Min BF16 value we can convert is 112 << 7 = 0x3800
  // Max BF16 value we can convert is 143 << 7 + <max fraction> =
  // 0x4780 + 0x7F = 0x47FF
  Value nosign_0 = b.and_(i32_ty, nosign, b.i32_val(0xffff0000));
  nosign_0 = b.umax(i32_ty, nosign_0, b.i32_val(0x38000000));
  nosign_0 = b.umin(i32_ty, nosign_0, b.i32_val(0x47ff0000));
  Value nosign_1 = b.and_(i32_ty, nosign, b.i32_val(0xffff));
  nosign_1 = b.umax(i32_ty, nosign_1, b.i32_val(0x3800));
  nosign_1 = b.umin(i32_ty, nosign_1, b.i32_val(0x47ff));
  nosign = b.or_(i32_ty, nosign_0, nosign_1);

  nosign = b.sub(i32_ty, nosign, b.i32_val(0x38003800));
  nosign = b.shl(i32_ty, nosign, b.i32_val(3));

  auto fp16x2VecTy = vec_ty(f16_ty, 2);
  Value fp16x2Vec = b.or_(i32_ty, nosign, sign);
  fp16x2Vec = b.bitcast(fp16x2Vec, fp16x2VecTy);
  return {b.extract_element(f16_ty, fp16x2Vec, b.i32_val(0)),
          b.extract_element(f16_ty, fp16x2Vec, b.i32_val(1))};
}

// For RTNE/RTZ callers. Round-trips through FP32 (exact for BF16 -> FP32) so
// the constrained FP trunc saturates overflow/Inf/NaN correctly.
template <RoundingMode Rounding>
static SmallVector<Value>
Bf16_to_Fp16WithRounding(Location loc, ConversionPatternRewriter &rewriter,
                         const SmallVector<Value> &v) {
  MLIRContext *ctx = rewriter.getContext();
  SmallVector<Value> result;
  result.reserve(v.size());
  for (Value elem : v) {
    Value fp32 = intel::convertBf16ToFp32(loc, rewriter, elem);
    Value fp16 = LLVM::ConstrainedFPTruncIntr::create(
        rewriter, loc, f16_ty, fp32,
        LLVM::RoundingModeAttr::get(
            ctx, LLVM::intel::convertTritonRoundingModeToLLVM(Rounding)),
        arith::getLLVMDefaultFPExceptionBehavior(*ctx));
    result.push_back(fp16);
  }
  return result;
}

// For RTNE/RTZ callers. FP16 -> FP32 extension is always exact, so the
// requested rounding only needs to apply on the FP32 -> BF16 narrowing step.
template <RoundingMode Rounding>
static SmallVector<Value>
Fp16_to_Bf16WithRounding(Location loc, ConversionPatternRewriter &rewriter,
                         const SmallVector<Value> &v) {
  SmallVector<Value> result;
  result.reserve(v.size());
  for (Value elem : v) {
    Value fp32 = LLVM::FPExtOp::create(rewriter, loc, f32_ty, elem);
    result.push_back(intel::convertFp32ToBf16(loc, rewriter, fp32, Rounding));
  }
  return result;
}

inline Type getFunctionType(Type resultType, ValueRange operands) {
  SmallVector<Type> operandTypes(operands.getTypes());
  return LLVM::LLVMFunctionType::get(resultType, operandTypes);
}

inline LLVM::LLVMFuncOp
appendOrGetExternFuncOp(ConversionPatternRewriter &rewriter, Operation *op,
                        StringRef funcName, Type funcType,
                        StringRef libname = "", StringRef libpath = "") {
  using LLVM::LLVMFuncOp;

  auto funcAttr = StringAttr::get(op->getContext(), funcName);
  Operation *funcOp = SymbolTable::lookupNearestSymbolFrom(op, funcAttr);
  if (funcOp)
    return cast<LLVMFuncOp>(*funcOp);

  auto parent = op->getParentOfType<LLVM::LLVMFuncOp>();
  OpBuilder b(parent);
  auto ret = LLVMFuncOp::create(b, op->getLoc(), funcName, funcType);
  ret.getOperation()->setAttr("libname",
                              StringAttr::get(op->getContext(), libname));
  ret.getOperation()->setAttr("libpath",
                              StringAttr::get(op->getContext(), libpath));
  return ret;
}

inline Type getElementType(Value value) {
  auto type = value.getType();
  if (auto tensorType = dyn_cast<RankedTensorType>(type))
    return tensorType.getElementType();
  return type;
}

template <typename Ty> Type toType(TritonLLVMIRRewriter &b) {
  return Ty::name.contains("f8E") ? ((Type)b.builder->getI8Type())
                                  : ((Type)Ty::get(b.builder->getContext()));
}

constexpr const auto SUPPORT_F8_CONV =
    triton::gpu::intel::TritonIntelGPUDialect::getSupportF8ConversionAttrName;
constexpr const auto SUPPORT_BF16_ARITH = triton::gpu::intel::
    TritonIntelGPUDialect::getSupportBFloat16ArithmeticAttrName;
constexpr const auto SUPPORT_BF16_CONV = triton::gpu::intel::
    TritonIntelGPUDialect::getSupportBFloat16ConversionAttrName;
constexpr const auto IS_LTS =
    triton::gpu::intel::TritonIntelGPUDialect::getIsLTSAttrName;
constexpr const char BUILTIN_HFTOHF8[] =
    "__builtin_spirv_ClampConvertFP16ToE4M3INTEL";
constexpr const char BUILTIN_HFTOBF8[] =
    "__builtin_spirv_ClampConvertFP16ToE5M2INTEL";
constexpr const char BUILTIN_BFTOHF8[] =
    "__builtin_spirv_ClampConvertBF16ToE4M3INTEL";
constexpr const char BUILTIN_BFTOBF8[] =
    "__builtin_spirv_ClampConvertBF16ToE5M2INTEL";
constexpr const char BUILTIN_HF8TOHF[] = "__builtin_spirv_ConvertE4M3ToFP16EXT";
constexpr const char BUILTIN_BF8TOHF[] = "__builtin_spirv_ConvertE5M2ToFP16EXT";

// Call the builtin function BaseName. If the
// input size > 1, pack the values in vectors of size pow 2 <= MaxVecSize.
template <auto BaseName, typename DstTy, size_t MaxVecSize = 16>
SmallVector<Value> BuiltinConvert(Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  const SmallVector<Value> &values) {
  auto convert = [&](TritonLLVMIRRewriter &rw, Value v) {
    Type srcTy;
    if (auto vecTy = dyn_cast<mlir::VectorType>(v.getType())) {
      srcTy = vecTy.getElementType();
    } else {
      srcTy = v.getType();
    }

    if (srcTy.isF32()) { // Convert to F16
      srcTy = rw.builder->getF16Type();
      v = LLVM::FPTruncOp::create(
          *rw.builder, loc,
          mlir::LLVM::intel::getTypeWithSameShape(v.getType(), srcTy), v);
    }

    auto result = mlir::triton::intel::convertWithFunctionCall(
        rw, v, BaseName, srcTy, toType<DstTy>(rw));

    // TODO: remove the below code when natively supported by IGC
    // Clamp the B/HF8 result to [min, max]
    int8_t min;
    int8_t max;
    int8_t inf;
    int8_t minf;
    if constexpr (std::is_same_v<DstTy, Float8E4M3Type>) {
      min = 0b11111110;
      max = 0b01111110;
      inf = 0b01111111;
      minf = 0b11111111;
    } else if constexpr (std::is_same_v<DstTy, Float8E5M2Type>) {
      min = 0b11111011;
      max = 0b01111011;
      inf = 0b01111100;
      minf = 0b11111100;
    } else {
      return result;
    }

    Type dstTy = rw.builder->getI8Type();
    Attribute maxAttr = rw.builder->getI8IntegerAttr(max);
    Attribute minAttr = rw.builder->getI8IntegerAttr(min);
    auto &lfs = static_cast<FloatType>(srcTy).getFloatSemantics();
    Attribute infAttr =
        rw.builder->getFloatAttr(srcTy, APFloat::getInf(lfs, false));
    Attribute minfAttr =
        rw.builder->getFloatAttr(srcTy, APFloat::getInf(lfs, true));
    if (auto vecTy = dyn_cast<mlir::VectorType>(v.getType())) {
      auto numEls = vecTy.getNumElements();
      auto srcVecTy = VectorType::get(numEls, srcTy);
      auto dstVecTy = VectorType::get(numEls, dstTy);
      maxAttr = DenseElementsAttr::get(dstVecTy, SmallVector(numEls, maxAttr));
      minAttr = DenseElementsAttr::get(dstVecTy, SmallVector(numEls, minAttr));
      infAttr = DenseElementsAttr::get(srcVecTy, SmallVector(numEls, infAttr));
      minfAttr =
          DenseElementsAttr::get(srcVecTy, SmallVector(numEls, minfAttr));
      srcTy = srcVecTy;
      dstTy = dstVecTy;
    }

    Value minVal = LLVM::ConstantOp::create(*rw.builder, loc, dstTy, minAttr);
    Value maxVal = LLVM::ConstantOp::create(*rw.builder, loc, dstTy, maxAttr);
    Value infVal = LLVM::ConstantOp::create(*rw.builder, loc, srcTy, infAttr);
    Value minfVal = LLVM::ConstantOp::create(*rw.builder, loc, srcTy, minfAttr);

    // Clamp -inf to min
    result = LLVM::SelectOp::create(
        *rw.builder, loc,
        LLVM::FCmpOp::create(*rw.builder, loc, LLVM::FCmpPredicate::oeq, v,
                             minfVal),
        minVal, result);
    // Clamp +inf to max
    result = LLVM::SelectOp::create(
        *rw.builder, loc,
        LLVM::FCmpOp::create(*rw.builder, loc, LLVM::FCmpPredicate::oeq, v,
                             infVal),
        maxVal, result);
    return result;
  };
  return mlir::LLVM::intel::vectorize(convert, loc, rewriter, values,
                                      MaxVecSize);
}

template <auto GetAttrName> bool HasAttr(Operation *op) {
  return mlir::triton::gpu::intel::hasSpirvTargetArch(op) &&
         mlir::LLVM::intel::hasModuleAttr(op, GetAttrName());
}

typedef std::function<SmallVector<Value>(Location, ConversionPatternRewriter &,
                                         const SmallVector<Value> &)>
    ConverterFunc;

struct Converter {
  const ConverterFunc func;
  // Minimum number of elements that can be converted by this function. If there
  // are less elements, the input vector should be padded with undef.
  size_t minElements;
  size_t maxElements;

  Converter(ConverterFunc func, size_t minElements = 1, size_t maxElements = 1)
      : func(func), minElements(minElements),
        maxElements(std::max(maxElements, minElements)) {
    assert(minElements > 0 && "minElements must be > 0");
  }
};

// Returns the K extent of `op`'s operand if it is a dot operand, 0 otherwise.
static int64_t getDotOperandK(Operation *op) {
  auto ty = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto enc =
      ty ? dyn_cast<triton::gpu::DotOperandEncodingAttr>(ty.getEncoding())
         : nullptr;
  if (!enc)
    return 0;
  return ty.getShape()[ty.getRank() - (enc.getOpIdx() == 0 ? 1 : 2)];
}

// Whether `op`'s operand is a dot B operand that each of several warps holds in
// full, i.e. all warps are along M.
static bool isDotBInEveryWarp(Operation *op) {
  auto ty = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto enc =
      ty ? dyn_cast<triton::gpu::DotOperandEncodingAttr>(ty.getEncoding())
         : nullptr;
  auto dpas =
      enc ? dyn_cast<triton::gpu::intel::DpasEncodingAttr>(enc.getParent())
          : nullptr;
  if (!dpas || enc.getOpIdx() != 1)
    return false;
  ArrayRef<unsigned> warps = dpas.getWarpsPerCTA();
  return warps.back() == 1 && warps[warps.size() - 2] > 1;
}

// Converts the next 8 f32 elements to bf16 (RTNE) with one vector
// __spirv_ConvertFToBF16INTEL call; IGC keeps scalar calls scalar, which
// raises register pressure (#8594). Returns {} when not applicable.
SmallVector<Value> convertFp32ToBf16x8(Operation *op, Location loc,
                                       ConversionPatternRewriter &rewriter,
                                       MultipleOperandsRange operands) {
  constexpr unsigned width = 8;
  if (operands.size() < width || !HasAttr<SUPPORT_BF16_CONV>(op))
    return {};
  TritonLLVMIRRewriter b(loc, rewriter);
  Value vec = b.undef(vec_ty(f32_ty, width));
  for (unsigned i = 0; i < width; ++i)
    vec = b.insert_element(vec, operands[i][0], b.i32_val(i));
  Value cvt = intel::convertWithFunctionCall(
      b, vec, "__spirv_ConvertFToBF16INTEL", f32_ty, i16_ty);
  SmallVector<Value> results;
  for (unsigned i = 0; i < width; ++i)
    results.push_back(
        b.bitcast(b.extract_element(i16_ty, cvt, b.i32_val(i)), bf16_ty));
  return results;
}

// Attempts to use vectorized conversions via inline PTX when possible.
struct FpToFpOpConversion
    : public ElementwiseOpConversionBase<FpToFpOp, FpToFpOpConversion> {
  using ElementwiseOpConversionBase<
      FpToFpOp, FpToFpOpConversion>::ElementwiseOpConversionBase;

  explicit FpToFpOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit = 1)
      : ElementwiseOpConversionBase(typeConverter, axisAnalysisPass, benefit) {}

  static Value convertFp16ToFp32(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v) {
    return LLVM::FPExtOp::create(rewriter, loc, f32_ty, v);
  }

  static Value convertFp32ToFp16(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v,
                                 const triton::RoundingMode rounding) {
    MLIRContext *ctx = rewriter.getContext();
    return LLVM::ConstrainedFPTruncIntr::create(
        rewriter, loc, f16_ty, v,
        LLVM::RoundingModeAttr::get(
            ctx, LLVM::intel::convertTritonRoundingModeToLLVM(rounding)),
        arith::getLLVMDefaultFPExceptionBehavior(*ctx));
  }

  static Converter &getConverter(Operation *op, Type srcTy, Type dstTy,
                                 std::optional<RoundingMode> roundingMode) {
    auto F8E4M3B15TyID = TypeID::get<Float8E4M3FNUZType>();
    auto F8E4M3TyID = TypeID::get<Float8E4M3FNType>();
    auto F8E5M2TyID = TypeID::get<Float8E5M2Type>();
    auto F16TyID = TypeID::get<Float16Type>();
    auto BF16TyID = TypeID::get<BFloat16Type>();
    auto F32TyID = TypeID::get<Float32Type>();
    auto F64TyID = TypeID::get<Float64Type>();

    if (srcTy.getTypeID() == dstTy.getTypeID()) {
      constexpr auto identityFn = [](Location, ConversionPatternRewriter &,
                                     const SmallVector<Value> &v) { return v; };

      if ((srcTy.getTypeID() == F8E4M3TyID ||
           dstTy.getTypeID() == F8E4M3TyID)) {
        static Converter c{identityFn, 2, 2};
        return c;
      } else {
        static Converter c{identityFn, 4, 4};
        return c;
      }
    }

    // If the predicate returns true, use converterA, otherwise - converterB
    struct ConverterSelector {
      std::function<bool(Operation *)> predicate;
      Converter converterA;
      Converter converterB;

      ConverterSelector(std::function<bool(Operation *)> predicate,
                        Converter converterA, Converter converterB)
          : predicate(predicate), converterA(converterA),
            converterB(converterB) {}

      ConverterSelector(ConverterFunc func, size_t minElements,
                        size_t maxElements)
          : ConverterSelector([](Operation *) { return true; },
                              {func, minElements, maxElements},
                              {nullptr, 1, 1}) {}

      ConverterSelector(ConverterFunc func, size_t numElements)
          : ConverterSelector(func, numElements, numElements) {}
    };

    auto undefRounding = static_cast<RoundingMode>(-1);
    static DenseMap<std::tuple<TypeID, TypeID, RoundingMode>, ConverterSelector>
        srcMap = {
            // F8 -> F16
            {{F8E4M3B15TyID, F16TyID, undefRounding}, {Fp8E4M3B15_to_Fp16, 4}},
            {{F8E4M3TyID, F16TyID, undefRounding},
             {HasAttr<SUPPORT_F8_CONV>,
              {BuiltinConvert<BUILTIN_HF8TOHF, Float16Type>, 1, 16},
              {Fp8E4M3Nv_to_Fp16<false>, 2}}},
            {{F8E5M2TyID, F16TyID, undefRounding},
             {HasAttr<SUPPORT_F8_CONV>,
              {BuiltinConvert<BUILTIN_BF8TOHF, Float16Type>, 1, 16},
              {Fp8E5M2_to_Fp16, 4}}},
            // F16 -> F8
            {{F16TyID, F8E4M3B15TyID, RoundingMode::RTZ},
             {Fp16_to_Fp8E4M3B15, 4}},
            {{F16TyID, F8E4M3B15TyID, RoundingMode::RTNE},
             // TODO: provide proper implementation for RTNE rounding.
             {Fp16_to_Fp8E4M3B15, 4}},
            {{F16TyID, F8E4M3TyID, RoundingMode::RTZ}, {Fp16_to_Fp8E4M3Nv, 2}},
            {{F16TyID, F8E4M3TyID, RoundingMode::RTNE},
             {HasAttr<SUPPORT_F8_CONV>,
              {BuiltinConvert<BUILTIN_HFTOHF8, Float8E4M3Type>, 1, 16},
              {Fp_to_Fp8_RTNE<Float16Type, Float8E4M3Type>, 1}}},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTZ},
             {Fp16_to_Fp8E5M2_RTZ, 4}},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTNE},
             {HasAttr<SUPPORT_F8_CONV>,
              {BuiltinConvert<BUILTIN_HFTOBF8, Float8E5M2Type>, 1, 16},
              {Fp_to_Fp8_RTNE<Float16Type, Float8E5M2Type>, 1}}},
            // F8 -> BF16
            {{F8E5M2TyID, BF16TyID, undefRounding},
             {HasAttr<SUPPORT_BF16_ARITH>,
              {Fp8E5M2_to_Bf16, 4},
              {Fp8E5M2_to_Bf16Table, 4}}},
            {{F8E4M3TyID, BF16TyID, undefRounding},
             {HasAttr<SUPPORT_BF16_ARITH>,
              {Fp8E4M3Nv_to_Bf16, 4},
              {Fp8E4M3Nv_to_Bf16Table, 4}}},
            // BF16 -> F8
            {{BF16TyID, F8E5M2TyID, RoundingMode::RTZ}, {Bf16_to_Fp8E5M2, 4}},
            {{BF16TyID, F8E5M2TyID, RoundingMode::RTNE},
             {HasAttr<SUPPORT_F8_CONV>,
              {BuiltinConvert<BUILTIN_BFTOBF8, Float8E5M2Type>, 1, 16},
              {Fp_to_Fp8_RTNE<BFloat16Type, Float8E5M2Type>, 1}}},
            {{BF16TyID, F8E4M3TyID, RoundingMode::RTZ}, {Bf16_to_Fp8E4M3Nv, 4}},
            {{BF16TyID, F8E4M3TyID, RoundingMode::RTNE},
             {HasAttr<SUPPORT_F8_CONV>,
              {BuiltinConvert<BUILTIN_BFTOHF8, Float8E4M3Type>, 1, 16},
              {Fp_to_Fp8_RTNE<BFloat16Type, Float8E4M3Type>, 1}}},
            // BF16 -> F16
            {{BF16TyID, F16TyID, undefRounding}, {Bf16_to_Fp16, 2}},
            {{BF16TyID, F16TyID, RoundingMode::RTNE},
             {Bf16_to_Fp16WithRounding<RoundingMode::RTNE>, 2}},
            {{BF16TyID, F16TyID, RoundingMode::RTZ},
             {Bf16_to_Fp16WithRounding<RoundingMode::RTZ>, 2}},
            // F16 -> BF16
            {{F16TyID, BF16TyID, RoundingMode::RTNE},
             {Fp16_to_Bf16WithRounding<RoundingMode::RTNE>, 2}},
            {{F16TyID, BF16TyID, RoundingMode::RTZ},
             {Fp16_to_Bf16WithRounding<RoundingMode::RTZ>, 2}},
            // F32 -> F8
            {{F32TyID, F8E4M3TyID, RoundingMode::RTNE},
             {Fp_to_Fp8_RTNE<Float32Type, Float8E4M3Type>, 1}},
            {{F32TyID, F8E5M2TyID, RoundingMode::RTNE},
             {Fp_to_Fp8_RTNE<Float32Type, Float8E5M2Type>, 1}},

            // The below convertors use intermediate F32->F16 conversion.
            // With this implementation a few tests fail due to
            // precision loss.
            // FIXME: Uncomment when the precision issue #847 is resolved
            // {{F32TyID, F8E4M3TyID, RoundingMode::RTNE},
            //  {HasAttr<SUPPORT_F8_CONV>,
            //   {BuiltinConvert<BUILTIN_HFTOHF8, Float8E4M3Type>, 1, 16},
            //   {Fp_to_Fp8_RTNE<Float32Type, Float8E4M3Type>, 1}}},
            // {{F32TyID, F8E5M2TyID, RoundingMode::RTNE},
            //  {HasAttr<SUPPORT_F8_CONV>,
            //   {BuiltinConvert<BUILTIN_HFTOBF8, Float8E5M2Type>, 1, 16},
            //   {Fp_to_Fp8_RTNE<Float32Type, Float8E5M2Type>, 1}}},
        };

    std::tuple<TypeID, TypeID, RoundingMode> key = {
        srcTy.getTypeID(), dstTy.getTypeID(),
        roundingMode.value_or(undefRounding)};

    // Software fp8e4m3 -> fp16 needs more choices than the two a
    // ConverterSelector holds: the integer-domain sequence on LTS drivers (see
    // Fp8E4M3Nv_to_Fp16Int for why) and pairs for dot operands with K < 64 and
    // for a B operand that every warp converts in full.
    //
    // FIXME: drop the LTS branch and Fp8E4M3Nv_to_Fp16Int once the float
    // sequence (which changed since the LoopSink blowup was measured; it now
    // has an fcmp/select) is checked to compile in reasonable time on the LTS
    // IGC, or the LTS driver line picks up an IGC that no longer mispredicts
    // it -- the rolling driver (1.17.39395+13) already does not -- so every
    // target gets the faster sequence. Worth re-checking whenever the LTS
    // driver pin is bumped.
    if (srcTy.getTypeID() == F8E4M3TyID && dstTy.getTypeID() == F16TyID &&
        !HasAttr<SUPPORT_F8_CONV>(op)) {
      bool barrier = needsFastMathReassocBarrier(op);
      if (HasAttr<IS_LTS>(op)) {
        static Converter c{Fp8E4M3Nv_to_Fp16Int<false>, 2};
        static Converter cBarrier{Fp8E4M3Nv_to_Fp16Int<true>, 2};
        return barrier ? cBarrier : c;
      }
      if (int64_t k = getDotOperandK(op);
          (k && k < 64) || isDotBInEveryWarp(op)) {
        static Converter c{Fp8E4M3Nv_to_Fp16Pairs<false>, 2};
        static Converter cBarrier{Fp8E4M3Nv_to_Fp16Pairs<true>, 2};
        return barrier ? cBarrier : c;
      }
      if (barrier) {
        static Converter c{Fp8E4M3Nv_to_Fp16<true>, 2};
        return c;
      }
    }

    if (auto it = srcMap.find(key); it != srcMap.end()) {
      auto &c = it->second;
      return c.predicate(op) ? c.converterA : c.converterB;
    }

    llvm::errs() << "Unsupported conversion from " << srcTy << " to " << dstTy;
    if (roundingMode.has_value())
      llvm::errs() << " with rounding mode "
                   << stringifyRoundingMode(roundingMode.value());
    llvm::errs() << "\n";
    llvm_unreachable("");
  }

  SmallVector<Value> createDestOps(FpToFpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcElementType = getElementType(op.getSrc());
    auto dstElementType = getElementType(op.getResult());
    auto roundingMode = op.getRounding();

    if (isa<Float8E5M2Type, Float8E4M3FNType>(dstElementType)) {
      assert(roundingMode.has_value() &&
             "Rounding mode must be specified for conversions to fp8");

      // For now only RTNE is supported for conversions from fp16 to fp8
      if (!srcElementType.isF32() &&
          roundingMode.value() != RoundingMode::RTNE) {
        llvm::errs() << "Unsupported rounding mode for conversion to fp8: "
                     << stringifyRoundingMode(roundingMode.value()) << "\n";
        llvm_unreachable("");
      }
    }

    if (srcElementType.isF32() && dstElementType.isF16()) {
      assert(roundingMode.has_value() &&
             "rounding mode must be specified for fp32->fp16 conversion");
      SmallVector<Value> outVals;
      for (Value v : operands[0]) {
        outVals.push_back(
            convertFp32ToFp16(loc, rewriter, v, roundingMode.value()));
      }
      return outVals;
    }

    // Every bf16 value is exact in f32, so truncating through f32 rounds once.
    if (srcElementType.isF64() && dstElementType.isBF16() &&
        roundingMode == RoundingMode::RTZ) {
      MLIRContext *ctx = rewriter.getContext();
      SmallVector<Value> outVals;
      for (Value v : operands[0]) {
        Value f32 = LLVM::ConstrainedFPTruncIntr::create(
            rewriter, loc, f32_ty, v,
            LLVM::RoundingModeAttr::get(ctx, LLVM::RoundingMode::TowardZero),
            arith::getLLVMDefaultFPExceptionBehavior(*ctx));
        outVals.push_back(
            intel::convertFp32ToBf16(loc, rewriter, f32, RoundingMode::RTZ));
      }
      return outVals;
    }

    if (srcElementType.isF32() && dstElementType.isBF16()) {
      assert(roundingMode.has_value() &&
             "rounding mode must be specified for fp32->bf16 conversion");
      if (roundingMode.value() == RoundingMode::RTNE)
        if (SmallVector<Value> vals =
                convertFp32ToBf16x8(op, loc, rewriter, operands);
            !vals.empty())
          return vals;
      SmallVector<Value> outVals;
      for (Value v : operands[0]) {
        outVals.push_back(
            intel::convertFp32ToBf16(loc, rewriter, v, roundingMode.value()));
      }
      return outVals;
    }

    if (srcElementType.isBF16() && dstElementType.isF32()) {
      SmallVector<Value> outVals;
      for (Value v : operands[0]) {
        outVals.push_back(intel::convertBf16ToFp32(loc, rewriter, v));
      }
      return outVals;
    }

    bool useFP16IntermediateSrc =
        srcElementType.isF32() &&
        !((roundingMode == RoundingMode::RTNE) &&
          (dstElementType.getTypeID() == TypeID::get<Float8E4M3FNType>() ||
           dstElementType.getTypeID() == TypeID::get<Float8E5M2Type>()));
    bool isDstFP32 = dstElementType.isF32();
    Type srcType = useFP16IntermediateSrc ? f16_ty : srcElementType;
    Type dstType = isDstFP32 ? f16_ty : dstElementType;
    Converter &converter =
        getConverter(op.getOperation(), srcType, dstType, roundingMode);
    uint64_t numProduce =
        std::max(converter.minElements,
                 std::min(converter.maxElements, operands.size()));
    uint64_t numConsume = std::min(numProduce, operands.size());

    SmallVector<Value> inVals;
    inVals.reserve(numConsume);
    for (unsigned i = 0; i < numConsume; i++)
      inVals.push_back(operands[i][0]);

    if (useFP16IntermediateSrc)
      for (Value &v : inVals)
        v = convertFp32ToFp16(loc, rewriter, v, roundingMode.value());

    if (numConsume != numProduce) // Pad with undef
      inVals.resize(numProduce, b.undef(typeConverter->convertType(srcType)));

    SmallVector<Value> outVals = converter.func(loc, rewriter, inVals);
    assert(outVals.size() == inVals.size());
    outVals.resize(numConsume);
    if (isDstFP32)
      for (Value &v : outVals)
        v = convertFp16ToFp32(loc, rewriter, v);

    // Pack values
    return outVals;
  }
};

// Returns (vec, idx) for each element of the struct `src` if every element is
// byte idx of an <N x i32> `vec` bitcast to bytes.
static std::optional<SmallVector<std::pair<Value, int64_t>>>
getBytesOfI32Vectors(Value src) {
  auto structTy = dyn_cast<LLVM::LLVMStructType>(src.getType());
  if (!structTy)
    return std::nullopt;
  SmallVector<Value> elems(structTy.getBody().size());
  for (auto insert = src.getDefiningOp<LLVM::InsertValueOp>(); insert;
       insert = insert.getContainer().getDefiningOp<LLVM::InsertValueOp>()) {
    if (insert.getPosition().size() != 1)
      return std::nullopt;
    Value &elem = elems[insert.getPosition()[0]];
    if (!elem)
      elem = insert.getValue();
  }
  SmallVector<std::pair<Value, int64_t>> bytes;
  for (Value elem : elems) {
    auto extract =
        elem ? elem.getDefiningOp<LLVM::ExtractElementOp>() : nullptr;
    if (!extract || !extract.getType().isInteger(8))
      return std::nullopt;
    auto bitcast = extract.getVector().getDefiningOp<LLVM::BitcastOp>();
    APInt idx;
    if (!bitcast || !matchPattern(extract.getPosition(), m_ConstantInt(&idx)))
      return std::nullopt;
    auto vecTy = dyn_cast<VectorType>(bitcast.getArg().getType());
    if (!vecTy || !vecTy.getElementType().isInteger(32))
      return std::nullopt;
    bytes.emplace_back(bitcast.getArg(), idx.getSExtValue());
  }
  return bytes;
}

// A dot operand that the DPAS lowering converts itself, one DPAS operand at a
// time (see isDPASOperandConvertedByDot). Converting it here as well would put
// the whole conversion ahead of the dot, where CSE then keeps it. The op is
// replaced by a cast of its fp8 source (see createLazyFp8Operand), which the
// DPAS lowering reads and erases: if the dot lowering ever used the cast as a
// converted value instead, the leftover cast would fail the conversion rather
// than feed undef to DPAS.
struct FpToFpOpConvertedByDotConversion
    : public ConvertOpToLLVMPattern<FpToFpOp> {
  using ConvertOpToLLVMPattern<FpToFpOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(FpToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!intel::isDPASOperandConvertedByDot(op))
      return failure();
    rewriter.replaceOp(op, intel::createLazyFp8Operand(
                               rewriter, op.getLoc(),
                               getTypeConverter()->convertType(op.getType()),
                               adaptor.getSrc()));
    return success();
  }
};

// fp8e4m3 -> fp16 of bytes that come packed in dwords, as 32-bit 2D block loads
// return them. The block load lowering unpacks them with a bitcast that IGC
// turns into a mov per byte; this reads each byte from its dword instead, as
// the high byte of a 16-bit window.
struct FpToFpOpFromDwordsConversion : public ConvertOpToLLVMPattern<FpToFpOp> {
  using ConvertOpToLLVMPattern<FpToFpOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(FpToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<intel::Fp8ToFp16Lowering> lowering =
        intel::Fp8ToFp16Lowering::get(op, adaptor.getSrc(), rewriter);
    if (!lowering || !lowering->readsDwords())
      return failure();
    SmallVector<unsigned> indices(lowering->size());
    std::iota(indices.begin(), indices.end(), 0);
    rewriter.replaceOp(
        op, packUniqueTensorElements(op.getLoc(), getTypeConverter(),
                                     lowering->convert(indices, rewriter),
                                     rewriter, op.getType()));
    return success();
  }
};

} // namespace

namespace mlir::triton::intel {

std::optional<Fp8ToFp16Lowering>
Fp8ToFp16Lowering::get(FpToFpOp op, Value llSrc,
                       ConversionPatternRewriter &rewriter) {
  Type srcTy = getElementTypeOrSelf(op.getSrc().getType());
  if (!isa<Float8E4M3FNType, Float8E5M2Type>(srcTy) ||
      !getElementTypeOrSelf(op.getType()).isF16() || op.getRounding())
    return std::nullopt;
  Fp8ToFp16Lowering lowering;
  lowering.op = op;
  // The choice of FpToFpOpFromDwordsConversion, which has the higher benefit.
  if (isa<Float8E4M3FNType>(srcTy) && !HasAttr<SUPPORT_F8_CONV>(op) &&
      !HasAttr<IS_LTS>(op) && !isDotBInEveryWarp(op))
    if (std::optional<SmallVector<std::pair<Value, int64_t>>> bytes =
            getBytesOfI32Vectors(llSrc))
      lowering.bytes = std::move(*bytes);
  if (lowering.bytes.empty())
    lowering.elems = unpackLLElements(op.getLoc(), llSrc, rewriter);
  return lowering;
}

SmallVector<Value>
Fp8ToFp16Lowering::convert(ArrayRef<unsigned> indices,
                           ConversionPatternRewriter &rewriter) const {
  FpToFpOp op = this->op; // Its accessors are not const.
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value> results;
  if (readsDwords()) {
    // Each byte is read from its dword as the high byte of a 16-bit window.
    bool barrier = needsFastMathReassocBarrier(op);
    for (unsigned i : indices) {
      auto [vec, idx] = bytes[i];
      Value dword = b.extract_element(i32_ty, vec, b.i32_val(idx / 4));
      if (idx % 4 >= 2)
        dword = b.lshr(i32_ty, dword, b.i32_val(16));
      Value window = b.trunc(i16_ty, dword);
      if (idx % 2 == 0)
        window = b.shl(i16_ty, window, b.i16_val(8));
      results.push_back(
          Fp8E4M3Nv_to_Fp16FromHighByte(loc, rewriter, window, barrier));
    }
    return results;
  }

  // The choice of FpToFpOpConversion, in the same groups of elements when
  // `indices` is a run of consecutive elements aligned to the group size.
  Converter &converter = FpToFpOpConversion::getConverter(
      op.getOperation(), getElementTypeOrSelf(op.getSrc().getType()), f16_ty,
      op.getRounding());
  for (size_t i = 0; i < indices.size();) {
    size_t numConsume = std::min(converter.maxElements, indices.size() - i);
    size_t numProduce = std::max(converter.minElements, numConsume);
    SmallVector<Value> in;
    for (size_t j = 0; j < numConsume; ++j)
      in.push_back(elems[indices[i + j]]);
    in.resize(numProduce, b.undef(i8_ty));
    SmallVector<Value> out = converter.func(loc, rewriter, in);
    out.resize(numConsume);
    results.append(out.begin(), out.end());
    i += numConsume;
  }
  return results;
}

} // namespace mlir::triton::intel

namespace {

template <typename SourceOp, typename DestOp>
struct ElementwiseOpConversion
    : ElementwiseOpConversionBase<SourceOp,
                                  ElementwiseOpConversion<SourceOp, DestOp>> {
  using Base =
      ElementwiseOpConversionBase<SourceOp,
                                  ElementwiseOpConversion<SourceOp, DestOp>>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  SmallVector<DestOp> createDestOps(SourceOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter,
                                    Type elemTy, MultipleOperandsRange operands,
                                    Location loc) const {
    assert((!getElementType(operands[0][0]).isBF16() &&
            !getElementType(operands[0][1]).isBF16()) &&
           "unsupported conversion");
    return {
        DestOp::create(rewriter, loc, elemTy, operands[0][0], operands[0][1])};
  }
};

// Converts the integer or f64 `v` to f32 with round-to-odd (toward zero, then
// the lowest bit set if inexact), so that the f32 -> bf16 rounding that follows
// is the only one.
static Value convertToFp32RoundToOdd(Location loc,
                                     ConversionPatternRewriter &rewriter,
                                     Value v, bool isSigned = false) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type ty = v.getType();
  if (ty.getIntOrFloatBitWidth() <= 24) // Exact in f32.
    return isSigned ? Value(LLVM::SIToFPOp::create(rewriter, loc, f32_ty, v))
                    : Value(LLVM::UIToFPOp::create(rewriter, loc, f32_ty, v));

  MLIRContext *ctx = rewriter.getContext();
  auto towardZero =
      LLVM::RoundingModeAttr::get(ctx, LLVM::RoundingMode::TowardZero);
  auto except = arith::getLLVMDefaultFPExceptionBehavior(*ctx);
  Value truncated, inexact;
  if (ty.isF64()) {
    truncated = LLVM::ConstrainedFPTruncIntr::create(rewriter, loc, f32_ty, v,
                                                     towardZero, except);
    Value back = b.fpext(ty, truncated);
    inexact = LLVM::FCmpOp::create(rewriter, loc, i1_ty,
                                   LLVM::FCmpPredicate::one, back, v);
  } else if (isSigned) {
    truncated = LLVM::ConstrainedSIToFP::create(rewriter, loc, f32_ty, v,
                                                towardZero, except);
    Value back = LLVM::FPToSIOp::create(rewriter, loc, ty, truncated);
    inexact = b.icmp_ne(back, v);
  } else {
    truncated = LLVM::ConstrainedUIToFP::create(rewriter, loc, f32_ty, v,
                                                towardZero, except);
    Value back = LLVM::FPToUIOp::create(rewriter, loc, ty, truncated);
    inexact = b.icmp_ne(back, v);
  }
  Value bits = b.bitcast(truncated, i32_ty);
  return b.bitcast(b.or_(bits, b.zext(i32_ty, inexact)), f32_ty);
}

struct SIToFPOpConversion
    : ElementwiseOpConversionBase<arith::SIToFPOp, SIToFPOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::SIToFPOp, SIToFPOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::SIToFPOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type inElemTy = getElementType(op.getIn());
    Type outElemTy = getElementType(op.getOut());
    if (outElemTy.isBF16() && inElemTy.isInteger(8) && operands.size() >= 4) {
      auto value =
          LLVM::SIToFPOp::create(rewriter, loc, f32_ty, operands[0][0]);
      return {
          intel::convertFp32ToBf16(loc, rewriter, value, RoundingMode::RTNE)};
    } else if (outElemTy.isBF16()) {
      Value value = convertToFp32RoundToOdd(loc, rewriter, operands[0][0],
                                            /*isSigned=*/true);
      return {
          intel::convertFp32ToBf16(loc, rewriter, value, RoundingMode::RTNE)};
    }

    return {LLVM::SIToFPOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct UIToFPOpConversion
    : ElementwiseOpConversionBase<arith::UIToFPOp, UIToFPOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::UIToFPOp, UIToFPOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::UIToFPOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // Left to the common lowering.
    if (!getElementType(op.getOut()).isBF16())
      return {};

    Value value = convertToFp32RoundToOdd(loc, rewriter, operands[0][0]);
    return {intel::convertFp32ToBf16(loc, rewriter, value, RoundingMode::RTNE)};
  }
};

struct FPToSIOpConversion
    : ElementwiseOpConversionBase<arith::FPToSIOp, FPToSIOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::FPToSIOp, FPToSIOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::FPToSIOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementType(op.getIn());
    if (inElemTy.isBF16()) {
      auto value = intel::convertBf16ToFp32(loc, rewriter, operands[0][0]);
      return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, value)};
    }

    return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct ExtFOpConversion
    : ElementwiseOpConversionBase<arith::ExtFOp, ExtFOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::ExtFOp, ExtFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::ExtFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementType(op.getIn());
    if (inElemTy.isBF16()) {
      auto outElemTy = getElementType(op.getOut());
      assert(outElemTy.isF32() && "unsupported conversion");
      return {intel::convertBf16ToFp32(loc, rewriter, operands[0][0])};
    }

    return {LLVM::FPExtOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct ArithBitcastOpConversion
    : ElementwiseOpConversionBase<arith::BitcastOp, ArithBitcastOpConversion> {
  using Base =
      ElementwiseOpConversionBase<arith::BitcastOp, ArithBitcastOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::BitcastOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    return {LLVM::BitcastOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct TruncFOpConversion
    : ElementwiseOpConversionBase<arith::TruncFOp, TruncFOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::TruncFOp, TruncFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::TruncFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto outElemTy = getElementType(op.getOut());
    if (outElemTy.isBF16()) {
      auto inElemTy = getElementType(op.getIn());
      assert((inElemTy.isF32() || inElemTy.isF64()) &&
             "unsupported conversion");
      if (inElemTy.isF32())
        if (SmallVector<Value> vals =
                convertFp32ToBf16x8(op, loc, rewriter, operands);
            !vals.empty())
          return vals;
      Value in = operands[0][0];
      if (inElemTy.isF64())
        in = convertToFp32RoundToOdd(loc, rewriter, in);
      return {// Trunc uses the default rounding mode: RTNE
              intel::convertFp32ToBf16(loc, rewriter, in, RoundingMode::RTNE)};
    }
    return {LLVM::FPTruncOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct ExpOpConversionApprox
    : ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox> {
  using Base = ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::ExpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // For non-FP32 input, call math library expf for higher-precision
    // calculation
    if (elemTy.getIntOrFloatBitWidth() != 32)
      return {};

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    const double log2e = 1.4426950408889634;
    Value prod = b.fmul(f32_ty, operands[0][0], b.f32_val(log2e));

    // Here we use llvm.exp2.f32 instead of math::Exp2Op. The latter
    // flushes denorms by default, but we want to preserve denorms by default
    // for expOp.
    StringRef funcName = "llvm.exp2.f32";
    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);

    return {LLVM::createLLVMCallOp(rewriter, loc, funcOp, prod).getResult()};
  }
};

// Emit an LLVM intrinsic call with the fast fast-math flag under
// ttig.fast_math. F32-only; returns {} otherwise so the caller falls through to
// the upstream pattern which calls the precise SPIR-V vendor library.
static SmallVector<Value>
emitFastMathF32Intrinsic(Operation *op, ConversionPatternRewriter &rewriter,
                         Type elemTy, MultipleOperandsRange operands,
                         Location loc, StringRef llvmIntrinsicName) {
  if (elemTy.getIntOrFloatBitWidth() != 32)
    return {};
  if (!op->getParentOfType<ModuleOp>()->hasAttr(
          triton::gpu::intel::TritonIntelGPUDialect::getFastMathAttrName()))
    return {};
  Type funcType = getFunctionType(elemTy, operands[0]);
  LLVM::LLVMFuncOp funcOp =
      appendOrGetExternFuncOp(rewriter, op, llvmIntrinsicName, funcType);
  auto call = LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0][0]);
  call.setFastmathFlagsAttr(LLVM::FastmathFlagsAttr::get(
      rewriter.getContext(), LLVM::FastmathFlags::fast));
  return {call.getResult()};
}

struct SinOpConversionApprox
    : ElementwiseOpConversionBase<math::SinOp, SinOpConversionApprox> {
  using Base = ElementwiseOpConversionBase<math::SinOp, SinOpConversionApprox>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::SinOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    return emitFastMathF32Intrinsic(op, rewriter, elemTy, operands, loc,
                                    "llvm.sin.f32");
  }
};

struct CosOpConversionApprox
    : ElementwiseOpConversionBase<math::CosOp, CosOpConversionApprox> {
  using Base = ElementwiseOpConversionBase<math::CosOp, CosOpConversionApprox>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::CosOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    return emitFastMathF32Intrinsic(op, rewriter, elemTy, operands, loc,
                                    "llvm.cos.f32");
  }
};

struct AbsFOpConversion
    : ElementwiseOpConversionBase<math::AbsFOp, AbsFOpConversion> {
  using Base = ElementwiseOpConversionBase<math::AbsFOp, AbsFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::AbsFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value v = operands[0][0];
    Type origTy = elemTy;
    if (!mlir::LLVM::intel::hasModuleAttr(
            op, triton::gpu::intel::TritonIntelGPUDialect::
                    getSupportBFloat16ArithmeticAttrName()) &&
        llvm::isa<BFloat16Type>(origTy)) {
      v = b.bitcast(v, i16_ty);
      elemTy = i16_ty;
    }
    if (llvm::isa<IntegerType>(elemTy)) {
      // Mask out the sign bit
      auto num_bits =
          getElementTypeOrSelf(op.getType()).getIntOrFloatBitWidth();
      assert(num_bits <= 16);
      auto mask = (1u << (num_bits - 1u)) - 1u;
      auto maskAttr = rewriter.getIntegerAttr(elemTy, mask);
      auto maskConst = LLVM::ConstantOp::create(rewriter, loc, maskAttr);
      Value res = b.and_(v, maskConst);
      if (origTy != elemTy)
        res = b.bitcast(res, origTy);
      return {res};
    }

    return {LLVM::FAbsOp::create(rewriter, loc, elemTy, v)};
  }
};

// Without native bf16 arithmetic (LTS drivers), a bf16 `math.fma` is computed
// in f32 and rounded back once. `arith-emulate-unsupported-floats` only widens
// arith ops, so it never reaches `math.fma`. This is exact for the
// `fma(s, 0, s)` that DecomposeScaledBlocked emits to turn an infinite scale
// into NaN, since the result is `s` or NaN, but a general bf16 fma is not
// correctly rounded this way: the f32 add rounds once and the bf16 conversion
// rounds again.
//
// A directed rounding mode lowers to the IGC `GenISA.fma.rt{z,n,p}`
// intrinsics. The SPIR-V translator drops the rounding mode of the
// constrained FMA intrinsic that the common pattern emits.
struct FmaOpConversion
    : ElementwiseOpConversionBase<math::FmaOp, FmaOpConversion> {
  using Base = ElementwiseOpConversionBase<math::FmaOp, FmaOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::FmaOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    std::optional<arith::RoundingMode> rounding = op.getRoundingmode();
    if (rounding && *rounding != arith::RoundingMode::to_nearest_even)
      return {createDirectedFma(rewriter, elemTy, operands[0], *rounding)};

    Value a = operands[0][0], b = operands[0][1], c = operands[0][2];
    bool widenBf16 = elemTy.isBF16() && !mlir::LLVM::intel::hasModuleAttr(
                                            op, SUPPORT_BF16_ARITH());
    if (widenBf16) {
      a = intel::convertBf16ToFp32(loc, rewriter, a);
      b = intel::convertBf16ToFp32(loc, rewriter, b);
      c = intel::convertBf16ToFp32(loc, rewriter, c);
      elemTy = f32_ty;
    }
    Value res = LLVM::FMAOp::create(rewriter, loc, elemTy, a, b, c);
    if (widenBf16)
      res = intel::convertFp32ToBf16(loc, rewriter, res, RoundingMode::RTNE);
    return {res};
  }

private:
  // Returns a null value for an unsupported type or mode, so the common
  // pattern is tried; it rounds a directed fp16/bf16 fma to nearest. The
  // frontend accepts directed modes only for fp32 and fp64.
  static Value createDirectedFma(ConversionPatternRewriter &rewriter,
                                 Type elemTy, ArrayRef<Value> args,
                                 arith::RoundingMode rounding) {
    if (!elemTy.isF32() && !elemTy.isF64())
      return {};
    StringRef suffix;
    switch (rounding) {
    case arith::RoundingMode::toward_zero:
      suffix = "rtz";
      break;
    case arith::RoundingMode::downward:
      suffix = "rtn";
      break;
    case arith::RoundingMode::upward:
      suffix = "rtp";
      break;
    default:
      return {};
    }
    std::string funcName =
        ("llvm.genx.GenISA.fma." + suffix + (elemTy.isF32() ? ".f32" : ".f64"))
            .str();
    SmallVector<Type> argTypes(args.size(), elemTy);
    auto funcAttrs = gpu::intel::noUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = getReadNoneMemoryEffectsAttr(rewriter);
    return gpu::intel::createDeviceFunctionCall(rewriter, funcName, elemTy,
                                                argTypes, args,
                                                /*paramAttrs=*/{}, funcAttrs)
        .getResult();
  }
};

// Without native bf16 arithmetic (LTS drivers), lower a bf16 `tt.clampf` in
// f32. `tt.clampf` is not an arith op, so `arith-emulate-unsupported-floats`
// does not widen it. The result is one of the inputs or NaN, so the f32
// round-trip is exact. Other cases fall through to the upstream pattern.
struct Bf16ClampFOpConversion
    : ElementwiseOpConversionBase<ClampFOp, Bf16ClampFOpConversion> {
  using Base = ElementwiseOpConversionBase<ClampFOp, Bf16ClampFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(ClampFOp op, Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<BFloat16Type>(getElementTypeOrSelf(op.getType())) ||
        mlir::LLVM::intel::hasModuleAttr(op, SUPPORT_BF16_ARITH()))
      return failure();
    return Base::matchAndRewrite(op, adaptor, rewriter);
  }

  SmallVector<Value> createDestOps(ClampFOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value x = intel::convertBf16ToFp32(loc, rewriter, operands[0][0]);
    Value lo = intel::convertBf16ToFp32(loc, rewriter, operands[0][1]);
    Value hi = intel::convertBf16ToFp32(loc, rewriter, operands[0][2]);
    Value v = LLVM::MaxNumOp::create(rewriter, loc, f32_ty, x, lo);
    Value res = LLVM::MinNumOp::create(rewriter, loc, v, hi);
    if (op.getPropagateNan() == PropagateNan::ALL) {
      // As in the upstream lowering, only `x` needs a NaN check.
      Value isNan =
          LLVM::FCmpOp::create(rewriter, loc, LLVM::FCmpPredicate::une, x, x);
      res =
          b.select(isNan, LLVM::createNaNConstant(loc, rewriter, f32_ty), res);
    }
    return {intel::convertFp32ToBf16(loc, rewriter, res, RoundingMode::RTNE)};
  }
};

// W/A for the SPIR-V translator (#9201), which lowers `llvm.exp2.bf16` only
// after another bf16 operation has added the BFloat16ArithmeticINTEL
// capability: lower a bf16 `math.exp2` in f32. Other types fall through to the
// upstream pattern.
struct Bf16Exp2OpConversion
    : ElementwiseOpConversionBase<math::Exp2Op, Bf16Exp2OpConversion> {
  using Base = ElementwiseOpConversionBase<math::Exp2Op, Bf16Exp2OpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(math::Exp2Op op, Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<BFloat16Type>(getElementTypeOrSelf(op.getType())))
      return failure();
    return Base::matchAndRewrite(op, adaptor, rewriter);
  }

  SmallVector<Value> createDestOps(math::Exp2Op op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Value x = intel::convertBf16ToFp32(loc, rewriter, operands[0][0]);
    Value res = LLVM::Exp2Op::create(rewriter, loc, f32_ty, x);
    return {intel::convertFp32ToBf16(loc, rewriter, res, RoundingMode::RTNE)};
  }
};

struct PreciseSqrtOpConversion
    : ElementwiseOpConversionBase<PreciseSqrtOp, PreciseSqrtOpConversion> {
  using Base =
      ElementwiseOpConversionBase<PreciseSqrtOp, PreciseSqrtOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(PreciseSqrtOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy,
                                   MultipleOperandsRange operandsRanges,
                                   Location loc) const {
    namespace intel = mlir::triton::gpu::intel;
    auto funcAttrs = intel::noUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = getReadNoneMemoryEffectsAttr(rewriter);

    if (mlir::LLVM::intel::hasModuleAttr(
            op, intel::TritonIntelGPUDialect::
                    getSupportRoundedDivideSqrtAttrName())) {
      SmallVector<Type> operandTypes(ValueRange(operandsRanges[0]).getTypes());
      std::string fnName = intel::mangle("__spirv_ocl_sqrt", operandTypes);
      LLVM::CallOp callOp = intel::createDeviceFunctionCall(
          rewriter, fnName, elemTy, operandTypes, operandsRanges[0],
          /*paramAttrs=*/{}, funcAttrs);
      // Attach FPRoundingMode decoration (RTE=0) for
      // SPV_INTEL_rounded_divide_sqrt.
      callOp->setAttr(mlir::triton::TritonGEN::TritonGENDialect::
                          getFPRoundingModeAttrName(),
                      rewriter.getI32IntegerAttr(0));
      return {callOp.getResult()};
    }

    // Rely on `-cl-fp32-correctly-rounded-divide-sqrt` for precise sqrt on
    // LTS drivers when no regular div/sqrt ops are present.
    if (mlir::LLVM::intel::hasModuleAttr(
            op, intel::TritonIntelGPUDialect::
                    getUseClRoundedDivideSqrtAttrName())) {
      return {LLVM::SqrtOp::create(rewriter, loc, elemTy, operandsRanges[0],
                                   LLVM::SqrtOp::Properties{},
                                   adaptor.getAttributes().getValue())};
    }

    // Fallback: use type-appropriate __imf_sqrt*_rn builtin.
    StringRef fnName = elemTy.isF32() ? "__imf_sqrtf_rn" : "__imf_sqrt_rn";
    SmallVector<Type> argTypes(ValueRange(operandsRanges[0]).getTypes());
    LLVM::CallOp callOp = intel::createDeviceFunctionCall(
        rewriter, fnName, elemTy, argTypes, operandsRanges[0],
        /*paramAttrs=*/{}, funcAttrs);
    return {callOp.getResult()};
  }
};

struct PreciseDivFOpConversion
    : ElementwiseOpConversionBase<triton::PreciseDivFOp,
                                  PreciseDivFOpConversion> {
  using Base = ElementwiseOpConversionBase<triton::PreciseDivFOp,
                                           PreciseDivFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(triton::PreciseDivFOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy,
                                   MultipleOperandsRange operandsRanges,
                                   Location loc) const {
    namespace intel = mlir::triton::gpu::intel;
    auto funcAttrs = intel::noUnwindWillReturnAttrs;
    funcAttrs.memEffectsAttr = getReadNoneMemoryEffectsAttr(rewriter);

    if (mlir::LLVM::intel::hasModuleAttr(
            op, intel::TritonIntelGPUDialect::
                    getSupportRoundedDivideSqrtAttrName())) {
      auto fdivOp = LLVM::FDivOp::create(
          rewriter, loc, elemTy, operandsRanges[0][0], operandsRanges[0][1]);
      // Attach FPRoundingMode decoration (RTE=0) for
      // SPV_INTEL_rounded_divide_sqrt.
      fdivOp->setAttr(mlir::triton::TritonGEN::TritonGENDialect::
                          getFPRoundingModeAttrName(),
                      rewriter.getI32IntegerAttr(0));
      return {fdivOp};
    }

    // Rely on `-cl-fp32-correctly-rounded-divide-sqrt` for precise division
    // on LTS drivers when no regular div/sqrt ops are present.
    if (mlir::LLVM::intel::hasModuleAttr(
            op, intel::TritonIntelGPUDialect::
                    getUseClRoundedDivideSqrtAttrName())) {
      return {LLVM::FDivOp::create(rewriter, loc, elemTy, operandsRanges[0][0],
                                   operandsRanges[0][1])};
    }

    // Fallback: use type-appropriate __imf_*div_rn builtin.
    StringRef fnName = elemTy.isF32() ? "__imf_fdiv_rn" : "__imf_ddiv_rn";
    SmallVector<Type> argTypes(ValueRange(operandsRanges[0]).getTypes());
    LLVM::CallOp callOp = intel::createDeviceFunctionCall(
        rewriter, fnName, elemTy, argTypes, operandsRanges[0],
        /*paramAttrs=*/{}, funcAttrs);
    return {callOp.getResult()};
  }
};

// Match a / (1 + exp(b)), setting expArg = b. Returns false if the RHS
// doesn't have that shape. Does not inspect the sign of b — callers emit
// fsigm(-b) so the folder handles any double-negation.
static bool matchSigmoidDenom(Value value, Value &expArg) {
  auto addOp = value.getDefiningOp<arith::AddFOp>();
  if (!addOp)
    return false;

  Value expCandidate;
  if (matchPattern(addOp.getLhs(), m_OneFloat()))
    expCandidate = addOp.getRhs();
  else if (matchPattern(addOp.getRhs(), m_OneFloat()))
    expCandidate = addOp.getLhs();
  else
    return false;

  auto expOp = expCandidate.getDefiningOp<math::ExpOp>();
  if (!expOp)
    return false;

  // Fuse only when exp has a single consumer to keep the rewrite profitable.
  if (!expOp->hasOneUse())
    return false;

  expArg = expOp.getOperand();
  return true;
}

struct SigmoidConversion : public ConvertOpToLLVMPattern<arith::DivFOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(arith::DivFOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter &rewriter) const override {
    if (!mlir::LLVM::intel::hasModuleAttr(
            op, triton::gpu::intel::TritonIntelGPUDialect::
                    getSupportSigmoidAttrName()))
      return failure();

    // Match a / (1 + exp(b)); expArg = b.
    Value expArg;
    if (!matchSigmoidDenom(op.getRhs(), expArg))
      return failure();

    Type srcElemTy = getElementTypeOrSelf(op.getType());
    Type elemTy = getTypeConverter()->convertType(srcElemTy);

    // Remap both the exp argument (b) and the dividend (a).
    Value expArgRemapped = rewriter.getRemappedValue(expArg);
    if (!expArgRemapped)
      return failure();
    Value lhsRemapped = rewriter.getRemappedValue(op.getLhs());
    if (!lhsRemapped)
      return failure();

    Location loc = op.getLoc();
    SmallVector<Value> expArgVals =
        unpackLLElements(loc, expArgRemapped, rewriter);
    SmallVector<Value> lhsVals = unpackLLElements(loc, lhsRemapped, rewriter);
    SmallVector<Value> resultVals;
    resultVals.reserve(expArgVals.size());

    // Emit a * fsigm(-b) for each element. The folder eliminates the double
    // negation when b is already negated (the common x/(1+exp(-x)) case).
    TritonLLVMIRRewriter b(loc, rewriter);
    for (size_t i = 0; i < expArgVals.size(); ++i) {
      Value negB = LLVM::FNegOp::create(rewriter, loc, expArgVals[i]);
      auto sigmoidResult = mlir::triton::intel::convertWithFunctionCall(
          b, negB, "__spirv_FSigmoidINTEL", elemTy, elemTy);
      Value result =
          LLVM::FMulOp::create(rewriter, loc, lhsVals[i], sigmoidResult);
      resultVals.push_back(result);
    }

    Value packed = packLLElements(loc, getTypeConverter(), resultVals, rewriter,
                                  op.getType());
    rewriter.replaceOp(op, packed);
    return success();
  }
};

// The LTS IGC miscompiles the i128 multiply upstream emits for 64-bit umulhi.
struct MulhiUIOpConversion
    : public ElementwiseOpConversionBase<MulhiUIOp, MulhiUIOpConversion> {
  using Base = ElementwiseOpConversionBase<MulhiUIOp, MulhiUIOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(MulhiUIOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type resultElementTy = getElementTypeOrSelf(op.getResult().getType());
    assert(resultElementTy.isInteger(32) || resultElementTy.isInteger(64));
    StringRef funcName =
        resultElementTy.isInteger(32) ? "__imf_umulhi" : "__imf_umul64hi";
    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);
    funcOp.setCConv(triton::gpu::intel::getDefaultCConv(op));
    auto callOp = LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0]);
    callOp.setCConv(funcOp.getCConv());
    return {callOp.getResult()};
  }
};

// Following pattern is copied from the common part to fix-up calling
// convention for created function declaration.
// TODO: propose changes in the common part to use CC provided by target.
struct ExternElementwiseOpConversion
    : public ElementwiseOpConversionBase<ExternElementwiseOp,
                                         ExternElementwiseOpConversion> {
  using Base = ElementwiseOpConversionBase<ExternElementwiseOp,
                                           ExternElementwiseOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;
  typedef typename Base::OpAdaptor OpAdaptor;

  SmallVector<Value> createDestOps(ExternElementwiseOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    StringRef funcName = op.getSymbol();
    if (funcName.empty())
      llvm::errs() << "ExternElementwiseOpConversion";

    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp = appendOrGetExternFuncOp(
        rewriter, op, funcName, funcType, op.getLibname(), op.getLibpath());
    funcOp.setCConv(triton::gpu::intel::getDefaultCConv(op));
    auto callOp = LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0]);
    callOp.setCConv(funcOp.getCConv());
    return {callOp.getResult()};
  }
};

template <typename SourceOp, typename DestOp>
struct ImplicitVectorizeMathElementwiseOpConversion
    : ElementwiseOpConversionBase<
          SourceOp,
          ImplicitVectorizeMathElementwiseOpConversion<SourceOp, DestOp>> {
  using Base = ElementwiseOpConversionBase<
      SourceOp, ImplicitVectorizeMathElementwiseOpConversion<SourceOp, DestOp>>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  // An interface to support variant DestOp builder.
  SmallVector<DestOp> createDestOps(SourceOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter,
                                    Type elemTy, MultipleOperandsRange operands,
                                    Location loc) const {
    return {DestOp::create(rewriter, loc, elemTy, operands[0],
                           adaptor.getAttributes().getValue())};
  }

  LogicalResult
  matchAndRewrite(SourceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(resultTy);
    if (!tensorTy)
      return failure();

    Attribute layoutAttr = tensorTy.getEncoding();
    if (!layoutAttr)
      return failure();

    // Optional: if a specific Triton layout attribute is expected.
    auto distributed =
        dyn_cast<triton::gpu::DistributedEncodingTrait>(layoutAttr);
    if (!distributed)
      return failure();

    // Get linear layout from distributed layout.
    auto linearLayout = distributed.toLinearLayout(tensorTy.getShape());
    auto ctx = op.getContext();
    if (!linearLayout.sublayoutIsZero(str_attr("lane"),
                                      to_vector(linearLayout.getOutDimNames())))
      return failure();

    unsigned threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
        op->template getParentOfType<ModuleOp>());

    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // element type
    auto resultElementTy = getElementTypeOrSelf(resultTy);
    Type elemTy = this->getTypeConverter()->convertType(resultElementTy);
    SmallVector<SmallVector<Value>> allOperands;
    unsigned numOperandsGrouped;
    for (auto operand : adaptor.getOperands()) {
      auto subOperands = unpackLLElements(loc, operand, rewriter);
      // change the uniform operands to the non-uniform operands to match the
      // number of threads per warp
      unsigned numOperands = subOperands.size();
      unsigned numNonUniformOperands = mlir::ceil(numOperands, threadsPerWarp);
      numOperandsGrouped = std::min(threadsPerWarp, numOperands);
      SmallVector<Value> nonUniformOperands(numNonUniformOperands);
      for (size_t i = 0; i < numNonUniformOperands; ++i) {
        Value groupedOperand = b.undef(vec_ty(elemTy, numOperandsGrouped));
        for (size_t j = 0; j < numOperandsGrouped; ++j) {
          groupedOperand = b.insert_element(groupedOperand,
                                            subOperands[i * threadsPerWarp + j],
                                            b.i32_val(j));
        }

        constexpr StringLiteral asmCode = R"({
  .decl OUT v_type=G type={0} num_elts={1} alias=<$0, 0>
  .decl IN v_type=G type={0} num_elts={2} alias=<$1, 0>
  mov (M1_NM, {2}) OUT(0,0)<1>  IN(0,0)<1;1,0>
})";

        std::string simdAsm = llvm::formatv(asmCode.data(), "f", threadsPerWarp,
                                            numOperandsGrouped)
                                  .str();
        ;
        XeBuilder xeBuilder;
        XeInstr &transNonUniform = *xeBuilder.create<XeInstr>(simdAsm);
        XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
        XeBuilder::Operand *input =
            xeBuilder.newOperand(groupedOperand, "rw.u");
        SmallVector<XeBuilder::Operand *> args{res, input};
        transNonUniform(args, /*onlyAttachMLIRArgs=*/true);
        nonUniformOperands[i] = xeBuilder.launch(rewriter, loc, elemTy, false);
        ;
      }
      allOperands.resize(numNonUniformOperands);
      for (auto v : llvm::enumerate(nonUniformOperands))
        allOperands[v.index()].push_back(v.value());
    }
    if (allOperands.size() == 0)
      allOperands.push_back({});

    SmallVector<Value> resultVals;
    for (auto it = allOperands.begin(), end = allOperands.end(); it != end;) {
      auto curr = this->createDestOps(op, adaptor, rewriter, elemTy,
                                      MultipleOperandsRange(it, end), loc);
      if (curr.size() == 0)
        return failure();
      for (auto v : curr) {
        if (!static_cast<bool>(v))
          return failure();
        resultVals.push_back(v);
      }
      it += curr.size();
    }
    SmallVector<Value> ungroupedResults;

    for (auto v : resultVals) {
      for (unsigned j = 0; j < numOperandsGrouped; ++j) {
        ungroupedResults.push_back(
            LLVM::intel::shuffleIdx(loc, rewriter, v, b.i32_val(j)));
      }
    }
    ungroupedResults = Base::maybeDeduplicate(op, ungroupedResults);
    Value view = packLLElements(loc, this->getTypeConverter(), ungroupedResults,
                                rewriter, resultTy);
    rewriter.replaceOp(op, view);

    return success();
  }
};

} // namespace

namespace mlir::triton::intel {
void populateElementwiseOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, const TargetInfoBase &targetInfo,
    PatternBenefit benefit) {

  patterns.add<PreciseSqrtOpConversion>(typeConverter, axisInfoAnalysis,
                                        benefit);
  patterns.add<PreciseDivFOpConversion>(typeConverter, axisInfoAnalysis,
                                        benefit);
  if (axisInfoAnalysis.getModuleOp()->hasAttr(
          gpu::intel::TritonIntelGPUDialect::getIsLTSAttrName()))
    patterns.add<MulhiUIOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<ExternElementwiseOpConversion>(typeConverter, axisInfoAnalysis,
                                              benefit);

  // Use lower benefit for common patterns to prioritize our versions.
  assert(benefit > 0);
  mlir::triton::populateElementwiseOpToLLVMPatterns(
      typeConverter, patterns, axisInfoAnalysis, benefit.getBenefit() - 1);
  patterns.add<gpu::ElementwiseOpConversion<arith::UIToFPOp, LLVM::UIToFPOp>,
               gpu::ElementwiseOpConversion<math::SqrtOp, math::SqrtOp>,
               gpu::ElementwiseOpConversion<math::RsqrtOp, math::RsqrtOp>>(
      typeConverter, axisInfoAnalysis, benefit.getBenefit() - 1);

  patterns.add<AbsFOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<FmaOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<SigmoidConversion>(typeConverter, benefit.getBenefit() + 10);
  patterns.add<ElementwiseOpConversion<arith::DivFOp, LLVM::FDivOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  // The default fp32 division is already approximate on Intel GPUs.
  patterns.add<ElementwiseOpConversion<triton::ApproxDivFOp, LLVM::FDivOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  patterns.add<ElementwiseOpConversion<arith::MulFOp, LLVM::FMulOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  patterns.add<ElementwiseOpConversion<arith::AddFOp, LLVM::FAddOp>>(
      typeConverter, axisInfoAnalysis, benefit);
  patterns.add<ElementwiseOpConversion<arith::SubFOp, LLVM::FSubOp>>(
      typeConverter, axisInfoAnalysis, benefit);

  patterns.add<ArithBitcastOpConversion>(typeConverter, axisInfoAnalysis,
                                         benefit);
  patterns.add<ExtFOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<TruncFOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<FPToSIOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<SIToFPOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<UIToFPOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<FpToFpOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<FpToFpOpFromDwordsConversion>(typeConverter,
                                             benefit.getBenefit() + 1);
  patterns.add<FpToFpOpConvertedByDotConversion>(typeConverter,
                                                 benefit.getBenefit() + 2);

  // ExpOpConversionApprox will try using ex2.approx if the input type is
  // FP32. For other input types, ExpOpConversionApprox will return failure and
  // ElementwiseOpConversion<math::ExpOp, math::ExpOp> defined below will call
  // a vendor specific math library for higher-precision calculation
  patterns.add<ExpOpConversionApprox>(typeConverter, axisInfoAnalysis, benefit);
  // SinOpConversionApprox / CosOpConversionApprox lower llvm.sin.f32 /
  // llvm.cos.f32 with the fast fast-math flag.
  patterns.add<SinOpConversionApprox>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<CosOpConversionApprox>(typeConverter, axisInfoAnalysis, benefit);
  // TODO(FIXME): spirv's OpenCL extension (fmin/fmax) does not support
  // nan propagation. Set these conversion benefit to the max benefit:
  // PatternBenefit::ImpossibleToMatchSentinel - 1 to make sure the
  // correctness
  PatternBenefit benefitForPropNan = 65534;
  mlir::triton::populateMinMaxFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis,
      /*hwNanPropagationSupported=*/false, benefitForPropNan);
  patterns.add<Bf16ClampFOpConversion>(typeConverter, axisInfoAnalysis,
                                       benefit.getBenefit() + 1);
  patterns.add<Bf16Exp2OpConversion>(typeConverter, axisInfoAnalysis,
                                     benefit.getBenefit() + 1);
  mlir::triton::populateClampFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, targetInfo, benefit);

  patterns.add<
      ImplicitVectorizeMathElementwiseOpConversion<math::LogOp, math::LogOp>>(
      typeConverter, axisInfoAnalysis, benefit.getBenefit() + 10);
}

} // namespace mlir::triton::intel
