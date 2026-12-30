#include "Dialect/TritonIntelGPU/Transforms/DecomposeScaledBlocked.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/DecomposeScaledBlocked.h"

using namespace mlir;
using namespace mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace {

// Intel specialization of upstream's `tt.dot_scaled` decomposition. The scale
// handling is upstream's: a native f8E8M0FNU scale is bitcast to i8 and decoded
// on the integer path, and with fastMath off `fma(s, 0, s)` turns the +inf that
// byte 0xFF decodes to into NaN. It differs in:
//   - results that already carry a DPAS layout, or no layout, are left alone,
//   - the `tt.dot` is created with TF32 input precision,
//   - the chained-dot-kind attribute is carried over,
//   - with an fp16 compute type the scale multiply is done in f32 (see
//     scaleArg).
class DecomposeScaledBlockedIntel : public ttg::DecomposeScaledBlocked {
public:
  using ttg::DecomposeScaledBlocked::DecomposeScaledBlocked;

  LogicalResult matchAndRewrite(DotScaledOp op,
                                PatternRewriter &rewriter) const override {
    Attribute enc = op.getType().getEncoding();
    if (!enc || isa<ttgi::DpasEncodingAttr>(enc))
      return failure();

    FloatType computeType =
        getComputeType(op.getAElemType(), op.getBElemType(), rewriter);
    auto a =
        cvtDotOperand(rewriter, op, 0, scaleArg(rewriter, op, 0, computeType));
    auto b =
        cvtDotOperand(rewriter, op, 1, scaleArg(rewriter, op, 1, computeType));
    auto dot = DotOp::create(rewriter, op.getLoc(), a, b, op.getC(),
                             InputPrecision::TF32, 0);
    StringRef kindName =
        ttgi::TritonIntelGPUDialect::getChainedDotKindAttrName();
    if (Attribute kind = op->getAttr(kindName))
      dot->setAttr(kindName, kind);

    rewriter.replaceOpWithNewOp<ttg::ConvertLayoutOp>(op, op.getType(), dot);
    return success();
  }

protected:
  // Upstream rounds the scale to fp16 when the compute type is fp16: scales
  // below 2^-24 become 0 and scales from 2^16 infinite, so the product is
  // wrong even when it is an fp16 value (0.5 * 2^16 = 32768 becomes inf, and
  // 0 * inf NaN), see #9275. Every e2m1, e4m3 and e5m2 value is exact in fp16
  // and its product with an E8M0 scale is exact in f32, or overflows f32 and
  // fp16 alike, so the value is upcast to fp16, multiplied by the f32 scale
  // and rounded once to fp16. bf16 covers the range of the E8M0 scales, and
  // fp16 the range of the e4m3 (float) scales, so these keep upstream's path.
  // TODO: upstream's DecomposeScaledBlocked::scaleArg rounds the same way;
  // once it is fixed there, drop this override, which repeats its upcast,
  // scale transpose and E8M0 decode.
  TypedValue<RankedTensorType> scaleArg(PatternRewriter &rewriter,
                                        DotScaledOp op, int opIdx,
                                        FloatType computeType) const override {
    TypedValue<RankedTensorType> scale =
        opIdx == 0 ? op.getAScale() : op.getBScale();
    if (!scale || !computeType.isF16() ||
        !isa<Float8E8M0FNUType, IntegerType>(scale.getType().getElementType()))
      return ttg::DecomposeScaledBlocked::scaleArg(rewriter, op, opIdx,
                                                   computeType);

    TypedValue<RankedTensorType> v = opIdx == 0 ? op.getA() : op.getB();
    Location loc = v.getLoc();
    int rank = v.getType().getRank();
    int kDim = opIdx == 0 ? rank - 1 : rank - 2;

    // Upcast the value to fp16 (exact), as upstream does.
    if ((opIdx == 0 ? op.getAElemType() : op.getBElemType()) ==
        ScaleDotElemType::E2M1) {
      bool kPack = opIdx == 0 ? op.getLhsKPack() : op.getRhsKPack();
      int packedDim = kPack ? kDim : (opIdx == 0 ? rank - 2 : rank - 1);
      v = ttg::Fp4ToFpOp::create(rewriter, loc, v, computeType, packedDim);
    } else if (v.getType().getElementType() != computeType) {
      v = cast<TypedValue<RankedTensorType>>(
          FpToFpOp::create(rewriter, loc, v.getType().clone(computeType), v,
                           RoundingModeAttr{})
              .getResult());
    }
    RankedTensorType vType = v.getType();
    Type f32Ty = rewriter.getF32Type();
    Value v32 = arith::ExtFOp::create(rewriter, loc, vType.clone(f32Ty), v,
                                      arith::FastMathFlagsAttr{});

    // The scale is given as for the lhs, also for the rhs.
    if (opIdx == 1)
      scale = TransOp::create(rewriter, loc, scale, getTransposeOrder(rank));
    RankedTensorType scaleTy = scale.getType();
    if (isa<Float8E8M0FNUType>(scaleTy.getElementType())) {
      scaleTy = scaleTy.clone(rewriter.getI8Type());
      scale = cast<TypedValue<RankedTensorType>>(
          BitcastOp::create(rewriter, loc, scaleTy, scale).getResult());
    }
    assert(scaleTy.getElementType().isInteger(8) && "expected E8M0 scales");

    // The E8M0 byte is the f32 exponent field. Byte 0 (2^-127) would become 0,
    // so it is clamped to 2^-126, the smallest normal f32 (1 << 23): an
    // infinite value times it stays infinite instead of NaN, and the finite
    // products still round to 0 in fp16. A normal value is not flushed by
    // denormal-flushing multiplies. Upstream clamps byte 0 for bf16 as well.
    Type i32Ty = rewriter.getI32Type();
    auto i32Const = [&](int32_t value) {
      return arith::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(scaleTy.clone(i32Ty),
                                 rewriter.getI32IntegerAttr(value)));
    };
    Value bits =
        arith::ExtUIOp::create(rewriter, loc, scaleTy.clone(i32Ty), scale);
    bits = arith::ShLIOp::create(rewriter, loc, bits, i32Const(23));
    bits = arith::MaxUIOp::create(rewriter, loc, bits, i32Const(1 << 23));
    auto scale32 = cast<TypedValue<RankedTensorType>>(
        BitcastOp::create(rewriter, loc, scaleTy.clone(f32Ty), bits)
            .getResult());
    if (!op.getFastMath()) {
      // Byte 255 decodes to +inf; fma(s, 0, s) keeps finite scales and turns
      // it into NaN.
      Value zero = arith::ConstantOp::create(
          rewriter, loc, rewriter.getZeroAttr(scale32.getType()));
      scale32 = cast<TypedValue<RankedTensorType>>(
          math::FmaOp::create(rewriter, loc, scale32, zero, scale32)
              .getResult());
    }
    scale32 = broadcastScale(rewriter, op, scale32, kDim, vType.getEncoding());

    Value scaled = arith::MulFOp::create(rewriter, loc, v32, scale32);
    return cast<TypedValue<RankedTensorType>>(
        arith::TruncFOp::create(rewriter, loc, vType, scaled).getResult());
  }
};

} // namespace

namespace mlir::triton::gpu::intel {

void populateDecomposeScaledBlockedPatterns(RewritePatternSet &patterns,
                                            int benefit) {
  patterns.add<DecomposeScaledBlockedIntel>(patterns.getContext(), benefit);
}

} // namespace mlir::triton::gpu::intel
