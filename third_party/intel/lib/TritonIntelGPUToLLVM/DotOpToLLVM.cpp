#include "PatternTritonGPUOpToLLVM.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;

using ::mlir::triton::gpu::getShapePerCTA;
using ::mlir::triton::gpu::isPermutationMatrixLayout;
using ::mlir::triton::gpu::toLinearLayout;
using ::mlir::triton::gpu::intel::DpasEncodingAttr;

namespace fma_details {
template <typename OpTy>
LogicalResult convertDPAS(OpTy op, typename OpTy::Adaptor adaptor,
                          TritonIntelGPUToLLVMTypeConverter *typeConverter,
                          ConversionPatternRewriter &rewriter);
LogicalResult convertIntegerFMADot(triton::DotOp op,
                                   triton::DotOp::Adaptor adaptor,
                                   const LLVMTypeConverter *typeConverter,
                                   ConversionPatternRewriter &rewriter);
} // namespace fma_details

namespace {
struct DotOpConversion : public ConvertTritonGPUOpToLLVMPattern<triton::DotOp> {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::DotOp>::ConvertTritonGPUOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    // D = A * B + C
    Value A = op.getA();
    Value D = op.getResult();

    auto DTensorTy = cast<RankedTensorType>(D.getType());
    if (!isPermutationMatrixLayout(
            toLinearLayout(DTensorTy.getShape(), DTensorTy.getEncoding())))
      return rewriter.notifyMatchFailure(
          op,
          "DotOp result encoding must have a permutation-matrix linear layout");

    // Here we assume the DotOp's operands always comes from shared memory.
    auto AShapePerCTA = getShapePerCTA(A.getType());
    size_t reduceAxis = 1;
    unsigned K = AShapePerCTA[reduceAxis];
    bool isOuter = K == 1;

    if (!isOuter && isa<DpasEncodingAttr>(DTensorTy.getEncoding())) {
      return fma_details::convertDPAS(op, adaptor, getTypeConverter(),
                                      rewriter);
    }

    if (isa<BlockedEncodingAttr>(DTensorTy.getEncoding())) {
      // On the LTS driver, lower integer dots to dp4a rather than to a mul/add
      // chain: LTS IGC folds such a chain back into a dp4a and mis-pairs its
      // two operands (intel/intel-xpu-backend-for-triton#7854). Rolling IGC
      // (2.42+) fixes the fold, so the generic lowering is used there.
      bool isLTS = op->getParentOfType<ModuleOp>()->hasAttr(
          triton::gpu::intel::TritonIntelGPUDialect::getIsLTSAttrName());
      if (isLTS && isa<IntegerType>(DTensorTy.getElementType()))
        return fma_details::convertIntegerFMADot(op, adaptor,
                                                 getTypeConverter(), rewriter);
      return convertFMADot(op, adaptor, getTypeConverter(), rewriter);
    }

    llvm::report_fatal_error(
        "Unsupported DotOp found when converting TritonGPU to LLVM.");
  }
};

struct DotScaledOpConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::DotScaledOp> {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::DotScaledOp>::ConvertTritonGPUOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::DotScaledOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value D = op.getResult();
    if (isa<DpasEncodingAttr>(
            cast<RankedTensorType>(D.getType()).getEncoding())) {
      return fma_details::convertDPAS(op, adaptor, getTypeConverter(),
                                      rewriter);
    }

    llvm::report_fatal_error(
        "Unsupported DotScaledOp found when converting TritonGPU to LLVM.");
  }
};

/// Lowers the FPSan byte dot to an int8 DPAS.
struct FpSanDotI8OpConversion
    : public ConvertTritonGPUOpToLLVMPattern<triton::instrument::DotI8Op> {
  using ConvertTritonGPUOpToLLVMPattern<
      triton::instrument::DotI8Op>::ConvertTritonGPUOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::instrument::DotI8Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dTy = op.getD().getType();
    if (!isa<DpasEncodingAttr>(dTy.getEncoding()) ||
        !isPermutationMatrixLayout(
            toLinearLayout(dTy.getShape(), dTy.getEncoding())))
      return rewriter.notifyMatchFailure(
          op, "integer dot requires a DPAS layout with a permutation-matrix "
              "linear layout");
    return fma_details::convertDPAS(op, adaptor, getTypeConverter(), rewriter);
  }
};
} // namespace

void mlir::triton::intel::populateDotOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<DotOpConversion, DotScaledOpConversion, FpSanDotI8OpConversion>(
      typeConverter, benefit);
}
