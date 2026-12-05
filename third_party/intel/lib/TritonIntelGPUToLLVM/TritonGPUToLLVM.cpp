#include "PipelineManager.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#include "intel/include/Analysis/AxisInfoExt.h"
#include "intel/include/Analysis/StrideInfo.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/GPUToTritonGEN/GPUToTritonGENPass.h"
#include "intel/include/TritonGENToLLVM/TritonGENToLLVMPass.h"

#include "intel/include/Analysis/Allocation.h"
#include "intel/include/Analysis/Membar.h"
#include "intel/include/Analysis/MembarAnalysis.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_CONVERTTRITONINTELGPUTOLLVM
#include "intel/include/TritonIntelGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

using namespace mlir;

namespace {

// Returns the value `assumeOp` proves non-negative (`x >= 0`, `x > -1`,
// `0 <= x` or `-1 < x`), or a null Value for any other kind of assumption.
static Value getNonNegativeValue(LLVM::AssumeOp assumeOp) {
  auto cmp = assumeOp.getCond().getDefiningOp<LLVM::ICmpOp>();
  if (!cmp)
    return {};
  auto isConst = [](Value v, int64_t c) {
    APInt val;
    return matchPattern(v, m_ConstantInt(&val)) && val.getSExtValue() == c;
  };
  Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
  switch (cmp.getPredicate()) {
  case LLVM::ICmpPredicate::sge:
    return isConst(rhs, 0) ? lhs : Value();
  case LLVM::ICmpPredicate::sgt:
    return isConst(rhs, -1) ? lhs : Value();
  case LLVM::ICmpPredicate::sle:
    return isConst(lhs, 0) ? rhs : Value();
  case LLVM::ICmpPredicate::slt:
    return isConst(lhs, -1) ? rhs : Value();
  default:
    return {};
  }
}

// Returns true if `v` reaches an `urem`/`srem`, following block arguments.
static bool feedsRemainder(Value v) {
  SmallVector<Value> work{v};
  // Deduplicate values, not operations: a branch can forward several values
  // derived from `v`, and each of them has to be followed.
  DenseSet<Value> visited{v};
  auto push = [&](Value next) {
    if (visited.insert(next).second)
      work.push_back(next);
  };
  // Bound the walk: this is a heuristic, not an analysis.
  while (!work.empty() && visited.size() < 256) {
    Value cur = work.pop_back_val();
    for (OpOperand &use : cur.getUses()) {
      Operation *user = use.getOwner();
      if (isa<LLVM::URemOp, LLVM::SRemOp>(user))
        return true;
      if (isa<LLVM::AssumeOp>(user))
        continue;
      if (auto br = dyn_cast<BranchOpInterface>(user)) {
        for (unsigned i = 0; i < user->getNumSuccessors(); ++i) {
          SuccessorOperands succOps = br.getSuccessorOperands(i);
          for (unsigned j = 0; j < succOps.size(); ++j)
            if (succOps[j] == cur)
              push(user->getSuccessor(i)->getArgument(
                  succOps.getProducedOperandCount() + j));
        }
        continue;
      }
      for (Value res : user->getResults())
        push(res);
    }
  }
  return false;
}

// `tl.assume` facts are consumed by the Triton passes and the lowering. Once
// they reach LLVM, a non-negativity fact on an index that feeds a remainder
// lets O3 turn `srem` into `urem` and fold `urem(pid * N + i, N)` to `i`. That
// collapses the kernel into a single basic block, which IGC on Xe2 schedules
// incorrectly (issue #9084). Drop exactly those assumes and keep the rest.
//
// FIXME: workaround for an IGC (Xe2 SWSB) scheduling bug, see #9084. Remove
// once IGC is fixed.
static void dropNonNegativeAssumesFeedingRemainders(ModuleOp mod) {
  mod.walk([](LLVM::AssumeOp assumeOp) {
    Value v = getNonNegativeValue(assumeOp);
    if (v && feedsRemainder(v))
      assumeOp.erase();
  });
}

/// Returns true if the module allocates shared memory with a partitioned
/// layout, i.e. one base pointer per physical shared memory partition.
bool hasPartitionedSharedMemory(ModuleOp mod) {
  auto isPartitioned = [](Type ty) {
    auto memDescTy = dyn_cast<triton::gpu::MemDescType>(ty);
    return memDescTy && isa<triton::gpu::PartitionedSharedEncodingAttr>(
                            memDescTy.getEncoding());
  };
  WalkResult res = mod.walk([&](Operation *op) {
    if (llvm::any_of(op->getResultTypes(), isPartitioned) ||
        llvm::any_of(op->getOperandTypes(), isPartitioned))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return res.wasInterrupted();
}

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<index::IndexDialect>();
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<triton::TritonGEN::TritonGENDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addIllegalDialect<triton::gpu::TritonGPUDialect>();
    addIllegalDialect<triton::gpu::intel::TritonIntelGPUDialect>();
    addIllegalDialect<mlir::gpu::GPUDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
    addDynamicallyLegalOp<LLVM::CallOp>([](LLVM::CallOp op) {
      return op.getCConv() == triton::gpu::intel::getRequiredCConv(op);
    });
  }
};

struct ConvertTritonGPUToLLVM
    : public triton::gpu::intel::impl::ConvertTritonIntelGPUToLLVMBase<
          ConvertTritonGPUToLLVM> {
  using ConvertTritonIntelGPUToLLVMBase::ConvertTritonIntelGPUToLLVMBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, TritonGEN::TritonGENDialect,
                    spirv::SPIRVDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    // Undo the bf16 emulation of {s,u}itofp, which rounds twice through f32.
    RewritePatternSet truncPatterns(context);
    arith::TruncFOp::getCanonicalizationPatterns(truncPatterns, context);
    walkAndApplyPatterns(mod, std::move(truncPatterns));

    mlir::triton::intel::TritonGPUToLLVMPipelineManager pipelineManager(
        mod, context);
    mlir::LowerToLLVMOptions option(context);
    auto targetInfo = mlir::triton::intel::createTargetInfo(mod);
    TritonIntelGPUToLLVMTypeConverter typeConverter(context, option,
                                                    *targetInfo);
    TritonLLVMConversionTarget convTarget(*context);
    int numWarps = triton::gpu::lookupNumWarps(mod);
    int numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);
    int threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);

    // Allocate shared memory and set barrier
    ModuleAllocation allocation(
        mod, ::mlir::triton::intel::allocationAnalysisScratchSizeFn);
    mlir::triton::intel::ModuleMembarAnalysis(allocation,
                                              ::mlir::intel::membarFilter)
        .run();

    // A gpu-scope release does not evict L1 lines that a store wrote back on
    // request, because IGC derives the evict from the default store policy
    // alone (EmitPass::emitMemoryFence). So 2D block stores are only written
    // back in modules that cannot hand data to another work-group. The check
    // is deliberately broad: consumer-side ops count too, which also keeps racy
    // hand-offs through plain stores working; LowerTo2DBlockLoad leaves the
    // volatile and `.cv` loads in place for it. Ops the check cannot see into
    // count as well: inline asm and impure extern calls. `.cg` loads do not:
    // AnnotateCacheControl puts that modifier on ordinary loads. The check
    // covers the whole module and runs before this pass converts anything,
    // since a noinline callee is a separate function here. Where write-back is
    // not allowed this strips the module attribute, which the 2D block-store
    // patterns read.
    // TODO: only releases at gpu scope or wider can publish data.
    StringRef l1WriteBackAttr = triton::gpu::intel::TritonIntelGPUDialect::
        getStoreL1WriteBackAttrName();
    if (!mod->hasAttrOfType<UnitAttr>(l1WriteBackAttr) ||
        mod.walk([](Operation *op) {
             if (isa<triton::AtomicOpInterface, triton::AtomicPollOp,
                     triton::ElementwiseInlineAsmOp, triton::gpu::InlineAsmOp>(
                     op) ||
                 triton::gpu::intel::isVolatileOrCVLoad(op))
               return WalkResult::interrupt();
             if (auto ext = dyn_cast<triton::ExternElementwiseOp>(op))
               return ext.getPure() ? WalkResult::advance()
                                    : WalkResult::interrupt();
             return WalkResult::advance();
           })
            .wasInterrupted())
      mod->removeAttr(l1WriteBackAttr);

    // Lower functions
    {
      mlir::LowerToLLVMOptions option(context);
      TritonIntelGPUToLLVMTypeConverter typeConverter(context, option,
                                                      *targetInfo);
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      pipelineManager.populateFunctionConversionPatterns(
          funcPatterns, typeConverter, numWarps, *targetInfo);

      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    // initSharedMemory is run before the conversion of call and ret ops,
    // because the call op has to know the shared memory base address of each
    // function
    initSharedMemory(typeConverter);

    // Convert call and ret ops
    {
      mlir::LowerToLLVMOptions option(context);
      TritonIntelGPUToLLVMTypeConverter typeConverter(context, option,
                                                      *targetInfo);
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    mlir::triton::intel::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
    mlir::triton::intel::ModuleStrideAnalysis strideAnalysis(mod,
                                                             axisInfoAnalysis);
    OpBuilder::InsertPoint indexInsertPoint;

    RewritePatternSet patterns(context);
    int benefit = patternBenefitPrioritizeOverLLVMConversions;
    pipelineManager.populateConversionPatterns(patterns, axisInfoAnalysis,
                                               strideAnalysis, typeConverter,
                                               *targetInfo, benefit);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();

    fixUpLoopAnnotation(mod);

    dropNonNegativeAssumesFeedingRemainders(mod);

    mod.walk([&](LLVM::LLVMFuncOp funcOp) {
      for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
        funcOp.removeArgAttr(i, "tt.divisibility");
        funcOp.removeArgAttr(i, "tt.constancy");
        funcOp.removeArgAttr(i, "tt.contiguity");
      }
    });
  }

private:
  void initSharedMemory(LLVMTypeConverter &typeConverter) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto ctx = mod.getContext();
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));

    // Shared memory is allocated statically: `global_smem` is an internal
    // array sized after `ttg.shared` (a compile time constant computed by the
    // `intel-allocate-shared-memory` pass), which the Level Zero runtime
    // allocates directly from the module. No kernel argument is needed.
    //
    // Fall back to a dynamic allocation (size 0, external linkage, base passed
    // in as a kernel argument by `tritonintelgpu-rewrite-stack-ptr`) when:
    //  - requested explicitly via `dynamic-shared-memory`,
    //  - `ttg.shared` is missing, so the size is unknown - in the compilation
    //    pipeline `intel-allocate-shared-memory` always sets it, so this only
    //    happens when this pass is run standalone (e.g. in lit tests),
    //  - the module uses partitioned shared memory: its per-partition bases
    //    would become constants, which LLVM folds into an `extractelement` from
    //    a constant vector of pointers - not expressible in SPIR-V without the
    //    SPV_INTEL_masked_gather_scatter extension (rejected by the driver).
    auto sharedAttr = mod->getAttrOfType<IntegerAttr>("ttg.shared");
    bool useDynamic =
        dynamicSharedMemory || !sharedAttr || hasPartitionedSharedMemory(mod);
    int64_t sharedMemSize = useDynamic ? 0 : sharedAttr.getInt();

    // Ask for 16B alignment on global_smem because that's the largest we should
    // ever need (4xi32).
    auto arrayTy = LLVM::LLVMArrayType::get(elemTy, sharedMemSize);
    auto global = LLVM::GlobalOp::create(
        b, loc, arrayTy, /*isConstant=*/false,
        useDynamic ? LLVM::Linkage::External : LLVM::Linkage::Internal,
        "global_smem", /*value=*/Attribute(), /*alignment=*/16,
        // Add ROCm support.
        static_cast<unsigned>(TritonGEN::TritonGENMemorySpace::kWorkgroup));
  }
};

} // anonymous namespace
