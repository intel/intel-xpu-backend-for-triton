#include "intel/include/Dialect/TritonGEN/IR/TritonGENMemorySpace.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

using namespace mlir;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUREWRITESTACKPTR
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

namespace {

struct TritonIntelGPURewriteStackPtrPass
    : public triton::gpu::intel::impl::TritonIntelGPURewriteStackPtrBase<
          TritonIntelGPURewriteStackPtrPass> {
public:
  using triton::gpu::intel::impl::TritonIntelGPURewriteStackPtrBase<
      TritonIntelGPURewriteStackPtrPass>::TritonIntelGPURewriteStackPtrBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();
    LLVM::LLVMPointerType ptrTy =
        ptr_ty(ctx, mlir::triton::TritonGEN::TritonGENMemorySpace::kWorkgroup);

    auto globalSmem = mod.lookupSymbol<LLVM::GlobalOp>("global_smem");
    if (!globalSmem) {
      return;
    }

    // The allocation strategy is encoded in `global_smem` (see
    // `initSharedMemory` in the TritonIntelGPU to LLVM conversion): with
    // internal linkage the shared memory is allocated statically in the module,
    // so `addressof @global_smem` is already a valid base and kernels need no
    // extra argument. With external linkage the base is allocated by the
    // runtime and passed in as a trailing argument, appended here.
    const bool dynamicSharedMemory =
        globalSmem.getLinkage() == LLVM::Linkage::External;

    // Kernels not using shared memory keep an unused zero sized `global_smem`,
    // which cannot be materialized in SPIR-V: poison its uses instead. A module
    // without `ttg.shared` (the conversion pass run standalone, without
    // `intel-allocate-shared-memory`) has an unknown shared memory size, which
    // the conversion lowers as a dynamic allocation: append the argument.
    auto sharedAttr = mod->getAttrOfType<IntegerAttr>("ttg.shared");
    bool usePoison = sharedAttr && sharedAttr.getInt() == 0;

    if (!dynamicSharedMemory && !usePoison)
      return;

    CallGraph<Allocation> allocation(mod);

    // 1: Process function arguments for root functions
    if (!usePoison) {
      for (auto &root : allocation.getRoots()) {
        insertFuncArguments(root, ptrTy);
      }
    }

    // 2: Collect all AddressOfOp that need updating
    SmallVector<LLVM::AddressOfOp> addressOps;
    mod.walk([&](LLVM::AddressOfOp addressOp) {
      if (addressOp.getGlobalName() != "global_smem")
        return;
      if (usePoison) {
        addressOps.push_back(addressOp);
      } else {
        auto funcOp = addressOp->getParentOfType<FunctionOpInterface>();
        if (funcOp && allocation.isRoot(funcOp)) {
          addressOps.push_back(addressOp);
        }
      }
    });

    // 3: Update collected AddressOfOp
    OpBuilder builder(ctx);
    for (LLVM::AddressOfOp addressOp : addressOps) {
      builder.setInsertionPoint(addressOp);
      Value newValue;
      if (usePoison) {
        newValue = LLVM::PoisonOp::create(builder, addressOp.getLoc(), ptrTy);
      } else {
        auto funcOp = addressOp->getParentOfType<FunctionOpInterface>();
        assert(funcOp && "AddressOfOp must be inside a function");
        newValue = funcOp.getArgument(funcOp.getNumArguments() - 1);
      }
      addressOp.replaceAllUsesWith(newValue);
      addressOp.erase();
    }
  }

private:
  void insertFuncArguments(FunctionOpInterface funcOp,
                           LLVM::LLVMPointerType ptrTy) {
    auto oldFuncType =
        dyn_cast<LLVM::LLVMFunctionType>(funcOp.getFunctionType());
    Type resultType = oldFuncType.getReturnType();
    SmallVector<Type> newArgTypes(oldFuncType.getParams().begin(),
                                  oldFuncType.getParams().end());
    newArgTypes.push_back(ptrTy);
    auto newFuncType = LLVM::LLVMFunctionType::get(resultType, newArgTypes);
    funcOp.setType(newFuncType);
    auto llvmFunc = cast<LLVM::LLVMFuncOp>(funcOp.getOperation());
    Block &entryBlock = llvmFunc.getBody().front();
    entryBlock.addArgument(ptrTy, funcOp.getLoc());
  }
};

} // anonymous namespace
