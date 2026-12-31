#pragma once
// What the fork's triton-opt registers (bin/RegisterTritonDialects.h),
// restricted to core and the Intel backend: core's dialects and passes come
// from libtriton, the Intel ones (and the Intel test passes) from the backend's
// own registration function, which the fork's triton-opt calls as well.
// The Intel lit inputs also use proton.record; no profiler is needed to parse
// it.
#include "intel/include/RegisterIntelDialects.h"
#include "proton/Dialect/include/Dialect/Proton/IR/Dialect.h"

#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Gluon/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
// Not "triton/Dialect/TritonGPU/Transforms/Passes.h": it includes the NVIDIA
// backend's nvidia/include/Dialect/NVWS/IR/Dialect.h, which the core wheel does
// not ship. The generated pass declarations and registration it wraps are
// self-contained.
namespace mlir::triton::gpu {
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Target/LLVMIR/Passes.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/InitAllPasses.h"

inline void registerIntelDialects(mlir::DialectRegistry &registry) {
  mlir::registerAllPasses();
  // core
  mlir::triton::registerTritonPasses();
  mlir::triton::gpu::registerTritonGPUPasses();
  mlir::triton::instrument::registerTritonInstrumentPasses();
  mlir::triton::gluon::registerGluonPasses();
  mlir::triton::registerConvertTritonToTritonGPUPass();
  mlir::triton::registerRelayoutTritonGPUPass();
  mlir::triton::gpu::registerAllocateSharedMemoryPass();
  mlir::triton::gpu::registerTritonGPUAllocateWarpGroups();
  mlir::triton::gpu::registerTritonGPUGlobalScratchAllocationPass();
  mlir::triton::gpu::registerCanonicalizeLLVMIR();
  mlir::registerLLVMDIScope();
  mlir::registerLLVMDILocalVariable();
  // the Intel backend and its test passes
  mlir::triton::intel::registerIntelDialectsAndPasses(registry);

  mlir::LLVM::registerInlinerInterface(registry);
  mlir::ub::registerConvertUBToLLVMInterface(registry);
  mlir::registerConvertMathToLLVMInterface(registry);
  mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
  mlir::arith::registerConvertArithToLLVMInterface(registry);

  registry.insert<mlir::triton::TritonDialect, mlir::cf::ControlFlowDialect,
                  mlir::triton::proton::ProtonDialect,
                  mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect,
                  mlir::triton::gpu::TritonGPUDialect,
                  mlir::triton::instrument::TritonInstrumentDialect,
                  mlir::math::MathDialect, mlir::arith::ArithDialect,
                  mlir::scf::SCFDialect, mlir::gpu::GPUDialect,
                  mlir::LLVM::LLVMDialect, mlir::triton::gluon::GluonDialect>();
}
