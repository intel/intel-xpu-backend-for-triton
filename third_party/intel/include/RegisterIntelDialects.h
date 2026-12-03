#pragma once
// The Intel backend's dialects and passes, including its test passes
// (intel/test/lib), for the mlir-opt style drivers that run its lit tests:
// core's triton-opt (bin/RegisterTritonDialects.cpp) and a driver built against
// an installed core. Link TritonIntelTestAnalysis for the test passes.
#include "intel/include/Dialect/Triton/Transforms/Passes.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/GPUToTritonGEN/Passes.h"
#include "intel/include/TritonAnnotateModule/Passes.h"
#include "intel/include/TritonGENToLLVM/Passes.h"
#include "intel/include/TritonGENToSPIRV/Passes.h"
#include "intel/include/TritonIntelGPUToLLVM/Passes.h"

#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/IR/DialectRegistry.h"

namespace mlir::test {
namespace intel {
void registerTestAxisInfoPass();
void registerTestRangeAnalysisPass();
void registerTestSymbolicBoundsPass();
void registerTestStrideInfoPass();
} // namespace intel
void registerTestLivenessPass();
void registerTestRegisterPressurePass();
} // namespace mlir::test

namespace mlir::triton::intel {

inline void registerIntelDialectsAndPasses(mlir::DialectRegistry &registry) {
  mlir::test::intel::registerTestAxisInfoPass();
  mlir::test::intel::registerTestRangeAnalysisPass();
  mlir::test::intel::registerTestSymbolicBoundsPass();
  mlir::test::intel::registerTestStrideInfoPass();
  mlir::test::registerTestLivenessPass();
  mlir::test::registerTestRegisterPressurePass();

  mlir::triton::intel::registerTritonIntelDescriptorVersioning();
  mlir::triton::intel::registerTritonIntelFuseReshape();
  mlir::triton::intel::registerTritonIntelRemoveMasks();
  mlir::triton::intel::registerTritonIntelStrideVersioning();
  mlir::triton::intel::registerTritonIntelSimplifySignedArithmetic();
  mlir::triton::intel::registerTritonRewriteTensorDescriptorToPointer();
  mlir::triton::intel::registerTritonIntelGPUFoldTrueCmpI();
  mlir::triton::intel::registerTritonIntelGPUPrepareIfCombining();
  mlir::triton::intel::registerTritonIntelReassociateDotScale();
  mlir::triton::intel::registerTritonIntelOptimizeLoadMasks();
  mlir::triton::intel::registerTritonIntelLoopInvariantCodeMotion();
  mlir::triton::gpu::intel::registerTritonAnnotateModulePass();
  mlir::triton::gpu::intel::registerTritonIntelGPUPasses();
  mlir::triton::gpu::intel::registerTritonIntelGPUToLLVMPasses();
  mlir::triton::registerConvertGPUToTritonGEN();
  mlir::triton::registerConvertTritonGENToLLVM();
  mlir::triton::registerTritonGENToLLVMPasses();
  mlir::triton::registerTritonGENToSPIRVPasses();

  registry.insert<mlir::triton::gpu::intel::TritonIntelGPUDialect,
                  mlir::triton::TritonGEN::TritonGENDialect,
                  mlir::spirv::SPIRVDialect>();
}

} // namespace mlir::triton::intel
