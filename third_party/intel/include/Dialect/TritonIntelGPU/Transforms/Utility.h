//===- Utility.h - Triton Intel GPU utilities -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_DIALECT_TRITONINTELGPU_TRANSFORMS_UTILITY_H
#define TRITON_DIALECT_TRITONINTELGPU_TRANSFORMS_UTILITY_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Tools/LinearLayout.h"

#include "intel/include/Dialect/TritonIntelGPU/IR/Attributes.h"

namespace mlir {
class ConversionPatternRewriter;
}

namespace mlir::triton {
class DescriptorLoadOp;
}

namespace mlir::triton::gpu::intel {

class RegisterPressureAnalysis;

// If the given type is a pointer of tensors, return the pointee type.
// Otherwise, attempt to cast the given type to a ranked tensor and return the
// dynamic cast result.
RankedTensorType getRankedTensorType(Type type);

// Check if given value is provably divisible by the divisor. Returns false for
// a non-positive divisor.
bool isDivisible(Value value, int64_t divisor);

// Infers the encoding of the source of op given the result encoding.
Attribute inferSrcEncoding(Operation *op, Attribute encoding);

/// Convert gather/scatter x offsets to the dim-1 slice of `valueType`.
Value buildConvertedXOffsets(OpBuilder &builder, Location loc, Value xOffsets,
                             RankedTensorType valueType);

// One sub-group block write: element i of lane l stores register regs[i]
// at tile (row, col + l + i * threadsPerWarp), for warp 0, block 0.
struct ScatterBlockWriteRun {
  SmallVector<unsigned> regs;
  int32_t row;
  int32_t col;
};

// nullopt unless rank 2, 16- or 32-bit elements, tpw * elemBytes >= 16,
// lane bases exactly {0,1},{0,2},...,{0,tpw/2}, and
// isPermutationMatrixLayout. Covers every canonical register exactly once.
// Canonical means no free-variable bit. Each row's chains of columns tpw apart
// are cut greedily into runs of 8, 4, 2, 1. srcTy needs a distributed encoding.
std::optional<SmallVector<ScatterBlockWriteRun>>
getScatterBlockWriteRuns(RankedTensorType srcTy);

// Retuns true if the operation is an expensive load or store operation.
bool isExpensiveLoadOrStore(Operation *op);

// Whether the kernel of `op` can end up with 512 GRFs per thread: the target
// has that mode, and the kernel no more than 32 warps (a larger mode cannot
// launch more).
bool canRunWith512GRFs(Operation *op);

// The target-neutral cache hints carried by a Triton memory operation.
struct CachePolicy {
  CacheModifier cacheModifier = CacheModifier::NONE;
  EvictionPolicy evictionPolicy = EvictionPolicy::NORMAL;
};

// Decodes the optional `cachePolicy` attribute of a Triton memory operation.
// Cache policies defined by another target carry no meaning for Intel GPUs, so
// they decode to the hardware default.
CachePolicy getCachePolicy(Attribute cachePolicy);

// Returns true if `op` is a load that must read memory afresh, as a poll of a
// flag set by another work-group does: it is volatile or has the `.cv` cache
// modifier.
bool isVolatileOrCVLoad(Operation *op);

// Returns true if the tensor type has a dot dpas encoding.
bool hasDotDpasEncoding(RankedTensorType tensorType);

// Returns true if the tensor type has a dpas encoding.
bool hasDpasEncoding(RankedTensorType tensorType);

// Returns the dot encoding of the tensor type or std::nullopt.
std::optional<DotOperandEncodingAttr>
getDotEncoding(RankedTensorType tensorType);

// Get backward slice of tensor values starting from the root node along with
// encoding propagation. The traversal stops at an operand for which
// `getExistingConversion` returns an existing converted value.
LogicalResult getConvertBackwardSlice(
    OpOperand &root, SetVector<Value> &slice, Attribute rootEncoding,
    DenseMap<Value, Attribute> &layout,
    std::function<bool(Operation *)> stopPropagation = nullptr,
    std::function<Value(OpOperand &, Attribute)> getExistingConversion =
        nullptr);

LLVM::LLVMFuncOp lookupOrCreateSPIRVFn(Operation *symbolTable, StringRef name,
                                       ArrayRef<Type> paramTypes,
                                       Type resultType);

LLVM::CallOp createSPIRVBuiltinCall(Location loc,
                                    ConversionPatternRewriter &rewriter,
                                    LLVM::LLVMFuncOp func, ValueRange args);

SmallVector<unsigned> calculateDPASInstShapeA(unsigned repeatCount,
                                              unsigned systolicDepth,
                                              unsigned opsPerChannel);

SmallVector<unsigned> calculateDPASInstShapeB(unsigned systolicDepth,
                                              unsigned opsPerChannel,
                                              unsigned executionSize);

SmallVector<unsigned> calculateDPASInstShapeC(unsigned repeatCount,
                                              unsigned executionSize);

SmallVector<unsigned> calculateShapeA(unsigned repeatCount,
                                      unsigned systolicDepth,
                                      unsigned opsPerChannel,
                                      ArrayRef<unsigned> repCluster);

SmallVector<unsigned> calculateShapeB(unsigned systolicDepth,
                                      unsigned opsPerChannel,
                                      unsigned executionSize,
                                      ArrayRef<unsigned> repCluster);

SmallVector<unsigned> calculateShapeC(unsigned repeatCount,
                                      unsigned executionSize,
                                      ArrayRef<unsigned> repCluster);

SmallVector<unsigned> calculateWarpsPerTile(unsigned capRepeatCount,
                                            unsigned capExecutionSize,
                                            const ArrayRef<int64_t> shape,
                                            unsigned numWarps);

SmallVector<unsigned>
calculateRepCluster(const DpasEncodingAttr::DPASCapability &dpasCap,
                    unsigned opsPerChan, ArrayRef<int64_t> retShape,
                    unsigned threadsPerWarp, unsigned a_bitwidth, bool is_FP8,
                    ArrayRef<int64_t> a_shape, ArrayRef<int64_t> b_shape,
                    ArrayRef<unsigned> warpsPerTile);

SmallVector<int64_t>
calculateDPASRepetitions(ArrayRef<int64_t> shape, DpasEncodingAttr::OpIdx opIdx,
                         ArrayRef<unsigned> warpsPerCTA,
                         ArrayRef<unsigned> repCluster, unsigned repeatCount,
                         unsigned systolicDepth, unsigned executionSize,
                         unsigned opsPerChannel);

// Returns true if `op` or an op nested in it may write memory. Unknown effects
// count as writes (TritonGPUReorderInstructions treats them as none). L2Cache
// writes are ignored: prefetches declare them only to survive CSE/DCE. Shared
// memory writes are ignored if `ignoreSharedMemory`.
bool mayWriteMemory(Operation *op, bool ignoreSharedMemory = false);

/// The operation ReduceVariableLiveness's in-loop sink moves \p loadOp before,
/// or null when that pass keeps \p loadOp in place, as it decides from
/// \p analysis (defined in ReduceVariableLiveness.cpp).
Operation *getInLoopSinkTarget(triton::DescriptorLoadOp loadOp,
                               const RegisterPressureAnalysis &analysis,
                               unsigned perLaneGRFBudget);

// The layout of the packed mxfp4 B operand of a bf16 or fp16 x mxfp4
// tt.dot_scaled emulated with DPAS of the 16-bit type: that of the 16-bit B
// operand \p dotEnc of the unpacked shape, whose two values of a byte
// (consecutive along K) are consecutive registers of a lane, with that register
// bit divided out. \p packedShape: the shape of the packed operand, [K / 2, N].
std::optional<LinearLayout>
getEmulatedMixedFp4OperandLayout(ArrayRef<int64_t> packedShape,
                                 DotOperandEncodingAttr dotEnc);

} // namespace mlir::triton::gpu::intel

#endif // TRITON_DIALECT_TRITONINTELGPU_TRANSFORMS_UTILITY_H
