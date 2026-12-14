//===- TargetInfo.cpp - Target dependent information ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "intel/include/TritonIntelGPUToLLVM/TargetInfo.h"
#include "Dialect/TritonIntelGPU/IR/Utils.h"
#include "SPIRVTargetInfo.h"
#include "Utility.h"
#include "Utils/LLVMIntr.h"
#include "Utils/Mangling.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENMemorySpace.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "llvm/Support/ErrorHandling.h"

#include <limits>
#include <numeric>

#if defined(_MSC_VER) && !defined(__clang__)
// from https://gist.github.com/pps83/3210a2f980fd02bb2ba2e5a1fc4a2ef0
#include <intrin.h>

static int __builtin_ctz(unsigned x) {
  unsigned long r;
  _BitScanForward(&r, x);
  return static_cast<int>(r);
}
#endif

using namespace mlir;

namespace mlir::triton::intel {

bool TargetInfo::supportMaximumMinimum() const { return false; }
Value TargetInfo::ballot(RewriterBase &rewriter, Location loc, Type type,
                         Value cmp) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Emulate vote.ballot.sync behavior using shift, shuffle, and or.
  // TODO: check for more efficient solution.
  auto mod = rewriter.getBlock()->getParent()->getParentOfType<ModuleOp>();
  Value threadId = getThreadId(rewriter, loc);
  int numThreadPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  Value laneId = b.and_(threadId, b.i32_val(numThreadPerWarp - 1));
  // No call takes more than one argument that creates an op, so that the order
  // of the ops does not depend on the order in which C++ evaluates arguments.
  Value zero = b.i32_val(0);
  Value one = b.i32_val(1);
  Value bit = b.select(cmp, one, zero);
  Value reduced_val = b.shl(bit, laneId);
  for (int offs = 1; offs < numThreadPerWarp; offs = offs << 1) {
    Value other_val = LLVM::intel::shuffleXor(loc, rewriter, reduced_val, offs);
    reduced_val = b.or_(reduced_val, other_val);
  }
  return reduced_val;
}

Value TargetInfo::getGlobalTimer(RewriterBase &rewriter, Location loc) const {
  // There is no real time counter, so count core clock cycles instead.
  auto mod = rewriter.getBlock()->getParent()->getParentOfType<ModuleOp>();
  auto clockRateAttr = mod->getAttrOfType<IntegerAttr>(
      triton::gpu::intel::TritonIntelGPUDialect::getCoreClockRateAttrName());
  if (!clockRateAttr || clockRateAttr.getInt() <= 0)
    llvm::report_fatal_error(
        Twine("getGlobalTimer needs a positive ") +
        triton::gpu::intel::TritonIntelGPUDialect::getCoreClockRateAttrName() +
        " to report nanoseconds");

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // The LTS driver does not implement the SPIR-V shader clock builtin.
  bool isLTS = mod->hasAttr(
      triton::gpu::intel::TritonIntelGPUDialect::getIsLTSAttrName());
  std::string funcName = isLTS ? "__builtin_IB_read_cycle_counter"
                               : mlir::triton::gpu::intel::mangle(
                                     "__spirv_ReadClockKHR_Rulong", {i32_ty});
  SmallVector<Type> argTypes;
  SmallVector<Value> args;
  if (!isLTS) {
    argTypes.push_back(i32_ty);
    args.push_back(b.i32_val(/*Device=*/1));
  }
  Value ticks = mlir::triton::gpu::intel::createDeviceFunctionCall(
                    rewriter, funcName, /*retType=*/i64_ty, argTypes, args,
                    /*paramAttrs=*/{}, gpu::intel::noUnwindWillReturnAttrs)
                    .getResult();

  // kHz is cycles per millisecond. The rate is nominal and the core clock
  // scales with DVFS, so a downclocked GPU makes a timeout fire late, never
  // early. Reduce by the GCD so the multiplication does not overflow after a
  // few hours of GPU uptime.
  int64_t coreClockRate = clockRateAttr.getInt();
  int64_t nsPerMs = 1000000;
  int64_t g = std::gcd(nsPerMs, coreClockRate);
  // No call takes more than one argument that creates an op, so that the order
  // of the ops does not depend on the order in which C++ evaluates arguments.
  Value den = b.i64_val(coreClockRate / g);
  Value num = b.mul(ticks, b.i64_val(nsPerMs / g));
  return b.udiv(num, den);
}

StringRef TargetInfo::getAtomicSyncScope(MemSyncScope scope) const {
  switch (scope) {
  case MemSyncScope::CTA:
    return "workgroup";
  case MemSyncScope::GPU:
    return "device";
  case MemSyncScope::SYSTEM:
    return {};
  }
  llvm_unreachable("unknown memory synchronization scope");
}

Value TargetInfo::loadRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                              Type valueTy, Value pred,
                              MemSyncScope scope) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto results =
      emitPredicated(rewriter, loc, pred, ValueRange{b.undef(valueTy)}, [&] {
        unsigned alignment = valueTy.getIntOrFloatBitWidth() / 8;
        Value loaded = LLVM::LoadOp::create(
            rewriter, loc, valueTy, ptr, alignment, /*isVolatile=*/false,
            /*isNonTemporal=*/false, /*isInvariant=*/false,
            /*isInvariantGroup=*/false, LLVM::AtomicOrdering::monotonic,
            getAtomicSyncScope(scope));
        return SmallVector<Value>{loaded};
      });
  return results.front();
}

void TargetInfo::storeRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                              Value value, Value pred,
                              MemSyncScope scope) const {
  emitPredicated(rewriter, loc, pred, ValueRange{}, [&] {
    unsigned alignment = value.getType().getIntOrFloatBitWidth() / 8;
    LLVM::StoreOp::create(rewriter, loc, value, ptr, alignment,
                          /*isVolatile=*/false, /*isNonTemporal=*/false,
                          /*isInvariantGroup=*/false,
                          LLVM::AtomicOrdering::monotonic,
                          getAtomicSyncScope(scope));
    return SmallVector<Value>{};
  });
}

void TargetInfo::releaseBeforeAtomicBarrier(Location loc,
                                            RewriterBase &rewriter,
                                            MemSyncScope scope) const {
  LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                        getAtomicSyncScope(scope));
}

void TargetInfo::acquireAfterAtomicBarrier(Location loc,
                                           RewriterBase &rewriter) const {
  LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                        getAtomicSyncScope(MemSyncScope::CTA));
}

void TargetInfo::barrier(Location loc, RewriterBase &rewriter,
                         triton::gpu::AddrSpace targets) const {
  using triton::gpu::AddrSpace;
  bool local = bitEnumContainsAll(targets, AddrSpace::Local);
  bool global = bitEnumContainsAll(targets, AddrSpace::GlobalRead) ||
                bitEnumContainsAll(targets, AddrSpace::GlobalWrite);
  // "All" fences every supported Intel memory domain. Dedicated tensor
  // memory domains have no Intel equivalent.
  if (targets != AddrSpace::All &&
      (bitEnumContainsAll(targets, AddrSpace::TensorRead) ||
       bitEnumContainsAll(targets, AddrSpace::TensorWrite)))
    llvm::report_fatal_error(
        "Tensor memory barriers are not supported on Intel GPU");
  TritonGEN::MemFence fence =
      local
          ? (global ? TritonGEN::MemFence::LOCAL_AND_GLOBAL
                    : TritonGEN::MemFence::LOCAL)
          : (global ? TritonGEN::MemFence::GLOBAL : TritonGEN::MemFence::NONE);
  TritonGEN::BarrierOp::create(rewriter, loc, fence);
}

void TargetInfo::clusterBarrier(Location loc, RewriterBase &rewriter,
                                Operation * /*sourceOp*/) const {
  llvm::report_fatal_error("Cluster barriers are not supported on Intel GPU");
}

void TargetInfo::warpSync(Location loc, RewriterBase &rewriter) const {
  spirv::ControlBarrierOp::create(rewriter, loc, spirv::Scope::Subgroup,
                                  spirv::Scope::Subgroup,
                                  spirv::MemorySemantics::AcquireRelease |
                                      spirv::MemorySemantics::WorkgroupMemory);
}

Value TargetInfo::getClusterCTAId(RewriterBase &rewriter, Location loc) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Clusters of thread blocks aren't supported.
  return b.i32_val(0);
}

// SPIR-V has no vector of pointers without SPV_INTEL_masked_gather_scatter.
// Cast per element: a cast of the whole vector keeps the pointer vector type.
static Value ptrsToInts(RewriterBase &rewriter, Location loc, Value val) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto vecTy = dyn_cast<VectorType>(val.getType());
  if (!vecTy)
    return b.ptrtoint(i64_ty, val);

  Value res = b.undef(vecTy.clone(i64_ty));
  for (int i = 0; i < vecTy.getNumElements(); ++i) {
    Value idx = b.i32_val(i);
    Value elem = b.extract_element(val, idx);
    res = b.insert_element(res, b.ptrtoint(i64_ty, elem), idx);
  }
  return res;
}

static Value intsToPtrs(RewriterBase &rewriter, Location loc, Value val,
                        Type ptrTy) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto vecTy = dyn_cast<VectorType>(ptrTy);
  if (!vecTy)
    return b.inttoptr(ptrTy, val);

  Value res = b.undef(vecTy);
  for (int i = 0; i < vecTy.getNumElements(); ++i) {
    Value idx = b.i32_val(i);
    Value elem = b.extract_element(val, idx);
    res = b.insert_element(res, b.inttoptr(vecTy.getElementType(), elem), idx);
  }
  return res;
}

void TargetInfo::storeDShared(RewriterBase &rewriter, Location loc, Value ptr,
                              Value ctaId, Value val, Value pred,
                              bool mayBeRedundant) const {
  if (isa<LLVM::LLVMPointerType>(getElementTypeOrSelf(val.getType())))
    val = ptrsToInts(rewriter, loc, val);
  LLVM::intel::createPredicatedBlock(rewriter, loc, pred, [&] {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    b.store(val, ptr);
    return ArrayRef<Value>();
  });
}

Value TargetInfo::loadDShared(RewriterBase &rewriter, Location loc, Value ptr,
                              Value ctaId, Type elemTy, Value pred,
                              Operation *localLoadOp) const {
  if (isa<LLVM::LLVMPointerType>(getElementTypeOrSelf(elemTy))) {
    Type loadTy = i64_ty;
    if (auto vecTy = dyn_cast<VectorType>(elemTy))
      loadTy = vecTy.clone(i64_ty);
    Value result =
        loadDShared(rewriter, loc, ptr, ctaId, loadTy, pred, localLoadOp);
    return intsToPtrs(rewriter, loc, result, elemTy);
  }

  assert(cast<mlir::LLVM::LLVMPointerType>(ptr.getType()).getAddressSpace() ==
             3 &&
         "Invalid addr space for loadShared");
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value undef = b.undef(elemTy);
  Block &endBlock = LLVM::intel::createPredicatedBlock(
      rewriter, loc, pred, SmallVector<Value, 1>{undef}, [&] {
        Value ret = b.load(elemTy, ptr);
        return SmallVector<Value, 1>{ret};
      });
  return *endBlock.args_begin();
}

Value TargetInfo::shuffleXor(RewriterBase &rewriter, Location loc, Value val,
                             int i) const {
  return LLVM::intel::shuffleXor(loc, rewriter, val, i);
}

std::pair<Value, Value> TargetInfo::shuffleUp(RewriterBase &rewriter,
                                              Location loc, Value val,
                                              int delta) const {
  // The SPIR-V lowering of `gpu.shuffle` does not compute its `valid` result,
  // so derive the bounds predicate from the lane id.
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // No call takes more than one argument that creates an op, as in ballot.
  Value bound = b.i32_val(delta);
  Value laneId = getLaneId(rewriter, loc);
  Value sourceInBounds = b.icmp_sge(laneId, bound);
  return {LLVM::intel::shuffleUp(loc, rewriter, val, delta), sourceInBounds};
}

std::pair<Value, Value> TargetInfo::shuffleDown(RewriterBase &rewriter,
                                                Location loc, Value val,
                                                int delta) const {
  // As for shuffleUp, derive the bounds predicate from the lane id.
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned warpSize = triton::gpu::lookupThreadsPerWarp(rewriter);
  // No call takes more than one argument that creates an op, as in ballot.
  Value bound = b.i32_val(warpSize - delta);
  Value laneId = getLaneId(rewriter, loc);
  Value sourceInBounds = b.icmp_ult(laneId, bound);
  return {LLVM::intel::shuffleDown(loc, rewriter, val, delta), sourceInBounds};
}

Value TargetInfo::shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                             int i) const {
  return LLVM::intel::shuffleIdx(loc, rewriter, val, i);
}

Value TargetInfo::shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                             Value i) const {
  return LLVM::intel::shuffleIdx(loc, rewriter, val, i);
}

Value TargetInfo::permute(RewriterBase &rewriter, Location loc, Value a,
                          Value b, Value selector) const {
  return LLVM::intel::permute(loc, rewriter, a, b, selector);
}

Value TargetInfo::programId(RewriterBase &rewriter, Location loc,
                            ModuleOp moduleOp, ProgramIDDim axis) const {
  Value blockId =
      ::mlir::gpu::BlockIdOp::create(rewriter, loc, mlir::gpu::Dimension(axis));
  return arith::IndexCastOp::create(rewriter, loc, i32_ty, blockId);
}

bool TargetInfo::warpReduce(RewriterBase &rewriter, Location loc,
                            SmallVector<Value> &acc, triton::ReduceOp op,
                            unsigned reduceLaneIdMask,
                            unsigned /*broadcastLaneIdMask*/) const {
  /**
  The reduceLaneIdMask is the bit map of the bases of the linear layout to be
  reduced within warp. Here is the code pieces of ReduceOpToLLVM.cpp:
  ```
    const auto &laneBases = layout.getBases().lookup(kLane);
    unsigned reduceLaneIdMask = 0;
    for (unsigned bit = 0; bit < laneBases.size(); ++bit) {
      if (laneBases[bit][op.getAxis()] != 0) {
        reduceLaneIdMask |= 1u << bit;
      }
    }
  ```
  For example of warp size=32:
  1. For a 32-lane reduction with interleave 1, the reduce of lanes are [0, 1,
  2, 3, 4, 5, 6, 7, ... 31], and the reduceLaneIdMask is 0b11111.
  2. For a 4-lane reduction with interleave 1, the reduce of lanes are [0, 1, 2,
  3], [4, 5, 6, 7], ... [28, 29, 30 ,31], and the reduceLaneIdMask is 0b00011.
  3. For a 4-lane reduction with interleave 2, the reduce of lanes are [0, 2, 4,
  6], [1, 3, 5, 7], ... [24, 26, 28 ,30], [25, 27, 29 ,31], and the
  reduceLaneIdMask is 0b00110. For other cases there is 0 in the middle of 1's,
  e.g: 0b00101. the reduce of lanes are [0, 1, 4, 5], ..., It is not supported
  by single intrinsic trivially.
  */
  assert(reduceLaneIdMask && "reduceLaneIdMask cannot be 0");
  unsigned tailingZeros = __builtin_ctz(reduceLaneIdMask);
  unsigned interleave = 0x1 << tailingZeros;
  unsigned bitMap = reduceLaneIdMask >> tailingZeros;
  unsigned numLaneToReduce = 1;
  while (bitMap & 0x1) {
    numLaneToReduce <<= 1;
    bitMap >>= 1;
  }
  if (bitMap)
    return false;
  // No horizontal reduce required.
  if (numLaneToReduce == 1)
    return false;
  // Horizontal reduce with interleave stride not supported.
  // TODO: It can be supported.
  if (interleave > 1)
    return false;
  // Check if it is a simple reduce operation supported by
  // TritonGEN::SubGroupReduceOp.
  if (op.getNumOperands() != 1 || op.getNumResults() != 1)
    return false;
  FailureOr<Operation *> reduceOp =
      gpu::intel::matchSingleBinaryCombine(op.getCombineOp());
  if (failed(reduceOp))
    return false;

  auto mod = op->getParentOfType<ModuleOp>();
  unsigned warpSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);

  if (!isSupportedWarpReduceOp(*reduceOp, numLaneToReduce, warpSize))
    return false;

  for (unsigned i = 0; i < acc.size(); ++i) {
    acc[i] = genWarpReduce(rewriter, loc, acc[i], *reduceOp, numLaneToReduce,
                           warpSize);
  }

  return true;
}

bool TargetInfo::warpScan(RewriterBase &rewriter, Location loc,
                          SmallVector<Value> &acc, triton::ScanOp op,
                          unsigned scanDim, unsigned threadStride) const {
  if (!gpu::intel::isSubgroupScanEnabled())
    return false;

  auto mod = op->getParentOfType<ModuleOp>();
  unsigned warpSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);

  // `InclusiveScan` scans the entire sub-group and SPIR-V offers no portable
  // clustered scan, so the axis must occupy every lane. Gate on the
  // unique-data lane count, which discounts broadcast duplicates.
  if (scanDim != warpSize)
    return false;

  // The builtin walks the lanes in lane order. A full-sub-group scan axis
  // implies unit thread stride for every layout `BlockedScanLayout::get`
  // admits today, but gate on it rather than assert, so widening that set
  // cannot silently start scanning the wrong lanes in a release build.
  if (threadStride != 1)
    return false;

  FailureOr<Operation *> combineOp = matchSupportedWarpScanOp(op);
  if (failed(combineOp))
    return false;

  for (Value &value : acc)
    value = genWarpScan(rewriter, loc, value, *combineOp, warpSize);

  return true;
}

void TargetInfo::printf(RewriterBase &rewriter, Value formatStrStart,
                        int /*formatStrByteCount*/, ValueRange args,
                        ArrayRef<bool> isSigned) const {
  emitter.printf(rewriter, formatStrStart, /*formatStrByteCount*/ 0, args,
                 isSigned);
}

void TargetInfo::printf(RewriterBase &rewriter, StringRef msg, ValueRange args,
                        ArrayRef<bool> isSigned) const {
  emitter.printf(rewriter, msg, args, isSigned);
}

void TargetInfo::assertFail(RewriterBase &rewriter, Location loc,
                            StringRef message, StringRef file, StringRef func,
                            int line) const {
  return emitter.assertFail(rewriter, loc, message, file, func, line);
}

void TargetInfo::assertTrap(RewriterBase &rewriter, Location loc) const {
  llvm_unreachable("requiresAssertTrap() is false; no separate trap needed");
}

unsigned TargetInfo::getReductionTreeArity(Operation *combinerOp) const {
  // Sole home of the within-thread fold order: treeReduce degenerates to a left
  // fold once the arity reaches the number of values combined. #6667 needs that
  // fold for TIMM fp16/bf16 accuracy; #6914 restricted it to non-float and
  // sub-32-bit-float types, because left-folding fp32 costs ~1.5e-6 relative
  // error.
  //
  // Classify from the *source* tensor's first element type, not the combiner's
  // own operands: for a multi-operand reduce (argmax) operand 0 of the combiner
  // can be the index, which would left-fold fp32 and reintroduce #6914.
  Type elemTy;
  if (auto reduceOp =
          dyn_cast_or_null<triton::ReduceOp>(combinerOp->getParentOp())) {
    elemTy = getElementTypeOrSelf(reduceOp.getOperandTypes().front());
  } else {
    // Detached synthesized vector combine region; single-operand by
    // construction, so unwrapping vector<2xT> to T is exact. Unreachable
    // today, as Intel reports false for supportBitwidth{16,32}Elementwise.
    elemTy = getElementTypeOrSelf(combinerOp->getOperand(0).getType());
  }

  if (isa<FloatType>(elemTy) && elemTy.getIntOrFloatBitWidth() >= 32)
    return TargetInfoBase::getReductionTreeArity(combinerOp);
  return std::numeric_limits<unsigned>::max();
}

int TargetInfo::getSharedAddressSpace() const {
  return TritonGEN::TritonGENMemorySpace::kWorkgroup;
}

bool TargetInfo::supportVectorizedAtomics() const {
  // Note: not currently tested or used, but AMD generally supports vectorized
  // atomics.
  return true;
}

int TargetInfo::getAddressSpace(Attribute addressSpace) const {
  int spaceId = 0;
  if (isa<triton::gpu::SharedMemorySpaceAttr>(addressSpace)) {
    spaceId = 3;
  } else {
    llvm::report_fatal_error("Only support SharedMemorySpace for now");
  }
  return spaceId;
}

Value TargetInfo::getGlobalStringStart(Location loc, RewriterBase &rewriter,
                                       StringRef name, StringRef value,
                                       unsigned addressSpace) const {
  return emitter.getGlobalStringStart(loc, rewriter, name, value, addressSpace);
}

std::unique_ptr<TargetInfo> createTargetInfo(ModuleOp mod) {
  if (triton::gpu::intel::hasSpirvTargetArch(mod))
    return std::unique_ptr<TargetInfo>(new SPIRVTargetInfo());
  llvm_unreachable("createTargetInfo: unsupported target arch");
}

} // namespace mlir::triton::intel
