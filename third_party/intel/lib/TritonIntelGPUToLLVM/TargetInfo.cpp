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
#include "intel/include/TritonIntelGPUToLLVM/XeAsmFormat.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include <TritonGENToLLVM/GenIntrinsicHelper.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/FormatVariadic.h>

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

struct XeSIMDReduceInstr : public XeVISAInstr {

  XeSIMDReduceInstr(XeBuilder *builder, const std::string &binOp,
                    unsigned warpSize, unsigned numLaneToReduce,
                    unsigned interleave, unsigned accSize, Type elemTy,
                    XeArch arch)
      : XeVISAInstr(builder, simdReduceAsm(binOp, warpSize, numLaneToReduce,
                                           interleave, accSize, elemTy, arch)) {
        };
};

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
  Value reduced_val = b.shl(b.select(cmp, b.i32_val(1), b.i32_val(0)), laneId);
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
  return b.udiv(b.mul(ticks, b.i64_val(nsPerMs / g)),
                b.i64_val(coreClockRate / g));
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
                              Value ctaId, Value val, Value pred) const {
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
  Value sourceInBounds = b.icmp_sge(getLaneId(rewriter, loc), b.i32_val(delta));
  return {LLVM::intel::shuffleUp(loc, rewriter, val, delta), sourceInBounds};
}

std::pair<Value, Value> TargetInfo::shuffleDown(RewriterBase &rewriter,
                                                Location loc, Value val,
                                                int delta) const {
  // As for shuffleUp, derive the bounds predicate from the lane id.
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned warpSize = triton::gpu::lookupThreadsPerWarp(rewriter);
  Value sourceInBounds =
      b.icmp_ult(getLaneId(rewriter, loc), b.i32_val(warpSize - delta));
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

static SmallVector<ArrayRef<Value>> splitInBatches(ArrayRef<Value> srcValues,
                                                   size_t batchSize) {
  SmallVector<ArrayRef<Value>> batches;
  for (; !srcValues.empty(); srcValues = srcValues.drop_front(batchSize))
    batches.push_back(srcValues.take_front(batchSize));
  return batches;
}

static Value genInterleavedWarpReduce(RewriterBase &rewriter, Location loc,
                                      Value input, unsigned waveOp,
                                      unsigned numLanesToReduce,
                                      unsigned interleave, unsigned warpSize) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned clusterSize = numLanesToReduce * interleave;
  if (clusterSize == warpSize) {
    gpu::intel::Intrinsic waveInterleave =
        gpu::intel::GenISA<llvm::GenISAIntrinsic::ID::GenISA_WaveInterleave>(
            rewriter, input.getType());
    return waveInterleave(
        rewriter, loc,
        {input, b.i8_val(waveOp), b.i32_val(interleave), b.i32_val(0)});
  }
  gpu::intel::Intrinsic waveClusteredInterleave = gpu::intel::GenISA<
      llvm::GenISAIntrinsic::ID::GenISA_WaveClusteredInterleave>(
      rewriter, input.getType());
  return waveClusteredInterleave(rewriter, loc,
                                 {input, b.i8_val(waveOp),
                                  b.i32_val(clusterSize), b.i32_val(interleave),
                                  b.i32_val(0)});
}

bool TargetInfo::warpBatchReduce(RewriterBase &rewriter, Location loc,
                                 SmallVector<SmallVector<Value>> &acc,
                                 triton::ReduceOp op,
                                 unsigned reduceLaneIdMask) const {
  static const bool enableBatchedReduce =
      triton::tools::getBoolEnv("TRITON_INTEL_ENABLE_SIMD_REDUCE");
  // Keep GenISA as the default; this opt-in selects the inline vISA path.
  static const bool useInlineVISAReduce =
      triton::tools::getBoolEnv("TRITON_INTEL_USE_INLINE_VISA_SIMD_REDUCE");
  const bool disableGenISABatchedClusterReduce =
      triton::tools::isEnvValueBool(
          triton::tools::getStrEnv("TRITON_INTEL_DISABLE_GENISA_BATCHED_"
                                   "CLUSTER_REDUCE"))
          .value_or(true);
  const bool disableGenISABatchedInterleaveReduce =
      triton::tools::isEnvValueBool(
          triton::tools::getStrEnv("TRITON_INTEL_DISABLE_GENISA_BATCHED_"
                                   "INTERLEAVE_REDUCE"))
          .value_or(true);
  if (!enableBatchedReduce)
    return false;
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

  if (!useInlineVISAReduce && disableGenISABatchedClusterReduce &&
      numLaneToReduce * interleave < warpSize)
    return false;
  if (!useInlineVISAReduce && disableGenISABatchedInterleaveReduce &&
      interleave > 1 && numLaneToReduce * interleave == warpSize)
    return false;

  if (!isSupportedWarpReduceOp(*reduceOp, numLaneToReduce, warpSize))
    return false;

  unsigned minSGSize =
      mod->getAttrOfType<IntegerAttr>(
             gpu::intel::TritonIntelGPUDialect::getMinSGSizeAttrName())
          .getInt();

  if (isa<arith::AddFOp, arith::MaxNumFOp>(*reduceOp)) {
    // So we have to align the number of simd reduce results to the warp size.
    unsigned accSize = acc.front().size();
    if (accSize == 1)
      return false;
    if ((accSize - 1) & accSize)
      return false;
    unsigned numResultPerRow = warpSize / numLaneToReduce;
    accSize = std::min(accSize, warpSize / numResultPerRow);
    Type elemType = acc[0][0].getType();
    VectorType reduceTy = vec_ty(elemType, accSize);

    // Group the acc in batch.
    SmallVector<Value> inputAccs;
    for (auto it : acc[0]) {
      inputAccs.push_back(it);
    }
    SmallVector<SmallVector<Value>> resultAccs(inputAccs.size() / accSize);

    enum class WaveOps : unsigned int {
      SUM,
      PROD,
      UMIN,
      UMAX,
      IMIN,
      IMAX,
      OR,
      XOR,
      AND,
      FSUM,
      FPROD,
      FMIN,
      FMAX,
      UNDEF
    };
    std::string batchedHorizontalReduce;
    auto waveOps = WaveOps::UNDEF;
    // TODO: support all possible reduction modes
    TypeSwitch<Operation *>(*reduceOp)
        .Case<arith::AddFOp>([&](auto) {
          batchedHorizontalReduce = "add";
          waveOps = WaveOps::FSUM;
        })
        .Case<arith::MaxNumFOp>([&](auto) {
          batchedHorizontalReduce = "max";
          waveOps = WaveOps::FMAX;
        })
        .Default(
            [&](auto) { llvm_unreachable("Unhandled batched reduce kind"); });

    gpu::intel::Intrinsic waveAll =
        gpu::intel::GenISA<llvm::GenISAIntrinsic::ID::GenISA_WaveAll>(rewriter,
                                                                      reduceTy);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto laneId = getLaneId(rewriter, loc);
    Value resualtLaneId =
        b.udiv(laneId, b.i32_val(numLaneToReduce * interleave));
    if (interleave > 1) {
      auto interLeaveLaneId = b.urem(laneId, b.i32_val(interleave));
      resualtLaneId = b.mul(resualtLaneId, b.i32_val(interleave));
      resualtLaneId = b.add(resualtLaneId, interLeaveLaneId);
    }
    llvm::transform(
        splitInBatches(inputAccs, accSize), std::begin(resultAccs),
        [&](ArrayRef<Value> inputs) {
          auto inputRange = llvm::enumerate(inputs);
          Value batchedReduceVal = std::accumulate(
              std::begin(inputRange), std::end(inputRange),
              LLVM::PoisonOp::create(rewriter, loc, reduceTy).getRes(),
              [reduceTy, loc, &rewriter](Value acc, auto entry) -> Value {
                auto [index, src] = entry;
                auto b = TritonLLVMOpBuilder(loc, rewriter);
                return b.insert_element(reduceTy, acc, src, b.i32_val(index));
              });
          SmallVector<Value> ret(accSize);
          if (!useInlineVISAReduce) {
            Value result;
            if (interleave > 1) {
              result = genInterleavedWarpReduce(rewriter, loc, batchedReduceVal,
                                                static_cast<unsigned>(waveOps),
                                                numLaneToReduce, interleave,
                                                warpSize);
            } else if (warpSize == numLaneToReduce) {
              result = waveAll(rewriter, loc,
                               {batchedReduceVal, b.i8_val((unsigned)waveOps),
                                b.i1_val(1), b.i32_val(0)});
            } else {
              gpu::intel::Intrinsic waveClustered = gpu::intel::GenISA<
                  llvm::GenISAIntrinsic::ID::GenISA_WaveClustered>(rewriter,
                                                                   reduceTy);
              result =
                  waveClustered(rewriter, loc,
                                {batchedReduceVal, b.i8_val((unsigned)waveOps),
                                 b.i32_val(numLaneToReduce), b.i32_val(0)});
            }

            for (unsigned j = 0; j < accSize; ++j) {
              ret[j] = b.extract_element(result, b.i32_val(j));
            }
          } else {
            XeBuilder xeBuilder;
            XeSIMDReduceInstr &bReduceOp = *xeBuilder.create<XeSIMDReduceInstr>(
                batchedHorizontalReduce, warpSize, numLaneToReduce, interleave,
                accSize, elemType, minSGSize == 8 ? Xe : Xe2);
            // The VISA inline asm doesn't support uniform result type. "=rw.u"
            //    auto res = vISABuilder.newOperand("=rw.u");
            XeBuilder::Operand *res = xeBuilder.newOperand("=rw");
            XeBuilder::Operand *in =
                xeBuilder.newOperand(batchedReduceVal, "rw");
            bReduceOp({res, in}, /*onlyAttachMLIRArgs=*/true);
            // Type resultTy = reduceTy.getElementType();
            Value result = xeBuilder.launch(rewriter, loc, elemType, false);
            for (unsigned j = 0; j < accSize; ++j) {
              if (numResultPerRow > 1) {
                ret[j] = LLVM::intel::shuffleIdx(
                    loc, rewriter, result,
                    b.add(b.i32_val(j * numResultPerRow), resualtLaneId));
              } else {
                ret[j] = LLVM::intel::shuffleIdx(loc, rewriter, result, j);
              }
            }
          }
          return ret;
        });

    unsigned grouped_iter = 0;
    for (unsigned i = 0; i < resultAccs.size(); ++i) {
      // The output of the inline vISA has to be the non-uniform value.
      // Have to shuffle the result to get the reduce value.
      SmallVector<Value> ret = resultAccs[i];
      for (unsigned j = 0; j < accSize; ++j) {
        inputAccs[grouped_iter++] = ret[j];
      }
    }
    grouped_iter = 0;
    for (auto &it : acc[0]) {
      it = inputAccs[grouped_iter++];
    }
#if 0
    auto res = vISABuilder.newOperand("=rw.u");
    auto in = vISABuilder.newOperand(batchedReduceVal, "rw");
    bReduceOp({res, in}, /*onlyAttachMLIRArgs=*/true);
    Value ret = vISABuilder.launch(rewriter, loc, reduceTy, false);
    Type resultTy = reduceTy.getElementType();
    for (unsigned i = 0; i < grouped_accs.size(); ++i) {
      grouped_accs[i] = b.extract_element(resultTy, ret, b.i32_val(i));
    }
#endif

    return true;
  }

  return false;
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
                          unsigned scanDim, unsigned warpSize) const {
  if (!gpu::intel::isSubgroupScanEnabled())
    return false;

  // `InclusiveScan` scans the entire sub-group and SPIR-V offers no portable
  // clustered scan, so the axis must occupy every lane. Gate on the
  // unique-data lane count, which discounts broadcast duplicates.
  if (scanDim != warpSize)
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
