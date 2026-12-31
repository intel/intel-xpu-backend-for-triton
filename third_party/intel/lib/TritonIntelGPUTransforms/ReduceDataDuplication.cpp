// clang-format off
// copied-from: lib/Dialect/TritonGPU/Transforms/ReduceDataDuplication.cpp
// copied-from-sha256: ec225b19c5fe0b6394b55276c11c9784439aa9d7b93b5df8683e3046d65c37ca
// clang-format on
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUREDUCEDATADUPLICATION
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

namespace {

/// Return the op before which the staging buffer replacing \p cvtOp is
/// allocated, or nullptr to allocate it at \p cvtOp. If \p cvtOp is in a loop
/// and its source is defined outside it, allocating before the loop runs the
/// store once. TritonGPUReorderInstructions cannot hoist it past prefetches
/// (#8283).
Operation *getLoopInvariantAllocAnchor(ConvertLayoutOp cvtOp) {
  auto loop = cvtOp->getParentOfType<LoopLikeOpInterface>();
  if (!loop)
    return nullptr;
  Operation *srcDef = cvtOp.getSrc().getDefiningOp();
  if (!srcDef || loop->isAncestor(srcDef))
    return nullptr;
  // Scalar-derived: staging it only costs shared memory (as upstream).
  if (isa<arith::ConstantOp, triton::SplatOp>(srcDef))
    return nullptr;
  Operation *anchor = srcDef->getBlock()->findAncestorOpInBlock(*cvtOp);
  if (!anchor)
    return nullptr;
  // The anchor's body can run before `cvtOp` on some iteration, so it must not
  // write memory (prefetches excepted).
  if (intel::mayWriteMemory(anchor))
    return nullptr;
  return anchor;
}

/// Return a shared layout for staging \p srcType to \p dstType picked from both
/// register layouts, as the generic convert_layout lowering picks its scratch
/// layout (optimalSwizzlingLdSt), or nullptr. The lowering reuses one tile of
/// that layout for each of its "reps"; here they are the highest offset bits,
/// so the buffer holds the whole tensor.
Attribute getSwizzledLinearEncoding(RankedTensorType srcType,
                                    RankedTensorType dstType,
                                    unsigned alignment) {
  MLIRContext *ctx = srcType.getContext();
  // The generic lowering widens sub-byte elements to i8 first.
  unsigned bitwidth = getIntOrFloatOrPtrBitWidth(srcType.getElementType());
  if (bitwidth < 8)
    return {};
  LinearLayout srcLayout = toLinearLayout(srcType);
  LinearLayout dstLayout = toLinearLayout(dstType);
  srcLayout = actionRemoveBroadcastedRegs(srcLayout).apply(srcLayout);
  dstLayout = actionRemoveBroadcastedRegs(dstLayout).apply(dstLayout);
  LinearLayout smem = optimalSwizzlingLdSt(srcLayout, dstLayout, bitwidth);

  auto getBases = [&](ArrayRef<StringRef> names) {
    std::vector<std::vector<int32_t>> bases;
    for (StringRef name : names) {
      auto dim = StringAttr::get(ctx, name);
      if (!smem.hasInDim(dim))
        continue;
      for (int i = 0, e = smem.getInDimSizeLog2(dim); i < e; ++i) {
        ArrayRef<int32_t> basis = smem.getBasis(dim, i);
        bases.emplace_back(basis.begin(), basis.end());
      }
    }
    return bases;
  };
  SmallVector<std::pair<StringAttr, int32_t>> outDims;
  for (StringAttr dim : smem.getOutDimNames())
    outDims.emplace_back(dim, smem.getOutDimSize(dim));
  LinearLayout layout({{StringAttr::get(ctx, "offset"),
                        getBases({"vector", "bank", "segment", "reps"})},
                       {StringAttr::get(ctx, "block"), getBases({"block"})}},
                      outDims, /*requireSurjective=*/true);
  return SharedLinearEncodingAttr::get(ctx, std::move(layout), alignment);
}

/// Return the number of shared memory instructions per thread that storing
/// \p srcType to a buffer in \p sharedEnc and loading \p dstType from it take,
/// vectorized as lowerLocalLdSt vectorizes them.
int getNumLocalLdSt(RankedTensorType srcType, RankedTensorType dstType,
                    Attribute sharedEnc) {
  MLIRContext *ctx = srcType.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  LinearLayout shared = toLinearLayout(srcType.getShape(), sharedEnc);
  int bitwidth = getIntOrFloatOrPtrBitWidth(srcType.getElementType());
  int numInsts = 0;
  for (RankedTensorType type : {srcType, dstType}) {
    LinearLayout regs = toLinearLayout(type);
    regs = actionRemoveBroadcastedRegs(regs).apply(regs);
    LinearLayout regsToShared = regs.invertAndCompose(shared);
    int vecSize = largestVectorisation(ctx, regsToShared, bitwidth).first;
    numInsts += regsToShared.getInDimSize(kReg) / vecSize;
  }
  return numInsts;
}

/// Return the number of shared memory accesses that a warp makes storing
/// \p srcType to a buffer in \p sharedEnc and loading \p dstType from it, with
/// the instructions vectorized as lowerLocalLdSt vectorizes them. An access
/// moves at most one 4-byte word per bank, out of \p numBanks, so an
/// instruction whose lanes touch several words of one bank takes as many
/// accesses (lanes touching the same word share it).
int getNumLocalLdStAccesses(RankedTensorType srcType, RankedTensorType dstType,
                            Attribute sharedEnc, int numBanks) {
  MLIRContext *ctx = srcType.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kOffset = StringAttr::get(ctx, "offset");
  LinearLayout shared = toLinearLayout(srcType.getShape(), sharedEnc);
  int bitwidth = getIntOrFloatOrPtrBitWidth(srcType.getElementType());
  int numAccesses = 0;
  for (RankedTensorType type : {srcType, dstType}) {
    LinearLayout regs = toLinearLayout(type);
    regs = actionRemoveBroadcastedRegs(regs).apply(regs);
    auto [vecSize, permutation] =
        largestVectorisation(ctx, regs.invertAndCompose(shared), bitwidth);
    LinearLayout regsToShared =
        permutation.apply(regs).invertAndCompose(shared);
    int vecBytes = std::max(1, vecSize * bitwidth / 8);
    for (int reg = 0; reg < regsToShared.getInDimSize(kReg); reg += vecSize) {
      SmallVector<int32_t> words;
      for (int lane = 0; lane < regsToShared.getInDimSize(kLane); ++lane) {
        SmallVector<std::pair<StringAttr, int32_t>> ins;
        for (StringAttr dim : regsToShared.getInDimNames())
          ins.push_back({dim, dim == kReg ? reg : dim == kLane ? lane : 0});
        int byte = 0;
        for (auto [dim, offset] : regsToShared.apply(ins))
          if (dim == kOffset)
            byte = offset * bitwidth / 8;
        for (int word = byte / 4; word < (byte + vecBytes + 3) / 4; ++word)
          words.push_back(word);
      }
      llvm::sort(words);
      words.erase(llvm::unique(words), words.end());
      SmallVector<int> wordsPerBank(numBanks, 0);
      for (int32_t word : words)
        ++wordsPerBank[word % numBanks];
      numAccesses += *llvm::max_element(wordsPerBank);
    }
  }
  return numAccesses;
}

class TritonIntelGPUReduceDataDuplicationPass
    : public intel::impl::TritonIntelGPUReduceDataDuplicationBase<
          TritonIntelGPUReduceDataDuplicationPass> {
public:
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mod.walk([&](triton::gpu::ConvertLayoutOp cvtOp) -> void {
      OpBuilder builder(cvtOp);
      auto srcType = cast<RankedTensorType>(cvtOp.getSrc().getType());
      auto dstType = cast<RankedTensorType>(cvtOp.getType());
      auto srcEncoding = srcType.getEncoding();
      if (isa<triton::gpu::SharedEncodingTrait>(srcEncoding))
        return;
      auto dstDotOp =
          dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstType.getEncoding());
      if (!dstDotOp)
        return;
      if (!cvtNeedsSharedMemory(cvtOp))
        return;
      auto srcOrder = triton::gpu::getOrder(srcType);
      auto rank = srcOrder.size(); // TODO: maybe we can use upstream code.
      if (auto srcDpasEncoding =
              dyn_cast<triton::gpu::intel::DpasEncodingAttr>(srcEncoding)) {
        auto opIdx =
            static_cast<intel::DpasEncodingAttr::OpIdx>(dstDotOp.getOpIdx());
        if ((opIdx == intel::DpasEncodingAttr::OpIdx::OperandA /* Operand A */
             && dstDotOp.getParent() == srcDpasEncoding &&
             srcDpasEncoding.getWarpsPerCTA()[rank - 1] ==
                 1 /* No parallel on N dim */) ||
            (opIdx == intel::DpasEncodingAttr::OpIdx::OperandB /* Operand B */
             && dstDotOp.getParent() == srcDpasEncoding &&
             srcDpasEncoding.getWarpsPerCTA()[rank - 2] ==
                 1 /* No parallel on M dim */))
          /* The destination dot layout has no duplication. */
          return;
      }
      SmallVector<unsigned> sharedOrder;
      if (rank == 3) {
        // add all elements except the element that is zero
        for (unsigned i = 0; i < rank; ++i)
          if (srcOrder[i] != 0)
            sharedOrder.emplace_back(srcOrder[i]);
        sharedOrder.emplace_back(0);
      } else {
        sharedOrder = std::move(srcOrder);
      }
      auto sharedMemorySpace =
          triton::gpu::SharedMemorySpaceAttr::get(srcType.getContext());
      Attribute sharedEnc = triton::gpu::SwizzledSharedEncodingAttr::get(
          mod.getContext(), dstDotOp, srcType.getShape(), sharedOrder,
          triton::gpu::getCGALayout(srcEncoding), srcType.getElementType());
      // The swizzled layout keeps the source's order, so a DPAS operand that
      // reads along another dimension, such as a K-contiguous A tile read
      // along M, loads it one element at a time (#8890). Use the layout the
      // generic lowering would pick from both layouts instead when it takes
      // at least 1.5x fewer shared memory instructions. With a small gain it
      // can be slower, as it trades vector stores for wider loads. The cutoff
      // sits between the gains measured on PVC: up to 1.13x for flash
      // attention's backward pass, where the generic layout was up to 4%
      // slower, and at least 1.65x for gemm-tensor-of-ptr and gemm-grouped,
      // where it matched skipping the buffer. Gains in between, such as some
      // gemm-grouped autotuning candidates at 1.38-1.42x, were not measured
      // on their own. DPAS sources and FMA operands (StageLargeFMADotsViaSLM
      // reads large ones from this buffer) keep the swizzled layout.
      if (!isa<triton::gpu::intel::DpasEncodingAttr>(srcEncoding) &&
          isa<triton::gpu::intel::DpasEncodingAttr>(dstDotOp.getParent())) {
        if (Attribute linearEnc = getSwizzledLinearEncoding(
                srcType, dstType,
                cast<triton::gpu::SharedEncodingTrait>(sharedEnc)
                    .getAlignment())) {
          int numSwizzled = getNumLocalLdSt(srcType, dstType, sharedEnc);
          int numLinear = getNumLocalLdSt(srcType, dstType, linearEnc);
          if (2 * numSwizzled >= 3 * numLinear)
            sharedEnc = linearEnc;
        }
      }
      // Each thread holds the whole K extent of its rows of A and columns of B
      // in an FMA dot, so a B tile stored N-contiguous as loaded can be read
      // one element at a time: the B tile of a BN = 2 dot is read down K one
      // element per load (#9395). Store a B tile in the other order
      // (K-contiguous for a tile loaded N-contiguous) when that takes at
      // least 3x fewer shared memory accesses, counting an
      // access per bank conflict with 16 banks: on BMG, the kernels this
      // changed ran 3.8-7.1x faster. Counting instructions instead also took
      // tiles whose K-contiguous stores put the lanes of a warp, K elements
      // apart, on one bank; those kernels ran up to 3.3x slower. 16 banks
      // matched the timings better than 32 or 64, and the tiles that 3x
      // leaves out (BN = 4) measured 0.85-1.13x. Not in a kernel that can run
      // with 512 GRFs: there a narrow pitch B tile is not staged through
      // shared memory at all (#9184), and the other tiles this changed ran up
      // to 8% slower on CRI.
      if (rank == 2 && dstDotOp.getOpIdx() == 1 &&
          !intel::canRunWith512GRFs(cvtOp) &&
          isa<triton::gpu::BlockedEncodingAttr>(dstDotOp.getParent())) {
        constexpr int numBanks = 16;
        SmallVector<unsigned> transposedOrder{sharedOrder[1], sharedOrder[0]};
        Attribute transposedEnc = triton::gpu::SwizzledSharedEncodingAttr::get(
            mod.getContext(), dstDotOp, srcType.getShape(), transposedOrder,
            triton::gpu::getCGALayout(srcEncoding), srcType.getElementType());
        if (getNumLocalLdStAccesses(srcType, dstType, sharedEnc, numBanks) >=
            3 * getNumLocalLdStAccesses(srcType, dstType, transposedEnc,
                                        numBanks))
          sharedEnc = transposedEnc;
      }
      auto tmpType = triton::gpu::MemDescType::get(
          dstType.getShape(), dstType.getElementType(), sharedEnc,
          sharedMemorySpace);
      if (Operation *anchor = getLoopInvariantAllocAnchor(cvtOp))
        builder.setInsertionPoint(anchor);
      auto tmp = triton::gpu::LocalAllocOp::create(builder, cvtOp.getLoc(),
                                                   tmpType, cvtOp.getSrc());
      builder.setInsertionPoint(cvtOp);
      auto newConvert = triton::gpu::LocalLoadOp::create(
          builder, cvtOp.getLoc(), dstType, tmp);
      cvtOp.replaceAllUsesWith(newConvert.getResult());
      cvtOp.erase();
    });
  }
};

} // namespace
