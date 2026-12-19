#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tritonintelgpu-share-descriptor-vector-width"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgi = mlir::triton::gpu::intel;

namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUSHAREDESCRIPTORVECTORWIDTH
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel

namespace {

// Elements per thread along the fastest dimension of a blocked tensor.
unsigned getVectorWidth(RankedTensorType type) {
  auto enc = cast<ttg::BlockedEncodingAttr>(type.getEncoding());
  return enc.getSizePerThread()[enc.getOrder()[0]];
}

// The shape and order of a blocked tensor. Coalesce relates accesses by these,
// not by element type, so widths are compared in elements.
using Key = std::pair<ArrayRef<int64_t>, ArrayRef<unsigned>>;

Key getKey(RankedTensorType type) {
  return {type.getShape(),
          cast<ttg::BlockedEncodingAttr>(type.getEncoding()).getOrder()};
}

// The blocked type of a descriptor load's result or a descriptor store's
// source, or null for any other op.
RankedTensorType getContributorType(Operation *op) {
  RankedTensorType type;
  if (auto load = dyn_cast<tt::DescriptorLoadOp>(op))
    type = load.getType();
  else if (auto store = dyn_cast<tt::DescriptorStoreOp>(op))
    type = store.getSrc().getType();
  if (!type || !isa_and_present<ttg::BlockedEncodingAttr>(type.getEncoding()))
    return nullptr;
  return type;
}

// Whether `load` is a pointer load narrower than a contributor of its key and
// reading under 128 bits per lane, the most Coalesce gives a load by itself.
bool isCandidate(tt::LoadOp load, const DenseMap<Key, unsigned> &maxWidths) {
  auto type = dyn_cast<RankedTensorType>(load.getType());
  if (!type || !isa_and_present<ttg::BlockedEncodingAttr>(type.getEncoding()) ||
      !isa<RankedTensorType>(load.getPtr().getType()))
    return false;

  // Coalesce converts every load pointer once, so the convert's source is the
  // pointer Coalesce saw; as there, a block-argument pointer keeps its width.
  Value ptr = load.getPtr();
  if (auto cvt = ptr.getDefiningOp<ttg::ConvertLayoutOp>())
    ptr = cvt.getSrc();
  if (isa<BlockArgument>(ptr))
    return false;
  unsigned width = getVectorWidth(type);
  return width * getIntOrFloatOrPtrBitWidth(type.getElementType()) < 128 &&
         maxWidths.lookup(getKey(type)) > width;
}

// Whether provenance crosses `op`. Accepted ops keep the shape and order, so a
// value's key never changes and one width per value is enough.
bool isAccepted(Operation *op) {
  if (!isa<ttg::ConvertLayoutOp>(op) &&
      (op->getNumRegions() != 0 || !op->hasTrait<OpTrait::Elementwise>() ||
       !isMemoryEffectFree(op)))
    return false;

  RankedTensorType first;
  auto isCompatible = [&](Type type) {
    auto tensorType = dyn_cast<RankedTensorType>(type);
    if (!tensorType)
      return !isa<TensorType>(type);
    // Int or float elements exclude pointer tensors: tt.addptr is elementwise.
    auto enc =
        dyn_cast_if_present<ttg::BlockedEncodingAttr>(tensorType.getEncoding());
    if (!enc || !tensorType.getElementType().isIntOrFloat())
      return false;
    if (!first)
      first = tensorType;
    auto firstEnc = cast<ttg::BlockedEncodingAttr>(first.getEncoding());
    return getKey(tensorType) == getKey(first) &&
           enc.getCGALayout() == firstEnc.getCGALayout() &&
           product(enc.getWarpsPerCTA()) ==
               product(firstEnc.getWarpsPerCTA()) &&
           product(enc.getThreadsPerWarp()) ==
               product(firstEnc.getThreadsPerWarp());
  };
  return llvm::all_of(op->getOperandTypes(), isCompatible) &&
         llvm::all_of(op->getResultTypes(), isCompatible);
}

// The encoding giving the load `op` of type `type` the width `maxWidth`, capped
// as Coalesce caps a pointer load, or null if it is not wider.
ttg::BlockedEncodingAttr getWidenedEncoding(Operation *op,
                                            RankedTensorType type,
                                            unsigned maxWidth,
                                            int threadsPerWarp) {
  unsigned width = getVectorWidth(type);
  auto enc = cast<ttg::BlockedEncodingAttr>(type.getEncoding());
  ArrayRef<unsigned> order = enc.getOrder();
  SmallVector<int64_t> shapePerCTA = ttg::getShapePerCTA(type);
  int numWarps = ttg::lookupNumWarps(op);
  int numElems = product<int64_t>(shapePerCTA);
  int numThreads = numWarps * threadsPerWarp;
  unsigned perThread = std::min<int64_t>(maxWidth, shapePerCTA[order[0]]);
  perThread = std::min<int>(perThread, std::max(numElems / numThreads, 1));
  if (perThread <= width)
    return nullptr;

  LDBG("widening " << *op << ": " << width << " -> " << perThread);
  SmallVector<unsigned> sizePerThread(type.getRank(), 1);
  sizePerThread[order[0]] = perThread;
  return ttg::BlockedEncodingAttr::get(op->getContext(), type.getShape(),
                                       sizePerThread, order, numWarps,
                                       threadsPerWarp, enc.getCGALayout());
}

// The candidates a value derives from, as sorted indices (origins), and the
// widest descriptor load it derives from.
struct Provenance {
  SmallVector<unsigned, 2> origins;
  unsigned width = 0;
};

// Adds the origins and width of `other` to `prov`.
void merge(Provenance &prov, const Provenance &other) {
  SmallVector<unsigned, 2> origins;
  std::set_union(prov.origins.begin(), prov.origins.end(),
                 other.origins.begin(), other.origins.end(),
                 std::back_inserter(origins));
  prov.origins = std::move(origins);
  prov.width = std::max(prov.width, other.width);
}

// Appends the widened loads of `func` to `rewrites`, or none of them if a value
// would derive from more than `maxOrigins` candidates.
void collectRewrites(
    FunctionOpInterface func, unsigned maxOrigins, int threadsPerWarp,
    SmallVectorImpl<std::pair<Operation *, Attribute>> &rewrites) {
  DenseMap<Key, unsigned> maxWidths;
  func.walk([&](Operation *op) {
    if (RankedTensorType type = getContributorType(op)) {
      unsigned &maxWidth = maxWidths[getKey(type)];
      maxWidth = std::max(maxWidth, getVectorWidth(type));
    }
  });
  if (maxWidths.empty())
    return;

  // Each candidate, indexed by origin, with the widest width related to it.
  SmallVector<std::pair<Operation *, unsigned>> candidates;
  DenseMap<Value, Provenance> provenance;
  auto relate = [&](ArrayRef<unsigned> origins, unsigned width) {
    for (unsigned origin : origins)
      candidates[origin].second = std::max(candidates[origin].second, width);
  };
  // In a multi-block region a use may be visited before its def; it then sees
  // no provenance, which can only miss a widening or an overflow.
  WalkResult walk = func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto store = dyn_cast<tt::DescriptorStoreOp>(op)) {
      auto it = provenance.find(store.getSrc());
      RankedTensorType type = getContributorType(op);
      if (type && it != provenance.end())
        relate(it->second.origins, getVectorWidth(type));
      return WalkResult::advance();
    }

    Provenance prov;
    auto load = dyn_cast<tt::LoadOp>(op);
    if (load && isCandidate(load, maxWidths)) {
      prov.origins.push_back(candidates.size());
      candidates.emplace_back(load, 0);
    } else if (isa<tt::DescriptorLoadOp>(op)) {
      if (RankedTensorType type = getContributorType(op)) {
        prov.width = getVectorWidth(type);
        // Coalesce gives each descriptor op its own width, so a bf16 load and
        // the wider fp8 store it feeds get different layouts. Unlike a pointer
        // load it has no 128-bit limit, since Coalesce gives it up to 128 bits.
        if (maxWidths.lookup(getKey(type)) > prov.width) {
          prov.origins.push_back(candidates.size());
          candidates.emplace_back(op, 0);
        }
      }
    } else if (isAccepted(op)) {
      for (Value operand : op->getOperands())
        if (auto it = provenance.find(operand); it != provenance.end())
          merge(prov, it->second);
    }
    if (prov.origins.size() > maxOrigins) {
      LDBG("max-origins exceeded in " << func.getName()
                                      << "; leaving it unchanged");
      return WalkResult::interrupt();
    }
    relate(prov.origins, prov.width);
    if (!prov.origins.empty() || prov.width != 0)
      for (Value result : op->getResults())
        provenance[result] = prov;
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return;

  for (auto [load, maxWidth] : candidates) {
    auto type = cast<RankedTensorType>(load->getResult(0).getType());
    if (Attribute newEnc =
            getWidenedEncoding(load, type, maxWidth, threadsPerWarp))
      rewrites.emplace_back(load, newEnc);
  }
}

struct TritonIntelGPUShareDescriptorVectorWidthPass
    : public ttgi::impl::TritonIntelGPUShareDescriptorVectorWidthBase<
          TritonIntelGPUShareDescriptorVectorWidthPass> {
  using ttgi::impl::TritonIntelGPUShareDescriptorVectorWidthBase<
      TritonIntelGPUShareDescriptorVectorWidthPass>::
      TritonIntelGPUShareDescriptorVectorWidthBase;

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    int threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(mod);

    // Collect first: convertDistributedOpEncoding erases the load it rewrites,
    // which would invalidate the walk.
    SmallVector<std::pair<Operation *, Attribute>> rewrites;
    mod.walk([&](FunctionOpInterface func) {
      collectRewrites(func, maxOrigins, threadsPerWarp, rewrites);
    });
    if (rewrites.empty())
      return markAllAnalysesPreserved();

    for (auto &[op, newEnc] : rewrites)
      convertDistributedOpEncoding(newEnc, op);
  }
};

} // namespace
