#ifndef TRITON_INTEL_ANALYSIS_MEMBAR_H
#define TRITON_INTEL_ANALYSIS_MEMBAR_H

#include "triton/Analysis/Allocation.h"

namespace mlir {
namespace triton {
class BufferRegionAnalysis;
namespace membar {
struct SMemAccess;
}
} // namespace triton
namespace intel {
/// Intel-specific callback to filter operations that need no barriers between
/// each other.
///
/// This is useful as the granularity to check whether barriers are needed is
/// quite coarse. The filter will return true if no barrier is needed between
/// the operations that issue `source` and `sink`.
bool membarFilter(const triton::membar::SMemAccess &source,
                  const triton::membar::SMemAccess &sink,
                  Allocation & /*allocation*/);

/// Place shared memory barriers with the upstream Membar cut solver, like
/// membar::placeBarriers in Shared mode with `membarFilter`. Three things
/// differ on Intel: `membarFilter` also sees implicit scratch, only workgroup
/// barriers are placed, and equal-cost cuts prefer to keep barriers out
/// of shared load live ranges. A barrier between adjacent DPAS operand
/// loads can also protect the first buffer from reuse in the next iteration.
LogicalResult placeBarriers(ModuleAllocation &moduleAllocation,
                            triton::BufferRegionAnalysis &regions);
} // namespace intel
} // namespace mlir

#endif // TRITON_INTEL_ANALYSIS_MEMBAR_H
