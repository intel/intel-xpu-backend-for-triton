#ifndef TRITONINTELGPU_TRANSFORMS_BLOCKIOUTILS_H
#define TRITONINTELGPU_TRANSFORMS_BLOCKIOUTILS_H

#include "intel/include/Dialect/TritonIntelGPU/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LogicalResult.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include <optional>

namespace mlir::triton::intel {
class ModuleAxisInfoAnalysis;
class ModuleStrideAnalysis;
} // namespace mlir::triton::intel

namespace mlir::triton::gpu::intel {

/// Proves d64 descriptor-store base alignment before dialect conversion.
// TODO: Move descriptor-store block I/O eligibility into a separate transform
// pass, like descriptor loads, instead of selecting the path during lowering.
class PackedDescriptorStoreAlignmentAnalysis {
public:
  PackedDescriptorStoreAlignmentAnalysis(
      ModuleOp module, triton::intel::ModuleAxisInfoAnalysis &axisInfo);
  bool isAligned(triton::DescriptorStoreOp op) const;

private:
  llvm::DenseSet<Operation *> alignedStores;
};

/// Information about a 2D block I/O tile shape, computed from a LinearLayout.
struct BlockIOTileSizeInfo {
  BlockIOTileSizeInfo() = delete;
  BlockIOTileSizeInfo(int tileHeight, int tileWidth, int numElemPerPackedVal,
                      int vBlocks, int rowDim, int colDim, bool transpose,
                      bool vnni,
                      std::optional<SetVector<unsigned>> regPackedBases)
      : tileHeight(tileHeight), tileWidth(tileWidth),
        numElemPerPackedVal(numElemPerPackedVal), vBlocks(vBlocks),
        rowDim(rowDim), colDim(colDim), transpose(transpose), vnni(vnni),
        regPackedBases(regPackedBases) {}
  static BlockIOTileSizeInfo unknown() {
    return {-1, -1, -1, -1, -1, -1, false, false, std::nullopt};
  }

  int tileHeight;
  int tileWidth;
  int numElemPerPackedVal;
  int vBlocks;
  int rowDim;
  int colDim;
  bool transpose;
  bool vnni;
  std::optional<SetVector<unsigned>> regPackedBases;

  bool isValid() const {
    return tileHeight >= 0 && tileWidth >= 0 && numElemPerPackedVal >= 0 &&
           vBlocks >= 0 && rowDim >= 0 && colDim >= 0;
  }
};

/// Size the 2D block load tile for `ll`. When a non-transposed tile's row
/// dimension is not fixed by the lanes, it is the dimension whose register
/// bases give the tallest tile. \p innerRowDimOnly restricts that choice to the
/// inner two dimensions, for descriptor loads, which can only tile those.
/// A non-zero \p maxRowGrowthHeight stops a non-transposed tile from growing
/// its rows from registers past that height (see
/// getBlockIOLoadMaxRowGrowthHeight). It does not cap the tile height: rows
/// from the lanes or from VNNI packing stay, and a transposed tile ignores it.
BlockIOTileSizeInfo getBlockIOLoadTileSize(const LinearLayout &, unsigned,
                                           unsigned, AxisInfo *, bool,
                                           bool innerRowDimOnly = false,
                                           unsigned maxRowGrowthHeight = 0);

/// Return the `maxRowGrowthHeight` to size a 2D block load of \p type by, for
/// the load \p op: the K depth of one DPAS instruction if \p type is a DPAS B
/// operand and the module has `ttig.dot_b_load_one_k_step`, else 0 (no limit
/// beyond the hardware's). It only changes how the tile is split into loads,
/// never whether the load can use 2D block I/O, so the validity checks leave
/// it out; estimateLoadHWCost does too (see there).
unsigned getBlockIOLoadMaxRowGrowthHeight(Operation *op, RankedTensorType type);

BlockIOTileSizeInfo getBlockIOPrefetchTileSize(const LinearLayout &, unsigned,
                                               unsigned, AxisInfo *,
                                               bool allow256Bytes);
/// Return the tensor dimension along which consecutive lanes (the fastest-
/// varying lane bit) advance in `ll` -- the dimension the hardware vectorizes
/// for 2D block I/O. This is the dimension getBlockIOTileSize uses to decide
/// block-I/O vs. scatter (block I/O requires it to equal the memory-contiguous
/// dimension). Returns std::nullopt when the first lane basis vector is not a
/// clean single-dimension stride, in which case the layout is not a 2D block
/// I/O candidate.
std::optional<unsigned> getLaneFastChangeDim(const LinearLayout &ll,
                                             MLIRContext *ctx);

/// Get the DPAS operand index from a tensor type's encoding.
/// The encoding must be DPAS or DotOperand-with-DPAS parent.
DpasEncodingAttr::OpIdx getOpIdx(RankedTensorType tensorTy);

/// Get the DPAS layout from a tensor type's encoding.
/// The encoding must be DPAS or DotOperand-with-DPAS parent.
DpasEncodingAttr getDpasLayout(RankedTensorType tensorTy);

/// Compute the shuffle mapping for transposed 2D block loads.
/// Returns failure if the transpose configuration is unsupported.
/// Used by both the TTGIR validation (to reject unsupported configs)
/// and the LLVM lowering (to produce the actual mapping).
FailureOr<LinearLayout> computeTransposeShuffleMapping(
    RankedTensorType tensorType, const LinearLayout &regMapping,
    int64_t numElemsPerLoad, const BlockIOTileSizeInfo &sizeInfo,
    unsigned threadsPerWarp, bool hasDPASOperandType, MLIRContext *ctx);

/// Check whether the packed element size and tile width satisfy the
/// 2D block address payload hardware restrictions.
bool check2DBlockAddressPayloadRestriction(unsigned packedElemSizeInBits,
                                           unsigned tileWidth);

/// Validate that a load with the given encoding and element size can be
/// lowered to 2D block I/O. Checks tile size, HW address restrictions,
/// inner-dim constraints, and transpose shuffle mapping. Returns true if valid.
/// \p innerRowDimOnly is as for getBlockIOLoadTileSize.
bool validate2DBlockLoadTile(const LinearLayout &ll, unsigned memContiguousDim,
                             unsigned elemSizeInBits,
                             RankedTensorType tensorType,
                             bool oneMatrixPerLoadForBT = false,
                             AxisInfo *maskAxisInfo = nullptr,
                             bool innerRowDimOnly = false);

/// Validate that a store with the given encoding and element size can be
/// lowered to 2D block I/O, applying the constraints the store lowering
/// enforces: a valid tile shape, the HW address payload restriction, no
/// transpose, and a single v-block. On success returns true and writes the
/// validated tile geometry (with vBlocks forced to 1) into \p sizeInfoOut; on
/// failure returns false and leaves \p sizeInfoOut unspecified.
///
/// This is the single source of truth for 2D block store eligibility, shared
/// by the store lowering patterns in LoadStoreOpToLLVM.cpp so their tile
/// validation cannot drift.
///
/// When \p allowColumnBlockFold is set, a 16-bit SG16 tile with a second
/// column block may be widened to 32-element rows by reordering register
/// bases. \p foldedColumnBlockOut reports whether this occurred.
bool validate2DBlockStoreTile(const LinearLayout &ll, unsigned memContiguousDim,
                              unsigned elemSizeInBits,
                              RankedTensorType tensorType,
                              AxisInfo *maskAxisInfo,
                              BlockIOTileSizeInfo &sizeInfoOut,
                              bool &foldedColumnBlockOut,
                              bool allowColumnBlockFold);

/// Return a blocked layout under which a row-major rank-2 load of \p type
/// passes validate2DBlockLoadTile, or std::nullopt. Lanes span at most 64
/// bytes of a row, and warps split the dim other than \p reducedDim (the
/// columns if none) first, to keep a reduction in a warp. \p type must have an
/// encoding, whose CGA layout is kept.
std::optional<triton::gpu::BlockedEncodingAttr>
pickBlockIOLoadEncoding(RankedTensorType type, unsigned numWarps,
                        unsigned threadsPerWarp,
                        std::optional<unsigned> reducedDim);

/// Determine whether memory layout is row-major from the block_io attribute.
bool isMemoryRowMajor(Operation *op);

/// Return true if \p order swaps the inner two dims and keeps the others.
bool isInnerDimsTranspose(ArrayRef<int32_t> order);

/// Check whether a load is eligible for 2D block IO lowering based on
/// attributes and encoding. Callers holding a generic Operation* that has
/// already been confirmed to be tt::LoadOp or tt::DescriptorLoadOp may use
/// this overload directly.
bool isBlockIOEligible(Operation *loadOp, RankedTensorType tensorTy);

/// Type-safe overload restricted to tt::LoadOp and tt::DescriptorLoadOp.
template <typename OpTy,
          std::enable_if_t<llvm::is_one_of<OpTy, triton::LoadOp,
                                           triton::DescriptorLoadOp>::value,
                           bool> = true>
bool isBlockIOEligible(OpTy loadOp, RankedTensorType tensorTy) {
  return isBlockIOEligible(loadOp.getOperation(), tensorTy);
}

/// Return true if the tile of \p op, loaded as \p tensorTy, passes the 2D block
/// I/O checks that need no descriptor definition or axis info: the load is
/// block I/O eligible, its layout passes the tile validation, and the tile uses
/// only the inner two dims. This is the layout-dependent part of
/// isDescriptorLoadLowerableTo2DBlock, for callers that must decide whether a
/// load would lower to a 2D block load in a layout it does not have yet.
/// \p transposed is as for isDescriptorLoadLowerableTo2DBlock.
bool isDescriptorLoadTileLowerable(triton::DescriptorLoadOp op,
                                   RankedTensorType tensorTy,
                                   bool transposed = false);

/// Return true if LowerTo2DBlockLoad would rewrite \p op to ttig.2d_block_load
/// with result type \p tensorTy, which may differ from op.getType(). Emits no
/// diagnostics and skips the target pitch check, which the pass reports as an
/// error, so true means "eligible", not "safe to emit" for hand-tagged IR.
/// \p transposed: \p tensorTy is the load transposed by a tt.trans of its inner
/// two dims.
bool isDescriptorLoadLowerableTo2DBlock(
    triton::DescriptorLoadOp op, RankedTensorType tensorTy,
    triton::intel::ModuleAxisInfoAnalysis &axisInfoAnalysis,
    bool transposed = false);

/// Estimate the hardware message count for a load with the given type and
/// encoding. Higher values indicate more HW cost. Used for cost modeling in
/// RemoveLayoutConversions. Returns a comparable scalar (not cycle-accurate).
unsigned estimateLoadHWCost(RankedTensorType type, Operation *loadOp);

/// Return the canonical memory-coalesced layout that tritongpu-coalesce assigns
/// to a descriptor load/store operand of the given type — sizePerThread
/// vectorized along the contiguous (last) dim, row-major order, warps/threads
/// distributed by BlockedEncodingAttr::get. RemoveLayoutConversions uses this
/// to recognize (and preserve) a Coalesce-inserted convert feeding a
/// tt.descriptor_store: folding it back to the producer's compute layout
/// demotes the store's global coalescing (issue #7104).
Attribute canonicalCoalescedDescStoreLayout(RankedTensorType type, int numWarps,
                                            int threadsPerWarp);

/// Runtime stride value along `dim`; null if none.
Value getRuntimeStrideValue(triton::intel::ModuleStrideAnalysis &strideAnalysis,
                            Value ptr, unsigned dim);

/// The largest value of a 2D block surface field (width, height, pitch): the
/// fields are 24 bits, see the `triton_gen.2Dblockload` verifier.
constexpr int64_t kMax2DBlockField = int64_t(1) << 24;
/// Row pitch limits of a 2D block surface, in bytes: at least
/// `kMinBlockPitchBytes`, a multiple of the target's pitch alignment (see
/// `get2DBlockIOPitchAlignment`), and at most `kMaxBlockPitchBytes`.
constexpr int64_t kMinBlockPitchBytes = 64;
constexpr int64_t kMaxBlockPitchBytes = kMax2DBlockField;
/// The most the TritonGEN lowering adds to a message's `base_width` when it
/// aligns the surface base down to 64 bytes.
constexpr int64_t kMaxBlockBaseAlignBytes = 63;

/// Whether a 2D block surface supports this row pitch. Shared by
/// MaterializeBlockPointer and LowerTo2DBlockLoad so they cannot drift.
/// A constant pitch must be >= 64 bytes, meet the target alignment and fit in
/// 24 bits.
/// A runtime pitch needs a stride value and a full row of >= 64 bytes.
bool isBlockPitchSupported(std::optional<int64_t> constPitchBytes,
                           bool hasRuntimeStride, int64_t fullRowBytes,
                           unsigned pitchAlignment);

/// Whether the stride-one index `v` is provably a multiple of `divisor`.
bool isDescriptorIndexAligned(triton::intel::ModuleAxisInfoAnalysis &axisInfo,
                              Value v, unsigned divisor);

/// Whether a scalar or integer attribute is divisible, treating null as zero.
bool isProvablyMultipleOf(OpFoldResult v, int64_t divisor,
                          triton::intel::ModuleAxisInfoAnalysis &axisInfo);

/// Build an i1 that is true when the runtime pitch `stride * elemSizeInBytes`
/// is at least 64 bytes, a multiple of `pitchAlignment` (the target's, see
/// `get2DBlockIOPitchAlignment`), within 24 bits, and covers a row of the
/// tile, `fullRowBytes` (the widest `base_width` a message gets before the
/// base is aligned down to 64 bytes). Computed in i64, so a stride that would
/// wrap in i32 fails. Null for a stride that is not an index or an integer of
/// at most 64 bits.
Value materializeRuntimePitchCheck(OpBuilder &builder, Location loc,
                                   Value stride, unsigned elemSizeInBytes,
                                   int64_t fullRowBytes,
                                   unsigned pitchAlignment);

/// Build `stride * elemSizeInBytes` as an i32; null for non-integer stride.
Value materializePitchBytes(OpBuilder &builder, Location loc, Value stride,
                            unsigned elemSizeInBytes);

/// True when `other` is absent or a positive-zero splat, the only fill value
/// the 2D block message's HW boundary check can produce. `-0.0` is excluded
/// to avoid flipping masked-out elements' sign bit.
bool isZeroFillOther(Value other);

/// A mask of the form `(rowBase + arange(0, N)) < bound`, or the same compare
/// written `bound > (rowBase + arange(0, N))`, broadcast along every other dim
/// (contiguous dim and any batch dims). Expressible as a 2D block load's
/// `base_height` instead of per-element predication.
///
/// `extraPred`, if non-null, is a batch-dims-only predicate ANDed into the
/// original mask (degenerate along the pitch and contiguous dims, so it's
/// uniform per hardware block-load message); the caller ANDs it into its
/// own per-message select instead of folding it into `base_height`. When the
/// AND sits below the final broadcast (`tt-reorder-broadcast`), `extraPred`
/// has that narrower shape rather than the mask's; use
/// `materializeExtraPred` to get a full-shape value.
struct RowLimitMaskInfo {
  unsigned boundedDim;
  Value rowBase;
  Value bound;
  Value extraPred;
};

/// Match `mask` against the row-limit pattern above for a tensor of any
/// rank >= 2: `matchBoundaryCheckMask` with no column bound and at most one
/// uniform conjunct, the one `extraPred` holds.
std::optional<RowLimitMaskInfo> matchRowLimitMask(Value mask, Value other,
                                                  ArrayRef<int64_t> tensorShape,
                                                  unsigned contiguousDim,
                                                  bool pitchDimIsBroadcast);

/// A boundary-check mask matched conjunct by conjunct: an AND of bounds
/// `(base + arange(0, extent)) < bound`, or the same compare written
/// `bound > (base + arange(0, extent))`, on the pitch dim, the
/// memory-contiguous dim, or both, and any number of predicates uniform along
/// both surface dims. The bounds map onto the 2D block message's own
/// `base_height` and `base_width` clamps, so the mask needs no per-element
/// predication at all. Both clamps are relative to the tensor's first row and
/// column, `clamp(bound - base, 0, extent)` (see `computeRowLimitHeight`), and
/// never exceed the tile.
///
/// `rowBound`/`colBound` are null when that dim carries no bound, else the
/// splat's scalar or, with `allowConstBounds`, the value of a splat constant as
/// an `IntegerAttr` of the compare's type; `rowBase`/`colBase` are null when
/// the index is a bare `arange`.
///
/// `extraPreds` are the uniform conjuncts (batch-dim predicates, or scalar
/// flags splatted to the mask's shape), each as `extraPred` in
/// `RowLimitMaskInfo`: the caller ANDs them into its own per-message select.
struct BoundaryMaskInfo {
  unsigned boundedDim; // the pitch dim, as in `RowLimitMaskInfo`
  Value rowBase;
  OpFoldResult rowBound;
  Value colBase;
  OpFoldResult colBound;
  SmallVector<Value> extraPreds;
};

/// Match `mask` against the pattern above for a tensor of any rank >= 2.
/// Fails unless every conjunct is recognised, `other` is
/// zero-fill-compatible, and a bound is present; a row bound also needs a
/// non-broadcast pitch dim. Each bound is i32 or i64 with the base of the
/// compare's own type (no extension between them), and may be ANDed with
/// `index >= 0`, which is dropped only if \p loadOp proves the index base
/// non-negative (see `triton::valueIsNonNegative`); without it only a bare
/// `arange` qualifies. A splat constant bound is matched only with
/// \p allowConstBounds.
std::optional<BoundaryMaskInfo>
matchBoundaryCheckMask(Value mask, Value other, ArrayRef<int64_t> tensorShape,
                       unsigned contiguousDim, bool pitchDimIsBroadcast,
                       Operation *loadOp, bool allowConstBounds = false);

/// Whether a matched column bound can become a runtime `base_width`; true when
/// \p info has none.
///
/// The surface width and the X coordinate both have to be a whole number of
/// `get2DBlockIOWidthGranuleBytes` granules for the message to be legal, which
/// is what `satisfies2DBlockReadAlignment` demands of a descriptor's inner
/// shape and index. The width is `bound - colBase`, so both carry the
/// requirement, and so does the origin shift the lowering derives from it. An
/// unknown divisibility refuses: neither value comes with an alignment
/// contract. Sub-byte elements refuse, as the width is counted in bytes.
///
/// Both `ttig.block_io`-stamping in `MaterializeBlockPointer` and the rewrite
/// in `LowerTo2DBlockLoad` must agree on this, or a load gets de-anchored
/// without gaining a 2D block read. Packed-load alignment additionally rejects
/// a compensated d64 base or an offset X that is not representable in packed
/// elements; those checks are in the lowering pass and in this utility.
bool colLimitIsHWCompatible(const BoundaryMaskInfo &info,
                            triton::intel::ModuleAxisInfoAnalysis &axisInfo,
                            unsigned elemSizeInBits);

/// A store mask's `base + arange(0, extent) < bound` along one surface dim, as
/// `BoundaryMaskInfo` holds it (`base` null for a bare `arange`).
struct StoreDimClamp {
  Value base;
  OpFoldResult bound;
  int64_t extent;
};

/// The dims along which a 2D block store's surface can enforce its mask.
struct StoreBoundaryClamp {
  std::optional<StoreDimClamp> row, col;
};

/// The clamps for the mask of \p op, constant bounds allowed: a dim's base must
/// be a multiple of `PowerOf2Ceil(extent)`, so `base + arange` cannot wrap, and
/// a column must pass `colLimitIsHWCompatible`. No dim clamps for a uniform
/// conjunct, with `TRITON_INTEL_DISABLE_STORE_BOUNDARY_CLAMP` set, or unless
/// the constant pitch \p pitchBytes covers the widest surface: the tensor's row
/// bytes, at least 64, plus any base alignment compensation.
StoreBoundaryClamp
matchStoreBoundaryClamp(triton::StoreOp op, unsigned contiguousDim,
                        std::optional<int64_t> pitchBytes,
                        triton::intel::ModuleAxisInfoAnalysis &axisInfo);

/// Return `extraPred` as a value of type \p maskTy: unchanged if it already has
/// that shape, else broadcast to it straight from its innermost source (so
/// no broadcast-of-broadcast is left behind).
Value materializeExtraPred(OpBuilder &builder, Location loc, Value extraPred,
                           RankedTensorType maskTy);

/// Compute `clamp(bound - rowBase, 0, rowExtent)` as an i32. `bound` and
/// `rowBase` are i32 or i64; the result is exact for any value, including i64
/// inputs whose difference overflows. `rowBase` may be null.
Value computeRowLimitHeight(OpBuilder &builder, Location loc, Value bound,
                            Value rowBase, int64_t rowExtent);

/// The column counterpart of `computeRowLimitHeight`, in bytes:
/// `clamp(bound - colBase, 0, colExtent) * elemSizeInBytes` as an i32.
/// `colBase` may be null.
Value computeColLimitWidth(OpBuilder &builder, Location loc, Value bound,
                           Value colBase, int64_t colExtent,
                           unsigned elemSizeInBytes);

} // namespace mlir::triton::gpu::intel

#endif // TRITONINTELGPU_TRANSFORMS_BLOCKIOUTILS_H
