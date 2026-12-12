#ifndef TRITON_DIALECT_TRITONINSTRUMENT_IR_FPSANI8DOTINTERFACE_H_
#define TRITON_DIALECT_TRITONINSTRUMENT_IR_FPSANI8DOTINTERFACE_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectInterface.h"
#include "llvm/ADT/ArrayRef.h"

namespace mlir::triton::instrument {

/// Implemented by a backend dialect to let FPSan lower `tt.dot` through
/// `tti.dot_i8` on that backend's matrix engine. Backends without an
/// implementation keep the generic tile emulation. NVIDIA MMAv2 is built into
/// the pass and does not use this interface.
class FpSanI8DotInterface : public DialectInterface::Base<FpSanI8DotInterface> {
public:
  FpSanI8DotInterface(Dialect *dialect) : Base(dialect) {}

  /// Whether `tti.dot_i8` is lowered on the target of `module`.
  virtual bool supportsI8Dot(ModuleOp module) const = 0;

  /// Native fragment of one i8 dot instruction, as {M, N, K}.
  virtual std::array<int64_t, 3> getI8DotShape(ModuleOp module) const = 0;

  /// Result layout of a `tti.dot_i8` over an M x N tile, spread over
  /// `numWarps` warps. The caller guarantees M and N are multiples of the
  /// native fragment and that every warp gets at least one fragment.
  virtual Attribute getI8DotResultLayout(ModuleOp module,
                                         ArrayRef<int64_t> tileShape,
                                         unsigned numWarps) const = 0;

  /// Operand layout (opIdx 0 = A, 1 = B) of an i8 `tti.dot_i8` whose result
  /// has layout `resultLayout`.
  virtual Attribute getI8DotOperandLayout(unsigned opIdx,
                                          Attribute resultLayout) const = 0;
};

} // namespace mlir::triton::instrument

#endif // TRITON_DIALECT_TRITONINSTRUMENT_IR_FPSANI8DOTINTERFACE_H_
