//===-TritonGENToLLVMIRTranslation.cpp - TritonGEN Dialect to LLVM IR -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a translation between the TritonGEN dialect and LLVM IR.
//
//===----------------------------------------------------------------------===//

#include "Target/LLVMIR/Dialect/TritonGEN/TritonGENToLLVMIRTranslation.h"

#include "Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"

namespace {
using namespace mlir;
class TritonGENDialectLLVMIRTranslationInterface
    : public LLVMTranslationDialectInterface {
public:
  using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;

  LogicalResult
  amendOperation(Operation *op, ArrayRef<llvm::Instruction *> instructions,
                 NamedAttribute attribute,
                 LLVM::ModuleTranslation &moduleTranslation) const final {
    StringRef attrName = attribute.getName().getValue();
    if (!attrName.starts_with("triton_gen"))
      return success();

    // A floating-point op of constants is folded and leaves no instruction.
    if (attrName ==
        triton::TritonGEN::TritonGENDialect::getKeepFPMathAttrName()) {
      for (llvm::Instruction *inst : instructions)
        inst->setMetadata(attrName, llvm::MDNode::get(inst->getContext(), {}));
      return success();
    }

    if (attrName ==
        triton::TritonGEN::TritonGENDialect::getFPRoundingModeAttrName()) {
      auto roundingModeAttr = dyn_cast<IntegerAttr>(attribute.getValue());
      if (!roundingModeAttr)
        return op->emitOpError(
            "Expecting integer attribute for FPRoundingMode");

      int64_t roundingMode = roundingModeAttr.getInt();
      if (instructions.empty()) {
        // The IRBuilder constant-folded the op (e.g. an fdiv of two constants).
        // No instruction to decorate.
        if (roundingMode == 0)
          return success();
        return op->emitOpError("cannot apply a non-RTE FPRoundingMode to a "
                               "constant-folded operation");
      }

      return handleFPRoundingMode(instructions.front(), roundingMode);
    }

    if (instructions.size() != 1)
      return op->emitOpError("Expecting a single instruction");

    assert(
        attrName ==
            triton::TritonGEN::TritonGENDialect::getCacheControlsAttrName() &&
        "Expecting cache controls attribute");
    auto decorationAttr =
        dyn_cast<triton::TritonGEN::DecorationCacheControlAttr>(
            attribute.getValue());
    if (!decorationAttr)
      return op->emitOpError(
          "Expecting triton_gen.decoration_cache_control attribute");
    return handleDecorationCacheControl(op, instructions.front(),
                                        decorationAttr);
  }

private:
  template <typename IntTy>
  static llvm::Metadata *getConstantIntMD(llvm::Type *type, IntTy val) {
    return llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(type, val));
  }

  static LogicalResult handleFPRoundingMode(llvm::Instruction *inst,
                                            int64_t roundingMode) {
    llvm::LLVMContext &ctx = inst->getContext();
    llvm::Type *i32Ty = llvm::IntegerType::getInt32Ty(ctx);
    // SPIR-V DecorationFPRoundingMode = 39
    constexpr uint32_t decorationFPRoundingMode = 39;
    llvm::Metadata *innerMD[] = {
        getConstantIntMD(i32Ty, decorationFPRoundingMode),
        getConstantIntMD(i32Ty, static_cast<uint32_t>(roundingMode))};
    llvm::Metadata *outerMD[] = {llvm::MDNode::get(ctx, innerMD)};
    inst->setMetadata("spirv.Decorations", llvm::MDNode::get(ctx, outerMD));
    return success();
  }

  static LogicalResult handleDecorationCacheControl(
      Operation *op, llvm::Instruction *inst,
      triton::TritonGEN::DecorationCacheControlAttr attribute) {
    ArrayRef<Attribute> attrs = attribute.getDecorations();
    SmallVector<llvm::Metadata *> decorations;
    llvm::LLVMContext &ctx = inst->getContext();
    llvm::Type *i32Ty = llvm::IntegerType::getInt32Ty(ctx);
    llvm::transform(
        attrs, std::back_inserter(decorations),
        [&ctx, i32Ty](Attribute attr) -> llvm::Metadata * {
          return TypeSwitch<Attribute, llvm::Metadata *>(attr)
              .Case<triton::TritonGEN::LoadCacheControlDecorationAttr,
                    triton::TritonGEN::StoreCacheControlDecorationAttr>(
                  [&ctx, i32Ty](auto attr) {
                    constexpr size_t decorationCacheControlArity = 4;
                    constexpr uint32_t loadCacheControlKey = 6442;
                    constexpr uint32_t storeCacheControlKey = 6443;
                    constexpr uint32_t decorationKey =
                        std::is_same_v<
                            decltype(attr),
                            triton::TritonGEN::LoadCacheControlDecorationAttr>
                            ? loadCacheControlKey
                            : storeCacheControlKey;
                    std::array<uint32_t, decorationCacheControlArity> values{
                        decorationKey, attr.getCacheLevel(),
                        static_cast<uint32_t>(attr.getCacheControl()),
                        attr.getOperandNumber()};
                    std::array<llvm::Metadata *, decorationCacheControlArity>
                        metadata;
                    llvm::transform(values, metadata.begin(),
                                    [i32Ty](uint32_t value) {
                                      return getConstantIntMD(i32Ty, value);
                                    });
                    return llvm::MDNode::get(ctx, metadata);
                  });
        });
    constexpr llvm::StringLiteral decorationCacheControlMDName =
        "spirv.DecorationCacheControlINTEL";
    inst->setMetadata(decorationCacheControlMDName,
                      llvm::MDNode::get(ctx, decorations));
    return success();
  }
};
} // namespace

namespace mlir {
void registerTritonGENDialectTranslation(DialectRegistry &registry) {
  registry.insert<triton::TritonGEN::TritonGENDialect>();
  registry.addExtension(
      +[](MLIRContext *ctx, triton::TritonGEN::TritonGENDialect *dialect) {
        dialect->addInterfaces<TritonGENDialectLLVMIRTranslationInterface>();
      });
}

void registerTritonGENDialectTranslation(MLIRContext &context) {
  DialectRegistry registry;
  registerTritonGENDialectTranslation(registry);
  context.appendDialectRegistry(registry);
}
} // namespace mlir
