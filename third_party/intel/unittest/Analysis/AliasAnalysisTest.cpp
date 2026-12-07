#include "intel/include/Analysis/AliasAnalysis.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

using namespace mlir;

namespace {

class AliasAnalysisTest : public ::testing::Test {
public:
  void SetUp() override {
    ctx.getOrLoadDialect<arith::ArithDialect>();
    ctx.getOrLoadDialect<func::FuncDialect>();
    ctx.getOrLoadDialect<scf::SCFDialect>();
    ctx.getOrLoadDialect<triton::TritonDialect>();
    ctx.getOrLoadDialect<triton::gpu::TritonGPUDialect>();
    ctx.getOrLoadDialect<triton::gpu::intel::TritonIntelGPUDialect>();
    ctx.getOrLoadDialect<triton::TritonGEN::TritonGENDialect>();
    builder = std::make_unique<OpBuilder>(&ctx);
  }

  OwningOpRef<ModuleOp> parse(StringRef ir) {
    return parseSourceString<ModuleOp>(ir, &ctx);
  }

  // Returns an owning handle to the module so the caller controls its
  // lifetime. MLIR ops created via ModuleOp::create() are owned by nothing, so
  // handing back a raw ModuleOp would leak (caught by LeakSanitizer).
  OwningOpRef<ModuleOp> createModule() {
    auto loc = builder->getUnknownLoc();
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    return module;
  }

  triton::FuncOp createFunction(ModuleOp module, StringRef name,
                                ArrayRef<Type> argTypes) {
    OpBuilder::InsertionGuard guard(*builder);
    builder->setInsertionPointToEnd(module.getBody());

    auto funcType = builder->getFunctionType(argTypes, {});
    auto funcOp = triton::FuncOp::create(*builder, builder->getUnknownLoc(),
                                         name, funcType);
    funcOp.addEntryBlock();
    builder->setInsertionPointToStart(&funcOp.getBody().front());

    return funcOp;
  }

  /// Like createFunction, but appends an empty `tt.return` at the end of
  /// the entry block and leaves the insertion point immediately BEFORE
  /// the return so the body can be built without caring about the
  /// terminator.
  triton::FuncOp createFunctionWithReturn(ModuleOp module, StringRef name,
                                          ArrayRef<Type> argTypes) {
    auto funcOp = createFunction(module, name, argTypes);
    // createFunction restores the insertion point on exit (via its
    // InsertionGuard), so we must explicitly re-enter the function body
    // before creating the terminator.
    builder->setInsertionPointToStart(&funcOp.getBody().front());
    auto loc = builder->getUnknownLoc();
    auto ret = triton::ReturnOp::create(*builder, loc, ValueRange{});
    builder->setInsertionPoint(ret);
    return funcOp;
  }

  /// Creates a tt.load with the default cache policy.
  triton::LoadOp makeLoad(Value ptr) {
    return triton::LoadOp::create(*builder, builder->getUnknownLoc(), ptr);
  }

  Type getPtrType(Type elemType) { return triton::PointerType::get(elemType); }

protected:
  MLIRContext ctx;
  std::unique_ptr<OpBuilder> builder;
};

// ===----------------------------------------------------------------------===//
// Test Alias Detection
// ===----------------------------------------------------------------------===//

TEST_F(AliasAnalysisTest, TwoLoadsSameArgDifferentOffsets) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto offset1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                           builder->getI32IntegerAttr(0));
  auto ptr1 = triton::AddPtrOp::create(*builder, loc, ptrType, arg0, offset1);
  auto load1 = makeLoad(ptr1);

  auto offset2 = arith::ConstantOp::create(*builder, loc, i32Type,
                                           builder->getI32IntegerAttr(16));
  auto ptr2 = triton::AddPtrOp::create(*builder, loc, ptrType, arg0, offset2);
  auto load2 = makeLoad(ptr2);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load1),
              ::testing::Contains(load2.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(load2),
              ::testing::Contains(load1.getOperation()));
}

// Distinct pointer arguments may alias: the caller can pass one buffer for
// both, so every pair of args below is MayAlias (GH#8987). The cache-hint
// heuristic assumes they do not overlap.
TEST_F(AliasAnalysisTest, TwoLoadsDistinctArgs) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);

  auto load1 = makeLoad(arg0);
  auto load2 = makeLoad(arg1);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load1),
              ::testing::ElementsAre(load2.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(load2),
              ::testing::ElementsAre(load1.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load1.getOperation()),
      ::testing::IsEmpty());
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load2.getOperation()),
      ::testing::IsEmpty());
}

TEST_F(AliasAnalysisTest, LoadAndStoreSameArg) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto offset1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                           builder->getI32IntegerAttr(0));
  auto ptr1 = triton::AddPtrOp::create(*builder, loc, ptrType, arg0, offset1);
  auto load = makeLoad(ptr1);

  auto offset2 = arith::ConstantOp::create(*builder, loc, i32Type,
                                           builder->getI32IntegerAttr(32));
  auto ptr2 = triton::AddPtrOp::create(*builder, loc, ptrType, arg0, offset2);
  auto value = arith::ConstantOp::create(*builder, loc, builder->getF16Type(),
                                         builder->getF16FloatAttr(1.0));
  auto storeOp = triton::StoreOp::create(*builder, loc, ptr2, value);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load),
              ::testing::Contains(storeOp.getOperation()));
  // The cache-hint heuristic keeps ops on the same argument as peers.
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load.getOperation()),
      ::testing::ElementsAre(storeOp.getOperation()));
}

TEST_F(AliasAnalysisTest, LoadAndStoreDistinctArgs) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);
  auto argB = funcOp.getArgument(1);

  auto load = makeLoad(argA);

  auto value = arith::ConstantOp::create(*builder, loc, builder->getF16Type(),
                                         builder->getF16FloatAttr(1.0));
  auto storeOp = triton::StoreOp::create(*builder, loc, argB, value);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load),
              ::testing::ElementsAre(storeOp.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load.getOperation()),
      ::testing::IsEmpty());
}

TEST_F(AliasAnalysisTest, SCFForIterCarriedPointer_JoinsWithInit) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto lb = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(0));
  auto ub = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(10));
  auto step = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(1));

  auto forOp =
      scf::ForOp::create(*builder, loc, lb, ub, step, ValueRange{argA});

  {
    OpBuilder::InsertionGuard loopGuard(*builder);
    builder->setInsertionPointToStart(forOp.getBody());
    auto iterPtr = forOp.getRegionIterArg(0);
    makeLoad(iterPtr);
    scf::YieldOp::create(*builder, loc, ValueRange{iterPtr});
  }

  builder->setInsertionPoint(funcOp.front().getTerminator());
  auto value = arith::ConstantOp::create(*builder, loc, builder->getF16Type(),
                                         builder->getF16FloatAttr(1.0));
  auto storeOp = triton::StoreOp::create(*builder, loc, argA, value);

  triton::LoadOp loadInLoop;
  forOp.getBody()->walk([&](triton::LoadOp op) { loadInLoop = op; });

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(loadInLoop),
              ::testing::Contains(storeOp.getOperation()));
}

TEST_F(AliasAnalysisTest, OpaqueLoadAliasesOpaqueAtomic) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getI32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);

  // Create an opaque pointer via arith.select (not recognized by analysis)
  auto i1Type = builder->getI1Type();
  auto condition = arith::ConstantOp::create(
      *builder, loc, i1Type, builder->getIntegerAttr(i1Type, 1));
  auto opaquePtr =
      arith::SelectOp::create(*builder, loc, condition, arg0, arg1);

  // Atomic on opaque pointer
  auto atomicValue = arith::ConstantOp::create(
      *builder, loc, builder->getI32Type(), builder->getI32IntegerAttr(1));
  auto atomicOp = triton::AtomicRMWOp::create(
      *builder, loc, builder->getI32Type(), triton::RMWOp::ADD,
      opaquePtr.getResult(), atomicValue, /*mask=*/Value(),
      /*sem=*/triton::MemSemantic::RELAXED,
      /*scope=*/triton::MemSyncScope::GPU);

  // Load from another opaque pointer (also via select)
  auto arg0_2 = funcOp.getArgument(0);
  auto arg1_2 = funcOp.getArgument(1);
  auto opaquePtr2 =
      arith::SelectOp::create(*builder, loc, condition, arg1_2, arg0_2);
  auto loadOp = makeLoad(opaquePtr2.getResult());

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(loadOp),
              ::testing::Contains(atomicOp.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(loadOp.getOperation()),
      ::testing::Contains(atomicOp.getOperation()));
}

TEST_F(AliasAnalysisTest, AtomicOnDistinctArgAliasesLoad) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getI32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);
  auto argB = funcOp.getArgument(1);

  // Atomic on resolved pointer A
  auto atomicValue = arith::ConstantOp::create(
      *builder, loc, builder->getI32Type(), builder->getI32IntegerAttr(1));
  auto atomicOp =
      triton::AtomicRMWOp::create(*builder, loc, builder->getI32Type(),
                                  triton::RMWOp::ADD, argA, atomicValue,
                                  /*mask=*/Value(),
                                  /*sem=*/triton::MemSemantic::RELAXED,
                                  /*scope=*/triton::MemSyncScope::GPU);

  // Load from resolved pointer B: a distinct arg, which may still point into
  // A's buffer.
  auto load = makeLoad(argB);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load),
              ::testing::ElementsAre(atomicOp.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load.getOperation()),
      ::testing::IsEmpty());
}

TEST_F(AliasAnalysisTest, OpaquePointerAliasesResolvedPointer) {
  // An opaque pointer (produced by an op the analysis doesn't model, e.g.
  // arith.select) has an unresolved origin. It must conservatively MayAlias
  // every tracked pointer — including resolved pointers derived directly
  // from a function argument that the opaque pointer could equal at runtime.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getI32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);

  // Opaque pointer: could be %arg0 or %arg1 at runtime.
  auto i1Type = builder->getI1Type();
  auto condition = arith::ConstantOp::create(
      *builder, loc, i1Type, builder->getIntegerAttr(i1Type, 1));
  auto opaquePtr =
      arith::SelectOp::create(*builder, loc, condition, arg0, arg1);

  // Load from the opaque pointer.
  auto opaqueLoad = makeLoad(opaquePtr.getResult());

  // Load from resolved %arg0 (which the opaque pointer may equal).
  auto resolvedLoadA = makeLoad(arg0);
  // Load from resolved %arg1 (same reasoning).
  auto resolvedLoadB = makeLoad(arg1);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  // Opaque pointer must MayAlias both resolved pointers.
  EXPECT_THAT(analysis.getAliasingMemOps(opaqueLoad),
              ::testing::Contains(resolvedLoadA.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(opaqueLoad),
              ::testing::Contains(resolvedLoadB.getOperation()));
  // And symmetrically: each resolved load must see the opaque load as a peer.
  EXPECT_THAT(analysis.getAliasingMemOps(resolvedLoadA),
              ::testing::Contains(opaqueLoad.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(resolvedLoadB),
              ::testing::Contains(opaqueLoad.getOperation()));
  // Resolved-vs-resolved distinct args MayAlias too.
  EXPECT_THAT(analysis.getAliasingMemOps(resolvedLoadA),
              ::testing::Contains(resolvedLoadB.getOperation()));

  // The heuristic keeps the opaque load as a peer of both resolved loads, but
  // assumes the two distinct arguments do not overlap.
  auto heuristic = [&](Operation *op) {
    return analysis.getCacheHintPeersAssumingDistinctArgs(op);
  };
  EXPECT_THAT(heuristic(opaqueLoad),
              ::testing::Contains(resolvedLoadA.getOperation()));
  EXPECT_THAT(heuristic(opaqueLoad),
              ::testing::Contains(resolvedLoadB.getOperation()));
  EXPECT_THAT(heuristic(resolvedLoadA),
              ::testing::Contains(opaqueLoad.getOperation()));
  EXPECT_THAT(heuristic(resolvedLoadB),
              ::testing::Contains(opaqueLoad.getOperation()));
  EXPECT_THAT(heuristic(resolvedLoadA), ::testing::Not(::testing::Contains(
                                            resolvedLoadB.getOperation())));
}

TEST_F(AliasAnalysisTest, ConvertLayoutPointerPassThrough) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());

  // Create a tensor-of-pointer type for load operand
  auto tensorPtrType = RankedTensorType::get({128}, ptrType);

  // Need a minimal blocked encoding
  auto cgaLayout = triton::gpu::CGAEncodingAttr::fromSplitParams(
      &ctx, /*CTAsPerCGA=*/{1}, /*CTASplitNum=*/{1}, /*CTAOrder=*/{0});
  auto blockedEnc = triton::gpu::BlockedEncodingAttr::get(
      &ctx, /*sizePerThread=*/{1}, /*threadsPerWarp=*/{32},
      /*warpsPerCTA=*/{1}, /*order=*/{0}, cgaLayout);
  auto tensorPtrTypeWithEnc = RankedTensorType::get({128}, ptrType, blockedEnc);

  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto basePtr = funcOp.getArgument(0);

  // Create splat (tensor-of-pointer from scalar pointer)
  auto splatPtr =
      triton::SplatOp::create(*builder, loc, tensorPtrType, basePtr);

  // Pass through convert_layout (on the pointer tensor)
  auto convertedPtr = triton::gpu::ConvertLayoutOp::create(
      *builder, loc, tensorPtrTypeWithEnc, splatPtr);

  // Load using the converted pointer
  auto loadedValue = triton::LoadOp::create(*builder, loc, convertedPtr);

  // Store using the base pointer (through a different chain)
  auto i32Type = builder->getI32Type();
  auto offset = arith::ConstantOp::create(*builder, loc, i32Type,
                                          builder->getI32IntegerAttr(64));
  auto storePtr =
      triton::AddPtrOp::create(*builder, loc, ptrType, basePtr, offset);
  auto storeValue = arith::ConstantOp::create(
      *builder, loc, builder->getF16Type(), builder->getF16FloatAttr(1.0));
  auto storeOp = triton::StoreOp::create(*builder, loc, storePtr, storeValue);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(loadedValue),
              ::testing::Contains(storeOp.getOperation()));
}

TEST_F(AliasAnalysisTest, ThreeLoadsSameArgReturnsBoth) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto loadA = makeLoad(arg0);
  auto loadB = makeLoad(arg0);
  auto loadC = makeLoad(arg0);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(loadA),
              ::testing::Contains(loadB.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(loadA),
              ::testing::Contains(loadC.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(loadB),
              ::testing::Contains(loadA.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(loadB),
              ::testing::Contains(loadC.getOperation()));
}

TEST_F(AliasAnalysisTest, DescriptorLoadAndDescriptorStoreSameBase) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto base = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto idx1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));

  auto tensorType = RankedTensorType::get({128, 64}, builder->getF32Type());
  auto descType = triton::TensorDescType::get({128, 64}, builder->getF32Type(),
                                              Attribute{});
  auto desc = triton::MakeTensorDescOp::create(*builder, loc, descType, base,
                                               ValueRange{c128, c64},
                                               ValueRange{c64_i64, c1});
  auto dload = triton::DescriptorLoadOp::create(*builder, loc, tensorType, desc,
                                                ValueRange{idx0, idx1},
                                                /*cachePolicy=*/Attribute());
  auto val = arith::ConstantOp::create(
      *builder, loc, tensorType,
      DenseElementsAttr::get(tensorType, builder->getF32FloatAttr(1.0)));
  auto storeOp = triton::DescriptorStoreOp::create(*builder, loc, desc, val,
                                                   ValueRange{idx0, idx1});

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(dload),
              ::testing::Contains(storeOp.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(dload.getOperation()),
      ::testing::ElementsAre(storeOp.getOperation()));
}

TEST_F(AliasAnalysisTest, DescriptorLoadAndRawLoadSameBase) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto base = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto idx1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));

  auto tensorType = RankedTensorType::get({128, 64}, builder->getF32Type());
  auto descType = triton::TensorDescType::get({128, 64}, builder->getF32Type(),
                                              Attribute{});
  auto desc = triton::MakeTensorDescOp::create(*builder, loc, descType, base,
                                               ValueRange{c128, c64},
                                               ValueRange{c64_i64, c1});
  auto dload = triton::DescriptorLoadOp::create(*builder, loc, tensorType, desc,
                                                ValueRange{idx0, idx1},
                                                /*cachePolicy=*/Attribute());
  auto rawload = makeLoad(base);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(dload),
              ::testing::Contains(rawload.getOperation()));
}

TEST_F(AliasAnalysisTest, DescriptorLoadAndStoresDistinctBases) {
  // Descriptors built on two distinct pointer args may still cover one buffer
  // (the caller can pass the same tensor for both), so a descriptor load
  // through one aliases a descriptor store and a raw store through the other.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto baseA = funcOp.getArgument(0);
  auto baseB = funcOp.getArgument(1);

  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));

  auto tensorType = RankedTensorType::get({128, 64}, builder->getF32Type());
  auto descType = triton::TensorDescType::get({128, 64}, builder->getF32Type(),
                                              Attribute{});
  auto descA = triton::MakeTensorDescOp::create(*builder, loc, descType, baseA,
                                                ValueRange{c128, c64},
                                                ValueRange{c64_i64, c1});
  auto descB = triton::MakeTensorDescOp::create(*builder, loc, descType, baseB,
                                                ValueRange{c128, c64},
                                                ValueRange{c64_i64, c1});
  auto dload = triton::DescriptorLoadOp::create(*builder, loc, tensorType,
                                                descA, ValueRange{idx0, idx0},
                                                /*cachePolicy=*/Attribute());
  auto val = arith::ConstantOp::create(
      *builder, loc, tensorType,
      DenseElementsAttr::get(tensorType, builder->getF32FloatAttr(1.0)));
  auto dstore = triton::DescriptorStoreOp::create(*builder, loc, descB, val,
                                                  ValueRange{idx0, idx0});
  auto scalar = arith::ConstantOp::create(*builder, loc, builder->getF32Type(),
                                          builder->getF32FloatAttr(1.0));
  auto rawStore = triton::StoreOp::create(*builder, loc, baseB, scalar);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(
      analysis.getAliasingMemOps(dload),
      ::testing::ElementsAre(dstore.getOperation(), rawStore.getOperation()));
  // tt.make_tensor_descriptor is Pure, so the heuristic sees only the stores,
  // both rooted in baseB.
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(dload.getOperation()),
      ::testing::IsEmpty());
}

TEST_F(AliasAnalysisTest, DescriptorLoadThroughSCFForIterArg) {
  // When a descriptor flows through scf.for iter_args, the
  // tt.descriptor_load's getDesc() is a block argument, not a direct
  // MakeTensorDescOp result. findMakeTensorDescOp must trace through the
  // iter_arg back to the original descriptor so the op is not dropped and
  // its base pointer is resolved correctly.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto base = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto idx1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));

  auto tensorType = RankedTensorType::get({128, 64}, builder->getF32Type());
  auto descType = triton::TensorDescType::get({128, 64}, builder->getF32Type(),
                                              Attribute{});
  auto desc = triton::MakeTensorDescOp::create(*builder, loc, descType, base,
                                               ValueRange{c128, c64},
                                               ValueRange{c64_i64, c1});

  auto lb = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(0));
  auto ub = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(10));
  auto step = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(1));
  auto forOp =
      scf::ForOp::create(*builder, loc, lb, ub, step, ValueRange{desc});

  triton::DescriptorLoadOp dload;
  {
    OpBuilder::InsertionGuard loopGuard(*builder);
    builder->setInsertionPointToStart(forOp.getBody());
    auto iterDesc = forOp.getRegionIterArg(0);
    dload = triton::DescriptorLoadOp::create(*builder, loc, tensorType,
                                             iterDesc, ValueRange{idx0, idx1},
                                             /*cachePolicy=*/Attribute());
    scf::YieldOp::create(*builder, loc, ValueRange{iterDesc});
  }

  builder->setInsertionPoint(funcOp.front().getTerminator());
  auto rawload = makeLoad(base);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  // The descriptor_load inside the loop must resolve through the iter_arg
  // to `base` and alias the raw load from `base`.
  EXPECT_THAT(analysis.getAliasingMemOps(dload),
              ::testing::Contains(rawload.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(rawload),
              ::testing::Contains(dload.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(dload.getOperation()),
      ::testing::ElementsAre(rawload.getOperation()));
}

// ===----------------------------------------------------------------------===//
// New Tests — Verifying Extended Analysis Behavior
// ===----------------------------------------------------------------------===//

TEST_F(AliasAnalysisTest, DescriptorThroughSCFIfMismatch) {
  // When a descriptor escapes an scf.if with mismatched branches (two
  // MakeTensorDescOps from different base pointers), the descriptor
  // becomes opaque and should conservatively MayAlias loads from either
  // base.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto baseA = funcOp.getArgument(0);
  auto baseB = funcOp.getArgument(1);

  auto i1Type = builder->getI1Type();
  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto condition = arith::ConstantOp::create(
      *builder, loc, i1Type, builder->getIntegerAttr(i1Type, 1));

  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));

  auto tensorType = RankedTensorType::get({128, 64}, builder->getF32Type());
  auto descType = triton::TensorDescType::get({128, 64}, builder->getF32Type(),
                                              Attribute{});

  // scf.if with mismatched descriptor branches
  auto ifOp = scf::IfOp::create(*builder, loc, descType, condition, true);
  {
    OpBuilder::InsertionGuard thenGuard(*builder);
    builder->setInsertionPointToStart(&ifOp.getThenRegion().front());
    auto descA = triton::MakeTensorDescOp::create(*builder, loc, descType,
                                                  baseA, ValueRange{c128, c64},
                                                  ValueRange{c64_i64, c1});
    scf::YieldOp::create(*builder, loc, ValueRange{descA.getResult()});
  }
  {
    OpBuilder::InsertionGuard elseGuard(*builder);
    builder->setInsertionPointToStart(&ifOp.getElseRegion().front());
    auto descB = triton::MakeTensorDescOp::create(*builder, loc, descType,
                                                  baseB, ValueRange{c128, c64},
                                                  ValueRange{c64_i64, c1});
    scf::YieldOp::create(*builder, loc, ValueRange{descB.getResult()});
  }

  auto opaqueDesc = ifOp.getResult(0);
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto idx1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto dload = triton::DescriptorLoadOp::create(
      *builder, loc, tensorType, opaqueDesc, ValueRange{idx0, idx1},
      /*cachePolicy=*/Attribute());

  auto loadA = makeLoad(baseA);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  // The opaque descriptor should MayAlias the raw load from baseA.
  EXPECT_THAT(analysis.getAliasingMemOps(dload),
              ::testing::Contains(loadA.getOperation()));
}

TEST_F(AliasAnalysisTest, InterfaceTrackedOpWithNoPointerIsPeer) {
  // Verify that ops implementing MemoryEffectOpInterface with Read/Write
  // effects (but not in the modeled types) are tracked as universal peers.
  // `tt.print` has MemWrite<GlobalMemory> and takes no pointer operands
  // (only a string prefix + optional variadic scalar args), so it becomes
  // a tracked op with a null pointer slot — a universal MayAlias peer.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);
  auto argB = funcOp.getArgument(1);

  auto loadA = makeLoad(argA);
  auto printOp =
      triton::PrintOp::create(*builder, loc, builder->getStringAttr("dbg"),
                              /*hex=*/builder->getBoolAttr(false), ValueRange{},
                              builder->getDenseI32ArrayAttr({}));
  auto loadB = makeLoad(argB);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(
      analysis.getAliasingMemOps(loadA),
      ::testing::ElementsAre(printOp.getOperation(), loadB.getOperation()));
  EXPECT_THAT(
      analysis.getAliasingMemOps(printOp.getOperation()),
      ::testing::ElementsAre(loadA.getOperation(), loadB.getOperation()));
  EXPECT_THAT(
      analysis.getAliasingMemOps(loadB),
      ::testing::ElementsAre(loadA.getOperation(), printOp.getOperation()));

  auto heuristic = [&](Operation *op) {
    return analysis.getCacheHintPeersAssumingDistinctArgs(op);
  };
  // The heuristic assumes the distinct-arg loads do not overlap.
  EXPECT_THAT(heuristic(loadA),
              ::testing::Not(::testing::Contains(loadB.getOperation())));
  EXPECT_THAT(heuristic(loadB),
              ::testing::Not(::testing::Contains(loadA.getOperation())));
  // The print op is a universal peer of both loads, and symmetrically.
  EXPECT_THAT(heuristic(loadA), ::testing::Contains(printOp.getOperation()));
  EXPECT_THAT(heuristic(loadB), ::testing::Contains(printOp.getOperation()));
  EXPECT_THAT(heuristic(printOp), ::testing::Contains(loadA.getOperation()));
  EXPECT_THAT(heuristic(printOp), ::testing::Contains(loadB.getOperation()));
}

TEST_F(AliasAnalysisTest, NonMemoryOpsDoNotPessimize) {
  // Verify that pure ops (no memory effects) are not tracked as peers: the
  // only peer of each load is the other load.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);
  auto argB = funcOp.getArgument(1);

  auto load1 = makeLoad(argA);

  // Pure ops
  auto i32Type = builder->getI32Type();
  auto c0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(0));
  auto c1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(1));
  auto sum = arith::AddIOp::create(*builder, loc, c0, c1);
  (void)sum;

  auto load2 = makeLoad(argB);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load1),
              ::testing::ElementsAre(load2.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(load2),
              ::testing::ElementsAre(load1.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load1.getOperation()),
      ::testing::IsEmpty());
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load2.getOperation()),
      ::testing::IsEmpty());
}

TEST_F(AliasAnalysisTest, OpaqueDescriptorPropagatesUnknown) {
  // Regression test for isPointerLike(TensorDescType) — a descriptor that
  // escapes control flow (via arith.select) should propagate Unknown and
  // conservatively MayAlias loads from either candidate base.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto baseA = funcOp.getArgument(0);
  auto baseB = funcOp.getArgument(1);

  auto i1Type = builder->getI1Type();
  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto condition = arith::ConstantOp::create(
      *builder, loc, i1Type, builder->getIntegerAttr(i1Type, 1));

  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));

  auto tensorType = RankedTensorType::get({128, 64}, builder->getF32Type());
  auto descType = triton::TensorDescType::get({128, 64}, builder->getF32Type(),
                                              Attribute{});

  auto descA = triton::MakeTensorDescOp::create(*builder, loc, descType, baseA,
                                                ValueRange{c128, c64},
                                                ValueRange{c64_i64, c1});
  auto descB = triton::MakeTensorDescOp::create(*builder, loc, descType, baseB,
                                                ValueRange{c128, c64},
                                                ValueRange{c64_i64, c1});

  // Opaque descriptor via arith.select (multiple candidates, no unique result)
  auto opaqueDesc =
      arith::SelectOp::create(*builder, loc, condition, descA, descB);

  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto idx1 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));
  auto dload = triton::DescriptorLoadOp::create(
      *builder, loc, tensorType, opaqueDesc.getResult(), ValueRange{idx0, idx1},
      /*cachePolicy=*/Attribute());

  auto loadA = makeLoad(baseA);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  // The opaque descriptor should MayAlias loadA (and symmetrically loadB).
  EXPECT_THAT(analysis.getAliasingMemOps(dload),
              ::testing::Contains(loadA.getOperation()));
}

TEST_F(AliasAnalysisTest, HeuristicUnboundEffectIsUniversalPeer) {
  // Impure inline asm declares a global write that names no operand, so the
  // heuristic lists it as a peer of a load through another argument, whatever
  // pointer operand it takes. A volatile tt.load declares such a write too, but
  // writes nothing: it is not a peer of the load through the other argument.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getI16Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);

  auto asmOp = triton::ElementwiseInlineAsmOp::create(
      *builder, loc, TypeRange{builder->getI16Type()}, /*asm_string=*/"",
      /*constraints=*/"=r,r", /*pure=*/false, /*packed_element=*/1,
      ValueRange{arg1});
  auto volatileLoad =
      triton::LoadOp::create(*builder, loc, arg1, /*isVolatile=*/true);
  auto load = makeLoad(arg0);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  auto heuristic = [&](Operation *op) {
    return analysis.getCacheHintPeersAssumingDistinctArgs(op);
  };
  EXPECT_THAT(heuristic(load), ::testing::ElementsAre(asmOp.getOperation()));
  EXPECT_THAT(heuristic(asmOp), ::testing::Contains(load.getOperation()));
  EXPECT_THAT(heuristic(volatileLoad),
              ::testing::Not(::testing::Contains(load.getOperation())));
}

TEST_F(AliasAnalysisTest, TtigDescriptorScatterResolvedToBase) {
  // ttig.descriptor_scatter resolves to its descriptor's base pointer, as
  // tt.descriptor_scatter does: the heuristic separates it from a load through
  // another argument; the sound query still lists it.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);
  auto baseB = funcOp.getArgument(1);

  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));

  auto descType =
      triton::TensorDescType::get({1, 64}, builder->getF32Type(), Attribute{});
  auto descB = triton::MakeTensorDescOp::create(*builder, loc, descType, baseB,
                                                ValueRange{c128, c64},
                                                ValueRange{c64_i64, c1});
  auto offsetsType = RankedTensorType::get({8}, i32Type);
  auto xOffsets = arith::ConstantOp::create(
      *builder, loc, offsetsType,
      DenseElementsAttr::get(offsetsType, builder->getI32IntegerAttr(0)));
  auto srcType = RankedTensorType::get({8, 64}, builder->getF32Type());
  auto src = arith::ConstantOp::create(
      *builder, loc, srcType,
      DenseElementsAttr::get(srcType, builder->getF32FloatAttr(1.0)));
  auto scatter = triton::gpu::intel::DescriptorScatterOp::create(
      *builder, loc, descB, xOffsets, idx0, src);
  auto load = makeLoad(argA);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load),
              ::testing::ElementsAre(scatter.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load.getOperation()),
      ::testing::IsEmpty());
}

TEST_F(AliasAnalysisTest, TtigDescriptorGatherResolvedToBase) {
  // ttig.descriptor_gather resolves to its descriptor's base pointer: the
  // heuristic keeps a store to that base as a peer and separates a store to
  // another argument; the sound query lists both.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto argA = funcOp.getArgument(0);
  auto baseB = funcOp.getArgument(1);

  auto i32Type = builder->getI32Type();
  auto i64Type = builder->getI64Type();
  auto c128 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(128));
  auto c64 = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(64));
  auto c64_i64 = arith::ConstantOp::create(*builder, loc, i64Type,
                                           builder->getI64IntegerAttr(64));
  auto c1 = arith::ConstantOp::create(*builder, loc, i64Type,
                                      builder->getI64IntegerAttr(1));
  auto idx0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(0));

  auto descType =
      triton::TensorDescType::get({1, 64}, builder->getF32Type(), Attribute{});
  auto descB = triton::MakeTensorDescOp::create(*builder, loc, descType, baseB,
                                                ValueRange{c128, c64},
                                                ValueRange{c64_i64, c1});
  auto offsetsType = RankedTensorType::get({8}, i32Type);
  auto xOffsets = arith::ConstantOp::create(
      *builder, loc, offsetsType,
      DenseElementsAttr::get(offsetsType, builder->getI32IntegerAttr(0)));
  auto resultType = RankedTensorType::get({8, 64}, builder->getF32Type());
  auto gather = triton::gpu::intel::DescriptorGatherOp::create(
      *builder, loc, resultType, descB, xOffsets, idx0);
  auto value = arith::ConstantOp::create(*builder, loc, builder->getF32Type(),
                                         builder->getF32FloatAttr(1.0));
  auto storeB = triton::StoreOp::create(*builder, loc, baseB, value);
  auto storeA = triton::StoreOp::create(*builder, loc, argA, value);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(
      analysis.getAliasingMemOps(gather.getOperation()),
      ::testing::ElementsAre(storeB.getOperation(), storeA.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(gather.getOperation()),
      ::testing::ElementsAre(storeB.getOperation()));
}

TEST_F(AliasAnalysisTest, CallIsUniversalPeer) {
  // A tt.call has no effect interface; a noinline callee may touch any memory,
  // so the call is a peer of every op in both queries, whatever it is passed.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF32Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);

  auto call = triton::CallOp::create(*builder, loc, StringRef("callee"),
                                     TypeRange{}, ValueRange{arg1});
  auto load = makeLoad(arg0);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(load),
              ::testing::ElementsAre(call.getOperation()));
  EXPECT_THAT(analysis.getAliasingMemOps(call.getOperation()),
              ::testing::ElementsAre(load.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load.getOperation()),
      ::testing::ElementsAre(call.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(call.getOperation()),
      ::testing::ElementsAre(load.getOperation()));
}

TEST_F(AliasAnalysisTest, QueryCreatedAfterConstructionGetsEveryTrackedOp) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp =
      createFunctionWithReturn(*module, "test_func", {ptrType, ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);

  auto value = arith::ConstantOp::create(*builder, loc, builder->getF16Type(),
                                         builder->getF16FloatAttr(1.0));
  auto storeOp = triton::StoreOp::create(*builder, loc, arg1, value);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  auto load = makeLoad(arg0);
  EXPECT_THAT(analysis.getAliasingMemOps(load),
              ::testing::Contains(storeOp.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(load.getOperation()),
      ::testing::Contains(storeOp.getOperation()));
}

TEST_F(AliasAnalysisTest, NoInterfaceQueryGetsEveryTrackedOp) {
  // ttg.barrier has no effect interface, so it is not collected; it may still
  // touch memory, so it gets every tracked op.
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto load = makeLoad(arg0);
  auto barrier = triton::gpu::BarrierOp::create(*builder, loc,
                                                triton::gpu::AddrSpace::Local);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(barrier.getOperation()),
              ::testing::ElementsAre(load.getOperation()));
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(barrier.getOperation()),
      ::testing::ElementsAre(load.getOperation()));
}

TEST_F(AliasAnalysisTest, PureQueryGetsNoPeer) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  makeLoad(arg0);
  auto i32Type = builder->getI32Type();
  auto c0 = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(0));
  auto sum = arith::AddIOp::create(*builder, loc, c0, c0);

  mlir::triton::intel::AliasAnalysis analysis(funcOp);
  EXPECT_THAT(analysis.getAliasingMemOps(sum.getOperation()),
              ::testing::IsEmpty());
  EXPECT_THAT(
      analysis.getCacheHintPeersAssumingDistinctArgs(sum.getOperation()),
      ::testing::IsEmpty());
}

// ===----------------------------------------------------------------------===//
// Test PointerRoots accessor
// ===----------------------------------------------------------------------===//

using ::mlir::triton::intel::AliasAnalysis;

TEST_F(AliasAnalysisTest, PointerRootsKnownViaAddPtr) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto off = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(16));
  auto ptr = triton::AddPtrOp::create(*builder, loc, ptrType, arg0, off);
  auto load = makeLoad(ptr);

  AliasAnalysis analysis(funcOp);
  auto result = analysis.getPointerRoots(load.getPtr());
  EXPECT_EQ(result.kind, AliasAnalysis::PointerRootKind::Known);
  EXPECT_THAT(result.roots, ::testing::ElementsAre(arg0));
}

TEST_F(AliasAnalysisTest, PointerRootsKnownViaSplat) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto splatType = RankedTensorType::get({16}, ptrType);
  auto splat = triton::SplatOp::create(*builder, loc, splatType, arg0);
  auto load = makeLoad(splat);

  AliasAnalysis analysis(funcOp);
  auto result = analysis.getPointerRoots(load.getPtr());
  EXPECT_EQ(result.kind, AliasAnalysis::PointerRootKind::Known);
  EXPECT_THAT(result.roots, ::testing::ElementsAre(arg0));
}

TEST_F(AliasAnalysisTest, PointerRootsUnknownViaArithSelect) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(
      *module, "test_func", {ptrType, ptrType, builder->getI1Type()});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);
  auto arg1 = funcOp.getArgument(1);
  auto cond = funcOp.getArgument(2);

  // arith.select on pointers: opaque producer — must be Unknown.
  auto sel = arith::SelectOp::create(*builder, loc, cond, arg0, arg1);
  auto load = makeLoad(sel.getResult());

  AliasAnalysis analysis(funcOp);
  auto result = analysis.getPointerRoots(load.getPtr());
  EXPECT_EQ(result.kind, AliasAnalysis::PointerRootKind::Unknown);
  EXPECT_TRUE(result.roots.empty());
}

TEST_F(AliasAnalysisTest, PointerRootsNotTrackedForNonMemOpPointer) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  // Build a pointer value that is never used by a tracked memory op. The
  // analysis only seeds the pointerRoots map from collected mem-op pointers,
  // so this value is NotTracked.
  auto i32Type = builder->getI32Type();
  auto off = arith::ConstantOp::create(*builder, loc, i32Type,
                                       builder->getI32IntegerAttr(4));
  auto ptr = triton::AddPtrOp::create(*builder, loc, ptrType, arg0, off);
  // No load/store consumes `ptr`.

  AliasAnalysis analysis(funcOp);
  auto result = analysis.getPointerRoots(ptr.getResult());
  EXPECT_EQ(result.kind, AliasAnalysis::PointerRootKind::NotTracked);
  EXPECT_TRUE(result.roots.empty());
}

TEST_F(AliasAnalysisTest, PointerRootsKnownThroughScfForIterArg) {
  OwningOpRef<ModuleOp> module = createModule();
  auto ptrType = getPtrType(builder->getF16Type());
  auto funcOp = createFunctionWithReturn(*module, "test_func", {ptrType});
  auto loc = builder->getUnknownLoc();
  auto arg0 = funcOp.getArgument(0);

  auto i32Type = builder->getI32Type();
  auto lb = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(0));
  auto ub = arith::ConstantOp::create(*builder, loc, i32Type,
                                      builder->getI32IntegerAttr(4));
  auto step = arith::ConstantOp::create(*builder, loc, i32Type,
                                        builder->getI32IntegerAttr(1));

  auto forOp =
      scf::ForOp::create(*builder, loc, lb, ub, step, ValueRange{arg0});

  {
    OpBuilder::InsertionGuard guard(*builder);
    builder->setInsertionPointToStart(forOp.getBody());
    auto iter = forOp.getRegionIterArg(0);
    auto load = makeLoad(iter);
    (void)load;
    scf::YieldOp::create(*builder, loc, ValueRange{iter});
  }

  AliasAnalysis analysis(funcOp);
  auto iter = forOp.getRegionIterArg(0);
  auto result = analysis.getPointerRoots(iter);
  EXPECT_EQ(result.kind, AliasAnalysis::PointerRootKind::Known);
  EXPECT_THAT(result.roots, ::testing::ElementsAre(arg0));
}

// ===----------------------------------------------------------------------===//
// Test mayClobber (static: no AliasAnalysis is constructed)
// ===----------------------------------------------------------------------===//

/// The ops of type `OpT` in `module`, in walk (post) order.
template <typename OpT> SmallVector<Operation *> opsOfType(ModuleOp module) {
  SmallVector<Operation *> ops;
  module.walk([&](OpT op) { ops.push_back(op.getOperation()); });
  return ops;
}

/// The pointer of the first tt.load in `module`.
Value firstLoadPtr(ModuleOp module) {
  return cast<triton::LoadOp>(opsOfType<triton::LoadOp>(module).front())
      .getPtr();
}

TEST_F(AliasAnalysisTest, MayClobberStoreOnOtherArg) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      %one = arith.constant 1.000000e+00 : f32
      tt.store %b, %one : !tt.ptr<f32>
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *store = opsOfType<triton::StoreOp>(*module).front();
  EXPECT_TRUE(AliasAnalysis::mayClobber(store, firstLoadPtr(*module)));
}

TEST_F(AliasAnalysisTest, MayClobberLoadDoesNot) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      %y = tt.load %b : !tt.ptr<f32>
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *otherLoad = opsOfType<triton::LoadOp>(*module)[1];
  EXPECT_FALSE(AliasAnalysis::mayClobber(otherLoad, firstLoadPtr(*module)));
}

// A volatile tt.load declares a write: no read moves across it.
TEST_F(AliasAnalysisTest, MayClobberVolatileLoad) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      %y = tt.load %b {isVolatile = true} : !tt.ptr<f32>
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *volatileLoad = opsOfType<triton::LoadOp>(*module)[1];
  EXPECT_TRUE(AliasAnalysis::mayClobber(volatileLoad, firstLoadPtr(*module)));
}

TEST_F(AliasAnalysisTest, MayClobberCall) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func private @callee(%p: !tt.ptr<f32>) attributes {noinline = true} {
      tt.return
    }
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      tt.call @callee(%b) : (!tt.ptr<f32>) -> ()
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *call = opsOfType<triton::CallOp>(*module).front();
  EXPECT_TRUE(AliasAnalysis::mayClobber(call, firstLoadPtr(*module)));
}

TEST_F(AliasAnalysisTest, MayClobberAtomicRelaxedAndAcqRel) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      %one = arith.constant 1.000000e+00 : f32
      %r0 = tt.atomic_rmw fadd, relaxed, gpu, %b, %one : (!tt.ptr<f32>, f32) -> f32
      %r1 = tt.atomic_rmw fadd, acq_rel, gpu, %b, %one : (!tt.ptr<f32>, f32) -> f32
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Value ptr = firstLoadPtr(*module);
  SmallVector<Operation *> atomics = opsOfType<triton::AtomicRMWOp>(*module);
  ASSERT_EQ(atomics.size(), 2u);
  EXPECT_TRUE(AliasAnalysis::mayClobber(atomics[0], ptr));
  EXPECT_TRUE(AliasAnalysis::mayClobber(atomics[1], ptr));
}

TEST_F(AliasAnalysisTest, MayClobberBarrierAddrSpaces) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      ttg.barrier none
      ttg.barrier local
      ttg.barrier local|global_read|global_write
      ttg.barrier global_write
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Value ptr = firstLoadPtr(*module);
  SmallVector<Operation *> barriers =
      opsOfType<triton::gpu::BarrierOp>(*module);
  ASSERT_EQ(barriers.size(), 4u);
  EXPECT_FALSE(AliasAnalysis::mayClobber(barriers[0], ptr));
  EXPECT_FALSE(AliasAnalysis::mayClobber(barriers[1], ptr));
  EXPECT_TRUE(AliasAnalysis::mayClobber(barriers[2], ptr));
  EXPECT_TRUE(AliasAnalysis::mayClobber(barriers[3], ptr));
}

// global_read makes the reads before the barrier complete before other threads
// pass it, so it orders them before those threads' later writes.
TEST_F(AliasAnalysisTest, MayClobberGlobalReadBarrier) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      ttg.barrier local|global_read
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *barrier = opsOfType<triton::gpu::BarrierOp>(*module).front();
  EXPECT_TRUE(AliasAnalysis::mayClobber(barrier, firstLoadPtr(*module)));
}

TEST_F(AliasAnalysisTest, MayClobberSplitBarriers) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      %bar = triton_gen.split_barrier_arrive
      triton_gen.split_barrier_wait %bar
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Value ptr = firstLoadPtr(*module);
  Operation *arrive =
      opsOfType<triton::TritonGEN::SplitBarrierArriveOp>(*module).front();
  Operation *wait =
      opsOfType<triton::TritonGEN::SplitBarrierWaitOp>(*module).front();
  EXPECT_FALSE(AliasAnalysis::mayClobber(arrive, ptr));
  EXPECT_FALSE(AliasAnalysis::mayClobber(wait, ptr));
}

TEST_F(AliasAnalysisTest, MayClobberPrefetch) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %t: tensor<2x32x!tt.ptr<f32>>, %d: !tt.tensordesc<16x32xf16>) {
      %x = tt.load %a : !tt.ptr<f32>
      %c0 = arith.constant 0 : i32
      ttig.prefetch %t {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : tensor<2x32x!tt.ptr<f32>>
      ttig.descriptor_prefetch %d[%c0, %c0] : !tt.tensordesc<16x32xf16>
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Value ptr = firstLoadPtr(*module);
  Operation *prefetch =
      opsOfType<triton::gpu::intel::PrefetchOp>(*module).front();
  Operation *descPrefetch =
      opsOfType<triton::gpu::intel::DescriptorPrefetchOp>(*module).front();
  EXPECT_FALSE(AliasAnalysis::mayClobber(prefetch, ptr));
  EXPECT_FALSE(AliasAnalysis::mayClobber(descPrefetch, ptr));
}

TEST_F(AliasAnalysisTest, MayClobberSharedMemoryWrite) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    #shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
    #smem = #ttg.shared_memory
    tt.func @f(%a: !tt.ptr<f32>, %m: !ttg.memdesc<1xi32, #shared, #smem, mutable>) {
      %x = tt.load %a : !tt.ptr<f32>
      %cst = arith.constant dense<1> : tensor<1xi32>
      ttg.local_store %cst, %m : tensor<1xi32> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *localStore = opsOfType<triton::gpu::LocalStoreOp>(*module).front();
  EXPECT_FALSE(AliasAnalysis::mayClobber(localStore, firstLoadPtr(*module)));
}

TEST_F(AliasAnalysisTest, MayClobberStoreInScfIf) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %c: i1) {
      %x = tt.load %a : !tt.ptr<f32>
      %one = arith.constant 1.000000e+00 : f32
      scf.if %c {
        tt.store %b, %one : !tt.ptr<f32>
      }
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *ifOp = opsOfType<scf::IfOp>(*module).front();
  EXPECT_TRUE(AliasAnalysis::mayClobber(ifOp, firstLoadPtr(*module)));
}

// scf.if has no effect interface of its own: its nested ops are answered
// with the same policy.
TEST_F(AliasAnalysisTest, MayClobberLocalBarrierInScfIf) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %c: i1) {
      %x = tt.load %a : !tt.ptr<f32>
      scf.if %c {
        ttg.barrier local
      }
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *ifOp = opsOfType<scf::IfOp>(*module).front();
  EXPECT_FALSE(AliasAnalysis::mayClobber(ifOp, firstLoadPtr(*module)));
}

// Constructing an AliasAnalysis asserts on an interface-tracked op with two
// pointer operands; mayClobber builds no analysis and must not abort.
TEST_F(AliasAnalysisTest, MayClobberImpureInlineAsm) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    tt.func @f(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>) {
      %x = tt.load %a : !tt.ptr<f32>
      %w = tt.elementwise_inline_asm "" {constraints = "=r,l,l", packed_element = 1 : i32, pure = false} %a, %b : !tt.ptr<f32>, !tt.ptr<f32> -> i32
      tt.return
    })mlir");
  ASSERT_TRUE(module);
  Operation *asmOp = opsOfType<triton::ElementwiseInlineAsmOp>(*module).front();
  EXPECT_TRUE(AliasAnalysis::mayClobber(asmOp, firstLoadPtr(*module)));
}

} // namespace
