#include "third_party/intel/include/Target/LLVMIR/PostProcess.h"
#include "third_party/intel/lib/Target/LLVMIR/LLVMPasses.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"

using namespace llvm;

namespace mlir::triton::intel {

// W/A for IGC bug on LTS2 driver (IGC < 2.19.0, Agama <= 1197)
//
// Replace every llvm.sadd.with.overflow.iN call with equivalent plain
// arithmetic before SPIR-V translation.
//
// The SPIRV-LLVM-Translator emulates this intrinsic via a helper function
// returning {iN, i1}. IGC's PromoteBools pass promotes i1->i8 inside that
// struct, but on LTS2 it uses a whole-struct bitcast ({i32,i1} -> {i32,i8})
// instead of element-wise promotion. The resulting extractvalue returning i8
// hits PromoteInt8Type, whose switch has no ExtractValue case — newVal is
// never set, blocking all downstream i8 consumers in the readiness check and
// causing an infinite loop in the promotion worklist.
//
// Fixed in IGC commit c1d34755f (v2.19.0) which replaced the bitcast with
// castAggregate() for proper element-by-element promotion. Pre-expanding
// here avoids the {iN, i1} struct-returning call entirely.
//
// Overflow condition (standard sign-bit trick):
//   overflow = (~(lhs ^ rhs) & (lhs ^ sum)) < 0
//   i.e. both operands shared a sign but the sum has a different sign.
void expandSaddWithOverflow(Module &module) {
  SmallVector<CallInst *> calls;

  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block)
        if (auto *call = dyn_cast<CallInst>(&inst))
          if (auto *callee = call->getCalledFunction())
            if (callee->getIntrinsicID() == Intrinsic::sadd_with_overflow)
              calls.push_back(call);

  for (CallInst *call : calls) {
    IRBuilder<> builder(call);
    Value *lhs = call->getArgOperand(0);
    Value *rhs = call->getArgOperand(1);

    Value *sum = builder.CreateAdd(lhs, rhs);
    // Use explicit temporaries to guarantee deterministic IR emission
    // order (nested builder calls have unspecified C++ evaluation order).
    Value *xorAB = builder.CreateXor(lhs, rhs);
    Value *notAB = builder.CreateNot(xorAB);
    Value *xorAS = builder.CreateXor(lhs, sum);
    Value *andVal = builder.CreateAnd(notAB, xorAS);
    Value *overflow =
        builder.CreateICmpSLT(andVal, ConstantInt::get(lhs->getType(), 0));

    Value *result = builder.CreateInsertValue(
        builder.CreateInsertValue(UndefValue::get(call->getType()), sum, {0}),
        overflow, {1});

    call->replaceAllUsesWith(result);
    call->eraseFromParent();
  }
}

// Returns the sub-byte (N<8) integer element type of `t` (scalar IntegerType
// or FixedVectorType of integers), or nullptr otherwise.
static IntegerType *getSubByteIntElement(Type *t) {
  if (auto *intTy = dyn_cast<IntegerType>(t))
    return intTy->getBitWidth() < 8 ? intTy : nullptr;
  if (auto *vecTy = dyn_cast<FixedVectorType>(t))
    if (auto *intTy = dyn_cast<IntegerType>(vecTy->getElementType()))
      return intTy->getBitWidth() < 8 ? intTy : nullptr;
  return nullptr;
}

// Returns an i32 type matching the shape of `narrowTy`: scalar i32 for a
// scalar narrow type, <K x i32> for <K x iN>.
static Type *getWideTypeForNarrow(Type *narrowTy, IRBuilder<> &builder) {
  Type *i32ElemTy = builder.getInt32Ty();
  if (auto *vecTy = dyn_cast<FixedVectorType>(narrowTy))
    return FixedVectorType::get(i32ElemTy, vecTy->getNumElements());
  return i32ElemTy;
}

// SPV_INTEL_int4 does not permit OpBitReverse on sub-byte OpTypeInt. Widen
// via i32 bitreverse (supported by SPV_KHR_bit_instructions):
//   zext iN -> i32; bitreverse.i32; lshr (32-N); trunc i32 -> iN
// Handles scalar iN and <K x iN> vectors uniformly.
void expandSubByteBitReverse(Module &module) {
  SmallVector<CallInst *> calls;

  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block)
        if (auto *call = dyn_cast<CallInst>(&inst))
          if (auto *callee = call->getCalledFunction())
            if (callee->getIntrinsicID() == Intrinsic::bitreverse)
              if (getSubByteIntElement(call->getType()))
                calls.push_back(call);

  for (CallInst *call : calls) {
    IRBuilder<> builder(call);
    Type *narrowTy = call->getType();
    unsigned narrowBits = getSubByteIntElement(narrowTy)->getBitWidth();
    Type *wideTy = getWideTypeForNarrow(narrowTy, builder);

    Value *zext = builder.CreateZExt(call->getArgOperand(0), wideTy);
    Value *rev32 = builder.CreateIntrinsic(Intrinsic::bitreverse, {wideTy},
                                           {zext}, /*FMFSource=*/nullptr);
    Value *shr =
        builder.CreateLShr(rev32, ConstantInt::get(wideTy, 32 - narrowBits));
    Value *result = builder.CreateTrunc(shr, narrowTy);

    call->replaceAllUsesWith(result);
    call->eraseFromParent();
  }
}

// IGC 2.42.6 and 2.45 crash on `llvm.ctpop.i2`, which LLVM forms for an `^`
// over the i1 elements a thread holds:
// `trunc (ctpop (bitcast <2 x i1> to i2)) to i1` (#9270). Widen every sub-byte
// ctpop through i32:
//   zext iN -> i32; ctpop.i32; trunc i32 -> iN
// Handles scalar iN and <K x iN> vectors uniformly.
void expandSubByteCtpop(Module &module) {
  SmallVector<CallInst *> calls;

  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block)
        if (auto *call = dyn_cast<CallInst>(&inst))
          if (auto *callee = call->getCalledFunction())
            if (callee->getIntrinsicID() == Intrinsic::ctpop)
              if (getSubByteIntElement(call->getType()))
                calls.push_back(call);

  for (CallInst *call : calls) {
    IRBuilder<> builder(call);
    Type *narrowTy = call->getType();
    Type *wideTy = getWideTypeForNarrow(narrowTy, builder);

    Value *zext = builder.CreateZExt(call->getArgOperand(0), wideTy);
    Value *pop32 = builder.CreateIntrinsic(Intrinsic::ctpop, {wideTy}, {zext},
                                           /*FMFSource=*/nullptr);
    Value *result = builder.CreateTrunc(pop32, narrowTy);

    call->replaceAllUsesWith(result);
    call->eraseFromParent();
  }
}

// SPV_INTEL_int4 does not permit OpBitwiseAnd on sub-byte OpTypeInt. Widen
// through i32:
//   zext iN -> i32 (both operands); and i32; trunc i32 -> iN
// Handles scalar iN and <K x iN> vectors uniformly.
void expandSubByteBitwiseAnd(Module &module) {
  SmallVector<BinaryOperator *> ands;

  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block)
        if (inst.getOpcode() == Instruction::And)
          if (getSubByteIntElement(inst.getType()))
            ands.push_back(cast<BinaryOperator>(&inst));

  for (BinaryOperator *op : ands) {
    IRBuilder<> builder(op);
    Type *narrowTy = op->getType();
    Type *wideTy = getWideTypeForNarrow(narrowTy, builder);

    Value *a32 = builder.CreateZExt(op->getOperand(0), wideTy);
    Value *b32 = builder.CreateZExt(op->getOperand(1), wideTy);
    Value *r32 = builder.CreateAnd(a32, b32);
    Value *result = builder.CreateTrunc(r32, narrowTy);

    op->replaceAllUsesWith(result);
    op->eraseFromParent();
  }
}

// The value of `bitcast <K x i1> %bits to ty` (ty = iN or <M x iN>, N<8),
// built without the bitcast: bit i of lane j is source lane j*N + i, assembled
// in i8 (zext, shl, or) and truncated to iN.
static Value *buildSubByteFromLanes(IRBuilder<> &builder, Value *bits,
                                    Type *ty) {
  IntegerType *narrowTy = getSubByteIntElement(ty);
  unsigned narrowBits = narrowTy->getBitWidth();
  auto buildLane = [&](unsigned j) {
    Value *acc = nullptr;
    for (unsigned i = 0; i < narrowBits; ++i) {
      Value *bit = builder.CreateZExt(
          builder.CreateExtractElement(bits, uint64_t(j * narrowBits + i)),
          builder.getInt8Ty());
      if (i)
        bit = builder.CreateShl(bit, i);
      acc = acc ? builder.CreateOr(acc, bit) : bit;
    }
    return builder.CreateTrunc(acc, narrowTy);
  };
  auto *vecTy = dyn_cast<FixedVectorType>(ty);
  if (!vecTy)
    return buildLane(0);
  Value *vec = PoisonValue::get(vecTy);
  for (unsigned j = 0; j < vecTy->getNumElements(); ++j)
    vec = builder.CreateInsertElement(vec, buildLane(j), uint64_t(j));
  return vec;
}

// Eliminate sub-byte integer types (iN, N<8, N!=4) before SPIR-V translation.
//
// Such types would require SPV_INTEL_arbitrary_precision_integers to be
// represented as OpTypeInt in SPIR-V, but IGC does not support that extension.
// They appear when the LLVM optimizer packs several i1 lanes (e.g. the results
// of a vector fcmp) into a narrow integer via `bitcast <K x i1> to <M x iN>`,
// reads a lane back with extractelement, and tests it against a constant with
// icmp -- the shape of an "any/all over a comparison" reduction.
//
// LLVM also folds an OR over the i1 elements a thread holds (a tensor
// `tt.assert` condition, an `|` reduction) into
// `icmp ne (bitcast <N x i1> to iN), 0`. The scalar is one lane. IGC 2.42.6
// crashes on it: its PromoteSubByte pass widens the `<2 x i1>` to `<2 x i8>`
// but keeps the i2, and InstCombine then divides by zero on the illegal bitcast
// (#9270). Fixed in IGC commit 72b4af8a95 (v2.43.0).
//
// Rewrite the whole `bitcast -> extractelement -> icmp eq/ne <const>` chain
// (without the extractelement for a scalar) onto the source i1 lanes so no
// sub-byte integer type is ever created. Lane j of the <M x iN> value aliases
// source i1 lanes [j*N, j*N + N); on little-endian (SPIR-V targets) bit i of
// the lane is source lane j*N + i. `lane == C` is thus the AND over those bits
// of (bit == the corresponding bit of C), built from i1 and/not; `ne` negates
// the result.
//
// A bitcast with any other user, such as the `ctpop` LLVM forms for an `^`
// over a thread's elements, is replaced by its value built from the same bits
// in i8 and truncated to iN. The value keeps its sub-byte type, but no bitcast
// from i1 lanes is left: IGC 2.45 still crashes on one that feeds a `ctpop`.
void expandSubByteVectorBitcast(Module &module) {
  SmallVector<BitCastInst *> bitcasts;

  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block)
        if (auto *bc = dyn_cast<BitCastInst>(&inst))
          if (getSubByteIntElement(bc->getType()))
            if (auto *srcTy =
                    dyn_cast<FixedVectorType>(bc->getOperand(0)->getType()))
              if (srcTy->getElementType()->isIntegerTy(1))
                bitcasts.push_back(bc);

  for (BitCastInst *bc : bitcasts) {
    unsigned narrowBits = getSubByteIntElement(bc->getType())->getBitWidth();
    bool isScalar = isa<IntegerType>(bc->getType());
    Value *bits = bc->getOperand(0);

    // The compares are rewritten if every user is `icmp eq/ne <const>`,
    // reached through `extractelement <const>` for an <M x iN> result.
    struct Rewrite {
      ICmpInst *cmp;
      ExtractElementInst *extract; // null for a scalar iN result
      uint64_t lane;
    };
    SmallVector<Rewrite> rewrites;
    bool rewritable = true;
    for (User *user : bc->users()) {
      ExtractElementInst *extract = nullptr;
      uint64_t lane = 0;
      User *cmpUser = user;
      if (!isScalar) {
        extract = dyn_cast<ExtractElementInst>(user);
        auto *idx = extract ? dyn_cast<ConstantInt>(extract->getIndexOperand())
                            : nullptr;
        if (!idx || !extract->hasOneUse()) {
          rewritable = false;
          break;
        }
        lane = idx->getZExtValue();
        cmpUser = *extract->user_begin();
      }
      auto *cmp = dyn_cast<ICmpInst>(cmpUser);
      if (!cmp || !cmp->isEquality() || !isa<ConstantInt>(cmp->getOperand(1))) {
        rewritable = false;
        break;
      }
      rewrites.push_back({cmp, extract, lane});
    }
    if (!rewritable) {
      // Any other user reads the value built from the lanes instead.
      IRBuilder<> b(bc);
      bc->replaceAllUsesWith(buildSubByteFromLanes(b, bits, bc->getType()));
      bc->eraseFromParent();
      continue;
    }
    if (rewrites.empty())
      continue;

    for (const Rewrite &r : rewrites) {
      uint64_t cst = cast<ConstantInt>(r.cmp->getOperand(1))->getZExtValue();
      IRBuilder<> b(r.cmp);
      // AND over bits of the lane: bit set in C must be 1, bit clear must be 0.
      Value *acc = nullptr;
      for (unsigned i = 0; i < narrowBits; ++i) {
        Value *bit = b.CreateExtractElement(bits, r.lane * narrowBits + i);
        if (!((cst >> i) & 1))
          bit = b.CreateNot(bit);
        acc = acc ? b.CreateAnd(acc, bit) : bit;
      }
      // acc is true iff lane == C; adjust for eq vs ne.
      if (r.cmp->getPredicate() == ICmpInst::ICMP_NE)
        acc = b.CreateNot(acc);
      r.cmp->replaceAllUsesWith(acc);
    }

    // Erase the replaced chain in dependency order: compare, then its
    // single-use extractelement, if any, then the bitcast once its last user
    // is gone.
    for (const Rewrite &r : rewrites) {
      r.cmp->eraseFromParent();
      if (r.extract)
        r.extract->eraseFromParent();
    }
    if (bc->use_empty())
      bc->eraseFromParent();
  }
}

static bool isI1Vector(Type *ty) {
  auto *vecTy = dyn_cast<FixedVectorType>(ty);
  return vecTy && vecTy->getElementType()->isIntegerTy(1);
}

// The bytes LLVM's layout gives a `<N x i1>`, as a type SPIR-V can represent:
// i8/i16/i32/i64 or <4 x i32>. Nothing produces other sizes (the i1 relayout
// accesses at most 16 bytes), so those accesses are left untouched.
static Type *getI1VectorStorageType(FixedVectorType *vecTy,
                                    const DataLayout &dl) {
  LLVMContext &ctx = vecTy->getContext();
  uint64_t bytes = dl.getTypeStoreSize(vecTy).getFixedValue();
  if (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8)
    return IntegerType::get(ctx, bytes * 8);
  if (bytes == 16)
    return FixedVectorType::get(Type::getInt32Ty(ctx), 4);
  return nullptr;
}

// Element `k` of a `<N x i1>` held in its storage type `raw`: bit k of the
// little-endian integer.
static Value *extractI1VectorBit(IRBuilder<> &builder, Value *raw, unsigned k) {
  Value *word = raw;
  if (auto *vecTy = dyn_cast<FixedVectorType>(raw->getType())) {
    unsigned wordBits = vecTy->getScalarSizeInBits();
    word = builder.CreateExtractElement(raw, uint64_t(k / wordBits));
    k %= wordBits;
  }
  auto *wordTy = cast<IntegerType>(word->getType());
  Value *mask =
      ConstantInt::get(wordTy, APInt::getOneBitSet(wordTy->getBitWidth(), k));
  return builder.CreateICmpNE(builder.CreateAnd(word, mask),
                              ConstantInt::get(wordTy, 0));
}

static void legalizeI1VectorLoad(LoadInst *load, const DataLayout &dl) {
  auto *vecTy = cast<FixedVectorType>(load->getType());
  Type *storageTy = getI1VectorStorageType(vecTy, dl);
  if (!storageTy)
    return;
  IRBuilder<> builder(load);
  LoadInst *raw =
      builder.CreateAlignedLoad(storageTy, load->getPointerOperand(),
                                load->getAlign(), load->isVolatile());
  raw->copyMetadata(
      *load, {LLVMContext::MD_alias_scope, LLVMContext::MD_noalias,
              LLVMContext::MD_nontemporal, LLVMContext::MD_invariant_load});

  // Constant-index extracts, the shape the optimizer leaves behind, read their
  // bit directly; any other user gets the whole vector rebuilt in registers.
  Value *bits = nullptr;
  SmallSetVector<User *, 8> users(load->user_begin(), load->user_end());
  for (User *user : users) {
    auto *extract = dyn_cast<ExtractElementInst>(user);
    auto *idx =
        extract ? dyn_cast<ConstantInt>(extract->getIndexOperand()) : nullptr;
    if (idx && idx->getValue().ult(vecTy->getNumElements())) {
      IRBuilder<> extractBuilder(extract);
      extract->replaceAllUsesWith(
          extractI1VectorBit(extractBuilder, raw, idx->getZExtValue()));
      extract->eraseFromParent();
      continue;
    }
    if (!bits) {
      bits = PoisonValue::get(vecTy);
      for (unsigned k = 0; k < vecTy->getNumElements(); ++k)
        bits = builder.CreateInsertElement(
            bits, extractI1VectorBit(builder, raw, k), uint64_t(k));
    }
    user->replaceUsesOfWith(load, bits);
  }
  load->eraseFromParent();
}

static void legalizeI1VectorStore(StoreInst *store, const DataLayout &dl) {
  Value *bits = store->getValueOperand();
  auto *vecTy = cast<FixedVectorType>(bits->getType());
  Type *storageTy = getI1VectorStorageType(vecTy, dl);
  if (!storageTy)
    return;
  IRBuilder<> builder(store);
  auto *wordTy = cast<IntegerType>(storageTy->getScalarType());
  unsigned wordBits = wordTy->getBitWidth();
  auto *storageVecTy = dyn_cast<FixedVectorType>(storageTy);

  SmallVector<Value *> words(storageVecTy ? storageVecTy->getNumElements() : 1,
                             nullptr);
  for (unsigned k = 0; k < vecTy->getNumElements(); ++k) {
    Value *bit = builder.CreateZExt(
        builder.CreateExtractElement(bits, uint64_t(k)), wordTy);
    if (k % wordBits)
      bit = builder.CreateShl(bit, k % wordBits);
    Value *&word = words[k / wordBits];
    word = word ? builder.CreateOr(word, bit) : bit;
  }
  assert(!llvm::is_contained(words, nullptr) &&
         "every storage word must be written");

  Value *raw = words.front();
  if (storageVecTy) {
    raw = PoisonValue::get(storageVecTy);
    for (auto [w, word] : llvm::enumerate(words))
      raw = builder.CreateInsertElement(raw, word, uint64_t(w));
  }
  StoreInst *newStore = builder.CreateAlignedStore(
      raw, store->getPointerOperand(), store->getAlign(), store->isVolatile());
  newStore->copyMetadata(*store,
                         {LLVMContext::MD_alias_scope, LLVMContext::MD_noalias,
                          LLVMContext::MD_nontemporal});
  store->eraseFromParent();
}

// Access `<N x i1>` memory only through integer types.
//
// LLVM bit-packs `<N x i1>` in memory (element k = bit k), IGC gives every i1
// a byte (`i1:8:8`), and SPIR-V defines no memory layout for Booleans. LLVM
// forms such accesses on its own: InstCombine folds `bitcast <M x iK> to
// <N x i1>` into the load feeding it, and a bitcast stored value into the
// store. IGC then either reads N bytes where LLVM meant N bits, returning the
// wrong elements without an error, or crashes. Rewrite such loads and stores
// as integer accesses of the same bytes, and do the bit (un)packing in
// registers.
void legalizeI1VectorMemory(Module &module) {
  const DataLayout &dl = module.getDataLayout();
  if (!dl.isLittleEndian())
    return;

  SmallVector<LoadInst *> loads;
  SmallVector<StoreInst *> stores;
  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block) {
        if (auto *load = dyn_cast<LoadInst>(&inst)) {
          if (isI1Vector(load->getType()))
            loads.push_back(load);
        } else if (auto *store = dyn_cast<StoreInst>(&inst)) {
          if (isI1Vector(store->getValueOperand()->getType()))
            stores.push_back(store);
        }
      }

  for (LoadInst *load : loads)
    legalizeI1VectorLoad(load, dl);
  for (StoreInst *store : stores)
    legalizeI1VectorStore(store, dl);
}

// W/A for IGC register allocation of `llvm.fma` (#8626) that keeps `tl.fma`
// bitwise-identical to a separately rounded multiply followed by an fma.
//
// Rewrite every scalar f32 `llvm.fma(a, b, c)` into
//   %m = fmul contract a, b
//   %r = fadd contract %m, c
// so IGC allocates registers as it does for the implicitly fused `a * b + c`
// (an `llvm.fma` call costs up to ~35% more spill on the vLLM fp8 unified
// attention kernels).
//
// This must run after the LLVM optimizer: InstCombine canonicalizes the
// operand order of a commutative `fadd`, which would put a separately rounded
// addend (`x * 0.1` in `tl.fma(0.9, g * g, x * 0.1)`) before the contract
// multiply. IGC then fuses that addend multiply instead of ours, and the
// rounding of `x * 0.1` is lost (1 ulp off eager). Emitting the pair here keeps
// the contract multiply as the first operand.
void expandFmaToContractPair(Module &module) {
  // Only the scalar f32 overload: other types have different declarations.
  Function *fma = Intrinsic::getDeclarationIfExists(
      &module, Intrinsic::fma, {Type::getFloatTy(module.getContext())});
  if (!fma)
    return;

  for (User *user : make_early_inc_range(fma->users())) {
    auto *call = dyn_cast<CallInst>(user);
    if (!call || call->getCalledFunction() != fma)
      continue;

    // `IRBuilder` (and IGC) fold a multiply of two constants, rounding the
    // product to f32 and leaving nothing to fuse. That changes the result of
    // an exact fma, so keep `llvm.fma` when both multiplicands are constants.
    if (isa<Constant>(call->getArgOperand(0)) &&
        isa<Constant>(call->getArgOperand(1)))
      continue;

    IRBuilder<> builder(call);
    builder.SetCurrentDebugLocation(call->getDebugLoc());
    FastMathFlags fmf = call->getFastMathFlags();
    fmf.setAllowContract(true);
    builder.setFastMathFlags(fmf);
    Value *mul =
        builder.CreateFMul(call->getArgOperand(0), call->getArgOperand(1));
    Value *add = builder.CreateFAdd(mul, call->getArgOperand(2));
    call->replaceAllUsesWith(add);
    call->eraseFromParent();
  }
}

void postProcessLLVMIR(llvm::Module &mod) {
  // __devicelib_assert_fail must be a declaration so that
  // IGC can replace it with a runtime assert function.
  // If a 'fallback' implementation is defined in SYCL libarary, the
  // assertion does not work correctly.
  for (auto &func : mod) {
    if (func.getName().str() == "__devicelib_assert_fail") {
      assert(func.isDeclaration() &&
             "__devicelib_assert_fail must be a declaration!");
    }
  }

  // Pre-expand llvm.sadd.with.overflow.* so the SPIR-V translator never
  // links in the {iN, i1} emulation function that triggers the IGC bug.
  expandSaddWithOverflow(mod);

  // Widen sub-byte bit ops forbidden by SPV_INTEL_int4.
  expandSubByteBitReverse(mod);
  expandSubByteBitwiseAnd(mod);

  expandSubByteVectorBitcast(mod);
  // IGC also crashes on a sub-byte `ctpop` (#9270).
  expandSubByteCtpop(mod);

  // IGC and LLVM disagree on the memory layout of `<N x i1>`.
  legalizeI1VectorMemory(mod);

  // IGC register allocation W/A for `llvm.fma` (#8626).
  expandFmaToContractPair(mod);
}

} // namespace mlir::triton::intel

PreservedAnalyses ExpandSaddWithOverflowPass::run(Module &M,
                                                  ModuleAnalysisManager &) {
  mlir::triton::intel::expandSaddWithOverflow(M);
  return PreservedAnalyses::none();
}

PreservedAnalyses ExpandSubByteBitReversePass::run(Module &M,
                                                   ModuleAnalysisManager &) {
  mlir::triton::intel::expandSubByteBitReverse(M);
  return PreservedAnalyses::none();
}

PreservedAnalyses ExpandSubByteCtpopPass::run(Module &M,
                                              ModuleAnalysisManager &) {
  mlir::triton::intel::expandSubByteCtpop(M);
  return PreservedAnalyses::none();
}

PreservedAnalyses ExpandSubByteBitwiseAndPass::run(Module &M,
                                                   ModuleAnalysisManager &) {
  mlir::triton::intel::expandSubByteBitwiseAnd(M);
  return PreservedAnalyses::none();
}

PreservedAnalyses ExpandSubByteVectorBitcastPass::run(Module &M,
                                                      ModuleAnalysisManager &) {
  mlir::triton::intel::expandSubByteVectorBitcast(M);
  return PreservedAnalyses::none();
}

PreservedAnalyses LegalizeI1VectorMemoryPass::run(Module &M,
                                                  ModuleAnalysisManager &) {
  mlir::triton::intel::legalizeI1VectorMemory(M);
  return PreservedAnalyses::none();
}

PreservedAnalyses ExpandFmaToContractPairPass::run(Module &M,
                                                   ModuleAnalysisManager &) {
  mlir::triton::intel::expandFmaToContractPair(M);
  return PreservedAnalyses::none();
}
