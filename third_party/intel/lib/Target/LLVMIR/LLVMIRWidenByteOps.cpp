#include "LLVMPasses.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/DemandedBits.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"

using namespace llvm;
using namespace llvm::PatternMatch;

// Rewrites `zext (op i8 x, C)` into `op (zext x), C'`, for chains of `and`,
// `or`, `xor` and `lshr` with a constant operand, so that the i8 value x is
// extended once and the ops are done at the extended width.
//
// IGC does an i8 op at 16 bits but writes its result back as a byte, and then
// extends it again for the zext: a packed e2m1 byte decoded as `x & 15` and
// `x >> 4` costs a byte move and a word move per nibble. LLVM keeps the ops at
// i8 because it only widens a zext operand that it can evaluate in the wider
// type entirely, and x (a masked load's phi, a vector element) is not. The
// pass runs after the optimization pipeline, whose InstCombine would narrow
// the ops again.
//
// Every op of a chain has a constant operand, so a chain has one i8 leaf; the
// ops are only rewritten when the zext is their only user, so no i8 op stays
// next to its widened copy.
//
// Only chains that end in a zext are handled, the form of the nibble decode.
// i8 ops that feed a sext, a uitofp or sitofp, or more than one zext are left
// as they are.
namespace {

bool isWidenableOp(Instruction *inst) {
  switch (inst->getOpcode()) {
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::LShr:
    return isa<Constant>(inst->getOperand(1));
  default:
    return false;
  }
}

bool isByteType(Type *type) { return type->getScalarType()->isIntegerTy(8); }

// The zext of the leaf to `type`, one per leaf and type, placed right after
// the leaf so that it dominates every chain of the leaf. Null if there is no
// such point.
Value *getExtendedLeaf(Value *leaf, Type *type,
                       DenseMap<std::pair<Value *, Type *>, Value *> &cache) {
  if (Value *cached = cache.lookup({leaf, type}))
    return cached;
  std::optional<BasicBlock::iterator> pos;
  if (auto *arg = dyn_cast<Argument>(leaf))
    pos = arg->getParent()->getEntryBlock().getFirstInsertionPt();
  else if (auto *inst = dyn_cast<Instruction>(leaf))
    pos = inst->getInsertionPointAfterDef();
  if (!pos)
    return nullptr;
  IRBuilder<> builder((*pos)->getParent(), *pos);
  return cache[{leaf, type}] =
             builder.CreateZExt(leaf, type, leaf->getName() + ".wide");
}

bool widenZExt(ZExtInst *zext,
               DenseMap<std::pair<Value *, Type *>, Value *> &cache,
               SmallVectorImpl<BinaryOperator *> &wideAnds) {
  Type *wideType = zext->getType();
  // 64-bit integer ops are not native on every target.
  if (wideType->getScalarSizeInBits() > 32)
    return false;
  // The chain from the zext down to its leaf.
  SmallVector<Instruction *> chain;
  Value *value = zext->getOperand(0);
  while (auto *inst = dyn_cast<Instruction>(value)) {
    if (!isWidenableOp(inst) || !inst->hasOneUse())
      break;
    chain.push_back(inst);
    value = inst->getOperand(0);
  }
  if (chain.empty())
    return false;
  Value *wide = getExtendedLeaf(value, wideType, cache);
  if (!wide)
    return false;

  // zext (lshr x, c) is lshr (zext x), c for c < 8; for c >= 8 the i8 lshr is
  // poison. and, or and xor commute with zext when the constant is extended.
  IRBuilder<> builder(zext);
  for (Instruction *inst : llvm::reverse(chain)) {
    Value *c = builder.CreateZExt(inst->getOperand(1), wideType);
    auto *wideOp = cast<BinaryOperator>(
        builder.CreateBinOp(cast<BinaryOperator>(inst)->getOpcode(), wide, c,
                            inst->getName() + ".wide"));
    // exact and disjoint hold at the extended width too.
    wideOp->copyIRFlags(inst);
    if (inst->getOpcode() == Instruction::And)
      wideAnds.push_back(wideOp);
    wide = wideOp;
  }
  zext->replaceAllUsesWith(wide);
  zext->eraseFromParent();
  // From the zext down: each op's only user was erased just before it.
  for (Instruction *inst : chain)
    inst->eraseFromParent();
  return true;
}

// The value of `mask` is about to change in bits that no user reads. Drop the
// poison-generating flags that may only have held for the old value: those of
// every user of a changed value, as BDCE does. A user whose bits are all read
// keeps its value, so the walk stops there.
void dropFlagsOfUsers(Instruction *mask, DemandedBits &demandedBits,
                      SmallPtrSetImpl<Instruction *> &dropped) {
  SmallVector<Instruction *> worklist{mask};
  while (!worklist.empty())
    for (User *user : worklist.pop_back_val()->users()) {
      auto *inst = dyn_cast<Instruction>(user);
      if (!inst || !dropped.insert(inst).second)
        continue;
      inst->dropPoisonGeneratingAnnotations();
      if (inst->getType()->isIntOrIntVectorTy() &&
          !demandedBits.getDemandedBits(inst).isAllOnes())
        worklist.push_back(inst);
    }
}

} // namespace

PreservedAnalyses WidenByteOpsPass::run(Function &F,
                                        FunctionAnalysisManager &AM) {
  SmallVector<ZExtInst *> zexts;
  for (Instruction &inst : instructions(F))
    if (auto *zext = dyn_cast<ZExtInst>(&inst))
      if (isByteType(zext->getSrcTy()))
        zexts.push_back(zext);

  DenseMap<std::pair<Value *, Type *>, Value *> cache;
  SmallVector<BinaryOperator *> wideAnds;
  bool changed = false;
  for (ZExtInst *zext : zexts)
    changed |= widenZExt(zext, cache, wideAnds);
  if (!changed)
    return PreservedAnalyses::all();

  // The pass runs after InstCombine, which no longer removes a widened mask
  // that its users make redundant: in `(x & 15) << 9 & 0xe00` the bits of
  // x & 15 above bit 2 are not used. Drop the masks that clear only bits no
  // user reads. InstCombine marked the shifts of a masked value nuw/nsw, which
  // makes DemandedBits count their high operand bits as read, and which a
  // shift of the unmasked value would violate: clear those flags for the
  // analysis. Only masks whose users are shifts left and masks by constants
  // are considered. Dropping a mask also drops the flags of the users of the
  // values that it changes; a shift gets its flags back only if its mask stays
  // and no dropped mask changes its operand.
  auto isMaskUser = [](User *user) {
    auto *op = dyn_cast<BinaryOperator>(user);
    return op && isa<Constant>(op->getOperand(1)) &&
           (op->getOpcode() == Instruction::Shl ||
            op->getOpcode() == Instruction::And);
  };
  struct ShlFlags {
    BinaryOperator *shl;
    bool nuw, nsw;
  };
  SmallVector<std::pair<BinaryOperator *, SmallVector<ShlFlags>>> candidates;
  for (BinaryOperator *wideAnd : wideAnds) {
    if (!llvm::all_of(wideAnd->users(), isMaskUser))
      continue;
    SmallVector<ShlFlags> flags;
    for (User *user : wideAnd->users())
      if (auto *shl = cast<BinaryOperator>(user);
          shl->getOpcode() == Instruction::Shl) {
        flags.push_back(
            {shl, shl->hasNoUnsignedWrap(), shl->hasNoSignedWrap()});
        shl->setHasNoUnsignedWrap(false);
        shl->setHasNoSignedWrap(false);
      }
    candidates.push_back({wideAnd, std::move(flags)});
  }
  if (candidates.empty())
    return PreservedAnalyses::none();

  AssumptionCache ac(F);
  DominatorTree dt(F);
  DemandedBits demandedBits(F, ac, dt);
  SmallVector<BinaryOperator *> redundant;
  SmallPtrSet<Instruction *, 16> dropped;
  for (auto &[wideAnd, flags] : candidates) {
    const APInt *mask;
    if (match(wideAnd->getOperand(1), m_APInt(mask)) &&
        (demandedBits.getDemandedBits(wideAnd) & ~*mask).isZero()) {
      redundant.push_back(wideAnd);
      dropFlagsOfUsers(wideAnd, demandedBits, dropped);
    }
  }
  for (auto &[wideAnd, flags] : candidates) {
    if (llvm::is_contained(redundant, wideAnd))
      continue;
    for (ShlFlags &f : flags)
      if (!dropped.contains(f.shl)) {
        f.shl->setHasNoUnsignedWrap(f.nuw);
        f.shl->setHasNoSignedWrap(f.nsw);
      }
  }
  for (BinaryOperator *wideAnd : redundant) {
    wideAnd->replaceAllUsesWith(wideAnd->getOperand(0));
    wideAnd->eraseFromParent();
  }
  return PreservedAnalyses::none();
}
