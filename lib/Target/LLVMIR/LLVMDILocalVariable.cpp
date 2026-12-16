#include "lib/Target/LLVMIR/LLVMDIUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "triton/Target/LLVMIR/Passes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Path.h"

// #include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
//===----------------------------------------------------------------------===//
// This file implements a pass to add ... to LLVM operations, and ...
//===----------------------------------------------------------------------===//

namespace mlir {
using namespace LLVMDIUtils;

#define DEBUG_TYPE "name-preservation"

#define GEN_PASS_DEF_LLVMDILOCALVARIABLE
#include "triton/Target/LLVMIR/Passes.h.inc"

// Identifies a source variable by name and the line it is assigned on.
using VariableKey = std::tuple<StringAttr, StringAttr, unsigned>;
static VariableKey getVariableKey(NameLoc nameLoc) {
  FileLineColLoc fileLoc = extractFileLoc(nameLoc.getChildLoc());
  return {nameLoc.getName(), fileLoc.getFilename(), fileLoc.getLine()};
}

// Returns the NameLoc of the statement an op belongs to.
static NameLoc getStatementNameLoc(Location loc) {
  while (auto callSite = dyn_cast<CallSiteLoc>(loc))
    loc = callSite.getCaller();
  if (auto fused = dyn_cast<FusedLoc>(loc);
      fused && fused.getLocations().size() == 1)
    loc = fused.getLocations().front();
  return dyn_cast<NameLoc>(loc);
}

// The frontend attaches the target's NameLoc to every op created while
// evaluating `name = ...`, each with the line of its own sub-expression. Only
// the value that leaves the statement is the source variable. A sub-expression
// is used within its statement, by an op on the same or an earlier line.
static bool isIntermediateOfNamedValue(Value value, NameLoc nameLoc) {
  auto [name, file, line] = getVariableKey(nameLoc);
  SmallVector<Value> worklist{value};
  while (!worklist.empty()) {
    for (OpOperand &use : worklist.pop_back_val().getUses()) {
      Operation *user = use.getOwner();
      if (isa<UnrealizedConversionCastOp>(user)) {
        llvm::append_range(worklist, user->getResults());
        continue;
      }
      if (auto branch = dyn_cast<BranchOpInterface>(user)) {
        std::optional<BlockArgument> arg =
            branch.getSuccessorBlockArgument(use.getOperandNumber());
        NameLoc argLoc = arg ? getStatementNameLoc(arg->getLoc()) : NameLoc();
        if (argLoc && argLoc.getName() == name)
          continue;
      }
      NameLoc userLoc = getStatementNameLoc(user->getLoc());
      if (!userLoc)
        continue;
      auto [userName, userFile, userLine] = getVariableKey(userLoc);
      if (userName == name && userFile == file && userLine <= line)
        return true;
    }
  }
  return false;
}

struct LLVMDILocalVariablePass
    : public impl::LLVMDILocalVariableBase<LLVMDILocalVariablePass> {

  // A bool is described and bound in its storage size from the data layout.
  IntegerType getBoolStorageType(MLIRContext *context) {
    auto i1 = IntegerType::get(context, 1);
    return IntegerType::get(context,
                            dataLayout->getTypeSize(i1).getFixedValue() * 8);
  }

  std::optional<unsigned> getBitWidth(Type type) {
    if (type.isInteger(1))
      return getBoolStorageType(type.getContext()).getWidth();
    if (isa<LLVM::LLVMPointerType>(type))
      return dataLayout->getTypeSizeInBits(type);
    return calcBitWidth(type);
  }

  LLVM::DITypeAttr convertValueType(MLIRContext *context, Type type) {
    if (auto ptrTy = dyn_cast<LLVM::LLVMPointerType>(type))
      return convertPtrType(context, ptrTy, NoneType::get(context),
                            *dataLayout);
    if (type.isInteger(1))
      return LLVM::DIBasicTypeAttr::get(context, llvm::dwarf::DW_TAG_base_type,
                                        StringAttr::get(context, "bool"),
                                        getBoolStorageType(context).getWidth(),
                                        llvm::dwarf::DW_ATE_boolean);
    return convertType(context, type);
  }

  Value widenBool(OpBuilder &builder, Location loc, Value value) {
    if (!value.getType().isInteger(1))
      return value;
    return LLVM::ZExtOp::create(
        builder, loc, getBoolStorageType(builder.getContext()), value);
  }

  // Returns element `idx` of a struct built by a chain of `insertvalue`s, or a
  // new `extractvalue` if the chain does not provide it.
  Value getElement(OpBuilder &builder, Location loc, Value value,
                   unsigned idx) {
    Value elem;
    for (Value container = value; !elem;) {
      auto insert = container.getDefiningOp<LLVM::InsertValueOp>();
      if (!insert)
        break;
      if (insert.getPosition() == ArrayRef<int64_t>{idx})
        elem = insert.getValue();
      container = insert.getContainer();
    }
    if (!elem)
      return LLVM::ExtractValueOp::create(builder, loc, value, idx);
    return elem;
  }

  // Binds `var` to `value`. A same-size bitcast's source is bound first, then
  // the bitcast itself, and the later binding wins wherever both survive.
  void bindValue(OpBuilder &builder, Location loc, Value value,
                 LLVM::DILocalVariableAttr var, LLVM::DIExpressionAttr expr) {
    SmallVector<Value> values{value};
    while (auto bitcast = values.back().getDefiningOp<LLVM::BitcastOp>()) {
      Type srcTy = bitcast.getArg().getType();
      Type dstTy = bitcast.getType();
      if (!srcTy.isIntOrFloat() || !dstTy.isIntOrFloat() ||
          srcTy.getIntOrFloatBitWidth() != dstTy.getIntOrFloatBitWidth())
        break;
      values.push_back(bitcast.getArg());
    }
    for (Value v : llvm::reverse(values))
      LLVM::DbgValueOp::create(builder, loc, widenBool(builder, loc, v), var,
                               expr);
  }

  // A struct of mixed scalars, such as a tensor descriptor
  // { shape..., stride..., base_ptr }: describe it as a structure.
  void fuseStructVariable(OpBuilder &builder, Location loc, Value value,
                          ArrayRef<Type> body, StringAttr name,
                          LLVM::DILocalScopeAttr scope, LLVM::DIFileAttr file) {
    MLIRContext *context = builder.getContext();
    SmallVector<uint64_t> offsets, sizes;
    SmallVector<LLVM::DINodeAttr> members;
    uint64_t offset = 0, maxBits = 0;
    for (auto [idx, type] : llvm::enumerate(body)) {
      if (!type.isIntOrFloat() && !isa<LLVM::LLVMPointerType>(type))
        return;
      std::optional<unsigned> bits = getBitWidth(type);
      if (!bits || !llvm::isPowerOf2_32(*bits))
        return;
      offset = llvm::alignTo(offset, *bits);
      members.push_back(LLVM::DIDerivedTypeAttr::get(
          context, llvm::dwarf::DW_TAG_member,
          StringAttr::get(context, "_" + Twine(idx)), /*file=*/nullptr,
          /*line=*/0, /*scope=*/nullptr, convertValueType(context, type), *bits,
          /*alignInBits=*/0, offset, /*dwarfAddressSpace=*/std::nullopt,
          LLVM::DIFlags::Zero, /*extraData=*/nullptr));
      offsets.push_back(offset);
      sizes.push_back(*bits);
      offset += *bits;
      maxBits = std::max<uint64_t>(maxBits, *bits);
    }

    auto structType = LLVM::DICompositeTypeAttr::get(
        context, llvm::dwarf::DW_TAG_structure_type,
        StringAttr::get(context, ""), file, /*line=*/0, /*scope=*/nullptr,
        /*baseType=*/nullptr, LLVM::DIFlags::Zero,
        llvm::alignTo(offset, maxBits), /*alignInBits=*/0,
        /*dataLocation=*/nullptr, /*rank=*/nullptr, /*allocated=*/nullptr,
        /*associated=*/nullptr, /*identifier=*/nullptr,
        /*discriminator=*/nullptr, members);
    auto var = LLVM::DILocalVariableAttr::get(
        context, scope, name, file, 0, 0, 0, structType, LLVM::DIFlags::Zero);

    for (unsigned idx = 0; idx < body.size(); ++idx) {
      auto fragment = LLVM::DIExpressionElemAttr::get(
          context, llvm::dwarf::DW_OP_LLVM_fragment,
          {offsets[idx], sizes[idx]});
      bindValue(builder, loc, getElement(builder, loc, value, idx), var,
                LLVM::DIExpressionAttr::get(context, fragment));
    }
  }

  // A tensor value is a struct holding the thread's elements.
  void fuseTensorVariable(OpBuilder &builder, Location loc, Value value,
                          LLVM::LLVMStructType structTy, StringAttr name,
                          LLVM::DILocalScopeAttr scope, LLVM::DIFileAttr file) {
    MLIRContext *context = builder.getContext();
    ArrayRef<Type> body = structTy.getBody();
    if (body.empty())
      return;
    if (!llvm::all_equal(body)) {
      fuseStructVariable(builder, loc, value, body, name, scope, file);
      return;
    }
    Type elemTy = body.front();
    std::optional<unsigned> elemBits = getBitWidth(elemTy);
    if (!elemBits)
      return;

    unsigned numElems = body.size();
    LLVM::DITypeAttr elemDIType = convertValueType(context, elemTy);
    // With one element per thread, describe the variable as a scalar.
    if (numElems == 1) {
      auto var = LLVM::DILocalVariableAttr::get(
          context, scope, name, file, 0, 0, 0, elemDIType, LLVM::DIFlags::Zero);
      bindValue(builder, loc, getElement(builder, loc, value, 0), var,
                LLVM::DIExpressionAttr::get(context));
      return;
    }

    auto subrange = LLVM::DISubrangeAttr::get(
        context, builder.getI64IntegerAttr(numElems), /*lowerBound=*/nullptr,
        /*upperBound=*/nullptr, /*stride=*/nullptr);
    auto arrayType = LLVM::DICompositeTypeAttr::get(
        context, llvm::dwarf::DW_TAG_array_type, StringAttr::get(context, ""),
        file, /*line=*/0, /*scope=*/nullptr, elemDIType, LLVM::DIFlags::Zero,
        numElems * *elemBits, /*alignInBits=*/0,
        /*dataLocation=*/nullptr, /*rank=*/nullptr, /*allocated=*/nullptr,
        /*associated=*/nullptr, /*identifier=*/nullptr,
        /*discriminator=*/nullptr, {subrange});
    auto var = LLVM::DILocalVariableAttr::get(
        context, scope, name, file, 0, 0, 0, arrayType, LLVM::DIFlags::Zero);

    for (unsigned idx = 0; idx < numElems; ++idx) {
      auto fragment = LLVM::DIExpressionElemAttr::get(
          context, llvm::dwarf::DW_OP_LLVM_fragment,
          {idx * *elemBits, *elemBits});
      bindValue(builder, loc, getElement(builder, loc, value, idx), var,
                LLVM::DIExpressionAttr::get(context, fragment));
    }
  }

  void fuseDILocalVariable(Operation *op) {
    if (op->getNumResults() == 0) {
      return;
    }

    // Skip ops outside of a function (e.g. module-level globals) where
    // diSubprogramAttr may not be valid for this op's scope.
    if (!diSubprogramAttr || !op->getParentOfType<LLVM::LLVMFuncOp>()) {
      return;
    }

    MLIRContext *context = op->getContext();
    OpBuilder builder(context);
    Location loc = op->getLoc();

    // if the location is a NameLoc, a.k.a it defines a value, then insert a
    // dbg-value intrinsic after the op
    if (NameLoc nameLoc = getStatementNameLoc(loc)) {
      Location childLoc = nameLoc.getChildLoc();
      StringAttr nameAttr = nameLoc.getName();
      if (isIntermediateOfNamedValue(op->getResult(0), nameLoc))
        return;

      // also see reference of operation construction from
      // mlir/lib/Target/LLVMIR/ModuleImport.cpp which translated llvm::Module
      // into mlir::LLVM::Operation

      // TODO: Those instantiation using defult is necessary for first viable
      // result, but no meaning for now
      LLVM::DIFileAttr diFileAttr =
          LLVM::DIFileAttr::get(context, "<unknown>", "<unknown>");

      // Extracting type info into DITypeAttr
      mlir::Type resultType = op->getResult(0).getType();
      if (isa<LLVM::LLVMVoidType>(resultType)) {
        // we cannot allow void type to be noted as data type, otherwise trigger
        // later assertion fault
        return;
      }
      // Right after lowering, `unrealized_conversion_cast`s back to Triton
      // types are still present (e.g. for kernel arguments); they are removed
      // later and cannot be the operand of `llvm.intr.dbg.value`.
      if (!LLVM::isCompatibleType(resultType))
        return;

      // LLVM Dialect to LLVM translation requires DILocalScope when
      // DILocalVariable is present
      LLVM::DILocalScopeAttr diLocalScopeAttr =
          dyn_cast<LLVM::DILocalScopeAttr>(diSubprogramAttr);

      builder.setInsertionPointAfter(op);
      if (auto structTy = dyn_cast<LLVM::LLVMStructType>(resultType)) {
        fuseTensorVariable(builder, childLoc, op->getResult(0), structTy,
                           nameAttr, diLocalScopeAttr, diFileAttr);
        return;
      }

      // Lowering a tensor op also produces per-element scalars carrying the
      // same name. The tensor variable already describes them.
      VariableKey key = getVariableKey(nameLoc);
      if (tensorVariables.contains(key) ||
          (isOpTriviallyDead(op) &&
           (structKeys.contains(key) || liveKeys.contains(key))))
        return;

      LLVM::DITypeAttr diTypeAttr = convertValueType(context, resultType);
      LLVM::DIFlags diFlags = LLVM::DIFlags::Zero;

      // DILocalVariable of LLVM Dialect, which will be translated to LLVM IR's
      // llvm::DILocalVariable
      LLVM::DILocalVariableAttr diLocalVarAttr;

      // TODO: current parameter only for first viable result for now
      diLocalVarAttr = LLVM::DILocalVariableAttr::get(
          context, diLocalScopeAttr, nameAttr, diFileAttr, 0, 0, 0, diTypeAttr,
          diFlags);

      // create and insert the dbg-value intrinsics after the op
      bindValue(builder, childLoc, op->getResult(0), diLocalVarAttr,
                LLVM::DIExpressionAttr::get(context));
    }
  }

  // Follow the same logic as LLVMDIScopePass to construct a subprogram scope
  LLVM::DISubprogramAttr getDISubprogramAttr(LLVM::LLVMFuncOp funcOp) {
    Location loc = funcOp.getLoc();
    if (auto fusedSubprogramAttr =
            loc->findInstanceOf<mlir::FusedLocWith<LLVM::DISubprogramAttr>>())
      return fusedSubprogramAttr.getMetadata();

    MLIRContext *context = &getContext();

    // To find a DICompileUnitAttr attached to a parent (the module for
    // example), otherwise create a default one.
    LLVM::DICompileUnitAttr compileUnitAttr;
    if (ModuleOp module = funcOp->getParentOfType<ModuleOp>()) {
      auto fusedCompileUnitAttr =
          module->getLoc()
              ->findInstanceOf<mlir::FusedLocWith<LLVM::DICompileUnitAttr>>();
      if (fusedCompileUnitAttr)
        compileUnitAttr = fusedCompileUnitAttr.getMetadata();
    }

    // Filename, line and colmun to associate to the function.
    LLVM::DIFileAttr fileAttr;
    int64_t line = 1;
    FileLineColLoc fileLoc = extractFileLoc(loc);
    if (!fileLoc && compileUnitAttr) {
      fileAttr = compileUnitAttr.getFile();
    } else if (!fileLoc) {
      fileAttr = LLVM::DIFileAttr::get(context, "<unknown>", "");
    } else {
      line = fileLoc.getLine();
      StringRef inputFilePath = fileLoc.getFilename().getValue();
      fileAttr = LLVM::DIFileAttr::get(
          context, llvm::sys::path::filename(inputFilePath),
          llvm::sys::path::parent_path(inputFilePath));
    }

    DistinctAttr distinctId;
    auto subprogramFlags = LLVM::DISubprogramFlags::Optimized;
    if (!funcOp.isExternal()) {
      distinctId = mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
      if (!compileUnitAttr) {
        compileUnitAttr = LLVM::DICompileUnitAttr::get(
            distinctId, llvm::dwarf::DW_LANG_C, fileAttr,
            StringAttr::get(context, "triton"),
            /*isOptimized=*/true, LLVM::DIEmissionKind::Full);
      }
      subprogramFlags = subprogramFlags | LLVM::DISubprogramFlags::Definition;
    } else {
      compileUnitAttr = {};
    }

    llvm::SmallVector<mlir::LLVM::DITypeAttr> types;
    mlir::DataLayout dl(
        funcOp.getOperation()->getParentOfType<mlir::ModuleOp>());
    for (auto resTy : funcOp.getResultTypes()) {
      LLVM::DITypeAttr tyAttr = convertType(context, resTy);
      types.push_back(tyAttr);
    }
    // If no return type then add a null type as a place holder for that.
    if (types.empty())
      types.push_back(mlir::LLVM::DINullTypeAttr::get(context));

    // Only pointer type and scalar types are supported for now
    OpBuilder builder(context);
    for (auto [idx, inTy] : llvm::enumerate(funcOp.getArgumentTypes())) {
      if (auto ptrTy = dyn_cast<LLVM::LLVMPointerType>(inTy)) {
        auto pointeeTy =
            funcOp.getArgAttrOfType<TypeAttr>(idx, "tt.pointee_type");
        // If no valid pointee type for this function argument, skip it.
        mlir::Type elTy =
            pointeeTy ? pointeeTy.getValue() : builder.getNoneType();
        LLVM::DITypeAttr tyAttr = convertPtrType(context, ptrTy, elTy, dl);
        types.push_back(tyAttr);
      } else if (auto structTy = dyn_cast<LLVM::LLVMStructType>(inTy)) {
        LLVM::DITypeAttr tyAttr =
            convertStructType(context, structTy, fileAttr, dl, line);
        types.push_back(tyAttr);
      } else if (auto arrayTy = dyn_cast<LLVM::LLVMArrayType>(inTy)) {
        LLVM::DITypeAttr tyAttr =
            convertArrayType(context, arrayTy, fileAttr, dl, line);
        types.push_back(tyAttr);
      } else {
        // Remaining types are scalar (int/float) or vector types
        // (e.g., from external function declarations for GPU builtins).
        assert((inTy.isIntOrFloat() || isa<mlir::VectorType>(inTy)) &&
               "Expected scalar or vector types");
        LLVM::DITypeAttr tyAttr = convertType(context, inTy);
        types.push_back(tyAttr);
      }
    }

    auto subroutineTypeAttr = LLVM::DISubroutineTypeAttr::get(
        context, llvm::dwarf::DW_CC_normal, types);

    StringAttr funcNameAttr = funcOp.getNameAttr();
    // Note that scopeline is set differently from LLVM's
    // DIScopeForLLVMFuncOpPass. I don't find reasons why scopeline should be
    // the column offset

    auto recId = mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
    auto id = mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
    auto subprogramAttr = LLVM::DISubprogramAttr::get(
        context, recId, /*isRecSelf=*/true, id, compileUnitAttr, fileAttr,
        funcNameAttr, funcNameAttr, fileAttr, /*line=*/line, /*scopeline=*/line,
        subprogramFlags, subroutineTypeAttr,
        /*retainNodes=*/llvm::ArrayRef<Attribute>{},
        /*annotations=*/{});

    return subprogramAttr;
  }

  // construct a subprogram of an operation by using its parent function's
  // DISubprogramAttr construction
  LLVM::DISubprogramAttr getDISubprogramAttr(Operation &op) {
    auto funcOp = op.getParentOfType<LLVM::LLVMFuncOp>();
    return getDISubprogramAttr(funcOp);
  }

  LLVM::DISubprogramAttr
  fuseFuncArgVariables(LLVM::LLVMFuncOp funcOp,
                       LLVM::DISubprogramAttr subprogramAttr) {

    MLIRContext *context = &getContext();
    OpBuilder builder(context);
    builder.setInsertionPointToStart(&funcOp.getBody().front());

    LLVM::DIFileAttr fileAttr = subprogramAttr.getFile();
    LLVM::DISubroutineTypeAttr subroutineTypeAttr = subprogramAttr.getType();
    int64_t line = subprogramAttr.getLine();
    // The input subprogramAttr has isRecSelf=true. Use it as the scope for
    // retainedNodes variables (proper recursive self-reference pattern).
    auto selfRefScopeAttr = dyn_cast<LLVM::DILocalScopeAttr>(subprogramAttr);
    auto diFlag = LLVM::DIFlags::Zero;

    // Collect argument info and create retainedNodes variables scoped to the
    // isRecSelf=true placeholder (these are nested inside the definition and
    // resolved during translation).
    unsigned resNum = funcOp.getNumResults() ? funcOp.getNumResults() : 1;
    SmallVector<Type> sigTypes(funcOp.getResultTypes());
    sigTypes.resize(resNum);
    llvm::append_range(sigTypes, funcOp.getArgumentTypes());
    SmallVector<LLVM::DITypeAttr> argTypeAttrs(subroutineTypeAttr.getTypes());
    for (auto [idx, ty] : llvm::enumerate(sigTypes))
      if (ty && ty.isInteger(1) && idx < argTypeAttrs.size())
        argTypeAttrs[idx] = convertValueType(context, ty);
    subroutineTypeAttr = LLVM::DISubroutineTypeAttr::get(
        context, subroutineTypeAttr.getCallingConvention(), argTypeAttrs);

    struct ArgInfo {
      unsigned argIdx;
      BlockArgument arg;
      Location childLoc;
      StringAttr nameAttr;
      LLVM::DITypeAttr typeAttr;
    };
    llvm::SmallVector<ArgInfo> argInfos;
    llvm::SmallVector<Attribute> retainedNodes;

    for (unsigned idx = resNum; idx < argTypeAttrs.size(); idx++) {
      LLVM::DITypeAttr argTypeAttr = argTypeAttrs[idx];
      unsigned argIdx = idx - resNum;
      BlockArgument arg = funcOp.getArgument(argIdx);

      Location argLoc = arg.getLoc();
      auto nameLoc = dyn_cast<NameLoc>(argLoc);
      if (!nameLoc)
        continue;

      // Create variable with isRecSelf=true scope for retainedNodes
      auto argVarAttr = LLVM::DILocalVariableAttr::get(
          context, selfRefScopeAttr, nameLoc.getName(), fileAttr, line,
          argIdx + 1, 0, argTypeAttr, diFlag);
      retainedNodes.push_back(argVarAttr);

      argInfos.push_back(
          {argIdx, arg, nameLoc.getChildLoc(), nameLoc.getName(), argTypeAttr});
    }

    // Create the resolved subprogram (isRecSelf=false) with retainedNodes.
    mlir::DistinctAttr recId = subprogramAttr.getRecId();
    mlir::DistinctAttr id =
        mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
    LLVM::DICompileUnitAttr compileUnitAttr = subprogramAttr.getCompileUnit();
    StringAttr funcNameAttr = subprogramAttr.getName();
    LLVM::DISubprogramFlags subprogramFlags =
        subprogramAttr.getSubprogramFlags();
    subprogramAttr = LLVM::DISubprogramAttr::get(
        context, recId, /*isRecSelf=*/false, id, compileUnitAttr, fileAttr,
        funcNameAttr, funcNameAttr, fileAttr, line, line, subprogramFlags,
        subroutineTypeAttr, retainedNodes, /*annotations=*/{});

    // Now create DbgValueOps with variables scoped to the RESOLVED subprogram.
    // The isRecSelf=true scope must NOT appear in DbgValueOps because the
    // translator's recursiveNodeMap entry is only valid during translation of
    // the isRecSelf=false definition and is popped afterwards.
    auto resolvedScopeAttr = dyn_cast<LLVM::DILocalScopeAttr>(subprogramAttr);
    for (auto &info : argInfos) {
      auto argVarAttr = LLVM::DILocalVariableAttr::get(
          context, resolvedScopeAttr, info.nameAttr, fileAttr, line,
          info.argIdx + 1, 0, info.typeAttr, diFlag);
      auto exprAttr = LLVM::DIExpressionAttr::get(context);
      (void)LLVM::DbgValueOp::create(
          builder, info.childLoc, widenBool(builder, info.childLoc, info.arg),
          argVarAttr, exprAttr);
    }

    Location loc = funcOp.getLoc();
    // Unwrap the old FusedLoc to avoid nesting a stale isRecSelf=true
    // subprogram in the location chain.
    if (auto fusedLoc = dyn_cast<FusedLoc>(loc)) {
      if (fusedLoc.getMetadata() &&
          isa<LLVM::DISubprogramAttr>(fusedLoc.getMetadata())) {
        loc = FusedLoc::get(context, fusedLoc.getLocations(), Attribute());
      }
    }
    funcOp->setLoc(mlir::FusedLoc::get(context, {loc}, subprogramAttr));
    return subprogramAttr;
  }

  // After creating the resolved subprogram, fix any DILexicalBlockFileAttr
  // locations in the function that still reference the old isRecSelf=true
  // subprogram. These were created by add_di_scope before this pass ran.
  void fixLexicalBlockScopes(LLVM::LLVMFuncOp funcOp,
                             LLVM::DISubprogramAttr oldSubprogram,
                             LLVM::DISubprogramAttr newSubprogram) {
    MLIRContext *context = &getContext();
    funcOp.walk([&](Operation *op) {
      Location loc = op->getLoc();
      Location newLoc =
          replaceLexicalBlockScope(context, loc, oldSubprogram, newSubprogram);
      if (newLoc != loc)
        op->setLoc(newLoc);
    });
  }

  Location replaceLexicalBlockScope(MLIRContext *context, Location loc,
                                    LLVM::DISubprogramAttr oldSP,
                                    LLVM::DISubprogramAttr newSP) {
    if (auto fusedLoc = dyn_cast<FusedLoc>(loc)) {
      // Recursively fix inner locations
      SmallVector<Location> newLocs;
      bool changed = false;
      for (Location inner : fusedLoc.getLocations()) {
        Location fixed = replaceLexicalBlockScope(context, inner, oldSP, newSP);
        newLocs.push_back(fixed);
        if (fixed != inner)
          changed = true;
      }

      auto metadata = fusedLoc.getMetadata();
      if (auto lexBlock =
              dyn_cast_or_null<LLVM::DILexicalBlockFileAttr>(metadata)) {
        if (auto scope =
                dyn_cast_or_null<LLVM::DISubprogramAttr>(lexBlock.getScope())) {
          if (scope == oldSP) {
            auto newBlock = LLVM::DILexicalBlockFileAttr::get(
                context, newSP, lexBlock.getFile(),
                lexBlock.getDiscriminator());
            return FusedLoc::get(context, newLocs, newBlock);
          }
        }
      }

      if (changed)
        return FusedLoc::get(context, newLocs, metadata);
    } else if (auto callSiteLoc = dyn_cast<CallSiteLoc>(loc)) {
      Location newCallee = replaceLexicalBlockScope(
          context, callSiteLoc.getCallee(), oldSP, newSP);
      Location newCaller = replaceLexicalBlockScope(
          context, callSiteLoc.getCaller(), oldSP, newSP);
      if (newCallee != callSiteLoc.getCallee() ||
          newCaller != callSiteLoc.getCaller())
        return CallSiteLoc::get(newCallee, newCaller);
    }
    return loc;
  }

  // set it while traversing into a function
  LLVM::DISubprogramAttr diSubprogramAttr = {};
  std::optional<DataLayout> dataLayout;
  // Source variables that are described as tensors (see fuseTensorVariable).
  llvm::DenseSet<VariableKey> tensorVariables;
  // Keys of all named structs, including those of sub-expressions.
  llvm::DenseSet<VariableKey> structKeys;
  // Keys of statements with a used value that leaves the statement.
  llvm::DenseSet<VariableKey> liveKeys;

  void runOnOperation() override {
    dataLayout.emplace(getOperation());
    getOperation()->walk([&](Operation *op) {
      if (op->getNumResults() == 0)
        return;
      NameLoc nameLoc = getStatementNameLoc(op->getLoc());
      if (!nameLoc)
        return;
      VariableKey key = getVariableKey(nameLoc);
      Value result = op->getResult(0);
      bool isStruct = isa<LLVM::LLVMStructType>(result.getType());
      bool isIntermediate = isIntermediateOfNamedValue(result, nameLoc);
      if (isStruct)
        structKeys.insert(key);
      if (isStruct && !isIntermediate)
        tensorVariables.insert(key);
      if (!isIntermediate && !isOpTriviallyDead(op))
        liveKeys.insert(key);
    });

    getOperation()->walk<WalkOrder::PreOrder>([&](Operation *op) -> void {
      if (isa<LLVM::LLVMFuncOp>(op)) {
        auto funcOp = cast<LLVM::LLVMFuncOp>(op);
        auto oldSubprogram = getDISubprogramAttr(funcOp);
        // External declarations (e.g., runtime builtins like vprintf) have no
        // body, so we cannot insert debug value intrinsics into them.
        if (!funcOp.isExternal()) {
          diSubprogramAttr = fuseFuncArgVariables(funcOp, oldSubprogram);
          // Fix DILexicalBlockFileAttr locations that still reference the old
          // isRecSelf=true subprogram from add_di_scope.
          if (oldSubprogram.getIsRecSelf())
            fixLexicalBlockScopes(funcOp, oldSubprogram, diSubprogramAttr);
        } else {
          diSubprogramAttr = oldSubprogram;
        }
      } else {
        fuseDILocalVariable(op);
      }
    });
  }
};

} // namespace mlir
