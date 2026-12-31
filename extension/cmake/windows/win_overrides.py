"""Write private copies of the few LLVM/MLIR headers whose *addresses* the extension shares
with libtriton. A DLL hands out data only to code compiled with __declspec(dllimport),
and without it the address of an imported function is a thunk in the importing DLL; so
these declarations get dllimport and libtriton exports the matching symbols. Otherwise
APFloat semantics, analysis keys, the `void` TypeID and the hashing seed would differ by
address across the DLL boundary."""
import os
import sys

# usage: win_overrides.py <LLVM include dir> <output include dir>
llvm_inc, out = sys.argv[1], sys.argv[2]
EDITS = {
    "llvm/ADT/APFloat.h": [("LLVM_ABI static const fltSemantics ", "__declspec(dllimport) static const fltSemantics ")],
    "llvm/IR/Analysis.h":
    [("LLVM_ABI static AnalysisSetKey AllAnalysesKey;", "__declspec(dllimport) static AnalysisSetKey AllAnalysesKey;"),
     ("LLVM_ABI static AnalysisSetKey SetKey;", "__declspec(dllimport) static AnalysisSetKey SetKey;"),
     ("extern template class LLVM_TEMPLATE_ABI AllAnalysesOn<Module>;",
      "extern template class __declspec(dllimport) AllAnalysesOn<Module>;"),
     ("extern template class LLVM_TEMPLATE_ABI AllAnalysesOn<Function>;",
      "extern template class __declspec(dllimport) AllAnalysesOn<Function>;")],
    "llvm/IR/PassInstrumentation.h":
    [("LLVM_ABI static AnalysisKey Key;", "__declspec(dllimport) static AnalysisKey Key;")],
    "llvm/Support/Debug.h": [("LLVM_ABI extern bool DebugFlag;", "extern __declspec(dllimport) bool DebugFlag;")],
    # With ABI-breaking checks on (an assertions LLVM), llvm::hash_value seeds every hash
    # with &install_fatal_error_handler. Without dllimport that address is the import
    # thunk in this DLL, so hashes, and every DenseMap shared with libtriton (IRMapping,
    # ...), would differ between the two sides.
    "llvm/Support/ErrorHandling.h":
    [("LLVM_ABI void install_fatal_error_handler(", "__declspec(dllimport) void install_fatal_error_handler(")],
    # SideEffects::Resource::Base::get() uses a header-inline static singleton, so a resource
    # created in libtriton (e.g. SharedMemory) has a different address than the extension's copy.
    # Compare by TypeID too (MLIR_USE_FALLBACK_TYPE_IDS makes TypeIDs equal across DLLs).
    "mlir/Interfaces/SideEffectInterfaces.h":
    [("      if (r == other)\n", "      if (r == other || r->getResourceID() == other->getResourceID())\n")],
    "mlir/Support/TypeID.h": [("MLIR_DECLARE_EXPLICIT_SELF_OWNING_TYPE_ID(void)\n",
                               "namespace mlir {\nnamespace detail {\ntemplate <> class TypeIDResolver<void> {\n"
                               "public:\n  static TypeID resolveTypeID() { return id; }\n\nprivate:\n"
                               "  __declspec(dllimport) static SelfOwningTypeID id;\n};\n} // namespace detail\n"
                               "} // namespace mlir\n")],
}
for rel, edits in EDITS.items():
    src = open(os.path.join(llvm_inc, rel), encoding="utf-8").read()
    for old, new in edits:
        n = src.count(old)
        assert n >= 1, (rel, old)
        src = src.replace(old, new)
        print(f"{rel}: {n}x {old.strip()[:50]}")
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or open(dst,
                                       encoding="utf-8").read() != src:  # keep the mtime: every configure runs this
        open(dst, "w", encoding="utf-8").write(src)
