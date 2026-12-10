/// Trimmed down clone of llvm opt to be able to test triton custom llvm ir
/// passes.
#include "lib/Target/LLVMIR/LLVMPasses.h"
#include "third_party/intel/lib/Target/LLVMIR/LLVMPasses.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/SystemUtils.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/TargetParser/Triple.h"
#include <optional>

using namespace llvm;

static cl::opt<std::string> InputFilename(cl::Positional,
                                          cl::desc("<input bitcode file>"),
                                          cl::init("-"),
                                          cl::value_desc("filename"));

static cl::opt<std::string> OutputFilename("o",
                                           cl::desc("Override output filename"),
                                           cl::value_desc("filename"));

static cl::opt<std::string> ClDataLayout("data-layout",
                                         cl::desc("data layout string to use"),
                                         cl::value_desc("layout-string"),
                                         cl::init(""));
static cl::opt<std::string>
    TargetTriple("mtriple", cl::desc("Override target triple for module"));

static cl::opt<bool>
    BreakStructPhiNodes("break-struct-phi-nodes",
                        llvm::cl::desc("run pass to break phi struct"),
                        cl::init(false));

static cl::opt<bool> GuardMaskedDivRem(
    "guard-masked-div-rem",
    llvm::cl::desc("run pass to guard masked div/rem against zero divisors"),
    cl::init(false));

static cl::opt<bool> ScalarizePtrVectors(
    "scalarize-ptr-vectors",
    llvm::cl::desc("rewrite dynamic indexing of `<N x ptr>` vectors into "
                   "scalar select cascades"),
    cl::init(false));

static cl::opt<bool> WidenByteOps(
    "widen-byte-ops",
    llvm::cl::desc("widen zero-extended chains of i8 and/or/xor/lshr with "
                   "constants to the extended width"),
    cl::init(false));

static cl::opt<bool> ExpandSaddOverflow(
    "expand-sadd-overflow",
    llvm::cl::desc("expand llvm.sadd.with.overflow into plain arithmetic"),
    cl::init(false));

static cl::opt<bool> ExpandSubByteBitReverse(
    "expand-subbyte-bitreverse",
    llvm::cl::desc("rewrite sub-byte llvm.bitreverse.iN via an i32 bitreverse"),
    cl::init(false));

static cl::opt<bool> ExpandSubByteBitwiseAnd(
    "expand-subbyte-bitwise-and",
    llvm::cl::desc("widen sub-byte `and iN` through i32"), cl::init(false));

static cl::opt<bool> ExpandSubByteVectorBitcast(
    "expand-subbyte-vector-bitcast",
    llvm::cl::desc("rewrite `bitcast <K x i1> to <M x iN>` fed to "
                   "extractelement + icmp onto the source i1 lanes"),
    cl::init(false));

static cl::opt<bool> LegalizeI1VectorMemory(
    "legalize-i1-vector-memory",
    llvm::cl::desc("rewrite `<N x i1>` loads and stores as integer accesses"),
    cl::init(false));

static cl::opt<bool> ExpandFmaToContractPair(
    "expand-fma-contract-pair",
    llvm::cl::desc("rewrite scalar f32 llvm.fma into a contractable "
                   "fmul/fadd pair (multiply first)"),
    cl::init(false));

static cl::opt<bool> MergeNVPTXAssertBlocks(
    "merge-nvptx-assert-blocks",
    cl::desc("share identical NVPTX assertion failure blocks"));

static cl::opt<bool> NVPTXVectorize(
    "nvptx-vectorize",
    llvm::cl::desc("run hardware-aware NVPTX arithmetic vectorization"),
    cl::init(false));

static cl::opt<unsigned> NVPTXComputeCapability(
    "nvptx-compute-capability",
    llvm::cl::desc("NVIDIA compute capability used for vectorization"),
    cl::init(90));

namespace {
static std::function<Error(Module *)> makeOptimizingPipeline() {
  return [](Module *m) -> Error {
    PipelineTuningOptions tuningOptions;
    PassBuilder pb(nullptr, tuningOptions);

    LoopAnalysisManager lam;
    FunctionAnalysisManager fam;
    CGSCCAnalysisManager cgam;
    ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    ModulePassManager mpm;
    if (ExpandSaddOverflow)
      mpm.addPass(ExpandSaddWithOverflowPass());
    if (ExpandSubByteBitReverse)
      mpm.addPass(ExpandSubByteBitReversePass());
    if (ExpandSubByteBitwiseAnd)
      mpm.addPass(ExpandSubByteBitwiseAndPass());
    if (ExpandSubByteVectorBitcast)
      mpm.addPass(ExpandSubByteVectorBitcastPass());
    if (LegalizeI1VectorMemory)
      mpm.addPass(LegalizeI1VectorMemoryPass());
    if (ExpandFmaToContractPair)
      mpm.addPass(ExpandFmaToContractPairPass());
    llvm::FunctionPassManager fpm;
    if (BreakStructPhiNodes)
      fpm.addPass(BreakStructPhiNodesPass());
    if (GuardMaskedDivRem)
      fpm.addPass(GuardMaskedDivRemPass());
    if (ScalarizePtrVectors)
      fpm.addPass(ScalarizePtrVectorsPass());
    if (WidenByteOps)
      fpm.addPass(WidenByteOpsPass());
    if (MergeNVPTXAssertBlocks)
      fpm.addPass(MergeNVPTXAssertBlocksPass());
    if (NVPTXVectorize)
      fpm.addPass(NVPTXVectorizerPass(NVPTXComputeCapability));
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
    mpm.run(*m, mam);
    return Error::success();
  };
}
} // namespace

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(
      argc, argv, "llvm .bc -> .bc modular optimizer and analysis printer\n");

  LLVMContext Context;
  SMDiagnostic Err;

  // Load the input module...
  auto SetDataLayout = [](StringRef, StringRef) -> std::optional<std::string> {
    if (ClDataLayout.empty())
      return std::nullopt;
    return ClDataLayout;
  };
  std::unique_ptr<Module> M;
  M = parseIRFile(InputFilename, Err, Context, ParserCallbacks(SetDataLayout));
  if (!M) {
    Err.print(argv[0], errs());
    return 1;
  }
  // If we are supposed to override the target triple or data layout, do so now.
  if (!TargetTriple.empty())
    M->setTargetTriple(Triple(Triple::normalize(TargetTriple)));
  auto optPipeline = makeOptimizingPipeline();
  if (auto err = optPipeline(M.get())) {
    llvm::errs() << "Failed to optimize LLVM IR " << err << "\n";
  }

  if (verifyModule(*M, &errs())) {
    errs() << argv[0] << ": " << InputFilename
           << ": error: input module is broken!\n";
    return 1;
  }

  // Write to standard output.
  std::unique_ptr<ToolOutputFile> Out;
  // Default to standard output.
  if (OutputFilename.empty())
    OutputFilename = "-";
  std::error_code EC;
  sys::fs::OpenFlags Flags = sys::fs::OF_TextWithCRLF;
  Out.reset(new ToolOutputFile(OutputFilename, EC, Flags));
  if (EC) {
    errs() << EC.message() << '\n';
    return 1;
  }
  Out->os() << *M << "\n";
  Out->keep();
  return 0;
}
