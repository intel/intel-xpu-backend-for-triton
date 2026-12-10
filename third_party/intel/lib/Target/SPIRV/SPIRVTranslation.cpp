#include "intel/include/Target/SPIRV/SPIRVTranslation.h"

#include "LLVMSPIRVLib.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Pass.h"

#if defined(LLVM_SPIRV_BACKEND_TARGET_PRESENT)
namespace llvm {

using namespace llvm;
using namespace SPIRV;

// The LLVM SPIR-V backend exposes an API call that translates LLVM module to
// SPIR-V and writes results into a string as binary SPIR-V output, providing
// diagnostics on fail and means of configuring translation.
extern "C" bool SPIRVTranslate(Module *M, std::string &SpirvObj,
                               std::string &ErrMsg,
                               const std::vector<std::string> &AllowExtNames,
                               llvm::CodeGenOptLevel OLevel,
                               Triple TargetTriple);

static inline Triple::SubArchType
spirvVersionToSubArch(SPIRV::VersionNumber VN) {
  switch (VN) {
  case SPIRV::VersionNumber::SPIRV_1_0:
    return Triple::SPIRVSubArch_v10;
  case VersionNumber::SPIRV_1_1:
    return Triple::SPIRVSubArch_v11;
  case VersionNumber::SPIRV_1_2:
    return Triple::SPIRVSubArch_v12;
  case VersionNumber::SPIRV_1_3:
    return Triple::SPIRVSubArch_v13;
  case VersionNumber::SPIRV_1_4:
    return Triple::SPIRVSubArch_v14;
  case VersionNumber::SPIRV_1_5:
    return Triple::SPIRVSubArch_v15;
  case VersionNumber::SPIRV_1_6:
    return Triple::SPIRVSubArch_v16;
  }
  return Triple::NoSubArch;
}

bool runSpirvBackend(Module *M, std::string &Result, std::string &ErrMsg,
                     const SPIRV::TranslatorOpts &TranslatorOpts) {
  static const std::string DefaultTriple = "spirv64v1.6-unknown-unknown";
  static const std::vector<std::string> AllowExtNames{"all"};

  // Correct the Triple value if needed
  Triple TargetTriple(M->getTargetTriple());
  if (TargetTriple.isSPIR()) {
    TargetTriple.setArch(TargetTriple.getArch() == Triple::spir64
                             ? Triple::spirv64
                             : Triple::spirv32,
                         TargetTriple.getSubArch());
    M->setTargetTriple(TargetTriple);
    // We need to reset Data Layout to conform with the TargetMachine
    M->setDataLayout("");
  }
  if (TargetTriple.getTriple().empty())
    TargetTriple.setTriple(DefaultTriple);
  if (TranslatorOpts.getMaxVersion() != VersionNumber::MaximumVersion) {
    TargetTriple.setArch(TargetTriple.getArch(),
                         spirvVersionToSubArch(TranslatorOpts.getMaxVersion()));
    M->setTargetTriple(TargetTriple);
  }

  // Translate the Module into SPIR-V
  return SPIRVTranslate(M, Result, ErrMsg, AllowExtNames,
                        CodeGenOptLevel::Aggressive, TargetTriple);
}

bool runSpirvBackend(Module *M, std::ostream &OS, std::string &ErrMsg,
                     const SPIRV::TranslatorOpts &TranslatorOpts) {
  std::string Result;
  bool Status = runSpirvBackend(M, Result, ErrMsg, TranslatorOpts);
  if (Status)
    OS << Result;
  return Status;
}

} // namespace llvm

#endif // LLVM_SPIRV_BACKEND_TARGET_PRESENT

namespace triton {

class SmallVectorBuffer : public std::streambuf {
  // All memory management is delegated to llvm::SmallVectorImpl
  llvm::SmallVectorImpl<char> &OS;

  // Since we don't touch any pointer in streambuf(pbase, pptr, epptr) this is
  // the only method we need to override.
  virtual std::streamsize xsputn(const char *s, std::streamsize n) override {
    OS.append(s, s + n);
    return n;
  }

public:
  SmallVectorBuffer() = delete;
  SmallVectorBuffer(const SmallVectorBuffer &) = delete;
  SmallVectorBuffer &operator=(const SmallVectorBuffer &) = delete;
  SmallVectorBuffer(llvm::SmallVectorImpl<char> &O) : OS(O) {}
};

/// Whether `extension` was confirmed usable by a ground-truth probe (see
/// `spirv_probes.py`'s `accepts_*`/`ocloc_accepts_*`).
static bool
isProbedExtensionAllowed(const std::map<std::string, bool> &probedExtensions,
                         llvm::StringRef extension) {
  auto It = probedExtensions.find(extension.str());
  return It != probedExtensions.end() && It->second;
}

/// Returns the list of SPIR-V extensions the translator is allowed to use.
/// Ideally the driver would be queried for the extensions it supports, however
/// no such query is available yet, therefore extensions that are not supported
/// by all drivers are gated on the driver kind (e.g. LTS vs. rolling).
///
/// The split below reflects the extensions the IGC shipped with the LTS driver
/// knows about; it can be refreshed for a newer LTS by extracting the extension
/// names from the shipped compiler library, e.g.:
///   strings -a libigc.so.<version> | grep -oE 'SPV_[A-Za-z0-9_]+' | sort -u
static llvm::SmallVector<SPIRV::ExtensionID>
getAllowedExtensions(bool isLTS,
                     const std::map<std::string, bool> &probedExtensions) {
  llvm::SmallVector<SPIRV::ExtensionID> AllowedExtensions{
      SPIRV::ExtensionID::SPV_EXT_shader_atomic_float_add,
      SPIRV::ExtensionID::SPV_EXT_shader_atomic_float16_add,
      SPIRV::ExtensionID::SPV_INTEL_2d_block_io,
      SPIRV::ExtensionID::SPV_INTEL_arbitrary_precision_integers,
      SPIRV::ExtensionID::SPV_INTEL_bfloat16_conversion,
      SPIRV::ExtensionID::SPV_INTEL_cache_controls,
      SPIRV::ExtensionID::SPV_INTEL_fp_fast_math_mode,
      SPIRV::ExtensionID::SPV_INTEL_inline_assembly,
      SPIRV::ExtensionID::SPV_INTEL_global_variable_decorations,
      SPIRV::ExtensionID::SPV_INTEL_memory_access_aliasing,
      SPIRV::ExtensionID::SPV_INTEL_split_barrier,
      SPIRV::ExtensionID::SPV_INTEL_subgroup_matrix_multiply_accumulate,
      SPIRV::ExtensionID::SPV_INTEL_subgroups,
      SPIRV::ExtensionID::SPV_INTEL_tensor_float32_conversion,
      SPIRV::ExtensionID::SPV_INTEL_unstructured_loop_controls,
      SPIRV::ExtensionID::SPV_KHR_bit_instructions,
      SPIRV::ExtensionID::SPV_KHR_non_semantic_info,
      SPIRV::ExtensionID::SPV_KHR_shader_clock};

  if (!isLTS) {
    AllowedExtensions.append(
        {SPIRV::ExtensionID::SPV_EXT_float8,
         SPIRV::ExtensionID::SPV_EXT_ocp_microscaling_types,
         SPIRV::ExtensionID::SPV_INTEL_16bit_atomics,
         SPIRV::ExtensionID::SPV_INTEL_bfloat16_arithmetic,
         SPIRV::ExtensionID::SPV_INTEL_fp_conversions,
         SPIRV::ExtensionID::SPV_INTEL_predicated_io,
         SPIRV::ExtensionID::SPV_INTEL_sigmoid,
         SPIRV::ExtensionID::
             SPV_INTEL_subgroup_matrix_multiply_accumulate_float4,
         SPIRV::ExtensionID::
             SPV_INTEL_subgroup_matrix_multiply_accumulate_float8,
         SPIRV::ExtensionID::
             SPV_INTEL_subgroup_scaled_matrix_multiply_accumulate,
         SPIRV::ExtensionID::SPV_KHR_bfloat16});
  }

  AllowedExtensions.push_back(
      isProbedExtensionAllowed(probedExtensions, "SPV_EXT_long_vector")
          ? SPIRV::ExtensionID::SPV_EXT_long_vector
          : SPIRV::ExtensionID::SPV_INTEL_vector_compute);

  if (isProbedExtensionAllowed(probedExtensions, "SPV_INTEL_maximum_registers"))
    AllowedExtensions.push_back(
        SPIRV::ExtensionID::SPV_INTEL_maximum_registers);

  if (isProbedExtensionAllowed(probedExtensions,
                               "SPV_INTEL_subgroup_bitcast_shuffle"))
    AllowedExtensions.push_back(
        SPIRV::ExtensionID::SPV_INTEL_subgroup_bitcast_shuffle);

  return AllowedExtensions;
}

static SPIRV::TranslatorOpts
getSPIRVOpts(bool isLTS, const std::map<std::string, bool> &probedExtensions) {
  SPIRV::TranslatorOpts SPIRVOpts{SPIRV::VersionNumber::SPIRV_1_4};

  SPIRVOpts.setMemToRegEnabled(true);
  SPIRVOpts.setPreserveOCLKernelArgTypeMetadataThroughString(true);
  SPIRVOpts.setPreserveAuxData(false);
  SPIRVOpts.setSPIRVAllowUnknownIntrinsics({"llvm.genx.GenISA."});

  int extraDIExpressions = 0;
  if (const char *extraDIExpressionsEnvVar =
          std::getenv("LLVM_EXTRACT_DI_LOCAL_VARIABLES")) {
    llvm::StringRef(extraDIExpressionsEnvVar)
        .getAsInteger(10, extraDIExpressions);
    SPIRVOpts.setAllowExtraDIExpressionsEnabled(true);
  }

  for (SPIRV::ExtensionID Ext : getAllowedExtensions(isLTS, probedExtensions))
    SPIRVOpts.setAllowedToUseExtension(Ext, true);
  return SPIRVOpts;
}

/// The SPIR-V translator has no lowering for `llvm.clmul` (emitted for
/// `tl.clmul`) and rejects it as an unknown intrinsic. Expand it into shifts,
/// ANDs and XORs:
///   clmul(x, y) = XOR over i of ((x << i) & -((y >> i) & 1))
/// This is done here rather than in `postProcessLLVMIR` so that the LLVM IR
/// kept as the `llir` stage still contains the intrinsic. Handles scalar iN and
/// <K x iN> vectors uniformly; i1 becomes a plain AND.
static void expandClmul(llvm::Module &module) {
  llvm::SmallVector<llvm::Function *> decls;
  llvm::SmallVector<llvm::CallInst *> calls;
  for (llvm::Function &func : module) {
    if (func.getIntrinsicID() != llvm::Intrinsic::clmul)
      continue;
    decls.push_back(&func);
    for (llvm::User *user : func.users())
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(user))
        calls.push_back(call);
  }

  for (llvm::CallInst *call : calls) {
    llvm::IRBuilder<> builder(call);
    llvm::Type *ty = call->getType();
    llvm::Value *x = call->getArgOperand(0);
    llvm::Value *y = call->getArgOperand(1);
    unsigned bits = ty->getScalarSizeInBits();
    if (bits == 1) {
      // SPIR-V has no shifts or arithmetic on booleans; clmul on i1 is AND.
      call->replaceAllUsesWith(builder.CreateAnd(x, y));
      call->eraseFromParent();
      continue;
    }
    llvm::Value *one = llvm::ConstantInt::get(ty, 1);
    llvm::Value *result = llvm::Constant::getNullValue(ty);
    for (unsigned i = 0; i < bits; ++i) {
      llvm::Value *shift = llvm::ConstantInt::get(ty, i);
      llvm::Value *bit = builder.CreateAnd(builder.CreateLShr(y, shift), one);
      llvm::Value *term = builder.CreateAnd(builder.CreateShl(x, shift),
                                            builder.CreateNeg(bit));
      result = builder.CreateXor(result, term);
    }
    call->replaceAllUsesWith(result);
    call->eraseFromParent();
  }

  for (llvm::Function *decl : decls)
    if (decl->use_empty())
      decl->eraseFromParent();
}

std::string
translateLLVMIRToSPIRV(llvm::Module &module, bool isLTS,
                       const std::map<std::string, bool> &probedExtensions) {
  llvm::SmallVector<char, 0> buffer;

  // verify and store llvm
  llvm::legacy::PassManager pm;
  pm.add(llvm::createVerifierPass());
  pm.run(module);

  if (module.materializeAll()) {
    llvm::errs() << "SPIRVTranslation: failed to read the LLVM module IR!";
    llvm::errs().flush();
    std::string result(buffer.begin(), buffer.end());
    return result;
  }

  expandClmul(module);

  // emit
  SmallVectorBuffer StreamBuf(buffer);
  std::ostream OS(&StreamBuf);
  std::string Err;

  SPIRV::TranslatorOpts SPIRVOpts = getSPIRVOpts(isLTS, probedExtensions);

#if defined(LLVM_SPIRV_BACKEND_TARGET_PRESENT)
  int SpvTranslateMode = 0;
  if (const char *EnvIsBackend = std::getenv("TRITON_USE_SPIRV_BACKEND"))
    llvm::StringRef(EnvIsBackend).getAsInteger(10, SpvTranslateMode);
  auto success = SpvTranslateMode
                     ? llvm::runSpirvBackend(&module, OS, Err, SPIRVOpts)
                     : llvm::writeSpirv(&module, SPIRVOpts, OS, Err);
#else
  auto success = llvm::writeSpirv(&module, SPIRVOpts, OS, Err);
#endif // LLVM_SPIRV_BACKEND_TARGET_PRESENT

  if (!success) {
    llvm::errs() << "SPIRVTranslation: SPIRV translation failed with"
                 << Err.c_str();
    llvm::errs().flush();
  }

  std::string result(buffer.begin(), buffer.end());
  return result;
}

} // namespace triton
