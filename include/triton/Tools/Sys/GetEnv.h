#ifndef TRITON_TOOLS_SYS_GETENV_H
#define TRITON_TOOLS_SYS_GETENV_H

#include <algorithm>
#include <assert.h>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>

namespace mlir::triton {

inline const std::set<std::string> CACHE_INVALIDATING_ENV_VARS = {
    // clang-format off
    "AMDGCN_ENABLE_DUMP",
    "AMDGCN_USE_BUFFER_ATOMICS",
    "AMDGCN_USE_BUFFER_OPS",
    "DISABLE_LLVM_OPT",
    "DISABLE_MMA_V3",
    "DISABLE_MMA_V5",
    "DISABLE_PTXAS_OPT",
    "LLVM_IR_ENABLE_DUMP",
    "LLVM_ENABLE_TIMING",
    "LLVM_PASS_PLUGIN_PATH",
    "LLVM_EXTRACT_DI_LOCAL_VARIABLES",
    "MLIR_ENABLE_DIAGNOSTICS",
    "MLIR_ENABLE_DUMP",
    "MLIR_DUMP_PATH",
    "MLIR_ENABLE_TIMING",
    "MLIR_DISABLE_MULTITHREADING",
    "TRITON_DEFAULT_FP_FUSION",
    "TRITON_DISABLE_LINE_INFO",
    "TRITON_DUMP_MIR",
    "TRITON_SWAP_MIR",
    "TRITON_SWAP_MIR_ENABLE_MISCHED",
    "TRITON_ENABLE_LLVM_DEBUG",
    "TRITON_ALLOW_FP_FUSION",
    "TRITON_HIP_USE_ASYNC_COPY",
    "TRITON_HIP_USE_BLOCK_PINGPONG",
    "TRITON_HIP_USE_COEXEC_SCHEDULER",
    "TRITON_HIP_USE_EXPERT_SCHEDULING",
    "TRITON_HIP_USE_IN_THREAD_TRANSPOSE",
    "TRITON_LLVM_DEBUG_ONLY",
    "TRITON_ENABLE_ASAN",
    "TRITON_OVERRIDE_ARCH",
    "TRITON_USE_SLP_VECTORIZER",
    "USE_IR_LOC",
    "NVPTX_ENABLE_DUMP",
    "ALLOW_LHS_TMEM_LAYOUT_CONVERSION",
    "TRITON_F32_DEFAULT",
    "TRITON_ENABLE_EXPERIMENTAL_CONSAN",
    "TRITON_CONSAN_INIT_ALLOCATIONS",
    "TRITON_PLUGIN_PATHS",
    "TRITON_PLUGIN_VERSION_CHECK",
    "TRITON_PARTITION_SCHEDULING_ENABLE_DUMP_DOT",
    "TRITON_PARTITION_SCHEDULING_DUMP_DATA_ONLY",
    "TRITON_PARTITION_SCHEDULING_DUMP_LOOP_ONLY",
    "TORCHINDUCTOR_USE_FAST_MATH",
    "TRITON_INTEL_2DBLOCK_ASSERT",
    "TRITON_INTEL_2DBLOCK_MULTIPLE_C_MATRICES_PER_LOAD",
    "TRITON_INTEL_AGGRESSIVE_DPAS_REUSE",
    "TRITON_INTEL_ANNOTATE_LATENCIES",
    "TRITON_INTEL_DESCRIPTOR_BLOCK_IO_RELAYOUT",
    "TRITON_INTEL_DEVICE_ARCH",
    "TRITON_INTEL_DISABLE_CANONICALIZE_POINTERS",
    "TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD",
    "TRITON_INTEL_DISABLE_DESCRIPTOR_SG_BLOCK_READ",
    "TRITON_INTEL_DISABLE_IGC_OPT",
    "TRITON_INTEL_DISABLE_LAZY_FP8_DPAS_OPERANDS",
    "TRITON_INTEL_DISABLE_WIDE_BLOCK_STORE",
    "TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS",
    "TRITON_INTEL_ENABLE_IGC_SHADER_DUMP",
    "TRITON_INTEL_FAST_MATH",
    "TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY",
    "TRITON_INTEL_PREDICATED_LOAD",
    "TRITON_INTEL_PREDICATED_STORE",
    "TRITON_INTEL_REMOVELAYOUTCONVERSION_SUPPORT_FOR_LOOP",
    "TRITON_INTEL_SUBGROUP_SCAN",
    "TRITON_INTEL_SYMBOLIC_MASKS",
    "TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_SCATTER_REWRITE",
    "TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_GATHER",
    "TRITON_INTEL_DISABLE_ANNOTATE_CACHE_CONTROL",
    "TRITON_INTEL_DISABLE_STORE_L1_WRITE_BACK",
    "TRITON_INTEL_ONE_MATRIX_PER_LOAD_BT",
    "TRITON_USE_SPIRV_BACKEND",
    "TRITON_INTEL_ENABLE_SIMD_REDUCE",
    "TRITON_INTEL_DISABLE_GENISA_BATCHED_CLUSTER_REDUCE",
    "TRITON_INTEL_DISABLE_GENISA_BATCHED_INTERLEAVE_REDUCE",
    "TRITON_INTEL_USE_INLINE_VISA_SIMD_REDUCE",
    // clang-format on
};

inline const std::set<std::string> CACHE_NEUTRAL_ENV_VARS = {
    // clang-format off
    "TRITON_REPRODUCER_PATH",
    "TRITON_ENABLE_PYTHON_STACKTRACE",
    "TRITON_INTEL_HLC_STATS",
    // clang-format on
};

namespace tools {

inline void assertIsRecognized(const std::string &env) {
  bool is_invalidating = CACHE_INVALIDATING_ENV_VARS.contains(env.c_str());
  bool is_neutral = CACHE_NEUTRAL_ENV_VARS.contains(env.c_str());
  std::string errmsg = env + "is not recognized. "
                             "Please add it to triton/Tools/Sys/GetEnv.h";
  assert((is_invalidating || is_neutral) && errmsg.c_str());
}

static std::mutex getenv_mutex;

inline std::string getStrEnv(const std::string &env) {
  std::lock_guard<std::mutex> lock(getenv_mutex);
  assertIsRecognized(env);
  const char *cstr = std::getenv(env.c_str());
  if (!cstr)
    return "";
  std::string result(cstr);
  return result;
}

// return value of a cache-invalidating boolean environment variable
inline bool getBoolEnv(const std::string &env) {
  std::lock_guard<std::mutex> lock(getenv_mutex);
  assertIsRecognized(env);
  const char *s = std::getenv(env.c_str());
  std::string str(s ? s : "");
  std::transform(str.begin(), str.end(), str.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return str == "on" || str == "true" || str == "1";
}

inline std::optional<bool> isEnvValueBool(std::string str) {
  std::transform(str.begin(), str.end(), str.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (str == "on" || str == "true" || str == "1")
    return true;
  if (str == "off" || str == "false" || str == "0")
    return false;
  return std::nullopt;
}
} // namespace tools
} // namespace mlir::triton

#endif
