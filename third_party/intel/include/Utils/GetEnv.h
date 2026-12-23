#ifndef TRITON_INTEL_UTILS_GETENV_H
#define TRITON_INTEL_UTILS_GETENV_H

// The Intel backend's environment variables, and how its C++ reads them.
//
// Core's triton/Tools/Sys/GetEnv.h asserts that every variable read through
// its helpers is in core's lists. The backend lists its own variables here and
// reads them with the helpers below, so its sources build the same way in tree
// and against an unmodified core. The values of CACHE_INVALIDATING_ENV_VARS
// enter the compile-cache key through the backend's hash
// (get_cache_invalidating_env_vars in triton_xpu.cc, XPUBackend.hash()).

#include "triton/Tools/Sys/GetEnv.h"

#include <algorithm>
#include <assert.h>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <set>
#include <string>

namespace mlir::triton::intel_env {

inline const std::set<std::string> CACHE_INVALIDATING_ENV_VARS = {
    // clang-format off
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
    "TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS",
    "TRITON_INTEL_DISABLE_IGC_OPT",
    "TRITON_INTEL_DISABLE_LAZY_FP8_DPAS_OPERANDS",
    "TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING",
    "TRITON_INTEL_DISABLE_STORE_BOUNDARY_CLAMP",
    "TRITON_INTEL_DISABLE_WIDE_BLOCK_STORE",
    "TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS",
    "TRITON_INTEL_ENABLE_IGC_SHADER_DUMP",
    "TRITON_INTEL_FAST_MATH",
    "TRITON_INTEL_PREDICATED_LOAD",
    "TRITON_INTEL_PREDICATED_STORE",
    "TRITON_INTEL_REMOVELAYOUTCONVERSION_SUPPORT_FOR_LOOP",
    "TRITON_INTEL_SUBGROUP_SCAN",
    "TRITON_INTEL_SYMBOLIC_MASKS",
    "TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_SCATTER_REWRITE",
    "TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_GATHER",
    "TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_FAST_PATH",
    "TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_SCATTER",
    "TRITON_INTEL_DISABLE_ANNOTATE_CACHE_CONTROL",
    "TRITON_INTEL_DISABLE_STORE_L1_WRITE_BACK",
    "TRITON_INTEL_ONE_MATRIX_PER_LOAD_BT",
    "TRITON_USE_SPIRV_BACKEND",
    // Env vars that feed `XPUOptions` fields (KNOBS_REFLECTED_IN_OPTIONS in
    // python/test/unit/intel/test_knob_cache_key.py). The compile cache hashes
    // the resolved field; these are listed for the autotune disk cache and the
    // warm-up pool's IR path, which see only these env vars, not resolved
    // options.
    "TRITON_INTEL_DISABLE_OPTIMIZE_LOAD_MASKS",
    "TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP",
    "TRITON_INTEL_DYNAMIC_SHARED_MEMORY",
    "TRITON_INTEL_ENABLE_CODE_SINKING",
    "TRITON_INTEL_ENABLE_DPAS_FOR_WARP_SIZE_32",
    "TRITON_INTEL_ENABLE_LOOP_DISTRIBUTION",
    "TRITON_INTEL_ENABLE_PREFETCH_COST_MODEL",
    "TRITON_INTEL_IN_LOOP_SINK",
    "TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY",
    "TRITON_INTEL_PIPELINE_TILE_BARRIER",
    "TRITON_INTEL_PITCH_VARIANT",
    "TRITON_LIBDEVICE_PATH",
    "TRITON_XPU_GEN_NATIVE_CODE",
    // clang-format on
};

inline const std::set<std::string> CACHE_NEUTRAL_ENV_VARS = {
    // clang-format off
    "TRITON_INTEL_HLC_STATS",
    // clang-format on
};

inline void assertIsRecognized(const std::string &env) {
  bool is_invalidating = CACHE_INVALIDATING_ENV_VARS.contains(env);
  bool is_neutral = CACHE_NEUTRAL_ENV_VARS.contains(env);
  std::string errmsg = env + " is not recognized. "
                             "Please add it to intel/include/Utils/GetEnv.h";
  assert((is_invalidating || is_neutral) && errmsg.c_str());
}

inline std::mutex getenv_mutex;

inline std::optional<std::string> getRawEnv(const std::string &env) {
  std::lock_guard<std::mutex> lock(getenv_mutex);
  assertIsRecognized(env);
  const char *cstr = std::getenv(env.c_str());
  return cstr ? std::optional<std::string>(cstr) : std::nullopt;
}

inline std::string getStrEnv(const std::string &env) {
  return getRawEnv(env).value_or(std::string());
}

inline bool getBoolEnv(const std::string &env) {
  std::string str = getStrEnv(env);
  std::transform(str.begin(), str.end(), str.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return str == "on" || str == "true" || str == "1";
}
} // namespace mlir::triton::intel_env

#endif // TRITON_INTEL_UTILS_GETENV_H
