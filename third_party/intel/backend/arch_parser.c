//===- arch_parser.c ------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <iostream>
#include <type_traits>

#include <sycl/sycl.hpp>

#if defined(_WIN32)
#define EXPORT_FUNC __declspec(dllexport)
#else
#define EXPORT_FUNC __attribute__((visibility("default")))
#endif

// Which architectures the SYCL headers name depends on the release, and
// __SYCL_COMPILER_VERSION does not reliably tell (release lines overlap, e.g.
// 2025.2.2 has a higher value than 2025.3.0). So ask the headers: an
// architecture they do not name is simply not matched. The helpers are
// templates so that the comparison with a missing enumerator is discarded
// instead of failing to compile.
#define OPTIONAL_ARCH(name, str)                                               \
  template <typename A, typename = void>                                       \
  struct has_##name : std::false_type {};                                      \
  template <typename A>                                                        \
  struct has_##name<A, std::void_t<decltype(A::name)>> : std::true_type {};    \
  template <typename A> const char *match_##name(A arch) {                     \
    if constexpr (has_##name<A>::value) {                                      \
      if (arch == A::name)                                                     \
        return str;                                                            \
    }                                                                          \
    return nullptr;                                                            \
  }

OPTIONAL_ARCH(intel_gpu_bmg_g31, "bmg")
OPTIONAL_ARCH(intel_gpu_ptl_h, "ptl_h")
OPTIONAL_ARCH(intel_gpu_ptl_u, "ptl_u")
OPTIONAL_ARCH(intel_gpu_nvl_s, "nvl_s")
OPTIONAL_ARCH(intel_gpu_nvl_u, "nvl_u")
OPTIONAL_ARCH(intel_gpu_nvl_p, "nvl_p")
OPTIONAL_ARCH(intel_gpu_cri, "cri")

template <typename A> const char *optional_arch_name(A arch) {
  const char *name = nullptr;
  (name = match_intel_gpu_bmg_g31(arch)) ||
      (name = match_intel_gpu_ptl_h(arch)) ||
      (name = match_intel_gpu_ptl_u(arch)) ||
      (name = match_intel_gpu_nvl_s(arch)) ||
      (name = match_intel_gpu_nvl_u(arch)) ||
      (name = match_intel_gpu_nvl_p(arch)) ||
      (name = match_intel_gpu_cri(arch));
  return name;
}

extern "C" EXPORT_FUNC const char *parse_device_arch(uint64_t dev_arch) {
  sycl::ext::oneapi::experimental::architecture sycl_arch =
      static_cast<sycl::ext::oneapi::experimental::architecture>(dev_arch);
  // FIXME: Add support for more architectures.
  const char *arch = "";
  switch (sycl_arch) {
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_arl_h:
    arch = "arl_h";
    break;
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_arl_s:
    arch = "arl_s";
    break;
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21:
    arch = "bmg";
    break;
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_dg2_g10:
    arch = "dg2";
    break;
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_lnl_m:
    arch = "lnl";
    break;
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_mtl_h:
    arch = "mtl";
    break;
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc:
    arch = "pvc";
    break;
  case sycl::ext::oneapi::experimental::architecture::unknown:
    arch = "unknown";
    break;
  default:
    if (const char *name = optional_arch_name(sycl_arch))
      arch = name;
    else
      std::cerr << "device architecture not recognized: "
                << (uint64_t)sycl_arch << std::endl;
  }

  return arch;
}
