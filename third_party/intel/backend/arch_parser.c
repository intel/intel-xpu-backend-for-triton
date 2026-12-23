//===- arch_parser.c ------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <iostream>

#include <sycl/sycl.hpp>

// Which architectures the SYCL headers name depends on the release, and
// __SYCL_COMPILER_VERSION does not reliably tell (release lines overlap, e.g.
// 2025.2.2 has a higher value than 2025.3.0). The headers define a
// __SYCL_TARGET_INTEL_GPU_<NAME>__ macro for each architecture they name, so
// test for that instead.

#if defined(_WIN32)
#define EXPORT_FUNC __declspec(dllexport)
#else
#define EXPORT_FUNC __attribute__((visibility("default")))
#endif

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
#ifdef __SYCL_TARGET_INTEL_GPU_BMG_G31__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31:
#endif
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
#ifdef __SYCL_TARGET_INTEL_GPU_PTL_H__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_ptl_h:
    arch = "ptl_h";
    break;
#endif
#ifdef __SYCL_TARGET_INTEL_GPU_PTL_U__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_ptl_u:
    arch = "ptl_u";
    break;
#endif
#ifdef __SYCL_TARGET_INTEL_GPU_NVL_S__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_nvl_s:
    arch = "nvl_s";
    break;
#endif
#ifdef __SYCL_TARGET_INTEL_GPU_NVL_U__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_nvl_u:
    arch = "nvl_u";
    break;
#endif
#ifdef __SYCL_TARGET_INTEL_GPU_NVL_P__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_nvl_p:
    arch = "nvl_p";
    break;
#endif
#ifdef __SYCL_TARGET_INTEL_GPU_CRI__
  case sycl::ext::oneapi::experimental::architecture::intel_gpu_cri:
    arch = "cri";
    break;
#endif
  case sycl::ext::oneapi::experimental::architecture::unknown:
    arch = "unknown";
    break;
  default:
    std::cerr << "device architecture not recognized: " << (uint64_t)sycl_arch
              << std::endl;
  }

  return arch;
}
