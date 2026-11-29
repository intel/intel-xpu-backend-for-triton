//===- arch_parser.c ------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <iostream>

#include <sycl/sycl.hpp>

#if defined(_WIN32)
#define EXPORT_FUNC __declspec(dllexport)
#else
#define EXPORT_FUNC __attribute__((visibility("default")))
#endif

// `dev_arch` comes from the SYCL runtime the process loaded, which can be newer
// than the headers this file is built against: Triton builds its helpers
// against the oldest headers of the runtime PyTorch links. So an architecture
// that not every supported release names is matched by its value, the device's
// Level Zero IP version, which is the same in every release.
#define ARCH(value)                                                            \
  static_cast<sycl::ext::oneapi::experimental::architecture>(value##ull)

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
  case ARCH(0x0000000500800000): // intel_gpu_bmg_g31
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
  case ARCH(0x0000000780000400): // intel_gpu_ptl_h
    arch = "ptl_h";
    break;
  case ARCH(0x0000000780400100): // intel_gpu_ptl_u
    arch = "ptl_u";
    break;
  case ARCH(0x0000000781000400): // intel_gpu_nvl_s
    arch = "nvl_s";
    break;
  case ARCH(0x0000000781400400): // intel_gpu_nvl_u
    arch = "nvl_u";
    break;
  case ARCH(0x00000008c2800000): // intel_gpu_nvl_p
    arch = "nvl_p";
    break;
  case ARCH(0x00000008c2c00000): // intel_gpu_cri
    arch = "cri";
    break;
  case sycl::ext::oneapi::experimental::architecture::unknown:
    arch = "unknown";
    break;
  default:
    std::cerr << "device architecture not recognized: " << (uint64_t)sycl_arch
              << std::endl;
  }

  return arch;
}
