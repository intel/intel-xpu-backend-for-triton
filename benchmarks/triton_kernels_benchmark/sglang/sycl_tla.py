"""SYCL-TLA baseline for the SGLang benchmarks.

The SYCL-TLA kernels (XeFMHA attention, grouped-GEMM MoE) ship as the `sgl_kernel` module of sgl-kernel-xpu.
It is built for BMG only, see scripts/sglang/install-sgl-kernel-xpu.sh, so every benchmark adds its
`sycl-tla` provider only when `import_sycl_tla` returns something.
"""

import importlib
from typing import Any, Optional

from triton_kernels_benchmark.benchmark_testing import DEVICE


def import_sycl_tla(qualified_name: str) -> Optional[Any]:
    """Import `<module>.<attribute>` from sgl-kernel-xpu, or return None when there is no SYCL-TLA baseline.

    That is the case on CUDA, when sgl-kernel-xpu is not installed, and on a GPU it has no kernels for: the
    BMG wheel loads on PVC but the CUTLASS-SYCL kernels then hang in the JIT instead of failing. A broken
    install (an ImportError other than a missing `sgl_kernel`) still raises.
    """
    if DEVICE != 'xpu':
        return None
    try:
        sgl_kernel_utils = importlib.import_module('sgl_kernel.utils')
    except ModuleNotFoundError as e:
        if e.name not in ('sgl_kernel', 'sgl_kernel.utils'):
            raise
        return None
    if not sgl_kernel_utils.is_xe2_arch():
        return None
    module_name, _, attribute = qualified_name.rpartition('.')
    return getattr(importlib.import_module(module_name), attribute)
