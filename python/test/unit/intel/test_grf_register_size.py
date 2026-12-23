"""Unit test for the per-target GRF register width, `properties['grf_register_size']`.

https://github.com/intel/intel-xpu-backend-for-triton/issues/8417

The width is 4 bytes times the smallest sub-group size and reaches
`RegisterPressureAnalysis` and `supportsSubGroupBlockIO` as the
`ttig.grf_register_size` module attribute.
The override rule (a target dict's `grf_register_size` wins and must be 32 or
64) is pinned in test_target_properties.py with the other overrides.

`test_grf_register_size_for` needs no device; `test_module_attribute` compiles
a kernel and checks that the width reaches the TTGIR.
"""
import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import is_xpu
from triton.backends.intel.compiler import grf_register_size_for


# SIMD8 devices (DG2, MTL, ARL) have 32-byte registers; SIMD16 ones (PVC, Xe2 and later) 64-byte ones.
@pytest.mark.parametrize("sub_group_sizes, expected", [([8, 16, 32], 32), ([16, 32], 64)])
def test_grf_register_size_for(sub_group_sizes, expected):
    assert grf_register_size_for(sub_group_sizes) == expected


@triton.jit
def _copy(X, Y, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs))


@pytest.mark.skipif(not is_xpu(), reason="Intel XPU device not available")
def test_module_attribute(device):
    x = torch.arange(16, dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    k = _copy[(1, )](x, y, BLOCK=16)
    # Derived from the driver's sub-group sizes, not from `parse_target`, so a wrong width fails.
    expected = 4 * min(triton.runtime.driver.active.get_current_target().arch["sub_group_sizes"])
    assert k.metadata.grf_register_size == expected
    assert f"ttig.grf_register_size = {expected} : i32" in k.asm["ttgir"]
