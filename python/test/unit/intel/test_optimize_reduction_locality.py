"""Runtime check for TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY (#9305).

The pass splits a row reduction of a DPAS tensor into an in-register step, a
sub-group transpose and a cross-warp step, through reshapes of the tensor. The
lit test pins the IR; this test checks the reduced values on hardware.
"""
import re

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import xpu_properties

pytestmark = pytest.mark.skipif(not xpu_properties()['has_subgroup_matrix_multiply_accumulate'],
                                reason="The pass only rewrites DPAS reductions")


@triton.jit
def _dot_row_reduce(A, B, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, USE_MAX: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    rk = tl.arange(0, K)
    a = tl.load(A + rm[:, None] * K + rk[None, :])
    b = tl.load(B + rk[:, None] * N + rn[None, :])
    acc = tl.dot(a, b)
    if USE_MAX:
        red = tl.max(acc, 1)
    else:
        red = tl.sum(acc, 1)
    tl.store(Out + rm, red)


@pytest.mark.parametrize("M, N, num_warps", [(16, 16, 1), (32, 64, 2), (64, 64, 4), (128, 64, 8), (128, 128, 8),
                                             (256, 64, 16)])
@pytest.mark.parametrize("use_max", [False, True], ids=["sum", "max"])
def test_dot_row_reduce(M, N, num_warps, use_max, device, monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY", "1")
    K = 32
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch.float16, device=device)
    b = torch.randn((K, N), dtype=torch.float16, device=device)
    out = torch.empty(M, dtype=torch.float32, device=device)
    kernel = _dot_row_reduce[(1, )](a, b, out, M, N, K, use_max, num_warps=num_warps)

    # The pass ran: its first reshape splits the dot result into seven dimensions.
    assert re.search(r"tt\.reshape %\S+ efficient_layout : tensor<\d+x\d+xf32, #\w+> -> tensor<(?:\d+x){7}f32",
                     kernel.asm["ttgir"])
    ref = a.float() @ b.float()
    ref = ref.max(1).values if use_max else ref.sum(1)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
