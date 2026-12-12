import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import is_xpu, xpu_properties

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")


@triton.jit
def gemm(A, B, C, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0., tl.float32)
    for j in range(0, K, BK):
        a = tl.load(A + m[:, None] * K + j + k[None, :])
        b = tl.load(B + n[None, :] * K + j + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc)


@pytest.mark.parametrize("dtype",
                         [torch.float16, torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2])
def test_fpsan_dot_dpas_matches_generic(dtype, device, fresh_knobs):
    """FPSan runs a K=32 dot as int8 DPAS and a K=16 dot as generic tile emulation. Both compute the same payload."""
    if not xpu_properties()["has_subgroup_matrix_multiply_accumulate"]:
        pytest.skip("requires DPAS")
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    M = N = 128
    K = 64
    torch.manual_seed(0)

    def gen():
        x = torch.randn((M, K), device=device) * 10.0**torch.randint(-20, 20, (M, K), device=device).float()
        x[::7, ::5] = 0.0
        x[3, 4] = float("inf")
        x[9, 9] = float("nan")
        return x.to(dtype)

    a, b = gen(), gen()
    out = {}
    for bk in (16, 32):
        c = torch.empty((M, N), device=device, dtype=torch.float32)
        gemm[(M // 32, N // 32)](a, b, c, N, K, 32, 32, bk, num_warps=4)
        out[bk] = c
    assert torch.equal(out[16].view(torch.int32), out[32].view(torch.int32))
