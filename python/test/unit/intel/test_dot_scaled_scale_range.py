"""bf16/fp16 x mxfp4/mxfp8 tt.dot_scaled decomposed into a tt.dot on targets without block-scaled DPAS (issue #9275).

The decomposition multiplies every value by its scale before the dot. The product of an e2m1, e4m3 or e5m2 value and an
E8M0 scale is exact in f32, and it has to be rounded once to the 16-bit compute type. Rounding the scale to fp16 first
flushes scales below 2^-24 to zero and makes scales from 2^16 infinite, even where the product is an fp16 value.
"""

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu, xpu_properties

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)

# 2^-26 and 2^-25 are below the fp16 range, 2^-24 is the smallest fp16 subnormal and 2^-17 another one, 2^15 .. 2^23
# reach and pass the fp16 maximum.
SCALE_BYTES = [101, 102, 103, 110, 127, 142, 143, 150]


def _decomposes_scaled_dot():
    # Targets with 16-wide DPAS (the DPAS width is the minimum sub-group size) and without block-scaled DPAS, as in
    # test_dot_scaled_fp4_emulated.py. This leaves out the targets with a minimum sub-group size of 8 (A770, ARL-H,
    # MTL, ARL-S), where the skip lists skip the other decomposed tt.dot_scaled tests; MTL and ARL-S also reject
    # bf16 arithmetic.
    if not is_xpu():
        return False
    arch = xpu_properties()
    return (arch.get("has_subgroup_matrix_multiply_accumulate", False) and min(arch["sub_group_sizes"]) == 16
            and not arch.get("has_subgroup_scaled_matrix_multiply_accumulate", False))


pytestmark = pytest.mark.skipif(not _decomposes_scaled_dot(),
                                reason="decomposition on XPU targets with 16-wide DPAS, without block-scaled DPAS")


@triton.jit
def _dot_scaled_kernel(a_ptr, b_ptr, b_scale_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       A_FMT: tl.constexpr, B_FMT: tl.constexpr):
    B_K: tl.constexpr = K // 2 if B_FMT == "e2m1" else K
    rm, rn, rs = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K // 32)
    a = tl.load(a_ptr + rm[:, None] * K + tl.arange(0, K)[None, :])
    b = tl.load(b_ptr + tl.arange(0, B_K)[:, None] * N + rn[None, :])
    b_scale = tl.load(b_scale_ptr + rn[:, None] * (K // 32) + rs[None, :])
    c = tl.dot_scaled(a, None, A_FMT, b, b_scale, B_FMT, tl.zeros((M, N), tl.float32))
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], c)


@pytest.mark.parametrize("a_fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("b_fmt", ["e2m1", "e4m3", "e5m2"])
@pytest.mark.parametrize("fast_math", [False, True])
def test_dot_scaled_scale_range(a_fmt, b_fmt, fast_math, device, monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")
    M, N, K = 64, 64, 128
    dtype = torch.float16 if a_fmt == "fp16" else torch.bfloat16
    generator = torch.Generator().manual_seed(0)
    scale_bytes = torch.tensor(SCALE_BYTES, dtype=torch.uint8)[torch.arange(N) % len(SCALE_BYTES)]
    b_scale = scale_bytes[:, None].repeat(1, K // 32).contiguous()
    scale = torch.exp2(scale_bytes.double() - 127)[None, :]
    if b_fmt == "e2m1":
        codes = torch.randint(0, 16, (K, N), dtype=torch.uint8, generator=generator)
        # Every value whose product overflows the compute type becomes 0: an infinite product would make its whole
        # column NaN through the zeros of A.
        codes = torch.where((E2M1[codes.long()] * scale).to(dtype).isinf(), 0, codes)
        value = E2M1[codes.long()]
        b = codes[0::2] | (codes[1::2] << 4)
    else:
        fp8 = torch.float8_e4m3fn if b_fmt == "e4m3" else torch.float8_e5m2
        bits = torch.randint(0, 256, (K, N), dtype=torch.uint8, generator=generator)
        value = bits.view(fp8).double()
        bits = torch.where(value.isnan() | (value * scale).to(dtype).isinf(), 0, bits)
        b = bits.view(fp8)
        value = b.double()
    # A is an identity, so every output is one product, rounded once to the compute type.
    a = torch.eye(M, K, dtype=dtype)
    expected = (value * scale).to(dtype).double()[:M].float()
    c = torch.empty(M, N, dtype=torch.float32, device=device)
    # A new JITFunction for every run: the in-memory cache of a JITFunction does not look at TRITON_INTEL_FAST_MATH.
    kernel = triton.jit(_dot_scaled_kernel.fn)
    h = kernel[(1, )](a.to(device), b.to(device), b_scale.to(device), c, M, N, K, a_fmt, b_fmt, num_warps=8)
    assert "tt.dot_scaled" not in h.asm["ttgir"]
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("a_fmt", ["bf16", "fp16"])
def test_dot_scaled_min_scale_keeps_inf(a_fmt, device, monkeypatch):
    # Scale byte 0 (2^-127) keeps an infinite e5m2 value infinite, not NaN (inf * 0), and the finite products are 0 in
    # the compute type. A is all ones, so every output is the sum of a column of B.
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    M, N, K = 64, 64, 128
    dtype = torch.float16 if a_fmt == "fp16" else torch.bfloat16
    bits = torch.full((K, N), 0x3C, dtype=torch.uint8)  # 1.0
    bits[5, 0::2] = 0x7C  # +inf
    bits[9, 1::2] = 0xFC  # -inf
    b = bits.view(torch.float8_e5m2)
    b_scale = torch.zeros((N, K // 32), dtype=torch.uint8)
    a = torch.ones(M, K, dtype=dtype)
    c = torch.empty(M, N, dtype=torch.float32, device=device)
    kernel = triton.jit(_dot_scaled_kernel.fn)
    kernel[(1, )](a.to(device), b.to(device), b_scale.to(device), c, M, N, K, a_fmt, "e5m2", num_warps=8)
    expected = torch.tensor([float("inf"), float("-inf")]).repeat(N // 2)[None, :].expand(M, N)
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)
