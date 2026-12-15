"""tt.dot_scaled with fewer than 8 rows (issue #8773).

The rows of a scaled dot with M = 1, 2 or 4 must equal the leading rows of the same dot with M = 8, bit for bit, and
the M = 8 result must match a float64 reference. The path under test depends on the target:
- Targets that report block scaled DPAS (`has_subgroup_scaled_matrix_multiply_accumulate`, and for e2m1 x e2m1 also
  `has_subgroup_scaled_matrix_multiply_accumulate_fp4`) keep the scaled dot and its small-M DPAS layout, and pad it to
  8-row instructions, the only form block scaled DPAS has.
- Other targets decompose the scaled dot into a `tt.dot` in AccelerateMatmul. Nothing is padded there. On PVC and BMG,
  e2m1 x e2m1 with M = 8 is emulated with bf16 DPAS instead (isEmulatedFp4ScaledDot needs M >= 8), so that pair
  compares two lowerings that split K differently.
Every sum in the data is exact in f32, so the results do not depend on how a lowering splits K.
"""

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_compile_warmup, is_xpu, xpu_properties


@triton.jit
def _dot_scaled(a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, c_ptr, d_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                A_FMT: tl.constexpr, B_FMT: tl.constexpr):
    A_K: tl.constexpr = K // 2 if A_FMT == "e2m1" else K
    B_K: tl.constexpr = K // 2 if B_FMT == "e2m1" else K
    rm, rn, rs = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K // 32)
    a = tl.load(a_ptr + rm[:, None] * A_K + tl.arange(0, A_K)[None, :])
    b = tl.load(b_ptr + tl.arange(0, B_K)[:, None] * N + rn[None, :])
    a_scale = tl.load(a_scale_ptr + rm[:, None] * (K // 32) + rs[None, :])
    b_scale = tl.load(b_scale_ptr + rn[:, None] * (K // 32) + rs[None, :])
    c = tl.load(c_ptr + rm[:, None] * N + rn[None, :])
    d = tl.dot_scaled(a, a_scale, A_FMT, b, b_scale, B_FMT, acc=c)
    tl.store(d_ptr + rm[:, None] * N + rn[None, :], d)


def _operand(fmt, rows, cols, pack_dim, generator, device):
    if fmt == "e4m3":
        # Multiples of 1/2 up to 8 in magnitude, all exact in e4m3.
        return (torch.randint(-16, 17, (rows, cols), generator=generator) / 2).to(torch.float8_e4m3fn).to(device)
    # e2m1: two values per byte along the packed dimension.
    shape = [rows, cols]
    shape[pack_dim] //= 2
    return torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8).to(device)


E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)


def _values(x, fmt, pack_dim):
    # The operand in float64. e2m1 packs two values per byte along pack_dim, the low nibble first.
    x = x.cpu()
    if fmt == "e4m3":
        return x.to(torch.float64)
    values = torch.stack([E2M1[(x & 0xF).long()], E2M1[(x >> 4).long()]], dim=pack_dim + 1)
    shape = list(x.shape)
    shape[pack_dim] *= 2
    return values.reshape(shape)


def _scales(scale):
    # E8M0 scales, one per 32 values along K, expanded to (rows, K).
    return torch.exp2(scale.cpu().to(torch.float64) - 127).repeat_interleave(32, dim=1)


@pytest.mark.skipif(not is_xpu(), reason="XPU-only test")
@pytest.mark.parametrize("a_fmt, b_fmt", [("e4m3", "e2m1"), ("e2m1", "e2m1"), ("e4m3", "e4m3")])
@pytest.mark.parametrize("M", [1, 2, 4])
@pytest.mark.enable_warmup
def test_dot_scaled_small_m_matches_m8(M, a_fmt, b_fmt, device):
    # K spans several DPAS instructions. On the padded path, the 8-row accumulator is chained through the K loop.
    N, K = 64, 128
    generator = torch.Generator(device="cpu").manual_seed(0)
    a = _operand(a_fmt, 8, K, 1, generator, device)
    b = _operand(b_fmt, K, N, 0, generator, device)
    # Scales from 2^-2 to 2^2. The values are multiples of 1/2 up to 8, so each product is a multiple of 2^-6 up to
    # 2^10. With an integer c up to 8, every partial sum over K = 128 is a multiple of 2^-6 below 2^18: exact in f32.
    a_scale = torch.randint(125, 130, (8, K // 32), generator=generator, dtype=torch.uint8).to(device)
    b_scale = torch.randint(125, 130, (N, K // 32), generator=generator, dtype=torch.uint8).to(device)
    c = torch.randint(-8, 9, (8, N), generator=generator).float().to(device)

    def run(m):
        d = torch.empty((m, N), dtype=torch.float32, device=device)
        # Pin 16 lanes. With TRITON_INTEL_ENABLE_DPAS_FOR_WARP_SIZE_32, the dot keeps 32 lanes and repeatCount is at
        # least 2, so M = 1 would not get repeatCount = 1.
        kernel = _dot_scaled[(1, )](a[:m], a_scale[:m], b, b_scale, c[:m], d, m, N, K, a_fmt, b_fmt, sub_32_dpas=False)
        return d, kernel

    d8, _ = run(8)
    d, kernel = run(M)
    if is_compile_warmup():
        # Warmup launches return no compiled kernel; only the compilations matter.
        return
    props = xpu_properties()
    # As canUseDPAS: e2m1 x e2m1 also needs the FP4 feature. A mixed dot is upcast to bf16 first.
    native = props["has_subgroup_scaled_matrix_multiply_accumulate"] and (
        props["has_subgroup_scaled_matrix_multiply_accumulate_fp4"] or not (a_fmt == b_fmt == "e2m1"))
    if native:
        # The scaled dot is not decomposed and keeps its small-M DPAS layout.
        ttgir = kernel.asm["ttgir"]
        assert "tt.dot_scaled" in ttgir and f"repeatCount = {M}," in ttgir
    # Pin the M = 8 baseline too, so that a fault it shares with the small-M dot is caught. The data is exact in f32;
    # the tolerance only leaves room for the precision, which the scaled MMA extension leaves implementation-defined.
    ref = (_values(a, a_fmt, 1) * _scales(a_scale)) @ (_values(b, b_fmt, 0) * _scales(b_scale).T) + c.cpu().double()
    torch.testing.assert_close(d8.cpu().double(), ref, rtol=1e-5, atol=1e-5)
    # Compare the bits: assert_close treats -0.0 and 0.0 as equal.
    torch.testing.assert_close(d.view(torch.int32), d8[:M].view(torch.int32), atol=0, rtol=0)
