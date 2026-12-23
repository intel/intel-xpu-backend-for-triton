"""mxfp4 x mxfp4 and bf16/fp16 x mxfp4 tt.dot_scaled on targets without block-scaled DPAS, which emulate them with
bf16 or fp16 DPAS that decode the packed operands (see isEmulatedFp4ScaledDot and isEmulatedMixedFp4ScaledDot in
AccelerateMatmul)."""
import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu, xpu_properties

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)


def _emulates_fp4_dot_scaled():
    # As isEmulatedFp4ScaledDot: 16-wide DPAS (the DPAS width is the minimum sub-group size), without block-scaled
    # DPAS and without bf8 DPAS. The resolved properties: the target alone does not report the probed ones.
    if not is_xpu():
        return False
    arch = xpu_properties()
    return (arch.get("has_subgroup_matrix_multiply_accumulate", False) and min(arch["sub_group_sizes"]) == 16
            and not arch.get("has_subgroup_scaled_matrix_multiply_accumulate", False)
            and not arch.get("has_subgroup_matrix_multiply_accumulate_bfloat8", False))


pytestmark = pytest.mark.skipif(not _emulates_fp4_dot_scaled(),
                                reason="emulation on XPU targets with 16-wide DPAS, without block-scaled or bf8 DPAS")


@triton.jit
def fp4_dot_scaled_kernel(a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr,
                          K: tl.constexpr, BLOCK_K: tl.constexpr, DESC: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    rs = tl.arange(0, BLOCK_K // 32)
    acc = tl.zeros((M, N), dtype=tl.float32)
    if DESC:
        a_desc = tl.make_tensor_descriptor(a_ptr, [M, K // 2], [K // 2, 1], [M, BLOCK_K // 2])
        b_desc = tl.make_tensor_descriptor(b_ptr, [K // 2, N], [N, 1], [BLOCK_K // 2, N])
    for k in range(0, K, BLOCK_K):
        if DESC:
            a = a_desc.load([0, k // 2])
            b = b_desc.load([k // 2, 0])
        else:
            rk = tl.arange(0, BLOCK_K // 2)
            a = tl.load(a_ptr + rm[:, None] * (K // 2) + k // 2 + rk[None, :])
            b = tl.load(b_ptr + (k // 2 + rk[:, None]) * N + rn[None, :])
        a_scale = tl.load(a_scale_ptr + rm[:, None] * (K // 32) + k // 32 + rs[None, :])
        b_scale = tl.load(b_scale_ptr + rn[:, None] * (K // 32) + k // 32 + rs[None, :])
        acc = tl.dot_scaled(a, a_scale, "e2m1", b, b_scale, "e2m1", acc)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


def _run(a, a_scale, b, b_scale, desc, M, N, K, device):
    # A new JITFunction for every run: the in-memory cache of a JITFunction does not look at TRITON_INTEL_FAST_MATH
    # or TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS.
    kernel = triton.jit(fp4_dot_scaled_kernel.fn)
    c = torch.empty(M, N, dtype=torch.float32, device=device)
    h = kernel[(1, )](a.to(device), a_scale.to(device), b.to(device), b_scale.to(device), c, M, N, K, BLOCK_K=128,
                      DESC=desc, num_warps=8)
    return c.cpu(), h.asm["ttgir"]


def _decode(packed, dim):
    lo, hi = E2M1[(packed & 0xF).long()], E2M1[(packed >> 4).long()]
    stacked = torch.stack([lo, hi], dim=dim + 1)
    shape = list(packed.shape)
    shape[dim] *= 2
    return stacked.reshape(shape)


@pytest.mark.parametrize("desc", [False, True])
@pytest.mark.parametrize("fast_math", [False, True])
def test_emulated_fp4_dot_scaled(desc, fast_math, device, monkeypatch):
    # Under fast math the two multiplies of a value (by 2^126 to decode it, and by its scale) could be reassociated
    # into one by 2^126 times the scale, which overflows for scales above 2^1 and turned zeros into NaN. Every
    # product and sum here is exact in f32.
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")
    M, N, K = 64, 64, 256
    torch.manual_seed(0)
    a = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8)
    b = torch.randint(0, 256, (K // 2, N), dtype=torch.uint8)
    a_scale = torch.randint(126, 134, (M, K // 32), dtype=torch.uint8)
    b_scale = torch.randint(126, 134, (N, K // 32), dtype=torch.uint8)
    a_f = _decode(a, 1) * torch.exp2(a_scale.double() - 127).repeat_interleave(32, dim=1)
    b_f = _decode(b, 0) * torch.exp2(b_scale.double() - 127).repeat_interleave(32, dim=1).T
    c, ttgir = _run(a, a_scale, b, b_scale, desc, M, N, K, device)
    # The dot is emulated, not decomposed.
    assert "tt.dot_scaled" in ttgir and "ttg.fp4_to_fp" not in ttgir
    torch.testing.assert_close(c, (a_f @ b_f).float(), rtol=0, atol=0)


@pytest.mark.parametrize("scale_byte", [0, 1, 254, 255])
def test_emulated_fp4_dot_scaled_extreme_scales(scale_byte, device, monkeypatch):
    # Scale byte 0 is 2^-127, a denormal, and byte 255 is NaN. The emulation gives the results of the decomposition.
    M, N, K = 64, 64, 256
    torch.manual_seed(0)
    a = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8)
    b = torch.randint(0, 256, (K // 2, N), dtype=torch.uint8)
    a_scale = torch.full((M, K // 32), scale_byte, dtype=torch.uint8)
    # The other operand brings the products back into range, except with byte 255.
    b_scale = torch.full((N, K // 32), 254 - scale_byte if scale_byte < 255 else 127, dtype=torch.uint8)
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    emulated, ttgir = _run(a, a_scale, b, b_scale, False, M, N, K, device)
    assert "tt.dot_scaled" in ttgir and "ttg.fp4_to_fp" not in ttgir
    monkeypatch.setenv("TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS", "1")
    decomposed, ttgir = _run(a, a_scale, b, b_scale, False, M, N, K, device)
    assert "ttg.fp4_to_fp" in ttgir
    if scale_byte == 255:
        assert torch.isnan(emulated).all()
    torch.testing.assert_close(emulated, decomposed, rtol=0, atol=0, equal_nan=True)


@triton.jit
def mixed_fp4_dot_scaled_kernel(a_ptr, b_ptr, b_scale_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                BLOCK_K: tl.constexpr, A_FORMAT: tl.constexpr, DESC_B: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    rk = tl.arange(0, BLOCK_K)
    rs = tl.arange(0, BLOCK_K // 32)
    c_ptrs = c_ptr + rm[:, None] * N + rn[None, :]
    # The accumulator starts from the values of C.
    acc = tl.load(c_ptrs)
    if DESC_B:
        b_desc = tl.make_tensor_descriptor(b_ptr, [K // 2, N], [N, 1], [BLOCK_K // 2, N])
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * K + k + rk[None, :])
        if DESC_B:
            b = b_desc.load([k // 2, 0])
        else:
            b = tl.load(b_ptr + (k // 2 + tl.arange(0, BLOCK_K // 2)[:, None]) * N + rn[None, :])
        b_scale = tl.load(b_scale_ptr + rn[:, None] * (K // 32) + k // 32 + rs[None, :])
        acc = tl.dot_scaled(a, None, A_FORMAT, b, b_scale, "e2m1", acc)
    tl.store(c_ptrs, acc)


def _run_mixed(a, b, b_scale, c0, block_k, a_format, desc_b, num_warps, device):
    # A new JITFunction for every run, as in _run.
    kernel = triton.jit(mixed_fp4_dot_scaled_kernel.fn)
    M, K = a.shape
    c = c0.clone().to(device)
    h = kernel[(1, )](a.to(device), b.to(device), b_scale.to(device), c, M, b.shape[1], K, block_k, a_format, desc_b,
                      num_warps=num_warps)
    return c.cpu(), h.asm["ttgir"]


def _is_emulated(ttgir):
    return "tt.dot_scaled" in ttgir and "ttg.fp4_to_fp" not in ttgir


# With B loaded from pointers this tile has 16 rows per warp and keeps the decomposition, which rounds an fp16
# scale to fp16 before the multiply: 2^-25 becomes 0 and 2^16 infinite.
BOUNDARY_CASES = [
    ("bf16", True),
    ("fp16", True),
    ("bf16", False),
    pytest.param(
        "fp16", False, marks=pytest.mark.xfail(strict=True,
                                               reason="the decomposition rounds the scale to fp16 first (#9275)")),
]


@pytest.mark.parametrize("a_format, desc_b", BOUNDARY_CASES)
@pytest.mark.parametrize("fast_math", [False, True])
def test_mixed_fp4_dot_scaled_boundary_scales(a_format, desc_b, fast_math, device, monkeypatch):
    # bf16/fp16 x mxfp4 (see isEmulatedMixedFp4ScaledDot): each B value times its scale is exact in f32 and is
    # rounded once to the 16-bit type, so the emulation gives the exactly rounded products, also for fp16 scales
    # outside the fp16 range: 2^-25 (byte 102) and 2^16 (byte 143). A is an identity, so every output is one product.
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")
    M, N, K = 64, 64, 128
    dtype = torch.float16 if a_format == "fp16" else torch.bfloat16
    torch.manual_seed(0)
    a = torch.eye(M, K, dtype=dtype)
    b = torch.randint(0, 256, (K // 2, N), dtype=torch.uint8)
    scale_bytes = torch.tensor([101, 102, 103, 127, 142, 143], dtype=torch.uint8)[torch.arange(N) % 6]
    b_scale = scale_bytes[:, None].repeat(1, K // 32).contiguous()
    # At byte 143 (2^16) only 0 and +-0.5 stay finite in fp16 (0.5 * 2^16 = 32768), and at byte 142 the values up
    # to 1.5 do; the mask keeps 0 and +-0.5 for both. An infinite product would make its whole row NaN through
    # the zeros of the identity.
    b = torch.where((scale_bytes >= 142)[None, :], b & 0x99, b)
    exact = (_decode(b, 0) * torch.exp2(scale_bytes.double() - 127)[None, :]).to(dtype).double()
    c, ttgir = _run_mixed(a, b, b_scale, torch.zeros(M, N), K, a_format, desc_b, 8, device)
    assert _is_emulated(ttgir) == desc_b
    torch.testing.assert_close(c, (a.double() @ exact).float(), rtol=0, atol=0)


@pytest.mark.parametrize("a_format", ["bf16", "fp16"])
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("M, N, K, num_warps", [(64, 128, 64, 8), (64, 64, 128, 8), (16, 256, 64, 4)])
def test_emulated_mixed_fp4_dot_scaled_dense(a_format, fast_math, M, N, K, num_warps, device, monkeypatch):
    # A dense A and a scale per K block and column, so that every value of B, with its nibble, its K position and
    # the scale of its block, reaches the result. The shapes have more DPAS along M than along N in a warp, as
    # many, and fewer.
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")
    dtype = torch.float16 if a_format == "fp16" else torch.bfloat16
    torch.manual_seed(0)
    a = torch.randn(M, K).to(dtype)
    b = torch.randint(0, 256, (K // 2, N), dtype=torch.uint8)
    b_scale = torch.randint(120, 135, (N, K // 32), dtype=torch.uint8)
    scale = torch.exp2(b_scale.double() - 127).repeat_interleave(32, dim=1).T
    ref = a.double() @ (_decode(b, 0) * scale).to(dtype).double()
    c, ttgir = _run_mixed(a, b, b_scale, torch.zeros(M, N), K, a_format, True, num_warps, device)
    assert _is_emulated(ttgir)
    torch.testing.assert_close(c.double(), ref, rtol=1e-5, atol=1e-5 * ref.abs().max().item())


@pytest.mark.parametrize("a_format", ["bf16", "fp16"])
@pytest.mark.parametrize("fast_math", [False, True])
def test_emulated_mixed_fp4_dot_scaled_k_loop(a_format, fast_math, device, monkeypatch):
    # Four iterations of a K loop that starts from a nonzero accumulator: the accumulator keeps its mapping across
    # the DPAS, and every iteration of the pipelined loop takes its own B and scales.
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")
    M, N, K, BLOCK_K = 64, 64, 256, 64
    dtype = torch.float16 if a_format == "fp16" else torch.bfloat16
    torch.manual_seed(0)
    a = torch.randn(M, K).to(dtype)
    b = torch.randint(0, 256, (K // 2, N), dtype=torch.uint8)
    b_scale = torch.randint(120, 135, (N, K // 32), dtype=torch.uint8)
    c0 = torch.randn(M, N)
    scale = torch.exp2(b_scale.double() - 127).repeat_interleave(32, dim=1).T
    ref = c0.double() + a.double() @ (_decode(b, 0) * scale).to(dtype).double()
    c, ttgir = _run_mixed(a, b, b_scale, c0, BLOCK_K, a_format, True, 8, device)
    assert _is_emulated(ttgir)
    torch.testing.assert_close(c.double(), ref, rtol=1e-5, atol=1e-5 * ref.abs().max().item())
