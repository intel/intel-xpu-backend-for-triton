"""End-to-end tests for host-side TensorDescriptor on Intel XPU backend.

Verifies that host-side TensorDescriptor objects (created on the host and passed
as kernel arguments) reach the efficient 2D block I/O hardware path, producing
the same results and codegen as device-side tl.make_tensor_descriptor, that
collapsing a rank-3 descriptor load into a rank-2 one keeps the bounds the
rank-3 form had (device-side descriptors included), and that the collapse still
happens when elementwise ops or a permute sit between the load and its reshape.
"""

import importlib

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu, xpu_properties
from triton.tools.tensor_descriptor import TensorDescriptor


def _backend_pkg() -> str:
    # In tree `triton.backends.intel`; out of tree the extension's own package.
    return triton.backends.backends["intel"].driver.__module__.rsplit(".", 1)[0]


def launched_kernel(kernel):
    return importlib.import_module(f"{_backend_pkg()}.driver").launched_kernel(kernel)


def _has_2d_block_io():
    """Check if current device supports 2D block I/O."""
    return xpu_properties()['has_2d_block_io']


@triton.jit
def _matmul_kernel(a_desc_or_ptr, b_desc_or_ptr, c_ptr, M, N, K, stride_am: tl.constexpr, stride_ak: tl.constexpr,
                   stride_bk: tl.constexpr, stride_bn: tl.constexpr, stride_cm, stride_cn, BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Simple matmul kernel that works with both host and device descriptors."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    if isinstance(a_desc_or_ptr, tl.tensor_descriptor):
        a_desc = a_desc_or_ptr
    else:
        a_desc = tl.make_tensor_descriptor(a_desc_or_ptr, shape=[M, K], strides=[stride_am, stride_ak],
                                           block_shape=[BLOCK_M, BLOCK_K])
    if isinstance(b_desc_or_ptr, tl.tensor_descriptor):
        b_desc = b_desc_or_ptr
    else:
        b_desc = tl.make_tensor_descriptor(b_desc_or_ptr, shape=[K, N], strides=[stride_bk, stride_bn],
                                           block_shape=[BLOCK_K, BLOCK_N])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = a_desc.load([pid_m * BLOCK_M, k])
        b = b_desc.load([k, pid_n * BLOCK_N])
        acc = tl.dot(a, b, acc)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask)


@pytest.mark.parametrize("M, N, K", [[128, 128, 64], [64, 64, 32]])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_host_descriptor_matmul_2d_block_io(M, N, K, dtype, device):
    """Host-side TensorDescriptor matmul produces correct results and 2D block loads."""
    BLOCK_M, BLOCK_N, BLOCK_K = 32, 32, 32

    torch.manual_seed(42)
    a = torch.randn((M, K), dtype=dtype, device=device)
    b = torch.randn((K, N), dtype=dtype, device=device)

    # Device-side path.
    c_device = torch.empty((M, N), dtype=torch.float32, device=device)
    grid = (M // BLOCK_M, N // BLOCK_N)
    kernel_device = _matmul_kernel[grid](
        a,
        b,
        c_device,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c_device.stride(0),
        c_device.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    # Host-side path.
    c_host = torch.empty((M, N), dtype=torch.float32, device=device)
    a_desc = TensorDescriptor(a, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    b_desc = TensorDescriptor(b, shape=[K, N], strides=[N, 1], block_shape=[BLOCK_K, BLOCK_N])
    kernel_host = _matmul_kernel[grid](
        a_desc,
        b_desc,
        c_host,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c_host.stride(0),
        c_host.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    # Correctness: both paths match reference.
    ref = (a.to(torch.float32) @ b.to(torch.float32))
    torch.testing.assert_close(c_device, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(c_host, ref, rtol=1e-2, atol=1e-2)

    # Codegen: both paths must generate the same number of 2D block loads.
    device_llir = kernel_device.asm["llir"]
    host_llir = launched_kernel(kernel_host).asm["llir"]
    device_loads = device_llir.count('spirv_Subgroup2DBlockLoad') + device_llir.count('GenISA.LSC2DBlockRead')
    host_loads = host_llir.count('spirv_Subgroup2DBlockLoad') + host_llir.count('GenISA.LSC2DBlockRead')
    assert device_loads > 0, "device-side path: no 2D block loads found"
    assert host_loads == device_loads, \
        f"host has {host_loads} 2D block loads, expected {device_loads} (same as device)"


@triton.jit
def _one_head_tile_kernel(a_desc, b_ptr, c_ptr, head, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    a = a_desc.load([0, head, 0]).reshape(BLOCK_M, BLOCK_D)
    offs_n = tl.arange(0, N)
    b = tl.load(b_ptr + tl.arange(0, BLOCK_D)[:, None] * N + offs_n[None, :])
    tl.store(c_ptr + tl.arange(0, BLOCK_M)[:, None] * N + offs_n[None, :], tl.dot(a, b))


# One-head tile of a (TOKENS, HEADS, HEAD_DIM) tensor. The (BLOCK_M, 1, BLOCK_D) block
# spans dimensions 0 and 2, so 2D block I/O needs the unit middle dimension collapsed.
# The collapse rebases the descriptor onto the head and makes the host descriptor's
# runtime strides[0] the 2D block pitch, which nothing checks, so it collapses only a
# head that is provably a multiple of the block wide. A tile wider than the head
# (104 < 128) keeps its rank-3 form, and either way pads the rest of its columns
# instead of reading the next head (issues/7679, issues/7464).
@pytest.mark.parametrize("HEAD_DIM, collapse", [(128, True), (104, False)])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_host_descriptor_rank3_unit_middle_dim(HEAD_DIM, collapse, device):
    TOKENS, HEADS, N = 256, 4, 64
    BLOCK_M, BLOCK_D, HEAD = 64, 128, 1

    torch.manual_seed(42)
    a = torch.randn((TOKENS, HEADS, HEAD_DIM), dtype=torch.float16, device=device)
    b = torch.randn((BLOCK_D, N), dtype=torch.float16, device=device)
    c = torch.empty((BLOCK_M, N), dtype=torch.float32, device=device)

    desc = TensorDescriptor(a, list(a.shape), list(a.stride()), [BLOCK_M, 1, BLOCK_D])
    kernel = _one_head_tile_kernel[(1, )](desc, b, c, HEAD, N, BLOCK_M, BLOCK_D)

    tile = torch.zeros((BLOCK_M, BLOCK_D), dtype=torch.float16, device=device)
    tile[:, :HEAD_DIM] = a[:BLOCK_M, HEAD, :]
    torch.testing.assert_close(c, tile.to(torch.float32) @ b.to(torch.float32), rtol=1e-2, atol=1e-2)

    # Check the descriptor rank, not `tt.reshape`: a rank-reducing descriptor_load also
    # leaves no reshape behind, yet nothing was collapsed.
    ttir = launched_kernel(kernel).asm["ttir"]
    assert (f"!tt.tensordesc<{BLOCK_M}x1x{BLOCK_D}x" in ttir) != collapse
    if collapse:
        # `b` is a 2D-eligible tl.load as well, so count nothing: check the
        # descriptor load itself kept 2D block I/O.
        loads = [l for l in launched_kernel(kernel).asm["ttgir"].splitlines() if "tt.descriptor_load" in l]
        assert loads and all("ttig.block_io" in l for l in loads), loads


@triton.jit
def _identity(BLOCK: tl.constexpr):
    """Identity matrix, built in registers so it adds no 2D-eligible load."""
    i = tl.arange(0, BLOCK)
    return (i[:, None] == i[None, :]).to(tl.float16)


@triton.jit
def _outer_tile_kernel(a_ptr, out_ptr, row_off, B: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[B, R, C], strides=[R * C, C, 1], block_shape=[1, BLOCK_R, BLOCK_C])
    a = desc.load([0, row_off, 0]).reshape(BLOCK_R, BLOCK_C)
    # The dot is what makes the reshape a fusion candidate; the identity operand
    # keeps the result equal to the loaded tile.
    acc = tl.dot(a, _identity(BLOCK_C))
    offs = tl.arange(0, BLOCK_R)[:, None] * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    tl.store(out_ptr + offs, acc)


# Unit *outermost* dimension: a (B, R, C) tile whose rows run past R must pad,
# not read the next slice. The rebased descriptor keeps R as its row extent, so
# those rows pad (issues/8001).
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_rank3_unit_outer_dim_pads(device, with_allocator):
    B, R, C, BLOCK_R, BLOCK_C, ROW_OFF = 2, 32, 64, 32, 64, 16

    torch.manual_seed(42)
    a = torch.randn((B, R, C), dtype=torch.float16, device=device)
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    kernel = _outer_tile_kernel[(1, )](a, out, ROW_OFF, B, R, C, BLOCK_R, BLOCK_C)

    tile = torch.zeros((BLOCK_R, BLOCK_C), dtype=torch.float16, device=device)
    tile[:R - ROW_OFF] = a[0, ROW_OFF:, :]
    torch.testing.assert_close(out, tile.to(torch.float32))

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _scaled_qk_kernel(q_ptr, k_ptr, out_ptr, head, S: tl.constexpr, D: tl.constexpr, BM: tl.constexpr,
                      BN: tl.constexpr):
    q_desc = tl.make_tensor_descriptor(q_ptr, shape=[2, S, D], strides=[S * D, D, 1], block_shape=[1, BM, D])
    k_desc = tl.make_tensor_descriptor(k_ptr, shape=[2, S, D], strides=[S * D, D, 1], block_shape=[1, BN, D])
    scale = 0.125  # A local float is an fp32 tensor: Q gets the extf -> mulf -> truncf chain.
    q = (q_desc.load([head, 0, 0]) * scale).to(tl.bfloat16).reshape(BM, D)
    k = tl.permute(k_desc.load([head, 0, 0]), [0, 2, 1]).reshape(D, BN)
    offs = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    tl.store(out_ptr + offs, tl.dot(q, k))


# The #8511 attention prologue: Q is scaled and K permuted between the rank-3
# load and its reshape, so both fuse only once the reshape is hoisted to the load.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_rank3_reshape_hoisted_to_load(device, with_allocator):
    S, D, BM, BN, HEAD = 128, 64, 128, 32, 1

    torch.manual_seed(42)
    q = torch.randn((2, S, D), dtype=torch.bfloat16, device=device)
    k = torch.randn((2, S, D), dtype=torch.bfloat16, device=device)
    out = torch.empty((BM, BN), dtype=torch.float32, device=device)
    kernel = _scaled_qk_kernel[(1, )](q, k, out, HEAD, S, D, BM, BN)

    ref = (q[HEAD, :BM].float() * 0.125).to(torch.bfloat16).float() @ k[HEAD, :BN].float().T
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    assert "!tt.tensordesc<1x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _head_cols_kernel(a_desc, out_ptr, head, col_off, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    a = a_desc.load([0, head, col_off]).reshape(BLOCK_M, BLOCK_D)
    acc = tl.dot(a, _identity(BLOCK_D))
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + offs, acc)


# Unit *middle* dimension, columns running past the end of one head: those
# columns must pad rather than read the next head. Complements
# test_host_descriptor_rank3_unit_middle_dim, which loads a head from column 0.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_host_descriptor_rank3_unit_middle_dim_pads_columns(device):
    TOKENS, HEADS, HEAD_DIM = 256, 4, 128
    BLOCK_M, BLOCK_D, HEAD, COL_OFF = 64, 64, 1, 96

    torch.manual_seed(42)
    a = torch.randn((TOKENS, HEADS, HEAD_DIM), dtype=torch.float16, device=device)
    out = torch.full((BLOCK_M, BLOCK_D), -1.0, dtype=torch.float32, device=device)
    desc = TensorDescriptor(a, list(a.shape), list(a.stride()), [BLOCK_M, 1, BLOCK_D])
    kernel = _head_cols_kernel[(1, )](desc, out, HEAD, COL_OFF, BLOCK_M, BLOCK_D)

    tile = torch.zeros((BLOCK_M, BLOCK_D), dtype=torch.float16, device=device)
    tile[:, :HEAD_DIM - COL_OFF] = a[:BLOCK_M, HEAD, COL_OFF:]
    torch.testing.assert_close(out, tile.to(torch.float32))

    assert f"!tt.tensordesc<{BLOCK_M}x1x{BLOCK_D}x" not in launched_kernel(kernel).asm["ttir"], "not fused"
    llir = launched_kernel(kernel).asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _neg_stride_kernel(a_ptr, out_ptr, batch, B: tl.constexpr, R: tl.constexpr, C: tl.constexpr, BLOCK_R: tl.constexpr,
                       BLOCK_C: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[B, R, C], strides=[-(R * C), C, 1],
                                     block_shape=[1, BLOCK_R, BLOCK_C])
    a = desc.load([batch, 0, 0]).reshape(BLOCK_R, BLOCK_C)
    acc = tl.dot(a, _identity(BLOCK_C))
    offs = tl.arange(0, BLOCK_R)[:, None] * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    tl.store(out_ptr + offs, acc)


# A negative outermost stride (issues/8001, case 2): the load fuses, the collapse
# offsets the base by the stride, and the right slice is read. The base sits at
# the last slice so the negative stride walks backwards inside the tensor rather
# than before the allocation.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_negative_outer_stride(device, with_allocator):
    B, R, C, BLOCK_R, BLOCK_C, BATCH = 4, 32, 64, 32, 64, 1

    torch.manual_seed(42)
    a = torch.randn((B, R, C), dtype=torch.float16, device=device)
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    kernel = _neg_stride_kernel[(1, )](a[B - 1], out, BATCH, B, R, C, BLOCK_R, BLOCK_C)

    torch.testing.assert_close(out, a[B - 1 - BATCH, :BLOCK_R, :].to(torch.float32))
    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _runtime_empty_kernel(a_ptr, out_ptr, heads, col_off, TOKENS: tl.constexpr, HEAD_DIM: tl.constexpr,
                          S0: tl.constexpr, S1: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
                          PADDING: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[TOKENS, heads, HEAD_DIM], strides=[S0, S1, 1],
                                     block_shape=[BLOCK_M, 1, BLOCK_D], padding_option=PADDING)
    a = desc.load([0, 0, col_off]).reshape(BLOCK_M, BLOCK_D)
    acc = tl.dot(a, _identity(BLOCK_D))
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + offs, acc)


# A collapsed dimension that is empty only at runtime, collapsing the *middle*
# dimension. The rank-3 load is pure padding; the fused one keeps the base where
# it is and the guard forces the column index past the head width, which is what
# makes it pad. Device-side because a host TensorDescriptor asserts every shape
# positive and cannot express it. `S1 < HEAD_DIM` makes the heads overlap, which
# nothing rejects.
#
# `col_off` selects the lowering path, and both must pad. It is the stride-one
# index: 0 is provably divisible so `block_io` is granted and the load is a 2D
# block read, which pads by reading past `base_width`; 3 is not, so `block_io` is
# withheld and the generic path pads by predication. `block_io` is asserted in
# both directions, because a silent demotion to a gather would leave the path
# this padding is about untested.
@pytest.mark.parametrize("padding", ["zero", "nan"])
@pytest.mark.parametrize("col_off, block_io", [(0, True), (3, False)])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_empty_collapsed_dim_pads(device, with_allocator, col_off, block_io, padding):
    TOKENS, HEAD_DIM, S0, S1, BLOCK_M, BLOCK_D = 64, 128, 512, 64, 64, 64

    torch.manual_seed(42)
    # Shifted away from zero so padding cannot be mistaken for real data.
    a = torch.randn(TOKENS * S0, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_M, BLOCK_D), -1.0, dtype=torch.float32, device=device)
    kernel = _runtime_empty_kernel[(1, )](a, out, 0, col_off, TOKENS, HEAD_DIM, S0, S1, BLOCK_M, BLOCK_D, padding)

    if padding == "nan":
        assert torch.isnan(out).all(), "padding must keep the descriptor's padding value"
    else:
        torch.testing.assert_close(out, torch.zeros_like(out))

    assert f"!tt.tensordesc<{BLOCK_M}x1x{BLOCK_D}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    loads = llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead')
    assert (loads > 0) == block_io, f"expected block_io={block_io}, got {loads} 2D block loads"


@triton.jit
def _runtime_empty_outer_kernel(a_ptr, out_ptr, batches, R: tl.constexpr, C: tl.constexpr, S0: tl.constexpr,
                                BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, PADDING: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[batches, R, C], strides=[S0, C, 1],
                                     block_shape=[1, BLOCK_R, BLOCK_C], padding_option=PADDING)
    a = desc.load([0, 0, 0]).reshape(BLOCK_R, BLOCK_C)
    acc = tl.dot(a, _identity(BLOCK_C))
    offs = tl.arange(0, BLOCK_R)[:, None] * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    tl.store(out_ptr + offs, acc)


# The outermost-collapse counterpart: the guard forces the row index past `R`,
# so the out-of-range read goes out of bounds in a different direction - past
# `base_height` here, past `base_width` above.
@pytest.mark.parametrize("padding", ["zero", "nan"])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_empty_outer_dim_pads(device, with_allocator, padding):
    R, C, S0, BLOCK_R, BLOCK_C = 32, 64, 1024, 32, 64

    torch.manual_seed(42)
    a = torch.randn(8192, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    kernel = _runtime_empty_outer_kernel[(1, )](a, out, 0, R, C, S0, BLOCK_R, BLOCK_C, padding)

    if padding == "nan":
        assert torch.isnan(out).all(), "padding must keep the descriptor's padding value"
    else:
        torch.testing.assert_close(out, torch.zeros_like(out))

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _runtime_empty_merged_kernel(a_ptr, out_ptr, n, batch, B: tl.constexpr, C: tl.constexpr, S0: tl.constexpr,
                                 BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # `n * BLOCK_R` is a runtime extent, so the fusion emits its empty-dimension
    # floor.
    desc = tl.make_tensor_descriptor(a_ptr, shape=[B, n * BLOCK_R, C], strides=[S0, C, 1],
                                     block_shape=[1, BLOCK_R, BLOCK_C])
    a = desc.load([batch, 0, 0]).reshape(BLOCK_R, BLOCK_C)
    acc = tl.dot(a, _identity(BLOCK_C))
    offs = tl.arange(0, BLOCK_R)[:, None] * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    tl.store(out_ptr + offs, acc)


# The dimension after the collapsed one empty at runtime (`n == 0`), with the
# collapsed one not. The rank-2 view's row extent is then 0, which the 2D block
# message encodes as `0 - 1`: a 16MB surface that reads real data. The fusion
# declares one block of rows instead, and the guard keys on the empty dimension
# too, or an in-range `batch` would read row 0 of that block. `batch` covers both
# halves of the guard and the in-range case; `n == 2` checks that the extra
# runtime terms still read the right slice (1 would be specialized to a
# `constexpr`).
@pytest.mark.parametrize("batch", [-1, 0, 3])
@pytest.mark.parametrize("n", [0, 2])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_empty_merged_dim_pads(device, with_allocator, n, batch):
    B, C, S0, BLOCK_R, BLOCK_C = 4, 64, 4096, 32, 64

    torch.manual_seed(42)
    a = torch.randn((B + 1) * S0, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    # S0 elements in, so that a negative index escaping the guard reads inside the
    # allocation and fails the comparison rather than faulting.
    kernel = _runtime_empty_merged_kernel[(1, )](a[S0:], out, n, batch, B, C, S0, BLOCK_R, BLOCK_C)

    tile = torch.zeros((BLOCK_R, BLOCK_C), dtype=torch.float16, device=device)
    if n > 0 and 0 <= batch < B:
        start = (batch + 1) * S0
        tile = a[start:start + BLOCK_R * BLOCK_C].reshape(BLOCK_R, BLOCK_C)
    torch.testing.assert_close(out, tile.to(torch.float32))

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _runtime_empty_merged_middle_kernel(a_ptr, out_ptr, n, head, S0, TOKENS: tl.constexpr, HEADS: tl.constexpr,
                                        S1: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    # `n * BLOCK_D` is a runtime head width, so the fusion emits its
    # empty-dimension floor - a surface width on this branch. A runtime width
    # fuses only under a runtime pitch, hence the runtime `S0`, and then only as
    # a provable multiple of the block, which `n * BLOCK_D` is.
    desc = tl.make_tensor_descriptor(a_ptr, shape=[TOKENS, HEADS, n * BLOCK_D], strides=[S0, S1, 1],
                                     block_shape=[BLOCK_M, 1, BLOCK_D])
    a = desc.load([0, head, 0]).reshape(BLOCK_M, BLOCK_D)
    acc = tl.dot(a, _identity(BLOCK_D))
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + offs, acc)


# The middle-collapse counterpart: the head width is empty at runtime (`n == 0`),
# so the floor is a surface *width* and the forced index runs past `base_width`
# rather than `base_height`. Both heads are in range, so only the guard's
# empty-dimension term makes the load pad; `n == 2` checks that the extra runtime
# terms still read the right head.
@pytest.mark.parametrize("head", [0, 3])
@pytest.mark.parametrize("n", [0, 2])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_empty_merged_middle_dim_pads(device, with_allocator, n, head):
    TOKENS, HEADS, BLOCK_M, BLOCK_D = 64, 4, 64, 64
    S1 = 2 * BLOCK_D
    S0 = HEADS * S1

    torch.manual_seed(42)
    a = torch.randn(TOKENS * S0, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_M, BLOCK_D), -1.0, dtype=torch.float32, device=device)
    kernel = _runtime_empty_merged_middle_kernel[(1, )](a, out, n, head, S0, TOKENS, HEADS, S1, BLOCK_M, BLOCK_D)

    tile = torch.zeros((BLOCK_M, BLOCK_D), dtype=torch.float16, device=device)
    if n > 0:
        tile = torch.as_strided(a, (TOKENS, HEADS, S1), (S0, S1, 1))[:BLOCK_M, head, :BLOCK_D]
    torch.testing.assert_close(out, tile.to(torch.float32))

    assert f"!tt.tensordesc<{BLOCK_M}x1x{BLOCK_D}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _overlap_outer_kernel(a_ptr, out_ptr, batch, B: tl.constexpr, R: tl.constexpr, C: tl.constexpr, S0: tl.constexpr,
                          BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, PADDING: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[B, R, C], strides=[S0, C, 1], block_shape=[1, BLOCK_R, BLOCK_C],
                                     padding_option=PADDING)
    a = desc.load([batch, 0, 0]).reshape(BLOCK_R, BLOCK_C)
    acc = tl.dot(a, _identity(BLOCK_C))
    offs = tl.arange(0, BLOCK_R)[:, None] * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    tl.store(out_ptr + offs, acc)


# An out-of-range collapsed index (4 of 4) clamps the base to the last slice, so
# without the guard the load would read that slice. The rank-3 form pads the
# whole tile, so the fused form must too (#8070). `S0 < R * C` makes the slices
# overlap, which nothing rejects.
#
# `batch` is a runtime argument on purpose. A `tl.constexpr` would still catch the
# wrong values - the guard folds to the extent, as @fuseGuardsCollapsedIndex-
# AtExtent shows - but it would not cover emitting the guard itself.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_overlapping_strides_out_of_range_outer_pads(device, with_allocator):
    B, R, C, S0, BLOCK_R, BLOCK_C = 4, 32, 64, 1024, 32, 64

    torch.manual_seed(42)
    # Shifted away from zero so padding cannot be mistaken for real data.
    a = torch.randn(8192, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    kernel = _overlap_outer_kernel[(1, )](a, out, B, B, R, C, S0, BLOCK_R, BLOCK_C, "zero")

    torch.testing.assert_close(out, torch.zeros_like(out))

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


# The same, with `padding_option="nan"`: forcing the index out of range is only
# correct if the padding *value* still comes from the descriptor. `test_block_io.
# py::test_block_io_nd_out_of_bounds` covers the 2D path's NaN masks from
# hand-written TTGIR; this reaches them through the fusion.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_out_of_range_collapsed_index_pads_nan(device, with_allocator):
    B, R, C, S0, BLOCK_R, BLOCK_C = 4, 32, 64, 1024, 32, 64

    torch.manual_seed(42)
    a = torch.randn(8192, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    kernel = _overlap_outer_kernel[(1, )](a, out, B, B, R, C, S0, BLOCK_R, BLOCK_C, "nan")

    assert torch.isnan(out).all(), "padding must keep the descriptor's padding value"

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    # Without this a gather would satisfy the check above and leave the NaN masks
    # this test is here for untested.
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


# A *negative* collapsed index, exercising the guard's `sge` half - the
# out-of-range cases above only reach the `slt` half. The clamp keeps the base
# at slice 0, so without the guard the load would read that slice.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_negative_collapsed_index_pads(device, with_allocator):
    B, R, C, S0, BLOCK_R, BLOCK_C = 4, 32, 64, 1024, 32, 64

    torch.manual_seed(42)
    a = torch.randn(8192, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    # S0 elements in: a multiple of 8 f16 elements, so the base stays 16-byte
    # aligned as `make_tensor_descriptor` requires.
    kernel = _overlap_outer_kernel[(1, )](a[S0:], out, -1, B, R, C, S0, BLOCK_R, BLOCK_C, "zero")

    torch.testing.assert_close(out, torch.zeros_like(out))

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"


# The guard's *true* branch: an emitted guard must still read the slice it was
# asked for. Every other in-range case in the suite folds it away, so this is the
# only one that would catch an inverted `inRange`.
#
# `BATCH` is 2, not 1: `specialize.cc` turns an integer argument equal to 1 into a
# `constexpr`, which would fold the guard and make this a duplicate of the lit
# case. The assertion on the emitted comparisons keeps that from creeping back.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_in_range_collapsed_index_reads_slice(device, with_allocator):
    B, R, C, S0, BLOCK_R, BLOCK_C, BATCH = 4, 32, 64, 1024, 32, 64, 2

    torch.manual_seed(42)
    a = torch.randn(8192, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_R, BLOCK_C), -1.0, dtype=torch.float32, device=device)
    kernel = _overlap_outer_kernel[(1, )](a, out, BATCH, B, R, C, S0, BLOCK_R, BLOCK_C, "zero")

    # `BLOCK_R == R` and `BLOCK_C == C`, so the slice is contiguous from `BATCH * S0`.
    tile = a[BATCH * S0:BATCH * S0 + BLOCK_R * BLOCK_C].reshape(BLOCK_R, BLOCK_C)
    torch.testing.assert_close(out, tile.to(torch.float32))

    assert f"!tt.tensordesc<1x{BLOCK_R}x{BLOCK_C}x" not in kernel.asm["ttir"], "not fused"
    ttir = kernel.asm["ttir"]
    assert "arith.cmpi sge" in ttir and "arith.cmpi slt" in ttir, "guard folded away"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _overlap_middle_kernel(a_ptr, out_ptr, head, TOKENS: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                           S0: tl.constexpr, S1: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[TOKENS, HEADS, HEAD_DIM], strides=[S0, S1, 1],
                                     block_shape=[BLOCK_M, 1, BLOCK_D])
    a = desc.load([0, head, 0]).reshape(BLOCK_M, BLOCK_D)
    acc = tl.dot(a, _identity(BLOCK_D))
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + offs, acc)


# The middle-collapse counterpart: here the guarded index becomes surface *X*,
# the one `satisfies2DBlockReadAlignment` queries, so this is the case whose
# `block_io` depends on `isDivisible` seeing through the guard's `muli`/`addi`.
# A failure here with the outer case passing localises that immediately.
#
# Head 4 of 4 clamps the base to head 3, so without the guard the load would read
# it. `S1 < HEAD_DIM` overlaps the heads, which nothing rejects.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_overlapping_strides_out_of_range_middle_pads(device, with_allocator):
    TOKENS, HEADS, HEAD_DIM, S0, S1, BLOCK_M, BLOCK_D = 64, 4, 128, 512, 64, 64, 64

    torch.manual_seed(42)
    a = torch.randn(TOKENS * S0, dtype=torch.float16, device=device) + 1.0
    out = torch.full((BLOCK_M, BLOCK_D), -1.0, dtype=torch.float32, device=device)
    kernel = _overlap_middle_kernel[(1, )](a, out, HEADS, TOKENS, HEADS, HEAD_DIM, S0, S1, BLOCK_M, BLOCK_D)

    torch.testing.assert_close(out, torch.zeros_like(out))

    assert f"!tt.tensordesc<{BLOCK_M}x1x{BLOCK_D}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


# Collapsing the middle dimension makes strides[0] the 2D block pitch. Here it is
# 32 f16 elements (64 bytes) against a 64-element (128-byte) head, so rows
# overlap. A strided view allows that, but a 2D block message needs a pitch no
# narrower than its width, so the load must read the right values without one.
# The test checks that the load stays unfused, not that it has no 2D block
# loads: the unfused rank-3 load may use them over its inner [HEADS, HEAD_DIM]
# plane, whose pitch is S1.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_middle_pitch_below_width(device, with_allocator):
    TOKENS, HEADS, HEAD_DIM, S0, S1, HEAD = 32, 2, 64, 32, 64, 1

    torch.manual_seed(42)
    a = torch.randn((TOKENS - 1) * S0 + (HEADS - 1) * S1 + HEAD_DIM, dtype=torch.float16, device=device)
    out = torch.full((TOKENS, HEAD_DIM), -1.0, dtype=torch.float32, device=device)
    kernel = _overlap_middle_kernel[(1, )](a, out, HEAD, TOKENS, HEADS, HEAD_DIM, S0, S1, TOKENS, HEAD_DIM)

    view = torch.as_strided(a, (TOKENS, HEADS, HEAD_DIM), (S0, S1, 1))
    torch.testing.assert_close(out, view[:, HEAD].to(torch.float32))
    assert f"!tt.tensordesc<{TOKENS}x1x{HEAD_DIM}x" in kernel.asm["ttir"], "fused with a pitch below its width"


@triton.jit
def _overlap_middle_runtime_width_kernel(a_ptr, out_ptr, head, head_dim, TOKENS: tl.constexpr, HEADS: tl.constexpr,
                                         S0: tl.constexpr, S1: tl.constexpr, BLOCK_M: tl.constexpr,
                                         BLOCK_D: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[TOKENS, HEADS, head_dim], strides=[S0, S1, 1],
                                     block_shape=[BLOCK_M, 1, BLOCK_D])
    a = desc.load([0, head, 0]).reshape(BLOCK_M, BLOCK_D)
    acc = tl.dot(a, _identity(BLOCK_D))
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + offs, acc)


# The same with the head width a runtime value: a 64-element (128-byte) pitch, as
# wide as the block, under a 96-element (192-byte) head. Only the runtime width
# exceeds the pitch, so the fusion cannot tell from the folded fields.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_middle_pitch_below_runtime_width(device, with_allocator):
    TOKENS, HEADS, HEAD_DIM, S0, S1, HEAD, BLOCK_D = 32, 2, 96, 64, 96, 1, 64

    torch.manual_seed(42)
    a = torch.randn((TOKENS - 1) * S0 + (HEADS - 1) * S1 + HEAD_DIM, dtype=torch.float16, device=device)
    out = torch.full((TOKENS, BLOCK_D), -1.0, dtype=torch.float32, device=device)
    kernel = _overlap_middle_runtime_width_kernel[(1, )](a, out, HEAD, HEAD_DIM, TOKENS, HEADS, S0, S1, TOKENS, BLOCK_D)

    view = torch.as_strided(a, (TOKENS, HEADS, HEAD_DIM), (S0, S1, 1))
    torch.testing.assert_close(out, view[:, HEAD, :BLOCK_D].to(torch.float32))
    assert f"!tt.tensordesc<{TOKENS}x1x{BLOCK_D}x" in kernel.asm["ttir"], "fused with a pitch below its width"


@triton.jit
def _runtime_pitch_head_kernel(a_ptr, out_ptr, head, head_dim, stride_t, TOKENS: tl.constexpr, HEADS: tl.constexpr,
                               BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    desc = tl.make_tensor_descriptor(a_ptr, shape=[TOKENS, HEADS, head_dim], strides=[stride_t, head_dim, 1],
                                     block_shape=[BLOCK_M, 1, BLOCK_D])
    a = desc.load([0, head, 0]).reshape(BLOCK_M, BLOCK_D)
    acc = tl.dot(a, _identity(BLOCK_D))
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + offs, acc)


# A runtime head width under a runtime pitch. The collapse would make `stride_t` the
# 2D block pitch, which nothing checks (one past 16 MB reads wrong values), so it
# collapses only a width that is provably a multiple of the block. A 64-element
# `head_dim` is specialized as a multiple of 16: it collapses under a 16-wide block,
# but not under a 64-wide one, which reads its head through the rank-3 load.
@pytest.mark.parametrize("BLOCK_D, collapse", [(16, True), (64, False)])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_pitch_runtime_head_dim(BLOCK_D, collapse, device, with_allocator):
    TOKENS, HEADS, HEAD_DIM, BLOCK_M, HEAD = 64, 4, 64, 64, 2

    torch.manual_seed(42)
    a = torch.randn((TOKENS, HEADS, HEAD_DIM), dtype=torch.float16, device=device)
    out = torch.full((BLOCK_M, BLOCK_D), -1.0, dtype=torch.float32, device=device)
    kernel = _runtime_pitch_head_kernel[(1, )](a, out, HEAD, HEAD_DIM, a.stride(0), TOKENS, HEADS, BLOCK_M, BLOCK_D)

    torch.testing.assert_close(out, a[:BLOCK_M, HEAD, :BLOCK_D].to(torch.float32))
    assert (f"!tt.tensordesc<{BLOCK_M}x1x{BLOCK_D}x" in kernel.asm["ttir"]) != collapse


@triton.jit
def _head_tiles_kernel(a, c_ptr, tokens, heads, stride_t, stride_h, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    # One (BLOCK_M, BLOCK_D) tile per head, from a host descriptor or one built here.
    # The identity operand leaves the descriptor load the only 2D-eligible one.
    if isinstance(a, tl.tensor_descriptor):
        desc = a
    else:
        desc = tl.make_tensor_descriptor(a, shape=[tokens, heads, BLOCK_D], strides=[stride_t, stride_h, 1],
                                         block_shape=[BLOCK_M, 1, BLOCK_D])
    head = tl.program_id(0)
    tile = desc.load([0, head, 0]).reshape(BLOCK_M, BLOCK_D)
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    tl.store(c_ptr + head * BLOCK_M * BLOCK_D + offs, tl.dot(tile, _identity(BLOCK_D)))


def _check_head_tiles(base, shape, strides, ref, host, device):
    """Load the first BLOCK_M rows of every head of the (tokens, heads, head_dim)
    tensor at `base` with `strides`, and compare against `ref`, the same tensor as
    torch sees it (torch has no negative strides)."""
    tokens, heads, head_dim = shape
    BLOCK_M = 64
    c = torch.full((heads, BLOCK_M, head_dim), float("nan"), dtype=torch.float32, device=device)
    if host:
        a = TensorDescriptor(base, list(shape), list(strides), [BLOCK_M, 1, head_dim])
    else:
        a = base
    kernel = _head_tiles_kernel[(heads, )](a, c, tokens, heads, strides[0], strides[1], BLOCK_M, head_dim)

    ref = ref[:BLOCK_M].transpose(0, 1).float()
    wrong = [h for h in range(heads) if not torch.equal(c[h], ref[h])]
    assert not wrong, f"wrong heads: {wrong}"
    assert f"!tt.tensordesc<{BLOCK_M}x1x{head_dim}x" not in launched_kernel(kernel).asm["ttir"], "not fused"
    llir = launched_kernel(kernel).asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


# A runtime negative strides[1] (issues/8072): heads stored in reverse, the base
# at the last one. Every head must read its own tile. A host descriptor and one
# built from kernel arguments both carry the stride as a runtime value.
@pytest.mark.parametrize("host", [True, False])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_negative_middle_stride(host, device, with_allocator):
    TOKENS, HEADS, HEAD_DIM = 128, 4, 128
    torch.manual_seed(42)
    a = torch.randn((TOKENS, HEADS, HEAD_DIM), dtype=torch.float16, device=device)
    _check_head_tiles(a[:, -1], a.shape, [HEADS * HEAD_DIM, -HEAD_DIM, 1], a.flip(1), host, device)


# A (heads, tokens, head_dim) tensor read as (tokens, heads, head_dim), e.g. BHSD
# storage seen as BSHD, has strides [head_dim, tokens * head_dim, 1]. Heads 128
# and 129 start 16 MiB or more into the tensor (128 * 512 * 128 * 2 bytes), past
# what a 24-bit 2D block surface field spans, and must read their own tiles too.
@pytest.mark.parametrize("host", [True, False])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_wide_middle_stride(host, device, with_allocator):
    HEADS, TOKENS, HEAD_DIM = 130, 512, 128
    torch.manual_seed(42)
    storage = torch.randn((HEADS, TOKENS, HEAD_DIM), dtype=torch.float16, device=device)
    view = storage.transpose(0, 1)
    _check_head_tiles(storage, view.shape, view.stride(), view, host, device)


# A middle collapse with no tokens at runtime: `shapes[0]` becomes the surface
# height, emitted as `0 - 1`, a 16M-row surface over real data. The rank-3 load
# pads every head, so the fused one must too. The other `_head_tiles_kernel`
# tests read the same heads with a runtime `tokens` that is not empty.
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_runtime_empty_middle_height_pads(device, with_allocator):
    TOKENS, HEADS, HEAD_DIM, BLOCK_M = 128, 4, 128, 64
    torch.manual_seed(42)
    # Shifted away from zero so padding cannot be mistaken for real data.
    a = torch.randn((TOKENS, HEADS, HEAD_DIM), dtype=torch.float16, device=device) + 1.0
    c = torch.full((HEADS, BLOCK_M, HEAD_DIM), float("nan"), dtype=torch.float32, device=device)
    kernel = _head_tiles_kernel[(HEADS, )](a, c, 0, HEADS, a.stride(0), a.stride(1), BLOCK_M, HEAD_DIM)

    torch.testing.assert_close(c, torch.zeros_like(c))
    assert f"!tt.tensordesc<{BLOCK_M}x1x{HEAD_DIM}x" not in kernel.asm["ttir"], "not fused"
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _runtime_strides_load(a_ptr, out_ptr, idx, stride0, stride1, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                          OUTER: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # A unit outer ([1, R, C]) or middle ([R, 1, C]) block, collapsed at `idx`.
    if OUTER:
        desc = tl.make_tensor_descriptor(a_ptr, shape=[S0, S1, S2], strides=[stride0, stride1, 1],
                                         block_shape=[1, BLOCK_R, BLOCK_C])
        a = desc.load([idx, 0, 0]).reshape(BLOCK_R, BLOCK_C)
    else:
        desc = tl.make_tensor_descriptor(a_ptr, shape=[S0, S1, S2], strides=[stride0, stride1, 1],
                                         block_shape=[BLOCK_R, 1, BLOCK_C])
        a = desc.load([0, idx, 0]).reshape(BLOCK_R, BLOCK_C)
    acc = tl.dot(a, _identity(BLOCK_C))
    offs = tl.arange(0, BLOCK_R)[:, None] * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    tl.store(out_ptr + offs, acc)


@triton.jit
def _runtime_strides_kernel(a_ptr, out_ptr, idx, stride0, stride1, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                            OUTER: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    _runtime_strides_load(a_ptr, out_ptr, idx, stride0, stride1, S0, S1, S2, OUTER, BLOCK_R, BLOCK_C)


# The same with i64 stride arguments, which reach the descriptor with no defining op.
@triton.jit
def _runtime_i64_strides_kernel(a_ptr, out_ptr, idx, stride0: tl.int64, stride1: tl.int64, S0: tl.constexpr,
                                S1: tl.constexpr, S2: tl.constexpr, OUTER: tl.constexpr, BLOCK_R: tl.constexpr,
                                BLOCK_C: tl.constexpr):
    _runtime_strides_load(a_ptr, out_ptr, idx, stride0, stride1, S0, S1, S2, OUTER, BLOCK_R, BLOCK_C)


# A runtime collapsed stride that is a 16-byte multiple, as `make_tensor_descriptor`
# requires, but 8 f16 elements past a multiple of 16, so it gets no divisibility
# hint. Folding the collapsed index into the base must not leave the base provably
# 2-byte aligned only, which keeps the load off 2D block I/O: the unfused outer load
# had 2D block I/O, and the middle one gets it as well. Whether the load fuses is
# not the point here, so only its values and its 2D block loads are checked; the
# identity operand leaves it the only 2D-eligible load.
#
# `idx` 2 leaves the base offset a runtime product. 1 is specialized to a
# constant and the collapsed extent is constexpr, so the offset folds to the
# stride itself: the `arith.extsi` of an i32 argument, or an i64 argument.
@pytest.mark.parametrize("i64", [False, True])
@pytest.mark.parametrize("idx", [1, 2])
@pytest.mark.parametrize("outer", [True, False])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_descriptor_unhinted_collapsed_stride_block_io(outer, idx, i64, device, with_allocator):
    N, R, C = 4, 32, 64
    if outer:  # (N, R, C), slices R * C + 8 elements apart
        shape, strides = (N, R, C), (R * C + 8, C, 1)
    else:  # (R, N, C), heads C + 8 elements apart
        shape, strides = (R, N, C), (N * (C + 8), C + 8, 1)

    torch.manual_seed(42)
    a = torch.randn(shape[0] * strides[0], dtype=torch.float16, device=device)
    out = torch.full((R, C), -1.0, dtype=torch.float32, device=device)
    kernel_fn = _runtime_i64_strides_kernel if i64 else _runtime_strides_kernel
    kernel = kernel_fn[(1, )](a, out, idx, strides[0], strides[1], *shape, outer, R, C)

    view = torch.as_strided(a, shape, strides)
    tile = view[idx] if outer else view[:, idx]
    torch.testing.assert_close(out, tile.to(torch.float32))
    llir = kernel.asm["llir"]
    assert llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead') > 0


@triton.jit
def _bool_copy_kernel(src_desc, dst_desc):
    dst_desc.store([0, 0], src_desc.load([0, 0]))


# Bool descriptors are bytes in memory: nonzero loads as True, stores write 0x01 (#8670).
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
def test_host_descriptor_bool_copy(device):
    raw = torch.ones((1, 32), dtype=torch.uint8, device=device)  # hidden columns 20-31 are nonzero
    raw[0, :20] = torch.tensor([0, 1, 2, 1] * 5, dtype=torch.uint8)  # 0x02 is nonzero with the low bit clear
    src = raw.view(torch.bool)[:, :20]  # shape [1, 20], stride [32, 1]: meets the 16-byte stride rule
    dst = torch.full((1, 32), 0xAA, dtype=torch.uint8, device=device)  # poison, so the fill lanes must be written
    kernel = _bool_copy_kernel[(1, )](TensorDescriptor.from_tensor(src, [1, 32]),
                                      TensorDescriptor.from_tensor(dst.view(torch.bool), [1, 32]))

    expected = torch.zeros_like(raw)
    expected[0, :20] = (raw[0, :20] != 0).to(torch.uint8)
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
    ttgir = launched_kernel(kernel).asm["ttgir"]
    assert "tt.descriptor_load" in ttgir and "tt.descriptor_store" in ttgir, "expected descriptor-native ops"
    assert "ttig.block_io" not in ttgir, "expected the generic descriptor path"


def _copy_launch_metadata(grid, metadata, args):
    return {"kernel_hash": metadata.hash, "desc": args["desc"]}


@triton.jit(launch_metadata=_copy_launch_metadata)
def _copy_kernel(desc, out_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    tile = desc.load([0, 0])
    offs_m = tl.arange(0, BLOCK_M)[:, None]
    offs_n = tl.arange(0, BLOCK_N)[None, :]
    tl.store(out_ptr + offs_m * BLOCK_N + offs_n, tile)


_TYPE_NAMES = {torch.float16: "fp16", torch.float32: "fp32", torch.float8_e5m2: "fp8e5", torch.float8_e4m3fn: "fp8e4nv"}


def _compile_unspecialized_copy(dtype, BM, BN):
    """`_copy_kernel` with no host descriptor key (attrs={}), as a core without the backend's key compiles it."""
    from triton.compiler import ASTSource
    t = _TYPE_NAMES[dtype]
    return triton.compile(
        ASTSource(_copy_kernel, signature={"desc": f"tensordesc<{t}[{BM},{BN}]>", "out_ptr": f"*{t}"},
                  constexprs={"BLOCK_M": BM, "BLOCK_N": BN}, attrs={}))


def _oob_source(dtype, device, M=11, N=20, BN=32):
    # A 16-byte-aligned row stride (BN) sliced to N columns, so a [16, BN] block has out-of-bounds elements.
    return torch.arange(M * BN, device=device, dtype=torch.float32).reshape(M, BN).to(dtype)[:, :N]


def _check_padded_copy(out, src, padding):
    M, N = src.shape
    out_f = out.to(torch.float32)
    torch.testing.assert_close(out_f[:M, :N], src.to(torch.float32), rtol=0, atol=0)
    oob = torch.ones_like(out_f, dtype=torch.bool)
    oob[:M, :N] = False
    assert (torch.isnan(out_f[oob]) if padding == "nan" else out_f[oob] == 0).all()


@triton.jit
def _select_copy_kernel(a_desc, b_desc, out_ptr, flag_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    tl.store(out_ptr + offs, a_desc.load([0, 0]))
    tl.store(out_ptr + BLOCK_M * BLOCK_N + offs, b_desc.load([0, 0]))
    if tl.load(flag_ptr) != 0:
        d = a_desc
    else:
        d = b_desc
    tl.store(out_ptr + 2 * BLOCK_M * BLOCK_N + offs, d.load([0, 0]))


@triton.jit
def _swap_copy_kernel(a_desc, b_desc, out_ptr, n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    tl.store(out_ptr + offs, a_desc.load([0, 0]))
    tl.store(out_ptr + BLOCK_M * BLOCK_N + offs, b_desc.load([0, 0]))
    x = a_desc
    y = b_desc
    for i in range(n):
        tl.store(out_ptr + (2 + i) * BLOCK_M * BLOCK_N + offs, x.load([0, 0]))
        x, y = y, x


def _merge_sources(mode, device, BM, BN):
    """Sources and descriptors a and b that differ in padding (zero, nan) or in TF32 rounding (on, off)."""
    if mode == "padding":
        a = _oob_source(torch.float16, device, BN=BN)
        b = _oob_source(torch.float16, device, BN=BN).add_(1)
        return a, b, TensorDescriptor.from_tensor(a, [BM, BN]), TensorDescriptor.from_tensor(b, [BM, BN], padding="nan")
    # 1.0 + 2^-20 differs from its TF32 rounding (1.0).
    a = b = torch.full((BM, BN), 1.0 + 2.0**-20, device=device, dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, [BM, BN], round_f32_to_tf32=True)
    return a, b, a_desc, TensorDescriptor.from_tensor(b, [BM, BN])


def _check_merge_copy(out, mode, src, from_a):
    if mode == "padding":
        _check_padded_copy(out, src, "zero" if from_a else "nan")
    else:
        torch.testing.assert_close(out, torch.ones_like(src) if from_a else src, rtol=0, atol=0)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("use_a", [False, True])
@pytest.mark.parametrize("mode", ["padding", "tf32"])
def test_host_descriptor_select(mode, use_a, device):
    """Two host descriptors merged by a runtime `if` (an arith.select after inlining): each load keeps its own
    descriptor's padding or TF32 rounding, and the direct loads of keyed descriptors that need nothing attached per
    load stay descriptor-native."""
    BM, BN = 16, 32
    flag = torch.tensor([int(use_a)], device=device, dtype=torch.int32)
    a, b, a_desc, b_desc = _merge_sources(mode, device, BM, BN)
    out = torch.empty((3, BM, BN), device=device, dtype=a.dtype)
    kernel = _select_copy_kernel[(1, )](a_desc, b_desc, out, flag, BM, BN)

    _check_merge_copy(out[0], mode, a, True)
    _check_merge_copy(out[1], mode, b, False)
    _check_merge_copy(out[2], mode, a if use_a else b, use_a)
    # TF32 rounding is attached per load, so only b's direct load stays native.
    ttgir = launched_kernel(kernel).asm["ttgir"]
    assert ttgir.count("tt.descriptor_load") == (2 if mode == "padding" else 1), "direct loads left the native path"


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("mode", ["padding", "tf32"])
def test_host_descriptor_loop_swap(mode, device):
    """Two host descriptors swapped in a runtime loop: each load keeps its own descriptor's padding or TF32
    rounding, and with the padding in the key the direct loads stay descriptor-native."""
    BM, BN = 16, 32
    a, b, a_desc, b_desc = _merge_sources(mode, device, BM, BN)
    out = torch.empty((4, BM, BN), device=device, dtype=a.dtype)
    kernel = _swap_copy_kernel[(1, )](a_desc, b_desc, out, 2, BM, BN)

    for i, from_a in enumerate((True, False, True, False)):
        _check_merge_copy(out[i], mode, a if from_a else b, from_a)
    if mode == "padding":
        ttgir = launched_kernel(kernel).asm["ttgir"]
        assert ttgir.count("tt.descriptor_load") == 2, "direct loads left the native path"


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float8_e5m2, torch.float8_e4m3fn])
@pytest.mark.parametrize("padding", ["zero", "nan"])
def test_unspecialized_host_descriptor_runtime_padding(dtype, padding, monkeypatch, device):
    """Unspecialized host descriptors (attrs={}) must honour runtime padding on GPU, including FP8 NaN."""
    # Keep launcher variant specialization off so this exercises the unspecialized kernel out of tree too.
    monkeypatch.setenv("TRITON_INTEL_HOST_DESC_VARIANTS", "0")
    BM, BN = 16, 32
    src = _oob_source(dtype, device, BN=BN)
    out = torch.empty((BM, BN), device=device, dtype=dtype)
    desc = TensorDescriptor.from_tensor(src, [BM, BN], padding=padding)
    _compile_unspecialized_copy(dtype, BM, BN)[(1, 1, 1)](desc, out)
    _check_padded_copy(out, src, padding)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("round_f32_to_tf32", [False, True])
def test_unspecialized_host_descriptor_runtime_tf32(round_f32_to_tf32, monkeypatch, device):
    """Unspecialized host descriptors (attrs={}) must honour runtime round_f32_to_tf32 on GPU."""
    monkeypatch.setenv("TRITON_INTEL_HOST_DESC_VARIANTS", "0")
    BM, BN = 16, 32
    # 1.0 + 2^-20 differs from its TF32 rounding (1.0).
    src = torch.full((BM, BN), 1.0 + 2.0**-20, device=device, dtype=torch.float32)
    out = torch.empty((BM, BN), device=device, dtype=torch.float32)
    desc = TensorDescriptor.from_tensor(src, [BM, BN], round_f32_to_tf32=round_f32_to_tf32)
    _compile_unspecialized_copy(torch.float32, BM, BN)[(1, 1, 1)](desc, out)
    expected = torch.ones_like(src) if round_f32_to_tf32 else src
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_host_descriptor_launcher_variants(monkeypatch, device):
    """Exercise launcher-side host descriptor specialization, launch hooks, env opt-out and fallback."""
    native = importlib.import_module(f"{_backend_pkg()}.native")
    # Cache the in-tree compile-cache key before faking an out-of-tree backend.
    native.code_key()
    monkeypatch.setattr(native, "in_libtriton", False)

    BM, BN = 16, 32
    src = torch.randn((64, 64), device=device, dtype=torch.float16)
    desc = TensorDescriptor.from_tensor(src, [BM, BN])
    out = torch.empty((BM, BN), device=device, dtype=torch.float16)

    # 1. A variant compiles, gets 2D block I/O, and the launch hooks see the variant.
    k = _compile_unspecialized_copy(torch.float16, BM, BN)
    assert k.run.host_desc_variants is not None
    captured = []

    def hook(launch_metadata):
        captured.append(launch_metadata.get())

    triton.knobs.runtime.launch_enter_hook.add(hook)
    try:
        k[(1, 1, 1)](desc, out)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(hook)
    variant = launched_kernel(k)
    assert variant is not k
    assert len(captured) == 1
    assert captured[0]["name"] == variant.name
    assert captured[0]["function"] == variant.function
    assert captured[0]["kernel_hash"] == variant.metadata.hash != k.metadata.hash
    assert captured[0]["desc"] is desc
    torch.testing.assert_close(out, src[:BM, :BN], rtol=0, atol=0)
    llir = variant.asm["llir"]
    assert llir.count("spirv_Subgroup2DBlockLoad") + llir.count("GenISA.LSC2DBlockRead") > 0

    # 2. The same shape with another padding or rounding launches another variant of the same kernel.
    src_oob = _oob_source(torch.float16, device, BN=BN)
    variants = []
    for padding in ("zero", "nan"):
        out.fill_(1)
        k[(1, 1, 1)](TensorDescriptor.from_tensor(src_oob, [BM, BN], padding=padding), out)
        variants.append(launched_kernel(k))
        _check_padded_copy(out, src_oob, padding)
    assert all(v is not k for v in variants)
    assert variants[0] is not variants[1]

    k32 = _compile_unspecialized_copy(torch.float32, BM, BN)
    src32 = torch.full((BM, BN), 1.0 + 2.0**-20, device=device, dtype=torch.float32)
    out32 = torch.empty_like(src32)
    variants = []
    for rnd in (False, True):
        k32[(1, 1, 1)](TensorDescriptor.from_tensor(src32, [BM, BN], round_f32_to_tf32=rnd), out32)
        variants.append(launched_kernel(k32))
        torch.testing.assert_close(out32, torch.ones_like(src32) if rnd else src32, rtol=0, atol=0)
    assert all(v is not k32 for v in variants)
    assert variants[0] is not variants[1]

    # 3. TRITON_INTEL_HOST_DESC_VARIANTS=0 and TRITON_KERNEL_OVERRIDE disable variant specialization cleanly.
    monkeypatch.setenv("TRITON_INTEL_HOST_DESC_VARIANTS", "0")
    k_disabled = _compile_unspecialized_copy(torch.float16, BM, BN)
    assert k_disabled.run.host_desc_variants is None
    out.zero_()
    k_disabled[(1, 1, 1)](desc, out)
    assert launched_kernel(k_disabled) is k_disabled
    torch.testing.assert_close(out, src[:BM, :BN], rtol=0, atol=0)
    monkeypatch.delenv("TRITON_INTEL_HOST_DESC_VARIANTS")

    with triton.knobs.compilation.scope():
        triton.knobs.compilation.override = True
        assert _compile_unspecialized_copy(torch.float16, BM, BN).run.host_desc_variants is None

    # 4. Compile failure warns once, caches None, and falls back to core's kernel (with runtime NaN padding).
    k_fallback = _compile_unspecialized_copy(torch.float16, BM, BN)
    attempts = []

    def boom(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError("synthetic variant failure")

    monkeypatch.setattr("triton.compiler.compile", boom)
    desc_nan = TensorDescriptor.from_tensor(src_oob, [BM, BN], padding="nan")
    out.zero_()
    with pytest.warns(UserWarning, match="no host descriptor variant"):
        k_fallback[(1, 1, 1)](desc_nan, out)
    assert launched_kernel(k_fallback) is k_fallback
    assert len(attempts) == 1
    _check_padded_copy(out, src_oob, "nan")

    # Second launch with the same key must not retry compilation.
    k_fallback[(1, 1, 1)](desc_nan, out)
    assert len(attempts) == 1


@triton.jit
def _pair_tuple_copy_kernel(desc_a, desc_pair, out_a, out_b, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    ta = desc_a.load([0, 0])
    tb = desc_pair[0].load([0, 0])
    offs_m = tl.arange(0, BLOCK_M)[:, None]
    offs_n = tl.arange(0, BLOCK_N)[None, :]
    tl.store(out_a + offs_m * BLOCK_N + offs_n, ta)
    tl.store(out_b + offs_m * BLOCK_N + offs_n, tb)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not _has_2d_block_io(), reason="2D block I/O not supported", run=False)
def test_host_descriptor_launcher_variants_tuple_and_by_key(monkeypatch, device):
    """Cover multi-descriptor pairing, tuple-nested descriptors, by_key hits, and non-shape attrs."""
    from triton.compiler import ASTSource

    native = importlib.import_module(f"{_backend_pkg()}.native")
    native.code_key()
    monkeypatch.setattr(native, "in_libtriton", False)

    BM, BN = 16, 32
    # Pointer-style tt.divisibility (without tt.shape.*), as passed by Inductor, must still trigger variants.
    ast_src = ASTSource(
        _pair_tuple_copy_kernel,
        signature={
            "desc_a": f"tensordesc<fp16[{BM},{BN}]>",
            "desc_pair": (f"tensordesc<fp16[{BM},{BN}]>", ),
            "out_a": "*fp16",
            "out_b": "*fp16",
        },
        constexprs={"BLOCK_M": BM, "BLOCK_N": BN},
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    k = triton.compile(ast_src)
    hdv = k.run.host_desc_variants
    assert hdv is not None and len(hdv.paths) == 2

    out_a = torch.empty((BM, BN), device=device, dtype=torch.float16)
    out_b = torch.empty((BM, BN), device=device, dtype=torch.float16)

    # Two distinct shapes that share the same divisibility key (64, 64) vs (128, 128) -> by_key hit (1 variant).
    a1 = torch.randn((64, 64), device=device, dtype=torch.float16)
    b1 = torch.randn((64, 64), device=device, dtype=torch.float16)
    k[(1, 1, 1)](TensorDescriptor.from_tensor(a1, [BM, BN]), (TensorDescriptor.from_tensor(b1, [BM, BN]), ), out_a,
                 out_b)
    v1 = launched_kernel(k)
    assert v1 is not k
    torch.testing.assert_close(out_a, a1[:BM, :BN], rtol=0, atol=0)
    torch.testing.assert_close(out_b, b1[:BM, :BN], rtol=0, atol=0)

    a2 = torch.randn((128, 128), device=device, dtype=torch.float16)
    b2 = torch.randn((128, 128), device=device, dtype=torch.float16)
    k[(1, 1, 1)](TensorDescriptor.from_tensor(a2, [BM, BN]), (TensorDescriptor.from_tensor(b2, [BM, BN]), ), out_a,
                 out_b)
    v2 = launched_kernel(k)
    assert v2 is v1 and len(hdv.by_key) == 1 and len(hdv.by_facts) == 2
    torch.testing.assert_close(out_a, a2[:BM, :BN], rtol=0, atol=0)
    torch.testing.assert_close(out_b, b2[:BM, :BN], rtol=0, atol=0)

    # Third shape with a non-divisible size -> distinct backend key -> second compiled variant.
    a3 = torch.randn((11, BN), device=device, dtype=torch.float16)[:, :20]
    b3 = torch.randn((11, BN), device=device, dtype=torch.float16)[:, :20]
    k[(1, 1, 1)](TensorDescriptor.from_tensor(a3, [BM, BN], padding="nan"),
                 (TensorDescriptor.from_tensor(b3, [BM, BN]), ), out_a, out_b)
    v3 = launched_kernel(k)
    assert v3 is not k and v3 is not v1 and len(hdv.by_key) == 2
    torch.testing.assert_close(out_a[:11, :20], a3, rtol=0, atol=0)
    assert torch.isnan(out_a[11:, :]).all()
    torch.testing.assert_close(out_b[:11, :20], b3, rtol=0, atol=0)
    assert (out_b[11:, :] == 0).all()
