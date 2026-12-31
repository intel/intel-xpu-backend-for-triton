"""A dot operand load with a runtime row stride gets 2D block reads only when its pitch is valid.

MaterializeBlockPointer versions the loop nest on a pitch check made once, before the nest, when the
kernel runs; a stride that is not a valid 2D block pitch (0 from `expand`, negative, past 24 bits, under
64 bytes, narrower than the tile row) takes the copy of the nest without block IO. Both paths must give
the right result.
"""

import importlib
import threading
import warnings

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu, xpu_properties


def launched_kernel(kernel):
    """The kernel the last launch ran: the valid pitch variant of `kernel` if the launcher took it."""
    driver = importlib.import_module(type(triton.runtime.driver.active).__module__)
    return driver.launched_kernel(kernel)


@triton.jit
def _gemm(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, BM: tl.constexpr, BN: tl.constexpr,
          BK: tl.constexpr, MASK: tl.constexpr):
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    a_ptrs = a_ptr + om[:, None] * sam + ok[None, :] * sak
    b_ptrs = b_ptr + ok[:, None] * sbk + on[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        if MASK:
            a = tl.load(a_ptrs, mask=(om[:, None] < M) & (ok[None, :] < K - k * BK), other=0.0)
            b = tl.load(b_ptrs, mask=(ok[:, None] < K - k * BK) & (on[None, :] < N), other=0.0)
        else:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    tl.store(c_ptr + om[:, None] * scm + on[None, :] * scn, acc.to(tl.float16),
             mask=(om[:, None] < M) & (on[None, :] < N))


def _make_a(kind, M, K, device):
    """Return (a passed to the kernel, its row stride, the dense matrix it reads)."""
    if kind == "valid":
        a = torch.randn(M, K, device=device, dtype=torch.float16)
        return a, a.stride(0), a
    if kind == "padded":
        # Rows padded to K + 64 elements: a valid pitch wider than the row.
        a = torch.randn(M, K + 64, device=device, dtype=torch.float16)[:, :K]
        return a, a.stride(0), a
    if kind == "zero":
        # 0 is divisible by 16, so a divisibility hint cannot rule it out.
        a = torch.randn(1, K, device=device, dtype=torch.float16).expand(M, K)
        return a, 0, a
    if kind == "negative":
        base = torch.randn(M, K, device=device, dtype=torch.float16)
        return base[M - 1:], -K, base.flip(0).contiguous()
    if kind == "past_24_bits":
        lda = (1 << 23) + 16  # lda * 2 bytes > 2^24
        storage = torch.empty((M - 1) * lda + K, device=device, dtype=torch.float16)
        a = torch.as_strided(storage, (M, K), (lda, 1))
        a.copy_(torch.randn(M, K, device=device, dtype=torch.float16))
        return a, lda, a
    if kind == "under_64_bytes":
        # Overlapping rows 32 bytes apart.
        storage = torch.randn(M * 16 + K, device=device, dtype=torch.float16)
        a = torch.as_strided(storage, (M, K), (16, 1))
        return a, 16, a.clone()
    if kind == "under_row_width":
        # Overlapping rows 64 bytes apart: a valid pitch by itself, but narrower than the 128-byte row of a
        # 64-column tile, so the rightmost message's `base_width` would exceed it.
        storage = torch.randn(M * 32 + K, device=device, dtype=torch.float16)
        a = torch.as_strided(storage, (M, K), (32, 1))
        return a, 32, a.clone()
    raise ValueError(kind)


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("kind", ["valid", "zero", "negative", "past_24_bits", "under_64_bytes", "under_row_width"])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch(kind, mask, device):
    torch.manual_seed(0)
    M, N, K = 16, 64, 256
    BM, BN, BK = 16, 64, 64 if kind == "under_row_width" else 32
    a, sam, a_ref = _make_a(kind, M, K, device)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    gemm = triton.jit(_gemm.fn)
    kernel = gemm[grid](a, b, c, M, N, K, sam, 1, *b.stride(), *c.stride(), BM=BM, BN=BN, BK=BK, MASK=mask, num_warps=4,
                        pitch_variant=False)
    assert kernel.run.pitch_variant is None
    ref = (a_ref.float() @ b.float()).half()
    torch.testing.assert_close(c, ref, atol=1e-1, rtol=1e-2)
    # The row stride of A is a runtime value: its load is versioned on the pitch check, made once before
    # the loop, so the only `scf.if` is the one around the two copies of the loop.
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    assert ttgir.count("scf.if") == 1
    assert ttgir.count("scf.for") == 2


@triton.jit
def _dot(a_ptr, b_ptr, c_ptr, sam, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    a = tl.load(a_ptr + om[:, None] * sam + ok[None, :])
    b = tl.load(b_ptr + ok[:, None] * BN + on[None, :])
    tl.store(c_ptr + om[:, None] * BN + on[None, :], tl.dot(a, b).to(tl.float16))


@pytest.mark.parametrize("kind", ["padded", "zero", "negative", "past_24_bits", "under_64_bytes"])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_no_loop(kind, device):
    """A load outside any loop is guarded by LowerTo2DBlockLoad: no loop to version."""
    torch.manual_seed(0)
    M, N, K = 16, 64, 32
    a, sam, a_ref = _make_a(kind, M, K, device)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = triton.jit(_dot.fn)[(1, )](a, b, c, sam, BM=M, BN=N, BK=K, num_warps=4, pitch_variant=False)
    torch.testing.assert_close(c, (a_ref.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    # A's load is stamped too (B's, with a constant pitch, always is): the pitch check guards it.
    ttgir = kernel.asm["ttgir"]
    stamped_loads = [line for line in ttgir.splitlines() if "tt.load" in line and 'ttig.block_io = "row_major"' in line]
    assert len(stamped_loads) == 2
    assert "ttig.block_io_checked_pitch_dim" not in ttgir


@triton.jit
def _grouped_gemm(a_ptr, b_ptr, c_ptr, lda_ptr, G, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, G):
        # The row stride of A changes in the outer loop.
        sam = tl.load(lda_ptr + g) * 16
        a_ptrs = a_ptr + g * 4096 + om[:, None] * sam + ok[None, :]
        b_ptrs = b_ptr + ok[:, None] * BN + on[None, :]
        for k in range(0, tl.cdiv(K, BK)):
            acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
            a_ptrs += BK
            b_ptrs += BK * BN
    tl.store(c_ptr + om[:, None] * BN + on[None, :], acc.to(tl.float16))


@pytest.mark.parametrize("ldas", [(16, 8), (16, 0), (1, 8)])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_changes_in_outer_loop(ldas, device):
    """A stride loaded in the outer loop is checked for every outer iteration before the nest: one invalid
    value (0, or 16 elements = 32 bytes) sends the whole nest to the copy without block IO."""
    torch.manual_seed(0)
    M, N, K, G = 16, 64, 64, len(ldas)
    storage = torch.randn(G * 4096, device=device, dtype=torch.float16)
    lda = torch.tensor(ldas, device=device, dtype=torch.int32)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = _grouped_gemm[(1, )](storage, b, c, lda, G, K, BM=M, BN=N, BK=32, num_warps=4)
    ref = torch.zeros(M, N, device=device, dtype=torch.float32)
    for g, s in enumerate(ldas):
        a = torch.as_strided(storage, (M, K), (s * 16, 1), g * 4096)
        ref += a.float() @ b.float()
    torch.testing.assert_close(c, ref.half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    # The inspector loop, and the two copies of the two-loop nest. No `scf.if` but the one around them.
    assert ttgir.count("scf.if") == 1


@triton.jit
def _grouped_gemm_while(a_ptr, b_ptr, c_ptr, lda_ptr, G, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    g = 0
    while g < G:
        # As tutorial 08 reads each problem's strides: in a `while`, around the K loop.
        sam = tl.load(lda_ptr + g) * 16
        a_ptrs = a_ptr + g * 4096 + om[:, None] * sam + ok[None, :]
        b_ptrs = b_ptr + ok[:, None] * BN + on[None, :]
        for k in range(0, tl.cdiv(K, BK)):
            acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
            a_ptrs += BK
            b_ptrs += BK * BN
        g += 1
    tl.store(c_ptr + om[:, None] * BN + on[None, :], acc.to(tl.float16))


@pytest.mark.parametrize("ldas", [(16, 8), (16, 0), (1, 8)])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_loaded_in_while(ldas, device):
    """A stride loaded in a `while` body can't be checked before the `while`: the K loop inside is versioned
    on a check in the body, so each problem takes the block loads or the fallback by its own stride."""
    torch.manual_seed(0)
    M, N, K, G = 16, 64, 64, len(ldas)
    storage = torch.randn(G * 4096, device=device, dtype=torch.float16)
    lda = torch.tensor(ldas, device=device, dtype=torch.int32)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = _grouped_gemm_while[(1, )](storage, b, c, lda, G, K, BM=M, BN=N, BK=32, num_warps=4)
    ref = torch.zeros(M, N, device=device, dtype=torch.float32)
    for g, s in enumerate(ldas):
        a = torch.as_strided(storage, (M, K), (s * 16, 1), g * 4096)
        ref += a.float() @ b.float()
    torch.testing.assert_close(c, ref.half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    assert ttgir.count("scf.if") == 1


@triton.jit
def _grouped_gemm_store(a_ptr, b_ptr, c_ptr, lda_ptr, G, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    for g in range(0, G):
        # Each problem's stride is loaded in the outer loop, and its result stored in it: the strides can't be
        # read ahead of the nest, as the nest may overwrite them.
        sam = tl.load(lda_ptr + g) * 16
        a_ptrs = a_ptr + g * 4096 + om[:, None] * sam + ok[None, :]
        b_ptrs = b_ptr + ok[:, None] * BN + on[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
            a_ptrs += BK
            b_ptrs += BK * BN
        tl.store(c_ptr + g * BM * BN + om[:, None] * BN + on[None, :], acc.to(tl.float16))


@pytest.mark.parametrize("ldas", [(16, 8), (16, 0), (1, 8)])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_loaded_in_storing_nest(ldas, device):
    """A stride loaded in the outer loop of a nest that stores can't be checked before the nest: as in a `while`,
    the K loop is versioned on a check in the outer loop's body, so each problem takes the block loads or the
    fallback by its own stride."""
    torch.manual_seed(0)
    M, N, K, G = 16, 64, 64, len(ldas)
    storage = torch.randn(G * 4096, device=device, dtype=torch.float16)
    lda = torch.tensor(ldas, device=device, dtype=torch.int32)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(G, M, N, device=device, dtype=torch.float16)
    kernel = _grouped_gemm_store[(1, )](storage, b, c, lda, G, K, BM=M, BN=N, BK=32, num_warps=4)
    for g, s in enumerate(ldas):
        a = torch.as_strided(storage, (M, K), (s * 16, 1), g * 4096)
        torch.testing.assert_close(c[g], (a.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    assert ttgir.count("scf.if") == 1


@triton.jit
def _grouped_gemm_store_assumed(a_ptr, b_ptr, c_ptr, lda_ptr, G, K, BM: tl.constexpr, BN: tl.constexpr,
                                BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    for g in range(0, G):
        sam = tl.load(lda_ptr + g) * 16
        # Bounds that prove each problem's pitch valid, with the divisibility of the offsets: at least the tile row,
        # within the 24-bit field.
        tl.assume(sam >= BK)
        tl.assume(sam <= 1 << 20)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            offa = tl.multiple_of(om[:, None] * sam + (k + ok)[None, :], [16, 16])
            acc += tl.dot(tl.load(a_ptr + g * 4096 + offa), tl.load(b_ptr + (k + ok)[:, None] * BN + on[None, :]))
        tl.store(c_ptr + g * BM * BN + om[:, None] * BN + on[None, :], acc.to(tl.float16))


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_loaded_in_storing_nest_assumed(device):
    """`tl.assume` bounds on a stride loaded in the outer loop of a nest that stores, with `tl.multiple_of` on the
    offsets, prove its pitch valid: block IO with no check and no copy of the nest."""
    torch.manual_seed(0)
    ldas = (16, 8)
    M, N, K, G = 16, 64, 64, len(ldas)
    storage = torch.randn(G * 4096, device=device, dtype=torch.float16)
    lda = torch.tensor(ldas, device=device, dtype=torch.int32)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(G, M, N, device=device, dtype=torch.float16)
    kernel = _grouped_gemm_store_assumed[(1, )](storage, b, c, lda, G, K, BM=M, BN=N, BK=32, num_warps=4)
    for g, s in enumerate(ldas):
        a = torch.as_strided(storage, (M, K), (s * 16, 1), g * 4096)
        torch.testing.assert_close(c[g], (a.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    # The outer loop and the K loop, with no versioned copy.
    assert ttgir.count("scf.for") == 2
    assert "scf.if" not in ttgir


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_versioning_disabled(device, monkeypatch):
    """TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING=1 keeps a single copy of the loop, without block IO for
    the runtime-stride loads."""
    monkeypatch.setenv("TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING", "1")
    torch.manual_seed(0)
    M, N, K = 16, 64, 256
    a, sam, a_ref = _make_a("valid", M, K, device)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    # A new JITFunction: the in-process kernel cache is not keyed on the environment, so `_gemm` would return
    # the kernel an earlier test compiled with versioning on.
    gemm = triton.jit(_gemm.fn)
    kernel = gemm[(1, 1)](a, b, c, M, N, K, sam, 1, *b.stride(), *c.stride(), BM=16, BN=64, BK=32, MASK=False,
                          num_warps=4)
    torch.testing.assert_close(c, (a_ref.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" not in ttgir
    assert ttgir.count("scf.for") == 1


@triton.jit(do_not_specialize=["sam"])
def _gemm_assumed(a_ptr, b_ptr, c_ptr, K, sam, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Bounds that prove the pitch valid: at least the 64-byte row, within the 24-bit field.
    tl.assume(sam >= 64)
    tl.assume(sam <= 1 << 20)
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offa = tl.multiple_of(om[:, None] * sam + (k + ok)[None, :], [16, 16])
        acc += tl.dot(tl.load(a_ptr + offa), tl.load(b_ptr + (k + ok)[:, None] * N + on[None, :]))
    tl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(tl.float16))


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_proven_by_assume(device):
    """`tl.multiple_of` and `tl.assume` bounds prove the pitch valid: block IO with no check and no copy."""
    torch.manual_seed(0)
    M, N, K = 32, 64, 256
    a = torch.randn(M, K, device=device, dtype=torch.float16)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = _gemm_assumed[(M // 16, 1)](a, b, c, K, a.stride(0), N=N, BM=16, BN=N, BK=32, num_warps=4)
    torch.testing.assert_close(c, (a.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    # No versioned copy of the loop.
    assert ttgir.count("scf.for") == 1


@triton.jit
def _gemm_wrapped_rows(a_ptr, b_ptr, c_ptr, M, K, sam, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    # The triton_kernels idiom: rows wrap in the last block, under a contiguity hint.
    omw = tl.max_contiguous(tl.multiple_of(om % M, BM), BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + omw[:, None] * sam + (k + ok)[None, :])
        acc += tl.dot(a, tl.load(b_ptr + (k + ok)[:, None] * N + on[None, :]))
    tl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(tl.float16), mask=om[:, None] < M)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_runtime_stride_pitch_wrapped_rows(device):
    """A 2D block tile reads its rows from the first one, so wrapped rows would read past the tensor: no block IO."""
    torch.manual_seed(0)
    M, N, K, BM = 40, 64, 256, 32
    a = torch.randn(M, K, device=device, dtype=torch.float16)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = _gemm_wrapped_rows[(triton.cdiv(M, BM), )](a, b, c, M, K, a.stride(0), N=N, BM=BM, BN=N, BK=32,
                                                        num_warps=4)
    torch.testing.assert_close(c, (a.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" not in ttgir
    assert ttgir.count("scf.for") == 1


def _run_gemm(gemm, kind, device, BK=32, **options):
    """Run `gemm` with the valid pitch variant asked for (`pitch_variant=True`) unless `options` say otherwise."""
    options = {"pitch_variant": True, **options}
    torch.manual_seed(0)
    M, N, K = 16, 64, 256
    a, sam, a_ref = _make_a(kind, M, K, device)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = gemm[(1, 1)](a, b, c, M, N, K, sam, 1, *b.stride(), *c.stride(), BM=16, BN=64, BK=BK, MASK=False,
                          num_warps=4, **options)
    torch.testing.assert_close(c, (a_ref.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    return kernel


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant(device):
    """A launch whose stride argument gives a valid pitch runs a variant compiled with that fact: block loads with
    no check and no copy of the loop. A launch of the same kernel with an invalid stride runs the checked kernel."""
    gemm = triton.jit(_gemm.fn)
    kernel = _run_gemm(gemm, "valid", device)
    # What the compiler recorded, in f16 elements, for `sam` (IR argument 6) and `sbk` (IR argument 7, as `sak`
    # is specialized to the constant 1): the row of the A tile (32 columns) or the B tile (64), the 24-bit pitch
    # field and the target's pitch alignment.
    multiple = xpu_properties().get("block_io_pitch_alignment", 16) // 2
    assert [list(e) for e in kernel.metadata.runtime_pitch_args] == [[6, 32, 1 << 23, multiple],
                                                                     [7, 64, 1 << 23, multiple]]
    ttgir = kernel.asm["ttgir"]
    assert ttgir.count("scf.if") == 1 and ttgir.count("scf.for") == 2

    variant = launched_kernel(kernel)
    assert variant is not kernel
    ttgir = variant.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" in ttgir
    assert "scf.if" not in ttgir
    assert ttgir.count("scf.for") == 1
    assert not variant.metadata.runtime_pitch_args
    # The launch facts have done their work by then: they are not passed on to LLVM.
    assert "ttig.launch_" not in variant.asm["llir"]

    # 0, a negative stride and one past the 24-bit field are multiples of 16 as the valid stride is, so core
    # launches the same kernel for them: the launcher must send them to the checked kernel.
    for kind in ("zero", "negative", "past_24_bits", "under_64_bytes"):
        assert _run_gemm(gemm, kind, device) is kernel
        assert launched_kernel(kernel) is kernel
    # A valid stride again, a different one: the same variant.
    assert _run_gemm(gemm, "padded", device) is kernel
    assert launched_kernel(kernel) is variant


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_under_row_width(device):
    """The record carries the tile row: a 64-byte pitch is valid for a 32-column f16 tile and not for a 64-column
    one, whose kernel must take the copy without block IO."""
    gemm = triton.jit(_gemm.fn)
    kernel = _run_gemm(gemm, "under_row_width", device, BK=32)
    assert launched_kernel(kernel) is not kernel
    kernel = _run_gemm(gemm, "under_row_width", device, BK=64)
    assert launched_kernel(kernel) is kernel


@triton.jit
def _dot_after_unit(a_ptr, b_ptr, c_ptr, unit, sam, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    ok = tl.arange(0, BK)
    a = tl.load(a_ptr + om[:, None] * sam + ok[None, :] * unit)
    b = tl.load(b_ptr + ok[:, None] * BN + on[None, :])
    tl.store(c_ptr + om[:, None] * BN + on[None, :], tl.dot(a, b).to(tl.float16))


@pytest.mark.parametrize("kind", ["padded", "zero", "under_64_bytes"])
@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_no_loop(kind, device):
    """A load outside any loop: the variant has no `scf.if` guard around it. `unit` is 1, which core specializes
    into a constant, so `sam` is IR argument 3 and launch argument 4."""
    torch.manual_seed(0)
    M, N, K = 16, 64, 32
    a, sam, a_ref = _make_a(kind, M, K, device)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = triton.jit(_dot_after_unit.fn)[(1, )](a, b, c, 1, sam, BM=M, BN=N, BK=K, num_warps=4, pitch_variant=True)
    torch.testing.assert_close(c, (a_ref.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    assert [e[0] for e in kernel.metadata.runtime_pitch_args] == [3]
    variant = launched_kernel(kernel)
    if kind != "padded":
        assert variant is kernel
        return
    assert variant is not kernel
    # Proven in the variant, guarded by LowerTo2DBlockLoad in the checked kernel.
    assert "ttig.block_io_checked_pitch_dim" in variant.asm["ttgir"]
    assert "ttig.block_io_checked_pitch_dim" not in kernel.asm["ttgir"]


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_opt_in(device, monkeypatch):
    """The variant is opt-in: the `pitch_variant` option, whose default is TRITON_INTEL_PITCH_VARIANT (off).
    TRITON_KERNEL_OVERRIDE keeps the checked kernel in any case."""
    monkeypatch.delenv("TRITON_INTEL_PITCH_VARIANT", raising=False)
    kernel = _run_gemm(triton.jit(_gemm.fn), "valid", device, pitch_variant=False)
    assert kernel.metadata.runtime_pitch_args
    assert kernel.run.pitch_variant is None
    assert launched_kernel(kernel) is kernel
    # Unset: off, or what the environment says.
    gemm = triton.jit(_gemm.fn)
    a, sam, _ = _make_a("valid", 16, 256, device)
    b = torch.randn(256, 64, device=device, dtype=torch.float16)
    c = torch.empty(16, 64, device=device, dtype=torch.float16)
    launch = lambda fn: fn[
        (1, 1)](a, b, c, 16, 64, 256, sam, 1, *b.stride(), *c.stride(), BM=16, BN=64, BK=32, MASK=False, num_warps=4)
    assert launch(gemm).run.pitch_variant is None
    monkeypatch.setenv("TRITON_INTEL_PITCH_VARIANT", "1")
    kernel = launch(triton.jit(_gemm.fn))
    assert launched_kernel(kernel) is not kernel
    # The option wins over the environment.
    assert _run_gemm(triton.jit(_gemm.fn), "valid", device, pitch_variant=False).run.pitch_variant is None
    monkeypatch.setattr(triton.knobs.compilation, "override", True)
    kernel = _run_gemm(triton.jit(_gemm.fn), "valid", device, BK=16)
    assert kernel.run.pitch_variant is None


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_compile_failure(device, monkeypatch):
    """A variant that fails to compile warns once and is not compiled again: the checked kernel runs."""
    gemm = triton.jit(_gemm.fn)
    # An invalid stride first: the checked kernel is compiled and no variant is.
    kernel = _run_gemm(gemm, "zero", device)
    compiles = []

    def boom(*args, **kwargs):
        compiles.append(args)
        raise RuntimeError("synthetic variant failure")

    monkeypatch.setattr("triton.compiler.compile", boom)
    with pytest.warns(UserWarning, match="no valid pitch variant"):
        assert _run_gemm(gemm, "valid", device) is kernel
    assert launched_kernel(kernel) is kernel
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _run_gemm(gemm, "padded", device) is kernel
    assert launched_kernel(kernel) is kernel
    assert len(compiles) == 1


@triton.jit
def _gemm_mixed(a_ptr, b_ptr, c_ptr, K, sam, sbk, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr):
    """A's row stride is a kernel argument, B's is computed from one."""
    a_ptrs = a_ptr + tl.arange(0, BM)[:, None] * sam + tl.arange(0, BK)[None, :]
    b_ptrs = b_ptr + tl.arange(0, BK)[:, None] * (sbk * 2) + tl.arange(0, BN)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BK
        b_ptrs += BK * sbk * 2
    tl.store(c_ptr + tl.arange(0, BM)[:, None] * N + tl.arange(0, BN)[None, :], acc.to(tl.float16))


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_mixed_nest(device):
    """A nest that also checks a pitch that is no kernel argument records nothing: a variant would keep the copy
    of the nest, so none is compiled."""
    torch.manual_seed(0)
    M, N, K = 16, 64, 256
    a, sam, a_ref = _make_a("valid", M, K, device)
    b = torch.randn(K, 2 * N, device=device, dtype=torch.float16)[:, :N]
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = triton.jit(_gemm_mixed.fn)[(1, )](a, b, c, K, sam, N, N=N, BM=M, BN=N, BK=32, num_warps=4,
                                               pitch_variant=True)
    torch.testing.assert_close(c, (a_ref.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
    ttgir = kernel.asm["ttgir"]
    assert ttgir.count("ttig.block_io_checked_pitch_dim") >= 2 and "scf.if" in ttgir
    assert not kernel.metadata.runtime_pitch_args
    assert kernel.run.pitch_variant is None
    assert launched_kernel(kernel) is kernel


@triton.jit
def _gemm_after_descriptor(b_desc, a_ptr, c_ptr, K, sam, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                           BK: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    a_ptrs = a_ptr + om[:, None] * sam + tl.arange(0, BK)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        acc += tl.dot(tl.load(a_ptrs), b_desc.load([k, 0]))
        a_ptrs += BK
    tl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(tl.float16))


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_after_host_descriptor(device):
    """A host tensor descriptor takes several kernel arguments: the stride argument after it is still the one the
    launcher checks, so a valid stride runs a kernel with no check and an invalid one the checked kernel."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    torch.manual_seed(0)
    M, N, K = 16, 64, 256
    gemm = triton.jit(_gemm_after_descriptor.fn)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    b_desc = TensorDescriptor(b, shape=[K, N], strides=[N, 1], block_shape=[32, N])
    for kind, checked in (("valid", False), ("zero", True), ("under_64_bytes", True), ("padded", False)):
        a, sam, a_ref = _make_a(kind, M, K, device)
        c = torch.empty(M, N, device=device, dtype=torch.float16)
        kernel = gemm[(1, )](b_desc, a, c, K, sam, N=N, BM=M, BN=N, BK=32, num_warps=4, pitch_variant=True)
        torch.testing.assert_close(c, (a_ref.float() @ b.float()).half(), atol=1e-1, rtol=1e-2)
        assert ("scf.if" in launched_kernel(kernel).asm["ttgir"]) == checked, kind


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("signature, recorded, expected, arg_names", [
    # A rank-2 descriptor is 11 kernel arguments: the stride after it is argument 11, at signature path (1, ).
    ({"d": "tensordesc<fp16[32,64]>", "s": "i32"}, [(11, 32, 1 << 23, 8)], [((1, ), (1, ), 32, 1 << 23, 8)], ()),
    # A constexpr is no kernel argument.
    ({"p": "*fp16", "c": "constexpr", "s": "i64"}, [(1, 32, 1 << 23, 8)], [((2, ), (2, ), 32, 1 << 23, 8)], ()),
    # A signature that leaves out a constexpr: the launch path indexes the signature, the attribute path the
    # function's arguments.
    ({"p": "*fp16", "n": "i32", "s": "i32"}, [(2, 32, 1 << 23, 8)], [((2, ), (3, ), 32, 1 << 23, 8)],
     ("p", "BLOCK", "n", "s")),
    # A stride in a tuple argument: its path goes into the tuple.
    ({"p": "*fp16", "s": ("i32", "i32")}, [(2, 32, 1 << 23, 8)], [((1, 1), (1, 1), 32, 1 << 23, 8)], ()),
    # A field of a descriptor (its row stride), a narrow integer and an argument past the signature: no variant.
    ({"d": "tensordesc<fp16[32,64]>", "s": "i32"}, [(3, 32, 1 << 23, 8)], [], ()),
    ({"p": "*fp16", "s": "i16"}, [(1, 32, 1 << 23, 8)], [], ()),
    ({"p": "*fp16", "s": "i32"}, [(2, 32, 1 << 23, 8)], [], ()),
    # A kernel compiled from a `.ttir` file: its source has no `fn` (and no `attrs`), no variant.
    ({"p": "*fp16", "s": "i32"}, [(1, 32, 1 << 23, 8)], [], None),
])
def test_valid_pitch_variant_argument_layout(signature, recorded, expected, arg_names):
    """The launcher maps a recorded kernel argument number to the launch argument it checks."""
    from types import SimpleNamespace

    driver = importlib.import_module(type(triton.runtime.driver.active).__module__)
    fn = None if arg_names is None else SimpleNamespace(arg_names=arg_names)
    src = SimpleNamespace(fn=fn, ext="ttir", signature=signature, constants={}, attrs={})
    assert driver._PitchVariant.find(src, SimpleNamespace(runtime_pitch_args=recorded, pitch_variant=True)) == expected


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
@pytest.mark.parametrize("same_thread", [True, False])
def test_valid_pitch_variant_reentrant_launch(device, fresh_knobs, same_thread):
    """A compile hook that launches the same kernel with a valid stride while the variant compiles, itself or from a
    thread it waits for, runs the checked kernel, instead of deadlocking or compiling the variant again; the outer
    launch runs the variant."""
    gemm = triton.jit(_gemm.fn)
    inner = []

    def launch():
        inner.append(launched_kernel(_run_gemm(gemm, "padded", device)))

    def listener(src, **kwargs):
        # Launches on every variant compile: compiling the variant again for the nested launch would recurse.
        if getattr(src, "_intel_pitch_variant", False):
            if same_thread:
                launch()
            else:
                waited = threading.Thread(target=launch, daemon=True)
                waited.start()
                waited.join()

    fresh_knobs.compilation.listener = listener
    outer = []
    # In a thread, so that a deadlock fails the test instead of hanging it.
    thread = threading.Thread(target=lambda: outer.append(launched_kernel(_run_gemm(gemm, "valid", device))),
                              daemon=True)
    thread.start()
    thread.join(timeout=600)
    assert not thread.is_alive(), "the launch from the compile hook deadlocked"
    assert len(inner) == 1 and "scf.if" in inner[0].asm["ttgir"]
    assert outer and "scf.if" not in outer[0].asm["ttgir"]


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
def test_valid_pitch_variant_marked_as_descriptor_variant(monkeypatch):
    """The pitch variant runs only when no host descriptor variant does, so its source is marked as one: on a core
    that does not key host descriptors, its launcher does not compile a descriptor variant again (one that failed)."""
    from types import SimpleNamespace

    driver = importlib.import_module(type(triton.runtime.driver.active).__module__)

    class Src(SimpleNamespace):

        def __init__(self, fn, signature, constants, attrs):
            super().__init__(fn=fn, signature=signature, constants=constants, attrs=attrs, ext="ttir")

    compiled = []
    monkeypatch.setattr(triton.compiler, "compile",
                        lambda src, **kwargs: compiled.append(src) or SimpleNamespace(run=None))
    monkeypatch.setattr(driver.native, "in_libtriton", False)  # a core that does not key host descriptors
    src = Src(SimpleNamespace(arg_names=("d", "s")), {"d": "tensordesc<fp16[32,64]>", "s": "i32"}, {}, {})
    metadata = SimpleNamespace(_asdict=dict, target=None, name="k")
    assert driver._HostDescriptorVariants.find(src)  # the kernel itself would get descriptor variants
    driver._PitchVariant(src, metadata, [((1, ), (1, ), 32, 1 << 23, 8)])._compile()
    assert len(compiled) == 1 and compiled[0]._intel_pitch_variant
    assert driver._HostDescriptorVariants.find(compiled[0]) == []


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
def test_valid_pitch_variant_compiled_after_interrupted_compile(monkeypatch):
    """A compile of the variant that is interrupted (`KeyboardInterrupt` is not an `Exception`, so it is not a failed
    variant) leaves the variant uncompiled: the next valid launch compiles it, rather than run the checked kernel
    for good."""
    from types import SimpleNamespace

    driver = importlib.import_module(type(triton.runtime.driver.active).__module__)

    class Src(SimpleNamespace):

        def __init__(self, fn, signature, constants, attrs):
            super().__init__(fn=fn, signature=signature, constants=constants, attrs=attrs, ext="ttir")

    calls = []

    def compile_(src, **kwargs):
        calls.append(src)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return SimpleNamespace(run=None)

    monkeypatch.setattr(triton.compiler, "compile", compile_)
    src = Src(SimpleNamespace(arg_names=("p", "s")), {"p": "*fp16", "s": "i32"}, {}, {})
    variant = driver._PitchVariant(src, SimpleNamespace(_asdict=dict, target=None, name="k"),
                                   [((1, ), (1, ), 32, 1 << 23, 8)])
    args = (None, 264)
    with pytest.raises(KeyboardInterrupt):
        variant.select(args)
    assert variant.select(args) is not None and len(calls) == 2
    assert variant.select(args) is not None and len(calls) == 2  # Compiled once.


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("stride, takes_variant", [
    (264, True),  # In range and a multiple of 8.
    (260, False),  # In range, not a multiple of 8.
    (24, False),  # Under the minimum.
    ((1 << 23) + 8, False),  # Over the maximum.
    (32, True),  # The minimum.
    (1 << 23, True),  # The maximum.
    (264.0, False),  # A float passed for the integer argument: the variant's facts are about an integer.
])
@pytest.mark.parametrize("nested", [False, True])
def test_valid_pitch_variant_select(stride, takes_variant, nested):
    """A launch takes the variant only when its stride meets the recorded minimum, maximum and multiple, also for
    a stride inside a tuple argument."""
    driver = importlib.import_module(type(triton.runtime.driver.active).__module__)
    path, args = ((1, 1), ("ptr", (0, stride))) if nested else ((1, ), ("ptr", stride))
    pitch_variant = driver._PitchVariant(src=None, metadata=None, checks=[(path, path, 32, 1 << 23, 8)])
    pitch_variant.variant = variant = object()  # Stands for the compiled variant: select does not compile it again.
    assert (pitch_variant.select(args) is variant) == takes_variant


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_not_needed(device):
    """A pitch proven by `tl.assume` records no argument: no variant."""
    torch.manual_seed(0)
    M, N, K = 16, 64, 256
    a, sam, _ = _make_a("valid", M, K, device)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    kernel = triton.jit(_gemm_assumed.fn, do_not_specialize=["sam"])[(1, )](a, b, c, K, sam, N=N, BM=M, BN=N, BK=32,
                                                                            num_warps=4, pitch_variant=True)
    assert not kernel.metadata.runtime_pitch_args
    assert kernel.run.pitch_variant is None


def _compile_events(fresh_knobs):
    """Record `(is the valid pitch variant, cache hit)` for every compile from now on."""
    events = []
    fresh_knobs.compilation.listener = lambda src, cache_hit, **_: events.append(
        (bool(getattr(src, "_intel_pitch_variant", False)), cache_hit))
    return events


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
@pytest.mark.parametrize("sam, options, compiles_variant", [
    (256, {"pitch_variant": True}, True),
    (0, {"pitch_variant": True}, False),
    (256, {"pitch_variant": False}, False),
])
def test_valid_pitch_variant_warmup(device, fresh_knobs, tmp_path, sam, options, compiles_variant):
    """`warmup()` with a valid stride also compiles the variant, so that the launch compiles nothing (issue #9367).
    With a stride of 0, or without the option, it compiles the checked kernel only."""
    fresh_knobs.cache.dir = str(tmp_path)
    events = _compile_events(fresh_knobs)
    gemm = triton.jit(_gemm.fn)
    f16 = torch.float16
    gemm.warmup(f16, f16, f16, 16, 64, 256, sam, 1, 64, 1, 64, 1, BM=16, BN=64, BK=32, MASK=False, num_warps=4,
                grid=(1, 1), **options)
    assert events == [(False, False)] + ([(True, False)] if compiles_variant else [])
    if not sam:
        return
    del events[:]
    kernel = launched_kernel(_run_gemm(gemm, "valid", device, **options))
    # The checked kernel comes from the function's own cache, the variant from the cache `warmup()` filled.
    assert events == ([(True, True)] if compiles_variant else [])
    assert ("scf.if" not in kernel.asm["ttgir"]) == compiles_variant


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture",
                   run=False)
def test_valid_pitch_variant_compile_warmup_pool(device, fresh_knobs, tmp_path):
    """CI's compile warmup captures a launch's integer arguments for a kernel with the option on, and its worker
    compiles the variant such a launch runs: the launch then compiles nothing (issue #9367). The same kernel is
    captured again for other integer arguments, and only once without the option."""
    import cloudpickle
    from triton._compile_warmup_pool import (ProcessPoolWarmupDispatcher, _cache_invalidating_env_vars,
                                             _plain_launch_values, _preload_with_compile_context)

    fresh_knobs.cache.dir = str(tmp_path)
    gemm = triton.jit(_gemm.fn)
    M, N, K = 16, 64, 256
    a = torch.randn(M, K, device=device, dtype=torch.float16)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    c = torch.empty(M, N, device=device, dtype=torch.float16)
    constexprs = dict(BM=16, BN=64, BK=32, MASK=False)
    launch = lambda sam: (a, b, c, M, N, K, sam, 1, *b.stride(), *c.stride())

    # The values come from the JIT launch's bound arguments: a tuple (a tuple or variadic parameter) stays a tuple, a
    # bool or a tensor is no integer argument, and outside a launch there are none.
    assert _plain_launch_values(None) is None
    assert _plain_launch_values(dict(ptr=a, shape=(M, K), strides=[256, 1], masked=True,
                                     n=3)) == dict(shape=(M, K), strides=(256, 1), n=3)

    dispatcher = ProcessPoolWarmupDispatcher(max_workers=1, trace_directory=None, phase="warmup")
    try:
        capture = lambda sam, **options: dispatcher._capture_preloads(
            triton.knobs.compilation.instrumentation_mode, _cache_invalidating_env_vars(), gemm, launch(sam),
            (1, 1), dict(constexprs, num_warps=4, **options), "test")
        captures = capture(256, pitch_variant=True)
        assert len(captures) == 1
        assert len(capture(256, pitch_variant=True)) == 0  # the same launch again
        assert len(capture(0, pitch_variant=True)) == 1  # other integer arguments: the worker decides again
        assert len(capture(256, pitch_variant=False)) == 1
        assert len(capture(0, pitch_variant=False)) == 0  # no variant asked for: one capture per kernel
        # A value that a heuristic (or an autotune config) supplies is the one captured.
        names = ("a_ptr", "b_ptr", "c_ptr", "M", "N", "K", "sam", "sak", "sbk", "sbn", "scm", "scn")
        with_sam = triton.heuristics(values={"sam": lambda args: 320})(gemm)
        launch_kwargs = {**dict(zip(names, launch(0))), **constexprs, "num_warps": 4, "pitch_variant": True}
        del launch_kwargs["sam"]
        heuristic_captures = dispatcher._capture_preloads(triton.knobs.compilation.instrumentation_mode,
                                                          _cache_invalidating_env_vars(), with_sam, (), (1, 1),
                                                          launch_kwargs, "test")
        assert len(heuristic_captures) == 1
        assert cloudpickle.loads(heuristic_captures[0].compile_context_bytes)[-1]["sam"] == 320
    finally:
        dispatcher.finish()

    # What the worker does with the capture.
    events = _compile_events(fresh_knobs)
    _preload_with_compile_context(gemm, *cloudpickle.loads(captures[0].compile_context_bytes))
    assert events == [(False, False), (True, False)]
    del events[:]
    kernel = launched_kernel(_run_gemm(gemm, "valid", device))
    assert events and all(hit for _, hit in events)
    assert "scf.if" not in kernel.asm["ttgir"]
