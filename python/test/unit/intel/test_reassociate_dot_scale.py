"""ReassociateDotScale under TRITON_INTEL_FAST_MATH.

Under fast math the pass rewrites `tl.dot(q, k) * scale`, with `q` and `scale`
loop-invariant, into `tl.dot(q * scale, k)` so the scaled operand can be hoisted
out of the loop. It widens the operand with arith.extf and narrows the product
back with arith.truncf, which do not lower for fp8 operands: the kernel failed
to compile with "'llvm.fpext' op operand #0 must be floating point". fp8
operands are now left alone.
"""

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu

pytestmark = pytest.mark.skipif(not is_xpu(), reason="Intel fast-math pass")

M, N, K, NUM_ITERS = 64, 64, 64, 4


@triton.jit
def scaled_dot_loop_kernel(q_ptr, k_ptr, out_ptr, scale, NUM_ITERS: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                           K: tl.constexpr):
    offs_m = tl.arange(0, M)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, K)
    q = tl.load(q_ptr + offs_m[:, None] * K + offs_k[None, :])
    acc = tl.zeros((M, N), dtype=tl.float32)
    for i in range(NUM_ITERS):
        k = tl.load(k_ptr + i * K * N + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(q, k) * scale
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("fast_math", [False, True])
def test_scaled_dot_in_loop(monkeypatch, dtype, fast_math, device):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")
    # A new JITFunction: the in-memory kernel cache does not see the knobs.
    kernel = triton.jit(scaled_dot_loop_kernel.fn)
    torch.manual_seed(0)
    q = torch.randn(M, K, device=device).to(dtype)
    k = torch.randn(NUM_ITERS, K, N, device=device).to(dtype)
    scale = 0.125
    out = torch.empty(M, N, dtype=torch.float32, device=device)
    kernel[(1, )](q, k, out, scale, NUM_ITERS=NUM_ITERS, M=M, N=N, K=K)
    ref = sum(q.float() @ k[i].float() for i in range(NUM_ITERS)) * scale
    # Under fast math the bf16 operand is scaled before the dot and rounded to bf16.
    tol = 2e-2 if fast_math and dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
