"""Tests for the opt-in `optimize_reduction_locality` XPUOptions field
(TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY when unset, #9305).

The pass splits a row reduction of a DPAS tensor into an in-register step, a
sub-group transpose and a cross-warp step, through reshapes of the tensor. The
lit test pins the IR; these tests check the reduced values on hardware and
that the option, not the env var alone, decides whether the pass runs.
"""
import re

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import xpu_properties
from triton.backends.intel.compiler import XPUBackend
from triton.compiler.compiler import ASTSource, make_backend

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


# The pass's first reshape splits the dot result into seven dimensions.
_SPLIT_RESHAPE = re.compile(r"tt\.reshape %\S+ efficient_layout : tensor<\d+x\d+xf32, #\w+> -> tensor<(?:\d+x){7}f32")


@pytest.mark.parametrize("M, N, num_warps", [(16, 16, 1), (32, 64, 2), (64, 64, 4), (128, 64, 8), (128, 128, 8),
                                             (256, 64, 16)])
@pytest.mark.parametrize("use_max", [False, True], ids=["sum", "max"])
def test_dot_row_reduce(M, N, num_warps, use_max, device):
    K = 32
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch.float16, device=device)
    b = torch.randn((K, N), dtype=torch.float16, device=device)
    out = torch.empty(M, dtype=torch.float32, device=device)
    kernel = _dot_row_reduce[(1, )](a, b, out, M, N, K, use_max, num_warps=num_warps, optimize_reduction_locality=True)

    assert _SPLIT_RESHAPE.search(kernel.asm["ttgir"])
    ref = a.float() @ b.float()
    ref = ref.max(1).values if use_max else ref.sum(1)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("env, option, expected", [
    (None, None, False),
    ("1", None, True),
    ("0", None, False),
    ("1", False, False),
    ("0", True, True),
])
def test_optimize_reduction_locality_precedence(env, option, expected, monkeypatch, fresh_triton_cache_scope):
    # The option wins over TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY, which defaults to off.
    if env is None:
        monkeypatch.delenv("TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY", raising=False)
    else:
        monkeypatch.setenv("TRITON_INTEL_OPTIMIZE_REDUCTION_LOCALITY", env)
    target = triton.runtime.driver.active.get_current_target()
    backend = make_backend(target)
    assert isinstance(backend, XPUBackend)
    opts = {} if option is None else {"optimize_reduction_locality": option}
    assert backend.parse_options(opts).optimize_reduction_locality is expected

    # Compile fresh: the env var is not in the cache key, so a cached kernel would hide a gate that read it
    # instead of the option.
    src = ASTSource(
        fn=_dot_row_reduce, signature={
            "A": "*fp16", "B": "*fp16", "Out": "*fp32", "M": "constexpr", "N": "constexpr", "K": "constexpr", "USE_MAX":
            "constexpr"
        }, constexprs={"M": 64, "N": 64, "K": 32, "USE_MAX": False})
    with fresh_triton_cache_scope():
        kernel = triton.compile(src, target=target, options={"num_warps": 4, **opts})
    assert bool(_SPLIT_RESHAPE.search(kernel.asm["ttgir"])) is expected
