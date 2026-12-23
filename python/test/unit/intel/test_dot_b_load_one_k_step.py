"""Tests for the opt-in `dot_b_load_one_k_step` XPUOptions field
(TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP when unset, #8803).

The option loads a DPAS B operand one DPAS K step of rows per 2D block load. The
lit test pins the tile sizes; these tests check the dot result on hardware for
descriptor and pointer loads of 16-bit and tf32 operands, and that the option,
not the env var alone, decides whether the module carries the attribute and
whether the B loads are split, also for a `.ttgir` input.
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
                                reason="The option only changes DPAS B operand loads")

_ATTR = "ttig.dot_b_load_one_k_step"
# A 2D block read in the LLVM IR, through either the SPIR-V builtins or GenISA.
_BLOCK_READ_CALL = re.compile(r"call .*(?:Subgroup2DBlockLoad|LSC2DBlockRead)")


@triton.jit
def _dot_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(A, shape=[M, K], strides=[K, 1], block_shape=[M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(B, shape=[K, N], strides=[N, 1], block_shape=[BLOCK_K, N])
    c_desc = tl.make_tensor_descriptor(C, shape=[M, N], strides=[N, 1], block_shape=[M, N])
    acc = tl.zeros((M, N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        acc = tl.dot(a_desc.load([0, k]), b_desc.load([k, 0]), acc, input_precision="tf32")
    c_desc.store([0, 0], acc)


@triton.jit
def _dot_ptr_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((M, N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc, input_precision="tf32")
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    tl.store(C + rm[:, None] * N + rn[None, :], acc)


_SIGNATURE = {
    "A": "*fp16", "B": "*fp16", "C": "*fp32", "M": "constexpr", "N": "constexpr", "K": "constexpr", "BLOCK_K":
    "constexpr"
}
_CONSTEXPRS = {"M": 64, "N": 64, "K": 128, "BLOCK_K": 32}


def _block_reads(kernel):
    return len(_BLOCK_READ_CALL.findall(kernel.asm["llir"]))


def _randn(shape, dtype, device):
    x = torch.randn(shape, dtype=dtype, device=device)
    if dtype == torch.float32:
        # Keep only the bits tf32 keeps, so the fp32 reference sees the same inputs as the DPAS.
        x = (x.view(torch.int32) & -8192).view(torch.float32)
    return x


@pytest.mark.parametrize("kernel_fn", [_dot_kernel, _dot_ptr_kernel], ids=["descriptor", "pointer"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("M, N, K, BLOCK_K, num_warps", [(64, 64, 128, 32, 4), (128, 128, 256, 64, 8)])
def test_dot_b_load_one_k_step(M, N, K, BLOCK_K, num_warps, dtype, kernel_fn, device):
    torch.manual_seed(0)
    a = _randn((M, K), dtype, device)
    b = _randn((K, N), dtype, device)
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device=device))
    reads = {}
    for option in (False, True):
        out = torch.empty((M, N), dtype=torch.float32, device=device)
        kernel = kernel_fn[(1, )](a, b, out, M, N, K, BLOCK_K, num_warps=num_warps, dot_b_load_one_k_step=option)
        assert (_ATTR in kernel.asm["ttgir"]) is option
        torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-3, atol=1e-3)
        reads[option] = _block_reads(kernel)
    # The B loads are split into one-K-step loads, so there are more of them.
    assert reads[True] > reads[False]


@pytest.mark.parametrize("env, option, expected", [
    (None, None, False),
    ("1", None, True),
    ("0", None, False),
    ("1", False, False),
    ("0", True, True),
])
def test_dot_b_load_one_k_step_precedence(env, option, expected, monkeypatch, fresh_triton_cache_scope):
    # The option wins over TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP, which defaults to off.
    if env is None:
        monkeypatch.delenv("TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP", raising=False)
    else:
        monkeypatch.setenv("TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP", env)
    target = triton.runtime.driver.active.get_current_target()
    backend = make_backend(target)
    assert isinstance(backend, XPUBackend)
    opts = {} if option is None else {"dot_b_load_one_k_step": option}
    assert backend.parse_options(opts).dot_b_load_one_k_step is expected

    def compile_kernel(options):
        src = ASTSource(fn=_dot_kernel, signature=_SIGNATURE, constexprs=_CONSTEXPRS)
        # Compile fresh, so the IR checked below comes from this compile and not from the cache.
        with fresh_triton_cache_scope():
            return triton.compile(src, target=target, options={"num_warps": 4, **options})

    kernel = compile_kernel(opts)
    assert (_ATTR in kernel.asm["ttgir"]) is expected
    # The attribute reaches the lowering: with it, the 32-row B loads become two 16-row loads each.
    baseline = compile_kernel({"dot_b_load_one_k_step": False})
    assert (_block_reads(kernel) > _block_reads(baseline)) is expected


def test_dot_b_load_one_k_step_ttgir_input(tmp_path, monkeypatch, fresh_triton_cache_scope):
    # A `.ttgir` input skips `make_ttgir`, so only `make_llir` sets the attribute from the option, and it also
    # drops an attribute the file carries when the option is off.
    monkeypatch.delenv("TRITON_INTEL_DOT_B_LOAD_ONE_K_STEP", raising=False)
    target = triton.runtime.driver.active.get_current_target()

    def compile_kernel(src, option):
        with fresh_triton_cache_scope():
            return triton.compile(src, target=target, options={"num_warps": 4, "dot_b_load_one_k_step": option})

    def compile_ttgir(kernel, option):
        path = tmp_path / f"dot_b_load_one_k_step_{len(list(tmp_path.iterdir()))}.ttgir"
        path.write_text(kernel.asm["ttgir"])
        return compile_kernel(str(path), option)

    src = ASTSource(fn=_dot_kernel, signature=_SIGNATURE, constexprs=_CONSTEXPRS)
    off = compile_kernel(src, False)
    on = compile_kernel(src, True)
    assert _ATTR not in off.asm["ttgir"] and _ATTR in on.asm["ttgir"]
    assert _block_reads(on) > _block_reads(off)
    assert _block_reads(compile_ttgir(off, True)) == _block_reads(on)
    assert _block_reads(compile_ttgir(on, False)) == _block_reads(off)
