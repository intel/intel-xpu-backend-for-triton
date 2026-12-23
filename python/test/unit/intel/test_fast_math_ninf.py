"""TRITON_INTEL_FAST_MATH without `ninf`.

Kernels use -inf on purpose: an online softmax starts its running max at -inf
and masks scores with -inf. Under `ninf` an instruction with an infinite operand
is poison, so LLVM deletes what depends on it: the first update of the online
softmax and, with `nsz`, the masking selects. Fast math therefore gives every
floating-point instruction the fast-math flags except `ninf`.
"""

import re

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu

pytestmark = pytest.mark.skipif(not is_xpu(), reason="Intel fast-math flags")

N = 1000  # not a power of two: the masked softmax block is partly masked
SPLIT = 64


@triton.jit
def merge_splits_kernel(logit_ptr, v_ptr, len_ptr, out_ptr, NUM_SPLITS: tl.constexpr, SPLIT: tl.constexpr,
                        D: tl.constexpr):
    # The second stage of a split-KV decode attention: merges the per-split
    # results with an online softmax whose running max starts at -inf.
    row = tl.program_id(0)
    offs = tl.arange(0, D)
    seq_len = tl.load(len_ptr + row)
    e_sum = 0.0
    e_max = -float("inf")
    acc = tl.zeros([D], dtype=tl.float32)
    for s in tl.range(0, NUM_SPLITS, num_stages=2):
        split_start = s * SPLIT
        split_end = tl.minimum(split_start + SPLIT, seq_len)
        if split_end > split_start:
            tv = tl.load(v_ptr + (row * NUM_SPLITS + s) * D + offs)
            tlogic = tl.load(logit_ptr + row * NUM_SPLITS + s)
            n_e_max = tl.maximum(tlogic, e_max)
            old_scale = tl.exp(e_max - n_e_max)
            acc *= old_scale
            exp_logic = tl.exp(tlogic - n_e_max)
            acc += exp_logic * tv
            e_sum = e_sum * old_scale + exp_logic
            e_max = n_e_max
    tl.store(out_ptr + row * D + offs, acc / e_sum)


@triton.jit
def masked_softmax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.where(mask, x, float("-inf"))
    p = tl.exp(x - tl.max(x, 0))
    tl.store(out_ptr + row * N + offs, p / tl.sum(p, 0), mask=mask)


def _set_fast_math(monkeypatch, fast_math):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "1" if fast_math else "0")


def _run_merge_splits(monkeypatch, fast_math, device):
    _set_fast_math(monkeypatch, fast_math)
    # A new JITFunction: the in-memory kernel cache does not see the knobs.
    kernel = triton.jit(merge_splits_kernel.fn)
    torch.manual_seed(0)
    rows, num_splits, d = 32, 8, 128
    logits = torch.randn(rows, num_splits, dtype=torch.float32, device=device)
    v = torch.randn(rows, num_splits, d, dtype=torch.float32, device=device)
    # Rows of different lengths, so later splits are empty for some of them.
    seq_len = torch.randint(1, num_splits * SPLIT + 1, (rows, ), dtype=torch.int32, device=device)
    out = torch.empty(rows, d, dtype=torch.float32, device=device)
    compiled = kernel[(rows, )](logits, v, seq_len, out, NUM_SPLITS=num_splits, SPLIT=SPLIT, D=d)
    valid = torch.arange(num_splits, device=device)[None, :] * SPLIT < seq_len[:, None]
    weights = torch.softmax(logits.masked_fill(~valid, float("-inf")), dim=1)
    ref = (weights[:, :, None] * v).sum(dim=1)
    return compiled, out, ref


@pytest.mark.parametrize("fast_math", [False, True])
def test_merge_splits(monkeypatch, fast_math, device):
    _, out, ref = _run_merge_splits(monkeypatch, fast_math, device)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("fast_math", [False, True])
def test_masked_softmax(monkeypatch, fast_math, device):
    _set_fast_math(monkeypatch, fast_math)
    kernel = triton.jit(masked_softmax_kernel.fn)
    torch.manual_seed(0)
    rows = 16
    x = torch.randn(rows, N, dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    kernel[(rows, )](x, out, N, BLOCK=triton.next_power_of_2(N))
    torch.testing.assert_close(out, torch.softmax(x, dim=1), rtol=1e-4, atol=1e-6)


def _fp_flags(llir):
    flags = re.findall(r"= f(?:add|sub|mul) ((?:(?:reassoc|nnan|ninf|nsz|arcp|contract|afn|fast) )*)", llir)
    assert flags, "no floating-point add, sub or mul in the LLVM IR"
    return set(flags)


def test_fast_math_flags(monkeypatch, device):
    compiled, _, _ = _run_merge_splits(monkeypatch, True, device)
    flags = _fp_flags(compiled.asm["llir"])
    assert flags == {"reassoc nnan nsz arcp contract afn "}, flags


@triton.jit
def sin_cos_to_fp8_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, (tl.sin(x) + tl.cos(x)).to(tl.float8e4nv))


def test_fast_math_flags_of_lowered_instructions(monkeypatch, device):
    # Some lowerings emit instructions with `fast` already (the fast sin/cos
    # intrinsics under fast math); fast math must clear their `ninf` as well.
    _set_fast_math(monkeypatch, True)
    kernel = triton.jit(sin_cos_to_fp8_kernel.fn)
    x = torch.randn(256, dtype=torch.float32, device=device)
    out = torch.empty(256, dtype=torch.float8_e4m3fn, device=device)
    llir = kernel[(1, )](x, out, BLOCK=256).asm["llir"]
    # LLVM merges the sin and cos of the same value into one llvm.sincos call.
    assert re.search(r"@llvm\.(sin|cos|sincos)\.f32", llir), "no sin/cos intrinsic in the LLVM IR"
    flagged = re.findall(r"= (?:tail )?[a-z]+ ((?:(?:reassoc|nnan|ninf|nsz|arcp|contract|afn|fast) )+)", llir)
    assert flagged, "no instruction with fast-math flags in the LLVM IR"
    assert not [f for f in flagged if "ninf" in f or "fast" in f], set(flagged)
