import os
import re

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def checkDbgInfo(llir, hasDbgInfo):
    assert hasDbgInfo == ('dbg_value' in llir)
    for name in ["offsets", "pid", "block_start", "mask", "x", "y", "output"]:
        assert hasDbgInfo == ('!DILocalVariable(name: \"' + name + '\"' in llir)


@pytest.mark.parametrize("lineInfoKey, diLocalVarKey, hasDbgInfo", [
    (None, None, False),
    # expect dbginfo based on parent proccess' TRITON_DISABLE_LINE_INFO
    (None, "1", "infer"),
    ("0", "1", True),
    ("1", "1", False),
    ("0", "0", False),
    ("1", "0", False),
])
def test_triton_debuginfo_on(lineInfoKey, diLocalVarKey, hasDbgInfo, device, monkeypatch):
    lineInfoKeyName = "TRITON_DISABLE_LINE_INFO"
    diLocalVarKeyName = "LLVM_EXTRACT_DI_LOCAL_VARIABLES"
    if lineInfoKey is not None:
        monkeypatch.setenv(lineInfoKeyName, lineInfoKey)
    if diLocalVarKey is not None:
        monkeypatch.setenv(diLocalVarKeyName, diLocalVarKey)

    isEnvSet = lambda env, str: env.get(str, None) is not None
    if hasDbgInfo == "infer":
        hasDbgInfo = (not isEnvSet(os.environ, lineInfoKeyName)
                      or os.environ[lineInfoKeyName].lower() not in ["on", "true", "1"])

    size = 98432
    torch.manual_seed(0)
    x = torch.rand(size, device=device)
    y = torch.rand(size, device=device)
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel.device_caches.clear()
    h = add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    checkDbgInfo(h.asm['llir'], hasDbgInfo)


@triton.jit
def tensor_variable_kernel(x_ptr, out_ptr, sum_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs,  # The mask's own line must not make it a second `x`.
                mask=offs < n_elements)
    acc = x * 2
    acc = acc + x
    tl.store(out_ptr + offs, acc, mask=offs < n_elements)
    # `tl.sum` is inlined from the standard library, and its lowering leaves unused values named `total`.
    total = tl.sum(acc, axis=0)
    tl.store(sum_ptr, total)


def has_sub_group_size(size):
    return is_xpu() and size in triton.runtime.driver.active.get_current_target().arch.get("sub_group_sizes", [])


# A marker, not `pytest.skip()`: under TEST_UNSKIP, `pytest.skip()` does nothing (python/test/conftest.py).
@pytest.mark.skipif(not has_sub_group_size(16), reason="needs an XPU with sub-group size 16")
@pytest.mark.parametrize("elems_per_thread", [1, 16])
def test_tensor_variable_debuginfo(elems_per_thread, device, monkeypatch):
    monkeypatch.setenv("LLVM_EXTRACT_DI_LOCAL_VARIABLES", "1")
    # CI may export TRITON_DISABLE_LINE_INFO=1, which disables all debug info.
    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "0")
    # GPUTarget.warp_size is a fixed 32 on XPU, so pass the sub-group size explicitly.
    num_warps, warp_size = 4, 16
    block = elems_per_thread * num_warps * warp_size
    x = torch.rand(block, device=device)
    out = torch.empty_like(x)
    total = torch.empty(1, device=device)
    tensor_variable_kernel.device_caches.clear()
    h = tensor_variable_kernel[(1, )](x, out, total, block, BLOCK_SIZE=block, num_warps=num_warps, warp_size=warp_size)
    llir = h.asm['llir']
    torch.testing.assert_close(out, x * 3)
    torch.testing.assert_close(total, (x * 3).sum()[None])
    # Each source variable is described once: no duplicates from sub-expressions or per-element scalars.
    names = dict(re.findall(r'^(!\d+) = !DILocalVariable\(name: "(\w+)"', llir, re.M))
    assert sorted(names.values()) == sorted(set(names.values())), f"duplicate variables: {sorted(names.values())}"
    for name in ["offs", "x", "acc", "total"]:
        assert name in names.values(), f"no variable {name}"
    # A tensor is one array variable with a fragment per element; a single element stays a scalar.
    assert ("DW_TAG_array_type" in llir) == (elems_per_thread > 1)
    assert ("DW_OP_LLVM_fragment" in llir) == (elems_per_thread > 1)
    # Every element must keep a live value; LLVM degrades the values it cannot track to `poison`. Collect, per
    # name, the fragment offset (None for a scalar) of each live value.
    live = {}
    for value, var, expr in re.findall(r'#dbg_value\((.*?), (!\d+), (!DIExpression\([^)]*\))', llir):
        if "poison" not in value:
            fragment = re.search(r'DW_OP_LLVM_fragment, (\d+)', expr)
            live.setdefault(names[var], []).append(fragment and int(fragment.group(1)))
    for name in ["offs", "x", "acc"]:
        kept = len(set(live.get(name, [])))
        assert kept == elems_per_thread, f"{name}: {kept} of {elems_per_thread} elements keep a value"
    # The reassigned `acc` keeps a value for each definition: one per element, per definition.
    assert len(live["acc"]) >= 2 * elems_per_thread
    # `total` is not checked for a live value: the optimizer rewrites the shared memory load it is bound to into
    # a load of another type, which leaves it `poison`.
