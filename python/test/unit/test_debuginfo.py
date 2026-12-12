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
def tensor_variable_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    acc = x * 2
    acc = acc + x
    tl.store(out_ptr + offs, acc)


@pytest.mark.skipif(not is_xpu(), reason="uses XPU sub-group sizes")
@pytest.mark.parametrize("elems_per_thread", [1, 16])
def test_tensor_variable_debuginfo(elems_per_thread, device, monkeypatch):
    monkeypatch.setenv("LLVM_EXTRACT_DI_LOCAL_VARIABLES", "1")
    # GPUTarget.warp_size is a fixed 32 on XPU, so pass the sub-group size explicitly.
    num_warps, warp_size = 4, 16
    sizes = triton.runtime.driver.active.get_current_target().arch.get("sub_group_sizes", [])
    if warp_size not in sizes:
        pytest.skip("sub-group size 16 is not supported")
    block = elems_per_thread * num_warps * warp_size
    x = torch.rand(block, device=device)
    out = torch.empty_like(x)
    tensor_variable_kernel.device_caches.clear()
    h = tensor_variable_kernel[(1, )](x, out, BLOCK_SIZE=block, num_warps=num_warps, warp_size=warp_size)
    llir = h.asm['llir']
    torch.testing.assert_close(out, x * 3)
    for name in ["offs", "x", "acc"]:
        assert f'!DILocalVariable(name: "{name}"' in llir
    # A tensor is one array variable with a fragment per element; a single element stays a scalar.
    assert ("DW_TAG_array_type" in llir) == (elems_per_thread > 1)
    assert ("DW_OP_LLVM_fragment" in llir) == (elems_per_thread > 1)
    # Every named variable must be bound to a live value; LLVM degrades the values it cannot track to `poison`.
    names = dict(re.findall(r'^(!\d+) = !DILocalVariable\(name: "(\w+)"', llir, re.M))
    values = {}
    for value, var in re.findall(r'#dbg_value\((.*?), (!\d+), !DIExpression', llir):
        values.setdefault(names[var], []).append(value)
    for name in ["offs", "x", "acc"]:
        assert not all("poison" in value for value in values[name]), f"{name} lost all its values"
    # The reassigned `acc` keeps a value for each definition: one per element, per definition.
    assert len(values["acc"]) >= 2 * elems_per_thread
