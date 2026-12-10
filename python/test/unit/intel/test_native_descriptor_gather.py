"""Native descriptor gathers (#8666) on XPU: a gather with a 16-byte-aligned row
access and a measured tile class (here 16-bit tt.dot A operands and an fp8 reduction) stays a ttig.descriptor_gather
and reads zero out of bounds. For aligned offsets its fallback matches pointer-expanded load widths; the fast path
redistributes loads and uses a subgroup bitcast shuffle. Other gathers, including the 16-bit stores and reductions
here, are expanded as with TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_GATHER=1.
"""

import os
import re
from collections import Counter

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu, xpu_properties

ENV = "TRITON_INTEL_DISABLE_NATIVE_DESCRIPTOR_GATHER"
pytestmark = [
    pytest.mark.skipif(not is_xpu(), reason="XPU-specific lowering"),
    pytest.mark.skipif(
        os.environ.get(ENV, "").lower() in ("1", "true", "on"), reason="native descriptor gathers disabled"),
]


@pytest.fixture(autouse=True)
def _allocator(device):
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device=device))


@triton.jit
def _gather_store(out_ptr, in_ptr, idx_ptr, y, X, Y, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
                  Y0: tl.constexpr = False):
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_X))
    desc = tl.make_tensor_descriptor(in_ptr, [X, Y], [Y, 1], [1, BLOCK_Y])
    out = desc.gather(idx, 0 if Y0 else y)
    tl.store(out_ptr + tl.arange(0, BLOCK_X)[:, None] * BLOCK_Y + tl.arange(0, BLOCK_Y)[None, :], out)


@triton.jit
def _gather_reduce(out_ptr, in_ptr, idx_ptr, w_ptr, y, X, Y, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
                   Y0: tl.constexpr = False):
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_X))
    w = tl.load(w_ptr + tl.arange(0, BLOCK_Y))
    desc = tl.make_tensor_descriptor(in_ptr, [X, Y], [Y, 1], [1, BLOCK_Y])
    g = desc.gather(idx, 0 if Y0 else y)
    tl.store(out_ptr + tl.arange(0, BLOCK_X), tl.sum(g.to(tl.float32) * w[None, :], 1))


@triton.jit
def _gather_dot(out_ptr, a_ptr, b_ptr, idx_ptr, y, X, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                BLOCK_K: tl.constexpr, Y0: tl.constexpr = False):
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_M))
    a_desc = tl.make_tensor_descriptor(a_ptr, [X, K], [K, 1], [1, BLOCK_K])
    a = a_desc.gather(idx, 0 if Y0 else y)
    b = tl.load(b_ptr + tl.arange(0, BLOCK_K)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :])
    tl.store(out_ptr + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :], tl.dot(a, b))


@triton.jit
def _gather_dot_loop(out_ptr, a_ptr, b_ptr, idx_ptr, X, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_M))
    desc = tl.make_tensor_descriptor(a_ptr, [X, K], [K, 1], [1, BLOCK_K])
    n = tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK_K)):
        cols = tile * BLOCK_K + k
        a = desc.gather(idx, tile * BLOCK_K)
        b = tl.load(b_ptr + cols[:, None] * BLOCK_N + n[None, :], cols[:, None] < K, 0)
        acc = tl.dot(a, b, acc)
    tl.store(out_ptr + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + n[None, :], acc)


@triton.jit
def _gather_dot_loop_descriptor_b(out_ptr, a_ptr, b_ptr, idx_ptr, X, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                  BLOCK_K: tl.constexpr):
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_M))
    a_desc = tl.make_tensor_descriptor(a_ptr, [X, K], [K, 1], [1, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(b_ptr, [BLOCK_N, K], [K, 1], [BLOCK_N, BLOCK_K])
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK_K)):
        a = a_desc.gather(idx, tile * BLOCK_K)
        b = b_desc.load([0, tile * BLOCK_K]).T
        acc = tl.dot(a, b, acc)
    tl.store(out_ptr + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :], acc)


@triton.jit
def _gather_hint(out_ptr, in_ptr, idx_ptr, b_ptr, X, w_ptr, P, HINT: tl.constexpr, BLOCK_X: tl.constexpr,
                 BLOCK_Y: tl.constexpr):
    # multiple_of drops a hint on a kernel argument, so the hinted extent is a loaded scalar. The gather feeds a
    # tt.dot so that it stays native.
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_X))
    desc = tl.make_tensor_descriptor(in_ptr, [X, tl.multiple_of(tl.load(w_ptr), HINT)], [P, 1], [1, BLOCK_Y])
    b = tl.load(b_ptr + tl.arange(0, BLOCK_Y)[:, None] * 16 + tl.arange(0, 16)[None, :])
    out = tl.dot(desc.gather(idx, 0), b)
    tl.store(out_ptr + tl.arange(0, BLOCK_X)[:, None] * 16 + tl.arange(0, 16)[None, :], out)


def _gather_ref(src, idx, y, block_y):
    rows = idx.long()
    cols = torch.arange(block_y, device=src.device) + y
    valid = ((rows >= 0) & (rows < src.shape[0]))[:, None] & ((cols >= 0) & (cols < src.shape[1]))[None, :]
    out = src[rows.clamp(0, src.shape[0] - 1)][:, cols.clamp(0, src.shape[1] - 1)]
    return torch.where(valid, out, torch.zeros_like(out))


def _make_case(case, n_rows, block_y, dtype, device):
    """Source rows, gather indices and y offset for one out-of-bounds rule."""
    torch.manual_seed(0)
    x, idx_dtype, y, cols = 128, torch.int32, 0, block_y
    if case == "i16_negative":
        x, idx_dtype = 33000, torch.int16  # zero-extending -32768.. would land inside the 33000 rows
    elif case == "cols_partial":
        cols = block_y * 5 // 8  # e.g. 80 columns in a 128-wide block: whole chunks fall past the row
    src = torch.randn(x, cols, device=device).to(dtype)
    idx = torch.randperm(x, device=device)[:n_rows]
    if case == "rows":  # valid, above and negative rows interleaved within one load
        idx[1::4] = x + torch.arange(len(idx[1::4]), device=device)
        idx[3::4] = -1 - torch.arange(len(idx[3::4]), device=device)
    elif case == "i16_negative":
        idx[1::2] = -32768 + torch.arange(len(idx[1::2]), device=device)
    elif case == "cols_straddle":
        y = 6  # unaligned window [6, 6 + BLOCK_Y) runs past the last column
    elif case == "cols_negative":
        y = -3
    elif case == "cols_negative_aligned":
        y = -16  # aligned, so whole chunks fall before the row
    return src, idx.to(idx_dtype), y


_BITS = {"half": 16, "bfloat": 16, "float": 32, "double": 64}


def _load_widths(llir, masked_only=False):
    """Byte width of every global load and predicated-load call. masked_only keeps the masked ones in either form: the
    calls, or, without predicated IO, the plain loads that a phi merges with a constant fill value."""
    loads = re.findall(r"(%[\w.]+) = load (<\d+ x \w+>|\w+), ptr addrspace\(1\)", llir)
    if masked_only:
        fills = re.findall(r"= phi .*\[ [^%\s][^,]*, %.*", llir)
        filled = {v for phi in fills for v in re.findall(r"\[ (%[\w.]+), ", phi)}
        loads = [load for load in loads if load[0] in filled]
    tys = [ty for _, ty in loads]
    tys += re.findall(r"= (?:tail )?call spir_func (<\d+ x \w+>|\w+) @_Z\d+__spirv_PredicatedLoadINTEL", llir)
    widths = Counter()
    for t in tys:
        n, e = re.fullmatch(r"<(\d+) x (\w+)>", t).groups() if t.startswith("<") else (1, t)
        if e in _BITS or re.fullmatch(r"i\d+", e):
            widths[int(n) * (_BITS.get(e) or int(e[1:])) // 8] += 1
    return widths


def _launch_arms(kernel, monkeypatch, admitted, *args, check_widths=True, **kwargs):
    """Launch `kernel` natively and compare it with a separate JITFunction compiled, not launched, with the pointer
    expansion: an admitted gather stays native; a rejected one compiles to the pointer arm's TTGIR."""
    monkeypatch.setenv(ENV, "1")
    pointer = triton.jit(kernel.fn).warmup(*args, grid=(1, ), **kwargs)
    monkeypatch.delenv(ENV)
    native = kernel[(1, )](*args, **kwargs)
    assert "ttig.descriptor_gather" not in pointer.asm["ttgir"]
    if admitted:
        _check_native(native)
        if "SubgroupBitcastShuffle" in native.asm["llir"]:
            assert {4, 8} & _load_widths(native.asm["llir"], masked_only=True).keys()
        elif check_widths:
            assert _load_widths(native.asm["llir"]) == _load_widths(pointer.asm["llir"])
    else:
        assert native.asm["ttgir"] == pointer.asm["ttgir"]
    return native


def _aligned(y, src):
    """Launch specialization proves alignment only for a y and a row pitch that are multiples of 16."""
    return y % 16 == 0 and src.shape[1] % 16 == 0


def _admitted(src):
    """The admission rule for these 16-bit tt.dot operands at 4 warps (their tile classes are native): a constexpr
    pitch and shape (both src.shape[1]) that launch specialization proves are multiples of 16 elements."""
    return src.shape[1] % 16 == 0


def _check_native(kernel):
    ttgir = kernel.asm["ttgir"]
    assert "tt.descriptor_gather" not in ttgir
    gathers = re.findall(
        r"ttig\.descriptor_gather .*?, tensor<\d+xi(?:16|32), (.+?)>, i32\) "
        r"-> tensor<\d+x\d+x\w+, (.+?)>(?= loc\(|\s*$)", ttgir, re.M)
    assert len(gathers) == 1
    offsets_enc, result_enc = gathers[0]
    assert offsets_enc == f"#ttg.slice<{{dim = 1, parent = {result_enc}}}>"


CASES = ["in_bounds", "rows", "i16_negative", "cols_straddle", "cols_negative", "cols_negative_aligned", "cols_partial"]
# Every case with a runtime y, and the y = 0 cases again with a constexpr y.
ARMS = [(c, False) for c in CASES] + [(c, True) for c in ["in_bounds", "rows", "i16_negative", "cols_partial"]]


@pytest.mark.parametrize("case, y0", ARMS)
def test_gather_store(case, y0, device, monkeypatch):
    src, idx, y = _make_case(case, 32, 128, torch.float16, device)
    out = torch.full((32, 128), 7.0, device=device, dtype=src.dtype)
    k = _launch_arms(_gather_store, monkeypatch, False, out, src, idx, y, src.shape[0], src.shape[1], 32, 128, Y0=y0,
                     num_warps=4)
    assert (16 in _load_widths(k.asm["llir"])) == _aligned(y, src)
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, y, 128).view(torch.int16))


@pytest.mark.parametrize("case, y0", ARMS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gather_reduce_vllm_layout(case, y0, dtype, device, monkeypatch):
    src, idx, y = _make_case(case, 64, 128, dtype, device)
    w = torch.randn(128, device=device)
    out = torch.empty(64, device=device)
    _launch_arms(_gather_reduce, monkeypatch, False, out, src, idx, w, y, src.shape[0], src.shape[1], 64, 128, Y0=y0,
                 num_warps=4)
    ref = (_gather_ref(src, idx, y, 128).float() * w[None, :]).sum(1)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("case, y0", ARMS)
def test_gather_dot(case, y0, device, monkeypatch):
    a, idx, y = _make_case(case, 64, 32, torch.float16, device)
    b = torch.randn(32, 64, device=device, dtype=torch.float16)
    out = torch.empty(64, 64, device=device)
    k = _launch_arms(_gather_dot, monkeypatch, _admitted(a), out, a, b, idx, y, a.shape[0], a.shape[1], 64, 64, 32,
                     check_widths=y0 or _aligned(y, a), Y0=y0, num_warps=4)
    # The gather's packed blocked layout uses per-lane loads before conversion to DotA.
    assert "SubgroupBitcastShuffle" not in k.asm["llir"]
    ref = _gather_ref(a, idx, y, 32).float() @ b.float()
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("y", [16, 50, -3, -16])
def test_gather_dot_nonzero_offset(y, device):
    torch.manual_seed(0)
    a = torch.randn(128, 64, device=device, dtype=torch.float16)
    idx = torch.randperm(128, device=device)[:64].to(torch.int32)
    idx[0] = -1
    b = torch.randn(32, 64, device=device, dtype=a.dtype)
    out = torch.empty(64, 64, device=device)
    kernel = _gather_dot[(1, )](out, a, b, idx, y, 128, 64, 64, 64, 32, num_warps=4)
    _check_native(kernel)
    torch.testing.assert_close(out, _gather_ref(a, idx, y, 32).float() @ b.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("y", [0, 48, -16, -3])
def test_gather_dot_chunk_boundaries(y, device):
    torch.manual_seed(0)
    a = torch.randn(128, 80, device=device, dtype=torch.bfloat16)
    idx = torch.randperm(128, device=device)[:32].to(torch.int32)
    idx[0] = -1
    b = torch.randn(64, 128, device=device, dtype=a.dtype)
    out = torch.empty(32, 128, device=device)
    kernel = _gather_dot[(1, )](out, a, b, idx, y, 128, 80, 32, 128, 64, num_warps=4)
    _check_native(kernel)
    torch.testing.assert_close(out, _gather_ref(a, idx, y, 64).float() @ b.float(), atol=1e-2, rtol=1e-2)


def test_gather_dot_loop_offsets(device):
    torch.manual_seed(0)
    a = torch.randn(128, 144, device=device, dtype=torch.bfloat16)
    idx = torch.randperm(128, device=device)[:64].to(torch.int32)
    idx[0] = -1
    b = torch.randn(144, 64, device=device, dtype=a.dtype)
    out = torch.empty(64, 64, device=device)
    kernel = _gather_dot_loop[(1, )](out, a, b, idx, 128, 144, 64, 64, 32, num_warps=4)
    _check_native(kernel)
    torch.testing.assert_close(out, _gather_ref(a, idx, 0, 144).float() @ b.float(), atol=1e-2, rtol=1e-2)


def test_gather_dot_loop_offsets_descriptor_b(device):
    torch.manual_seed(0)
    a = torch.randn(128, 144, device=device, dtype=torch.bfloat16)
    idx = torch.randperm(128, device=device)[:64].to(torch.int32)
    idx[0] = -1
    b = torch.randn(64, 144, device=device, dtype=a.dtype)
    out = torch.empty(64, 64, device=device)
    kernel = _gather_dot_loop_descriptor_b[(1, )](out, a, b, idx, 128, 144, 64, 64, 32, num_warps=4)
    _check_native(kernel)
    torch.testing.assert_close(out, _gather_ref(a, idx, 0, 144).float() @ b.float().T, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_warps", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gather_dot_class_num_warps(num_warps, dtype, device):
    a, idx, y = _make_case("rows", 128, 64, dtype, device)
    b = torch.randn(64, 64, device=device, dtype=dtype)
    out = torch.empty(128, 64, device=device)
    kernel = _gather_dot[(1, )](out, a, b, idx, y, a.shape[0], a.shape[1], 128, 64, 64, Y0=True, num_warps=num_warps)
    _check_native(kernel)
    torch.testing.assert_close(out, _gather_ref(a, idx, y, 64).float() @ b.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("y", [0, 48, -16])
@pytest.mark.parametrize("predicated", [True, False])
def test_gather_dot_sg32_packed_row_offsets(dtype, y, predicated, device, monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_PREDICATED_LOAD", "1" if predicated else "0")
    torch.manual_seed(0)
    a = torch.randn(128, 80, device=device, dtype=dtype)
    idx = torch.randperm(128, device=device).to(torch.int32)
    idx[0] = -1
    idx[17] = 128
    b = torch.randn(64, 128, device=device, dtype=dtype)
    out = torch.empty(128, 128, device=device)
    kernel = _gather_dot[(1, )](out, a, b, idx, y, 128, 80, 128, 128, 64, num_warps=8, sub_32_dpas=True)
    _check_native(kernel)
    assert '"ttg.threads-per-warp" = 32' in kernel.asm["ttgir"]
    assert "SubgroupBitcastShuffle" in kernel.asm["llir"]
    torch.testing.assert_close(out, _gather_ref(a, idx, y, 64).float() @ b.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_warps, block_x", [(2, 32), (4, 64), (8, 128)])
def test_gather_fp8_class_num_warps(num_warps, block_x, device):
    src, idx, y = _make_case("rows", block_x, 128, torch.float8_e4m3fn, device)
    w = torch.randn(128, device=device)
    out = torch.empty(block_x, device=device)
    kernel = _gather_reduce[(1, )](out, src, idx, w, y, src.shape[0], src.shape[1], block_x, 128, Y0=True,
                                   num_warps=num_warps)
    _check_native(kernel)
    ref = (_gather_ref(src.float(), idx, y, 128) * w[None, :]).sum(1)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("y0", [True, False])
def test_gather_reduce_fp8(y0, device, monkeypatch):
    """An fp8 tile converted by tt.fp_to_fp stays native with either constexpr or runtime y."""
    src, idx, y = _make_case("rows", 64, 128, torch.float8_e4m3fn, device)
    w = torch.randn(128, device=device)
    out = torch.empty(64, device=device)
    _launch_arms(_gather_reduce, monkeypatch, True, out, src, idx, w, y, src.shape[0], src.shape[1], 64, 128, Y0=y0,
                 num_warps=4)
    ref = (_gather_ref(src.float(), idx, y, 128) * w[None, :]).sum(1)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("width, hint, block_y", [(24, 24, 64), (0, 16, 64)])
def test_gather_shape_hint(width, hint, block_y, device):
    """Admitted shapes whose divisor is not a power of two (24, whose power-of-two part proves 8 elements) or is maximal
    (an empty row): load chunks must not straddle the extent."""
    torch.manual_seed(0)
    src = torch.randn(128, 64, device=device, dtype=torch.bfloat16)
    idx = torch.randperm(128, device=device)[:64].to(torch.int32)
    b = torch.randn(block_y, 16, device=device, dtype=src.dtype)
    out = torch.full((64, 16), 7.0, device=device)
    w = torch.tensor([width], device=device, dtype=torch.int32)
    k = _gather_hint[(1, )](out, src, idx, b, 128, w, 64, hint, 64, block_y, num_warps=4)
    _check_native(k)
    masked_widths = set(_load_widths(k.asm["llir"], masked_only=True))
    assert "SubgroupBitcastShuffle" not in k.asm["llir"]
    assert masked_widths == {16}
    g = _gather_ref(src[:, :width], idx, 0, block_y) if width else torch.zeros(64, block_y, device=device,
                                                                               dtype=src.dtype)
    torch.testing.assert_close(out, g.float() @ b.float(), atol=1e-2, rtol=1e-2)


# Hand-written TTGIR pins a layout the frontend does not reliably produce: vectorized lanes spanning rows.
_TTGIR = """
#blocked = #ttg.blocked<{{sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [1, 4], order = [1, 0]}}>
#sx = #ttg.slice<{{dim = 1, parent = #blocked}}>
#sy = #ttg.slice<{{dim = 0, parent = #blocked}}>
module attributes {{{attrs}}} {{
  tt.func public @gather_rows(%in: !tt.ptr<f16> {{tt.divisibility = 16 : i32}}, %idxp: !tt.ptr<i32> {{tt.divisibility = 16 : i32}},
                              %out: !tt.ptr<f16> {{tt.divisibility = 16 : i32}}{yarg}) {{
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64t = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %r = tt.make_range {{end = 32 : i32, start = 0 : i32}} : tensor<32xi32, #sx>
    %cr = tt.make_range {{end = 64 : i32, start = 0 : i32}} : tensor<64xi32, #sy>
    %desc = tt.make_tensor_descriptor %in, [%c256, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %ip = tt.splat %idxp : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>, #sx>
    %ipp = tt.addptr %ip, %r : tensor<32x!tt.ptr<i32>, #sx>, tensor<32xi32, #sx>
    %idx = tt.load %ipp : tensor<32x!tt.ptr<i32>, #sx>
    %g = ttig.descriptor_gather %desc[%idx, {y}] : (!tt.tensordesc<1x64xf16>, tensor<32xi32, #sx>, i32) -> tensor<32x64xf16, #blocked>
    %rows = tt.expand_dims %r {{axis = 1 : i32}} : tensor<32xi32, #sx> -> tensor<32x1xi32, #blocked>
    %rowoff = arith.muli %rows, %c64t : tensor<32x1xi32, #blocked>
    %cols = tt.expand_dims %cr {{axis = 0 : i32}} : tensor<64xi32, #sy> -> tensor<1x64xi32, #blocked>
    %rb = tt.broadcast %rowoff : tensor<32x1xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %cb = tt.broadcast %cols : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x64xi32, #blocked>
    %op = tt.splat %out : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #blocked>
    %opp = tt.addptr %op, %off : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
    tt.store %opp, %g : tensor<32x64x!tt.ptr<f16>, #blocked>
    tt.return
  }}
}}
"""


@triton.jit
def _copy16(in_ptr, out_ptr):
    tl.store(out_ptr + tl.arange(0, 16), tl.load(in_ptr + tl.arange(0, 16)))


@pytest.mark.parametrize("y", [None, 6, -3])
def test_gather_ttgir_lanes_on_rows(y, device, tmp_path):
    """A constant y = 0 loads 4-element chunks; a runtime y, here straddling the row end or starting before it,
    loads one element at a time."""
    x = torch.zeros(16, device=device)
    attrs = re.search(r"^module attributes \{(.*)\} \{$", _copy16[(1, )](x, x).asm["ttgir"], re.M).group(1)
    attrs = re.sub(r'"ttg.threads-per-warp" = \d+', '"ttg.threads-per-warp" = 16', attrs)
    path = tmp_path / "gather.ttgir"
    path.write_text(_TTGIR.format(attrs=attrs, yarg="" if y is None else ", %y: i32", y="%c0" if y is None else "%y"))
    k = triton.compile(str(path), options={"warp_size": 16, "num_warps": 4})
    widths = _load_widths(k.asm["llir"])
    assert (8 if y is None else 2) in widths and (8 in widths) == (y is None)
    torch.manual_seed(0)
    src = torch.randn(256, 64, device=device, dtype=torch.float16)
    idx = torch.randperm(256, device=device)[:32].to(torch.int32)
    idx[1::4] = 256 + torch.arange(8, device=device, dtype=torch.int32)  # valid, above and negative rows
    idx[3::4] = -1 - torch.arange(8, device=device, dtype=torch.int32)
    out = torch.full((32, 64), 7.0, device=device, dtype=torch.float16)
    k[(1, 1, 1)](src, idx, out, *([] if y is None else [y]))
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, y or 0, 64).view(torch.int16))


_TTGIR_SG16_DPAS = """
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#br = #ttg.slice<{dim = 1, parent = #blocked}>
#bc = #ttg.slice<{dim = 0, parent = #blocked}>
#dpas = #ttig.dpas<{repeatCount = 4, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [4, 16], B = [16, 16], C = [4, 16]}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#rows = #ttg.slice<{dim = 1, parent = #dot}>
module attributes {ATTRS} {
  tt.func public @gather_dpas(%in: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                              %idxp: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                              %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %y = arith.constant YOFFSET : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %ct = arith.constant dense<16> : tensor<16x1xi32, #blocked>
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #br>
    %ip = tt.splat %idxp : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>, #br>
    %ipp = tt.addptr %ip, %r : tensor<16x!tt.ptr<i32>, #br>, tensor<16xi32, #br>
    %idx = tt.load %ipp : tensor<16x!tt.ptr<i32>, #br>
    %idxdot = ttg.convert_layout %idx : tensor<16xi32, #br> -> tensor<16xi32, #rows>
    %desc = tt.make_tensor_descriptor %in, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %g = ttig.descriptor_gather %desc[%idxdot, %y] : (!tt.tensordesc<1x16xf16>, tensor<16xi32, #rows>, i32) -> tensor<16x16xf16, #dot>
    %gb = ttg.convert_layout %g : tensor<16x16xf16, #dot> -> tensor<16x16xf16, #blocked>
    %rr = tt.expand_dims %r {axis = 1 : i32} : tensor<16xi32, #br> -> tensor<16x1xi32, #blocked>
    %rowoff = arith.muli %rr, %ct : tensor<16x1xi32, #blocked>
    %cr = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #bc>
    %colv = tt.expand_dims %cr {axis = 0 : i32} : tensor<16xi32, #bc> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %rowoff : tensor<16x1xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %cb = tt.broadcast %colv : tensor<1x16xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<16x16xi32, #blocked>
    %op = tt.splat %out : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #blocked>
    %opp = tt.addptr %op, %off : tensor<16x16x!tt.ptr<f16>, #blocked>, tensor<16x16xi32, #blocked>
    tt.store %opp, %gb : tensor<16x16x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
"""


@pytest.mark.parametrize("warp_size, y", [(16, 0), (16, 2), (32, 0), (32, 4)])
def test_gather_dpas_address_width(y, warp_size, device, tmp_path):
    props = xpu_properties()
    if warp_size not in props["sub_group_sizes"] or not props["has_subgroup_matrix_multiply_accumulate"]:
        pytest.skip(f"SG{warp_size} DPAS is not supported")
    if props["is_lts"]:
        pytest.skip("the gather bitcast shuffle is not supported on LTS")
    x = torch.zeros(16, device=device)
    attrs = re.search(r"^module attributes \{(.*)\} \{$", _copy16[(1, )](x, x).asm["ttgir"], re.M).group(1)
    attrs = re.sub(r'"ttg.threads-per-warp" = \d+', f'"ttg.threads-per-warp" = {warp_size}', attrs)
    attrs = re.sub(r'"ttg.num-warps" = \d+', '"ttg.num-warps" = 4', attrs)
    ttgir = _TTGIR_SG16_DPAS.replace("ATTRS", attrs).replace("YOFFSET", str(y))
    if warp_size == 32:
        ttgir = ttgir.replace("threadsPerWarp = [1, 16]", "threadsPerWarp = [1, 32]")
        ttgir = ttgir.replace("repeatCount = 4", "repeatCount = 8")
        ttgir = ttgir.replace("threadsPerWarp = 16, warpsPerCTA", "threadsPerWarp = 32, warpsPerCTA")
        ttgir = ttgir.replace("A = [4, 16]", "A = [8, 16]").replace("C = [4, 16]", "C = [8, 16]")
    path = tmp_path / "gather_dpas.ttgir"
    path.write_text(ttgir)
    k = triton.compile(str(path), options={"warp_size": warp_size, "num_warps": 4})
    assert k.metadata.threads_per_warp == warp_size
    llir = k.asm["llir"]
    assert "SubgroupBitcastShuffleINTEL" in llir or "GenISA.SubgroupBitcastShuffle" in llir
    assert (4 if y == 2 else 8) in _load_widths(llir, masked_only=True)
    torch.manual_seed(0)
    src = torch.randn(256, 16, device=device, dtype=torch.float16)
    idx = torch.randperm(256, device=device)[:16].to(torch.int32)
    idx[1::4] = 256
    idx[3::4] = -1
    out = torch.full((16, 16), 7.0, device=device, dtype=torch.float16)
    k[(1, 1, 1)](src, idx, out)
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, y, 16).view(torch.int16))


@pytest.mark.parametrize("y", [0, 4])
@pytest.mark.parametrize("warp_size", [16, 32])
def test_gather_blocked_address_reordering(warp_size, y, device, tmp_path):
    props = xpu_properties()
    if warp_size not in props["sub_group_sizes"]:
        pytest.skip(f"SG{warp_size} is not supported")
    if props["is_lts"]:
        pytest.skip("the gather bitcast shuffle is not supported on LTS")
    x = torch.zeros(16, device=device)
    attrs = re.search(r"^module attributes \{(.*)\} \{$", _copy16[(1, )](x, x).asm["ttgir"], re.M).group(1)
    attrs = re.sub(r'"ttg.threads-per-warp" = \d+', f'"ttg.threads-per-warp" = {warp_size}', attrs)
    attrs = re.sub(r'"ttg.num-warps" = \d+', '"ttg.num-warps" = 4', attrs)
    ttgir = _TTGIR.format(attrs=attrs, yarg="", y="%y")
    ttgir = ttgir.replace("%c0 = arith.constant 0 : i32", f"%y = arith.constant {y} : i32")
    ttgir = ttgir.replace(
        "sizePerThread = [1, 4], threadsPerWarp = [2, 8]",
        f"sizePerThread = [1, 1], threadsPerWarp = [1, {warp_size}]",
    ).replace("tensor<32x", "tensor<64x").replace("end = 32 : i32", "end = 64 : i32")
    path = tmp_path / "gather_blocked.ttgir"
    path.write_text(ttgir)
    k = triton.compile(str(path), options={"warp_size": warp_size, "num_warps": 4})
    assert k.metadata.threads_per_warp == warp_size
    assert "SubgroupBitcastShuffle" in k.asm["llir"]
    assert 8 in _load_widths(k.asm["llir"], masked_only=True)
    torch.manual_seed(0)
    src = torch.randn(256, 64, device=device, dtype=torch.float16)
    idx = torch.randperm(256, device=device)[:64].to(torch.int32)
    idx[1::4] = 256
    idx[3::4] = -1
    out = torch.full((64, 64), 7.0, device=device, dtype=torch.float16)
    k[(1, 1, 1)](src, idx, out)
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, y, 64).view(torch.int16))


@pytest.mark.parametrize("out_of_bounds", [False, True])
@pytest.mark.parametrize("y", [0, 4])
def test_gather_interleaved_lanes_fallback(y, out_of_bounds, device, tmp_path, monkeypatch):
    props = xpu_properties()
    if 16 not in props["sub_group_sizes"]:
        pytest.skip("SG16 is not supported")
    if props["is_lts"]:
        pytest.skip("the gather fast path is not supported on LTS")
    monkeypatch.setenv("TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_FAST_PATH", "0")
    x = torch.zeros(16, device=device)
    attrs = re.search(r"^module attributes \{(.*)\} \{$", _copy16[(1, )](x, x).asm["ttgir"], re.M).group(1)
    attrs = re.sub(r'"ttg.threads-per-warp" = \d+', '"ttg.threads-per-warp" = 16', attrs)
    attrs = re.sub(r'"ttg.num-warps" = \d+', '"ttg.num-warps" = 1', attrs)
    ttgir = _TTGIR.format(attrs=attrs, yarg="", y="%c0")
    # Column, row, then column lane bits do not match the fast path's bitcast shuffle.
    ttgir = ttgir.replace(
        "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [1, 4], order = [1, 0]}>",
        "#ttg.linear<{register = [[0, 8], [2, 0], [4, 0]], "
        "lane = [[0, 1], [1, 0], [0, 2], [0, 4]], warp = [], block = []}>",
    )
    ttgir = (ttgir.replace("32x", "8x").replace("end = 32 : i32", "end = 8 : i32").replace("64x", "16x").replace(
        "dense<64>", "dense<16>").replace("constant 64 : i32", "constant 16 : i32").replace(
            "constant 64 : i64",
            "constant 16 : i64").replace("end = 64 : i32",
                                         "end = 16 : i32").replace("%c0 = arith.constant 0 : i32",
                                                                   f"%c0 = arith.constant {y} : i32"))
    path = tmp_path / "gather_interleaved_lanes.ttgir"
    path.write_text(ttgir)
    k = triton.compile(str(path), options={"warp_size": 16, "num_warps": 1})
    assert k.metadata.threads_per_warp == 16
    assert "ttig.descriptor_gather" in k.asm["ttgir"]
    assert "SubgroupBitcastShuffle" not in k.asm["llir"]

    torch.manual_seed(0)
    src = torch.randn(256, 16, device=device, dtype=torch.float16)
    idx = torch.tensor([2, 7, 19, 34, 60, 101, 151, 200], device=device, dtype=torch.int32)
    if out_of_bounds:
        idx[1] = -1
        idx[5] = 256
    out = torch.full((8, 16), 7.0, device=device, dtype=torch.float16)
    k[(1, 1, 1)](src, idx, out)
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, y, 16).view(torch.int16))


@pytest.mark.parametrize("out_of_bounds", [False, True])
def test_gather_vnni_fallback(out_of_bounds, device, tmp_path):
    if 32 not in xpu_properties()["sub_group_sizes"]:
        pytest.skip("SG32 is not supported")
    x = torch.zeros(16, device=device)
    attrs = re.search(r"^module attributes \{(.*)\} \{$", _copy16[(1, )](x, x).asm["ttgir"], re.M).group(1)
    attrs = re.sub(r'"ttg.threads-per-warp" = \d+', '"ttg.threads-per-warp" = 32', attrs)
    attrs = re.sub(r'"ttg.num-warps" = \d+', '"ttg.num-warps" = 1', attrs)
    ttgir = _TTGIR.format(attrs=attrs, yarg="", y="%c0")
    ttgir = ttgir.replace(
        "sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [1, 4]",
        "sizePerThread = [2, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1]",
    )
    ttgir = (ttgir.replace("32x", "8x").replace("end = 32 : i32", "end = 8 : i32").replace("64x", "16x").replace(
        "dense<64>", "dense<16>").replace("constant 64 : i32", "constant 16 : i32").replace(
            "constant 64 : i64", "constant 16 : i64").replace("end = 64 : i32", "end = 16 : i32"))
    path = tmp_path / "gather_vnni.ttgir"
    path.write_text(ttgir)
    k = triton.compile(str(path), options={"warp_size": 32, "num_warps": 1})
    assert k.metadata.threads_per_warp == 32
    assert "SubgroupBitcastShuffle" not in k.asm["llir"]

    torch.manual_seed(0)
    src = torch.randn(256, 16, device=device, dtype=torch.float16)
    idx = torch.tensor([2, 7, 19, 34, 60, 101, 151, 200], device=device, dtype=torch.int32)
    if out_of_bounds:
        idx[1] = -1
        idx[5] = 256
    out = torch.full((8, 16), 7.0, device=device, dtype=torch.float16)
    k[(1, 1, 1)](src, idx, out)
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, 0, 16).view(torch.int16))


@pytest.mark.parametrize("cols", [64, 256])
@pytest.mark.parametrize("warp_size", [16, 32])
@pytest.mark.parametrize(
    "size_per_thread, warps_per_cta, packed",
    [([1, 2], [1, 4], True), ([2, 2], [1, 4], True), ([2, 2], [4, 1], True), ([2, 1], [4, 1], False)],
    ids=["packed-columns", "packed-rows-and-columns", "packed-rows-and-columns-row-warps", "two-byte-address"],
)
def test_gather_issue_9129_9130(size_per_thread, warps_per_cta, packed, warp_size, cols, device, tmp_path):
    if warp_size not in xpu_properties()["sub_group_sizes"]:
        pytest.skip(f"SG{warp_size} is not supported")
    x = torch.zeros(16, device=device)
    attrs = re.search(r"^module attributes \{(.*)\} \{$", _copy16[(1, )](x, x).asm["ttgir"], re.M).group(1)
    attrs = re.sub(r'"ttg.threads-per-warp" = \d+', f'"ttg.threads-per-warp" = {warp_size}', attrs)
    attrs = re.sub(r'"ttg.num-warps" = \d+', '"ttg.num-warps" = 4', attrs)
    ttgir = _TTGIR.format(attrs=attrs, yarg="", y="%c0")
    ttgir = ttgir.replace(
        "sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [1, 4]",
        f"sizePerThread = {size_per_thread}, threadsPerWarp = [1, {warp_size}], warpsPerCTA = {warps_per_cta}",
    )
    ttgir = (ttgir.replace("64x", f"{cols}x").replace("dense<64>", f"dense<{cols}>").replace(
        "constant 64 : i32", f"constant {cols} : i32").replace("constant 64 : i64", f"constant {cols} : i64").replace(
            "end = 64 : i32", f"end = {cols} : i32").replace("32x", "64x").replace("end = 32 : i32", "end = 64 : i32"))
    path = tmp_path / "gather_issue_9129_9130.ttgir"
    path.write_text(ttgir)
    k = triton.compile(str(path), options={"warp_size": warp_size, "num_warps": 4})
    assert k.metadata.threads_per_warp == warp_size
    if packed:
        assert "SubgroupBitcastShuffle" not in k.asm["llir"]

    torch.manual_seed(0)
    src = torch.randn(256, cols, device=device, dtype=torch.float16)
    idx = torch.randperm(256, device=device)[:64].to(torch.int32)
    idx[1::4] = 256
    idx[3::4] = -1
    out = torch.full((64, cols), -1.0, device=device, dtype=torch.float16)
    k[(1, 1, 1)](src, idx, out)
    assert torch.equal(out.view(torch.int16), _gather_ref(src, idx, 0, cols).view(torch.int16))
