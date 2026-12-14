import torch
import pytest
import triton
import triton.language as tl
from triton._internal_testing import xpu_properties


@triton.jit
def type_convert(src, dst, rounding: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(src + idxs)
    y = x.to(dst.dtype.element_ty, fp_downcast_rounding=rounding)
    tl.store(dst + idxs, y)


@pytest.mark.parametrize("dst_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("src_dtype", [torch.float16, torch.bfloat16, torch.float32],
                         ids=["float16", "bfloat16", "float32"])
def test_convert_to_fp8(src_dtype, dst_dtype, device):
    src_idtype = torch.int32 if src_dtype == torch.float32 else torch.int16
    finfo = torch.finfo(dst_dtype)
    min_val = torch.tensor(finfo.min, dtype=dst_dtype).view(torch.uint8).item()
    max_val = torch.tensor(finfo.max, dtype=dst_dtype).view(torch.uint8).item()
    SIZE = 2**16
    BLOCK_SIZE = SIZE // 32
    src = torch.arange(0, SIZE, dtype=src_idtype, device=device)
    if src_dtype == torch.float32:
        src = src << 16 | src
    src = src.view(src_dtype)
    dst = torch.empty_like(src, dtype=dst_dtype, device=device)
    type_convert[(SIZE // BLOCK_SIZE, )](triton.reinterpret(src, src_dtype), triton.reinterpret(dst, dst_dtype), 'rtne',
                                         BLOCK_SIZE)

    dst = dst.view(torch.uint8)
    expect = src.to(dtype=dst_dtype).view(torch.uint8)
    diff_mask = dst != expect
    src = src[diff_mask]
    dst = dst[diff_mask]
    expect = expect[diff_mask]

    for s, si, e, d in zip(src, src.view(src_idtype), expect.view(torch.uint8), dst.view(torch.uint8)):
        if torch.isnan(s):
            e = 0b01111111
        elif torch.isposinf(s) or (s >= 57344.) or (s >= 464. and dst_dtype == torch.float8_e4m3fn):
            e = max_val
        elif torch.isneginf(s) or (s <= -57344.) or (s <= -464. and dst_dtype == torch.float8_e4m3fn):
            e = min_val
        elif si == 0b1000000000000000:  # -0.0
            e = 0b10000000

        if d != e:
            sfmt = "032b" if src_dtype == torch.float32 else "016b"
            dfmt = "08b"
            msg = f"Src={s}({format(si, sfmt)}). Expected={format(e, dfmt)}. Actual={format(d, dfmt)}."
            pytest.fail(msg)


@pytest.mark.parametrize("src_dtype", ["int32", "uint32", "int64", "uint64"])
def test_convert_int_to_bf16_rounding(src_dtype, device):
    # Values near bf16 ties, which come out wrong when rounded through f32 first.
    signed = not src_dtype.startswith("u")
    top = 2**(int(src_dtype[-2:]) - (2 if signed else 1))
    tie = top + top // 2**8
    values = [tie - 1, tie, tie + 1, 2**24 + 2**16 + 1]
    expected = [top, top, top + top // 2**7, 2**24 + 2**17]
    if signed:
        values += [-value for value in values]
        expected += [-value for value in expected]
    src = torch.tensor(values, dtype=getattr(torch, src_dtype), device=device)
    dst = torch.empty_like(src, dtype=torch.bfloat16)
    type_convert[(1, )](src, dst, None, src.numel())
    torch.testing.assert_close(dst, torch.tensor(expected, dtype=torch.bfloat16, device=device), rtol=0, atol=0)


def test_convert_fp64_to_bf16_overflow(device):
    if not xpu_properties()["has_fp64"]:
        pytest.xfail("float64 not supported on current xpu hardware")
    # Finite values that overflow f32 still round to bf16 inf; inf and NaN stay as they are.
    f32_max = torch.finfo(torch.float32).max
    bf16_tie = (2 - 2**-8) * 2.0**127  # halfway between the bf16 max and inf
    inf, nan = float("inf"), float("nan")
    values = [
        f32_max, f32_max * (1 + 2**-30), 2.0**128,
        torch.finfo(torch.float64).max, inf, bf16_tie, bf16_tie * (1 - 2**-50), nan
    ]
    expected = [inf, inf, inf, inf, inf, inf, torch.finfo(torch.bfloat16).max, nan]
    values += [-value for value in values]
    expected += [-value for value in expected]
    src = torch.tensor(values, dtype=torch.float64, device=device)
    dst = torch.empty_like(src, dtype=torch.bfloat16)
    type_convert[(1, )](src, dst, None, src.numel())
    torch.testing.assert_close(dst, torch.tensor(expected, dtype=torch.bfloat16, device=device), rtol=0, atol=0,
                               equal_nan=True)
