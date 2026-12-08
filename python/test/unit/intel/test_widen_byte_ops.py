"""A packed e2m1 byte decoded with uint8 nibble ops (`p & 15`, `p >> 4`) is widened before IGC, which writes i8 results
as bytes (https://github.com/intel/intel-xpu-backend-for-triton/issues/9102). TRITON_INTEL_DISABLE_WIDEN_BYTE_OPS=1
keeps the i8 ops; both give the same values."""

import re

import torch

import triton
import triton.language as tl

KNOB = "TRITON_INTEL_DISABLE_WIDEN_BYTE_OPS"
BYTE_OP = re.compile(r"= (and|lshr) (<\d+ x )?i8 ")


@triton.jit
def _decode_e2m1(P, L, H, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    p = tl.load(P + i, i < N, 0)
    low = (p & 15).to(tl.int16)
    high = (p >> 4).to(tl.int16)
    # The e2m1 bits in an fp16: exponent and mantissa, and sign; scaled by 2^14 to the e2m1 values.
    lo = (((low & 7) << 9) | ((low & 8) << 12)).to(tl.float16, bitcast=True)
    hi = (((high & 7) << 9) | ((high & 8) << 12)).to(tl.float16, bitcast=True)
    tl.store(L + i, lo.to(tl.float32) * 16384.0, i < N)
    tl.store(H + i, hi.to(tl.float32) * 16384.0, i < N)


def _decode(p, fresh_triton_cache_scope):
    lo, hi = torch.empty(p.shape, dtype=torch.float32, device=p.device), torch.empty_like(p, dtype=torch.float32)
    # The knob is read when compiling, and the in-memory kernel cache is keyed by the arguments only.
    _decode_e2m1.device_caches.clear()
    with fresh_triton_cache_scope():
        kernel = _decode_e2m1[(triton.cdiv(p.numel(), 256), )](p, lo, hi, p.numel(), 256)
    return lo, hi, kernel.asm["llir"]


def test_widen_byte_ops(device, monkeypatch, fresh_triton_cache_scope):
    # Every byte, with a tail that the mask cuts off.
    p = torch.arange(256 * 3 + 7, dtype=torch.int32).remainder(256).to(torch.uint8).to(device)
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
    ref_lo, ref_hi = lut[p.cpu().long() & 15], lut[p.cpu().long() >> 4]

    monkeypatch.delenv(KNOB, raising=False)
    lo, hi, llir = _decode(p, fresh_triton_cache_scope)
    assert not BYTE_OP.search(llir), BYTE_OP.search(llir).group(0)

    monkeypatch.setenv(KNOB, "1")
    lo_off, hi_off, llir_off = _decode(p, fresh_triton_cache_scope)
    assert BYTE_OP.search(llir_off)

    for got in (lo, lo_off):
        torch.testing.assert_close(got.cpu(), ref_lo, rtol=0, atol=0)
    for got in (hi, hi_off):
        torch.testing.assert_close(got.cpu(), ref_hi, rtol=0, atol=0)
    # -0 and +0 compare equal above: compare the bits.
    assert torch.equal(lo.cpu().view(torch.int32), ref_lo.view(torch.int32))
    assert torch.equal(hi.cpu().view(torch.int32), ref_hi.view(torch.int32))
