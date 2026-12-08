"""
Regression test for FP8E4M3FN -> FP16 conversion.

Guards the fmul-based converter that replaces the 22-op lookup table with a
short bit-manipulation-plus-multiply sequence. Validates the conversion
across all 256 possible fp8 byte values, including NaN propagation for the
two reserved fp8e4m3 NaN encodings (0x7F, 0xFF).

Converter algorithm (one element at a time; dot operands with K < 64 and a dot B
operand held by every warp are converted in pairs, see below):
1. Sign-extend each fp8 byte to i16 and shift it left by 7.
2. Mask the shifted value with 0xBFFF.
3. Multiply by 256.0 (2^8, the fp16/fp8 exponent bias difference). This is
   exact for every byte, normal or subnormal.
4. The reserved bytes 0x7F/0xFF come out of step 3 as +/-480.0, the only
   magnitude above the largest finite fp8e4m3 value (448.0). A compare of the
   magnitude against 448.0 selects the quiet NaN 0x7E00 for them.

The NaN is a constant, with the input sign discarded (the integer-domain
converter used on LTS drivers keeps the sign). This test checks `isnan` for
those two bytes rather than a specific bit pattern.

The pair converter handles the two reserved bytes between steps 2 and 3, replacing
step 4: adding 0x80 to the value of step 2 carries into bit 14 for 0x7F/0xFF
only, and OR-ing that bit in makes the exponent all ones (a signed quiet NaN; the
sign and payload of the product are unspecified). There is no compare or select
in that path. The dot operand tests below cover it with K = 32.

NOTE: under TRITON_INTEL_FAST_MATH=1, the emitted ops carry fast-math flags,
which license LLVM to drop the compare/select of step 4 (or to treat a NaN
result as poison). The outcome for the two reserved bytes in that mode is
therefore unspecified (a finite +/-480.0 is one possible result) -- this
test exercises only the default, non-fast-math converter and is not valid
under TRITON_INTEL_FAST_MATH=1. It
has no skip for that mode because the test suite does not set that env var
by default.

NOTE: This test validates the SOFTWARE fallback converter (used on PVC/Max).
On Xe3P+ with ttig.support_f8_conversion, the SPIR-V builtin path is used
instead and this test does not exercise that path.
"""
import struct
import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_compile_warmup, is_xpu, xpu_properties


def expected_fp16_for_byte(byte: int) -> int:
    """
    Reference implementation for the 254 FINITE fp8e4m3 byte values.

    Returns the fp16 bit pattern (uint16) that the Triton converter produces
    for the given fp8 byte value. This model does NOT apply to the two
    reserved NaN byte encodings (0x7F, 0xFF) -- see `is_fp16_nan` and the
    module docstring for how those two bytes are checked instead.

    Algorithm:
    1. Strip sign: u = byte & 0x7F
    2. Shift to fp16 layout: shifted = u << 7
       - fp8: 1 sign + 4 exp + 3 mantissa
       - fp16: 1 sign + 5 exp + 10 mantissa
       - After <<7, bits land at fp16 positions with exp bias still 7
    3. Multiply by 256.0 (2^8) to rebias from 7 to 15
       - For normals: (1 + m/8) * 2^(e-15) * 256 = (1 + m/8) * 2^(e-7)
       - For subnormals: same multiplier works due to mantissa position
    4. Restore sign bit from byte bit 7 to fp16 bit 15

    NOTE: this shift-and-multiply model is bit-identical to the new
    converter's output on all 254 finite bytes (see module docstring); only
    the two reserved bytes differ between the old and new converters.
    """
    # Strip sign, take 7 bits of exp+mantissa
    u = byte & 0x7F
    sign_bit = (byte & 0x80) << 8
    # Shift to align with fp16 layout
    shifted = (u << 7) & 0xFFFF
    # Bitcast to fp16
    h_in = struct.unpack('<e', struct.pack('<H', shifted))[0]
    # Multiply by 256.0 to rebias exponent from 7 to 15
    mul = np.float16(256.0)
    h_out = float(np.float16(h_in) * mul)
    out_bits = struct.unpack('<H', struct.pack('<e', h_out))[0]
    # Restore sign bit: byte bit 7 -> fp16 bit 15
    return (out_bits | sign_bit) & 0xFFFF


# The two reserved fp8e4m3 byte encodings (sign | exp=1111 | mantissa=111).
# The converter propagates these to NaN rather than a finite value; they are
# checked via `is_fp16_nan` instead of `expected_fp16_for_byte`.
RESERVED_NAN_BYTES = (0x7F, 0xFF)


def is_fp16_nan(bits: int) -> bool:
    """Return True if the fp16 bit pattern encodes a NaN (biased exponent
    all-ones and a non-zero mantissa)."""
    exponent = (bits >> 10) & 0x1F
    mantissa = bits & 0x3FF
    return exponent == 0x1F and mantissa != 0


@triton.jit
def fp8_to_fp16_kernel(src_ptr, dst_ptr, BLOCK: tl.constexpr):
    """Convert FP8E4M3FN to FP16 via tl.cast."""
    offs = tl.arange(0, BLOCK)
    x = tl.load(src_ptr + offs)
    y = x.to(tl.float16)
    tl.store(dst_ptr + offs, y)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
def test_fp8e4m3fn_to_fp16_all_bytes(device):
    """
    Exhaustive test of all 256 FP8E4M3FN byte values.

    Validates bit-exact conversion to FP16 against the reference
    implementation for the 254 finite byte values (see module docstring for
    the converter algorithm). The two reserved NaN byte encodings (0x7F,
    0xFF) are validated for NaN-ness only, since their sign/payload is
    unspecified.

    This test ensures no regressions in the conversion path.
    """
    # Allocate 256 input bytes covering all possible fp8 values
    src_uint8 = torch.arange(256, dtype=torch.uint8, device=device)
    src = triton.reinterpret(src_uint8, torch.float8_e4m3fn)
    dst = torch.empty(256, dtype=torch.float16, device=device)

    # Launch kernel with BLOCK=256 (single workgroup)
    fp8_to_fp16_kernel[(1, )](src, dst, BLOCK=256)

    # Convert output to uint16 for bit-exact comparison
    dst_bits = dst.view(torch.uint16).cpu().tolist()

    # Check for mismatches. The 254 finite bytes are compared bit-exactly
    # against the reference model; the two reserved NaN bytes (0x7F, 0xFF)
    # are only checked for NaN-ness, since their sign/payload is
    # unspecified (see module docstring).
    mismatches = []
    for b in range(256):
        got = dst_bits[b]
        if b in RESERVED_NAN_BYTES:
            if not is_fp16_nan(got):
                mismatches.append((b, "NaN", got))
            continue
        expected = expected_fp16_for_byte(b)
        if expected != got:
            mismatches.append((b, expected, got))

    if mismatches:
        # Format up to 20 mismatches for diagnostics
        msg = '\n'.join(f"  byte=0x{b:02x} expected={e if isinstance(e, str) else f'0x{e:04x}'} got=0x{g:04x}"
                        for b, e, g in mismatches[:20])
        total = len(mismatches)
        if total > 20:
            msg += f"\n  ... and {total - 20} more mismatches"
        pytest.fail(f"{total} bytes mismatched (out of 256):\n{msg}")


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("op_idx, num_warps", [(0, 1), (1, 1), (1, 4)])
@pytest.mark.parametrize("k", [32, 64])
@pytest.mark.parametrize("block_io", ["row_major", "column_major"])
@pytest.mark.enable_warmup
def test_fp8e4m3fn_to_fp16_dot_operand(op_idx, num_warps, k, block_io, device, tmp_path):
    """Exhaustive FP8E4M3FN -> FP16 conversion in dot operand layouts loaded by 2D block loads."""
    shape = (1024 // k, k) if op_idx == 0 else (k, 1024 // k)
    transpose = block_io == "column_major"
    src_shape = shape[::-1] if transpose else shape
    src_ty = f"{src_shape[0]}x{src_shape[1]}xf8E4M3FN"
    fp8_ty = f"{shape[0]}x{shape[1]}xf8E4M3FN"
    f16_ty = f"{shape[0]}x{shape[1]}xf16"
    support_block_io = xpu_properties()['has_2d_block_io']
    # A transposed load reads the [src_shape] block in the layout whose tt.trans is #dot.
    trans_dot = {
        (0, 1, 32):
        "#ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>",
        (0, 1, 64):
        "#ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [32, 0], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>",
        (1, 1, 32):
        "#ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [16, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>",
        (1, 1, 64):
        "#ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>",
        (1, 4, 32):
        "#ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [16, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 0], [0, 0]], block = []}>",
        (1, 4, 64):
        "#ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 0], [0, 0]], block = []}>",
    }[(op_idx, num_warps, k)] if transpose else "#dot"
    load = (
        f'tt.descriptor_load %src_desc[%c0_i32, %c0_i32] {{ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}} '
        f': !tt.tensordesc<{src_ty}> -> tensor<{src_ty}, #src>')
    if transpose:
        load = (f"%x_t = {load}\n        %x = tt.trans %x_t {{order = array<i32: 1, 0>}} : "
                f"tensor<{src_ty}, #src> -> tensor<{fp8_ty}, #dot>")
    else:
        load = f"%x = {load}"

    ir = f"""
    #dpas = #ttig.dpas<{{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [{num_warps}, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}}>
    #dot = #ttg.dot_op<{{opIdx = {op_idx}, parent = #dpas, kWidth = {2 if op_idx == 1 else 1}}}>
    #src = {trans_dot}
    module attributes {{{"ttig.support_2d_block_io, " if support_block_io else ""}"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {num_warps} : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32}} {{
      tt.func public @fp8_to_fp16(%src: !tt.ptr<f8E4M3FN> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<f16> {{tt.divisibility = 16 : i32}}) {{
        %c0_i32 = arith.constant 0 : i32
        %c1_i64 = arith.constant 1 : i64
        %src_rows = arith.constant {src_shape[0]} : i32
        %src_cols = arith.constant {src_shape[1]} : i32
        %src_stride = arith.constant {src_shape[1]} : i64
        %dst_rows = arith.constant {shape[0]} : i32
        %dst_cols = arith.constant {shape[1]} : i32
        %dst_stride = arith.constant {shape[1]} : i64
        %src_desc = tt.make_tensor_descriptor %src, [%src_rows, %src_cols], [%src_stride, %c1_i64] : !tt.ptr<f8E4M3FN>, !tt.tensordesc<{src_ty}>
        {load}
        %y = tt.fp_to_fp %x : tensor<{fp8_ty}, #dot> -> tensor<{f16_ty}, #dot>
        %dst_desc = tt.make_tensor_descriptor %dst, [%dst_rows, %dst_cols], [%dst_stride, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<{f16_ty}>
        tt.descriptor_store %dst_desc[%c0_i32, %c0_i32], %y : !tt.tensordesc<{f16_ty}>, tensor<{f16_ty}, #dot>
        tt.return
      }}
    }}
    """

    # Every byte value at every byte position of a 32-bit word.
    i = torch.arange(1024)
    src = ((i // 4 + 64 * (i % 4)) % 256).to(torch.uint8).reshape(src_shape)
    dst = torch.full(shape, float("inf"), dtype=torch.float16, device=device)

    temp_file = tmp_path / "fp8e4m3fn_to_fp16_dot_operand.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))
    kernel[(1, 1, 1)](src.to(device).view(torch.float8_e4m3fn), dst)

    if is_compile_warmup():
        return
    if support_block_io:
        llir = kernel.asm["llir"]
        assert llir.count("spirv_Subgroup2DBlockLoad") + llir.count("GenISA.LSC2DBlockRead") > 0

    loaded = (src.T if transpose else src).to(torch.int64)
    nan = torch.isin(loaded, torch.tensor(RESERVED_NAN_BYTES))
    expected = torch.tensor([expected_fp16_for_byte(b) for b in range(256)])[loaded]
    got = dst.cpu().view(torch.int16).to(torch.int64) & 0xFFFF
    torch.testing.assert_close(got[~nan], expected[~nan])
    assert dst.cpu()[nan].isnan().all()
