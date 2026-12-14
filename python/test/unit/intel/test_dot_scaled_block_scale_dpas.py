import pytest

import triton
import triton.language as tl
from triton._internal_testing import is_xpu
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _fp8_dot_scaled_gemm(A, B, A_scale, B_scale, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_desc = tl.make_tensor_descriptor(A, [M, K], [K, 1], [BM, BK])
    b_desc = tl.make_tensor_descriptor(B, [N, K], [K, 1], [BN, BK])
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_g = tl.arange(0, BK // 32)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k in range(0, K, BK):
        a = a_desc.load([pid_m * BM, k])
        b = b_desc.load([pid_n * BN, k])
        a_sc = tl.load(A_scale + offs_m[:, None] * (K // 32) + (k // 32 + offs_g)[None, :])
        b_sc = tl.load(B_scale + offs_n[:, None] * (K // 32) + (k // 32 + offs_g)[None, :])
        acc = tl.dot_scaled(a, a_sc, "e4m3", b.T, b_sc, "e4m3", acc)
    c_desc = tl.make_tensor_descriptor(C, [M, N], [N, 1], [BM, BN])
    c_desc.store([pid_m * BM, pid_n * BN], acc.to(tl.bfloat16))


@triton.jit
def _fp4_dot_scaled(A, A_scale, B, B_scale, C, K: tl.constexpr):
    r = tl.arange(0, 32)
    a = tl.load(A + r[:, None] * (K // 2) + tl.arange(0, K // 2)[None, :])
    b = tl.load(B + tl.arange(0, K // 2)[:, None] * 32 + r[None, :])
    s = r[:, None] * (K // 32) + tl.arange(0, K // 32)[None, :]
    c = tl.dot_scaled(a, tl.load(A_scale + s), "e2m1", b, tl.load(B_scale + s), "e2m1")
    tl.store(C + r[:, None] * 32 + r[None, :], c)


def _cri_target(fp8_dpas):
    # A CRI as the driver reports it; only the fp8 DPAS capability varies.
    props = {
        "name": "Intel(R) Graphics [0x674f]",
        "arch": "cri",
        "architecture": 37627101184,
        "device_id": 26447,
        "driver_version": "1.17.39576",
        "version": "35.11.0",
        "gpu_eu_count": 256,
        "gpu_subslice_count": 32,
        "max_compute_units": 256,
        "max_work_group_size": 1024,
        "max_num_sub_groups": 64,
        "sub_group_sizes": [16, 32],
        "has_fp64": True,
        "has_fp16": True,
        "has_atomic64": True,
        "has_bfloat16_conversions": True,
        "has_subgroup_2d_block_io": True,
        "has_subgroup_matrix_multiply_accumulate": True,
        "has_subgroup_matrix_multiply_accumulate_tensor_float32": False,
        "local_mem_size": 393216,
        "last_level_cache_size": 33554432,
        "memory_clock_rate": 0,
        "platform_name": "Intel(R) oneAPI Unified Runtime over Level-Zero V2",
        "has_subgroup_matrix_multiply_accumulate_bfloat8": fp8_dpas,
        "has_subgroup_scaled_matrix_multiply_accumulate": True,
        "has_f8_conversions": True,
        "has_f4_conversions": True,
        "has_2d_block_io": True,
        "has_bfloat16_conversion": True,
        "__intel_already_queried_extensions__": True,
    }
    return GPUTarget("xpu", props, warp_size=32)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("fp8_dpas", [True, False])
def test_fp8_dot_scaled_lowers_to_block_scale_dpas(fp8_dpas, fresh_knobs):
    # Block scale DPAS takes fp8 operands whether or not the target also reports fp8 DPAS (#8986).
    # Stop at SPIR-V (`fresh_knobs` also drops CI's TRITON_XPU_GEN_NATIVE_CODE): the checks below only read
    # TTGIR and LLVM IR, and an `ocloc` that does not know CRI (the LTS driver's) cannot build a zebin for it.
    fresh_knobs.intel.gen_native_code = False
    sig = {
        "A": "*fp8e4nv", "B": "*fp8e4nv", "A_scale": "*u8", "B_scale": "*u8", "C": "*bf16", "M": "i32", "N": "i32", "K":
        "i32", "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"
    }
    attrs = {(i, ): [["tt.divisibility", 16]] for i in range(8)}
    src = ASTSource(fn=_fp8_dot_scaled_gemm, signature=sig, constexprs={"BM": 128, "BN": 128, "BK": 64}, attrs=attrs)
    kernel = triton.compile(src, target=_cri_target(fp8_dpas),
                            options={"num_warps": 16, "num_stages": 3, "grf_mode": "256"})
    assert "opsPerChan = 4" in kernel.asm["ttgir"]
    assert "tt.dot_scaled" in kernel.asm["ttgir"]
    assert "SubgroupScaledMatrixMultiplyAccumulateINTEL" in kernel.asm["llir"]


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific test")
@pytest.mark.parametrize("K", [32, 64])
def test_fp4_dot_scaled_needs_a_full_block_scale_dpas_k(K, fresh_knobs):
    # One FP4 block scale DPAS takes K = 64 (two scales per row): K = 32 must decompose, not fail to lower.
    fresh_knobs.intel.gen_native_code = False
    target = _cri_target(True)
    target.arch["has_subgroup_scaled_matrix_multiply_accumulate_fp4"] = True
    sig = {"A": "*u8", "A_scale": "*u8", "B": "*u8", "B_scale": "*u8", "C": "*fp32"}
    kernel = triton.compile(ASTSource(fn=_fp4_dot_scaled, signature=sig, constexprs={"K": K}), target=target)
    assert ("SubgroupScaledMatrixMultiplyAccumulateINTEL" in kernel.asm["llir"]) == (K == 64)
