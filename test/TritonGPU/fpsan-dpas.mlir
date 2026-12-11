// RUN: triton-opt %s -split-input-file -tritoninstrument-fp-sanitizer | FileCheck %s

// CHECK: #[[$MMA:.*]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [4, 1]

// COM: On a target with DPAS, FPSan decomposes tt.dot into byte dots on DPAS layouts.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: @dot_i8_decomposition_dpas
  tt.func public @dot_i8_decomposition_dpas() -> tensor<32x32xf32, #blocked> {
    // CHECK: tti.dot_i8 {{.*}} aSigned = false, bSigned = false
    // CHECK-SAME: parent = #[[$MMA]], kWidth = 2
    // CHECK: tti.dot_i8 {{.*}} aSigned = true, bSigned = true
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %a = tt.splat %one : f16 -> tensor<32x32xf16, #dot_operand_a>
    %b = tt.splat %one : f16 -> tensor<32x32xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<32x32xf16, #dot_operand_a> * tensor<32x32xf16, #dot_operand_b> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }
}

// -----

// COM: Without DPAS support the generic tile emulation is kept.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @dot_no_dpas
  tt.func public @dot_no_dpas() -> tensor<32x32xf32, #blocked> {
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %a = tt.splat %one : f16 -> tensor<32x32xf16, #dot_operand_a>
    %b = tt.splat %one : f16 -> tensor<32x32xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<32x32xf16, #dot_operand_a> * tensor<32x32xf16, #dot_operand_b> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }
}
