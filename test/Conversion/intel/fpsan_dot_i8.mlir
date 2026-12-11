// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s

// COM: The FPSan byte dot is an int8 DPAS with an i32 accumulator. A and B choose their signedness independently.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 32], B = [32, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: llvm.func spir_kernelcc @dot_i8_signed
  tt.func public @dot_i8_signed(%a: tensor<8x32xi8, #dot_a>, %b: tensor<32x16xi8, #dot_b>, %c: tensor<8x16xi32, #mma>) -> tensor<8x16xi32, #mma> {
    // CHECK: triton_gen.dpas {{.*}} {pa = i8, pb = i8, rc = 8}
    %d = tti.dot_i8 %a, %b, %c, aSigned = true, bSigned = true : tensor<8x32xi8, #dot_a> * tensor<32x16xi8, #dot_b> -> tensor<8x16xi32, #mma>
    tt.return %d : tensor<8x16xi32, #mma>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @dot_i8_mixed
  tt.func public @dot_i8_mixed(%a: tensor<8x32xi8, #dot_a>, %b: tensor<32x16xi8, #dot_b>, %c: tensor<8x16xi32, #mma>) -> tensor<8x16xi32, #mma> {
    // CHECK: triton_gen.dpas {{.*}} {pa = u8, pb = i8, rc = 8}
    %d = tti.dot_i8 %a, %b, %c, aSigned = false, bSigned = true : tensor<8x32xi8, #dot_a> * tensor<32x16xi8, #dot_b> -> tensor<8x16xi32, #mma>
    tt.return %d : tensor<8x16xi32, #mma>
  }
}
