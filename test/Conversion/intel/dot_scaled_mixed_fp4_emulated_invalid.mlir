// RUN: not --crash triton-opt %s --convert-triton-intel-gpu-to-llvm 2>&1 | FileCheck %s

// COM: The lowering of an emulated bf16 x mxfp4 tt.dot_scaled decodes the bytes of B in the order of the layout that
// COM: AccelerateMatmul gives the packed operand. Here the first two register bases of that layout are swapped.
// CHECK: emulated mixed mxfp4 dot: the B operand does not have the packed 16-bit operand layout
#linear = #ttg.linear<{register = [[2, 0], [1, 0], [4, 0], [0, 16], [8, 0], [16, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8]], warp = [[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[16, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [64, 0], [0, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  tt.func public @b_in_another_layout(%a: tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %b: tensor<32x128xi8, #linear>, %sb: tensor<128x2xi8, #linear1>, %c: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %d = tt.dot_scaled %a, %b scale %sb, %c lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x128xi8, #linear>, tensor<128x2xi8, #linear1> -> tensor<128x128xf32, #mma>
    tt.return %d : tensor<128x128xf32, #mma>
  }
}
