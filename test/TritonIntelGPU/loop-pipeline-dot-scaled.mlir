// RUN: triton-opt %s -split-input-file -tritonintelgpu-pipeline="num-stages=3" | FileCheck %s --implicit-check-not=ttig.prefetch

// COM: A K loop whose only matmul is a tt.dot_scaled is pipelined like a tt.dot loop: the 2D block
// COM: loads of the A and B operands are prefetched num-stages - 1 iterations ahead (issue #8931).
// COM: The scale operands are not prefetched as dot operands, not even one loaded in the loop with a
// COM: `ttig.block_io` load, as the B scale is here: a scale has a linear layout, not a dot-operand one,
// COM: so its load does not feed the dot as an operand tile (`ttig.prefetch` is the implicit CHECK-NOT
// COM: of the RUN line). This module has no `ttig.support_prefetch_256b`: with it (Xe3P and later),
// COM: the B scale load would be prefetched as an elementwise load instead.

#linear = #ttg.linear<{register = [[8, 0], [16, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [0, 0]], warp = [[0, 0], [0, 0], [32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[16, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [64, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [4, 4], repCluster = [4, 2], A = [32, 32], B = [32, 32], C = [32, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [16, 0], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [64, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_subgroup_matrix_multiply_accumulate_bf8, ttig.support_subgroup_scaled_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func public @dot_scaled_only(
  // CHECK-SAME:      %[[DESC_A:.*]]: !tt.tensordesc<128x64xf8E4M3FN>, %[[DESC_B:.*]]: !tt.tensordesc<128x64xf8E4M3FN>, %[[OFF_M:.*]]: i32, %[[OFF_N:.*]]: i32, %{{.*}}: i32, %[[SCALE_A:.*]]: tensor<128x2xi8, #linear>, %[[SCALE_B_PTR:.*]]: tensor<128x2x!tt.ptr<i8>, #linear{{[0-9]*}}>)
  // COM: Two iterations ahead for each operand before the loop:
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]][%[[OFF_M]], {{.*}}] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN>
  // CHECK:         ttig.descriptor_prefetch %[[DESC_B]][%[[OFF_N]], {{.*}}] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN>
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]][%[[OFF_M]], {{.*}}] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN>
  // CHECK:         ttig.descriptor_prefetch %[[DESC_B]][%[[OFF_N]], {{.*}}] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN>
  // CHECK:         scf.for
  // COM: ... and one of each in every iteration, next to the loads feeding the dot_scaled:
  // CHECK:           ttig.descriptor_prefetch %[[DESC_A]][%[[OFF_M]], {{.*}}] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN>
  // CHECK:           ttig.descriptor_prefetch %[[DESC_B]][%[[OFF_N]], {{.*}}] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN>
  // CHECK-DAG:       %[[A:.*]] = tt.descriptor_load %[[DESC_A]]
  // CHECK-DAG:       tt.descriptor_load %[[DESC_B]]
  // CHECK-DAG:       %[[B:.*]] = tt.trans
  // CHECK-DAG:       %[[SCALE_B:.*]] = tt.load %[[SCALE_B_PTR]] {ttig.block_io = "row_major"}
  // CHECK:           tt.dot_scaled %[[A]] scale %[[SCALE_A]], %[[B]] scale %[[SCALE_B]]
  // CHECK-NOT:       ttig.descriptor_prefetch
  tt.func public @dot_scaled_only(%descA: !tt.tensordesc<128x64xf8E4M3FN>, %descB: !tt.tensordesc<128x64xf8E4M3FN>, %offM: i32, %offN: i32, %K: i32, %scaleA: tensor<128x2xi8, #linear>, %scaleBPtr: tensor<128x2x!tt.ptr<i8>, #linear1>) -> tensor<128x128xf32, #mma> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %acc = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%acc_in = %cst) -> (tensor<128x128xf32, #mma>) : i32 {
      %a = tt.descriptor_load %descA[%offM, %k] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN> -> tensor<128x64xf8E4M3FN, #dot0>
      %bt1 = tt.descriptor_load %descB[%offN, %k] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf8E4M3FN> -> tensor<128x64xf8E4M3FN, #linear_t0>
      %b = tt.trans %bt1 {order = array<i32: 1, 0>} : tensor<128x64xf8E4M3FN, #linear_t0> -> tensor<64x128xf8E4M3FN, #dot1>
      %scaleB = tt.load %scaleBPtr {ttig.block_io = "row_major"} : tensor<128x2x!tt.ptr<i8>, #linear1>
      %d = tt.dot_scaled %a scale %scaleA, %b scale %scaleB, %acc_in lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<128x64xf8E4M3FN, #dot0>, tensor<128x2xi8, #linear> * tensor<64x128xf8E4M3FN, #dot1>, tensor<128x2xi8, #linear1> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    }
    tt.return %acc : tensor<128x128xf32, #mma>
  }
}

// -----

// COM: A bf16 x mxfp4 tt.dot_scaled emulated without block-scaled DPAS: the packed B has a linear layout (the bf16 DPAS
// COM: B layout with each pair of K values merged into a byte), and its load is prefetched like a dot operand, as the
// COM: one of A is. Its scale, also in a linear layout and loaded with a `ttig.block_io` load, is not.

#linear = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [0, 16], [8, 0], [16, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8]], warp = [[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[16, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [64, 0], [0, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 32], order = [1, 0]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func public @emulated_bf16_fp4(
  // CHECK-SAME:      %[[DESC_A:.*]]: !tt.tensordesc<128x64xbf16>, %[[DESC_B:.*]]: !tt.tensordesc<32x128xi8>, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %[[SCALE_B_PTR:.*]]: tensor<128x2x!tt.ptr<i8>, #linear{{[0-9]*}}>)
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         scf.for
  // CHECK:           ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK:           ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK-DAG:       %[[A:.*]] = tt.descriptor_load %[[DESC_A]]
  // CHECK-DAG:       %[[B:.*]] = tt.descriptor_load %[[DESC_B]]
  // CHECK-DAG:       %[[SCALE_B:.*]] = tt.load %[[SCALE_B_PTR]] {ttig.block_io = "row_major"}
  // CHECK:           tt.dot_scaled %[[A]], %[[B]] scale %[[SCALE_B]]
  // CHECK-NOT:       ttig.descriptor_prefetch
  tt.func public @emulated_bf16_fp4(%descA: !tt.tensordesc<128x64xbf16>, %descB: !tt.tensordesc<32x128xi8>, %offM: i32, %offN: i32, %K: i32, %scaleBPtr: tensor<128x2x!tt.ptr<i8>, #linear1>) -> tensor<128x128xf32, #mma> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %acc = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%acc_in = %cst) -> (tensor<128x128xf32, #mma>) : i32 {
      %a = tt.descriptor_load %descA[%offM, %k] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #dot0>
      %b = tt.descriptor_load %descB[%k, %offN] {ttig.block_io = "row_major"} : !tt.tensordesc<32x128xi8> -> tensor<32x128xi8, #linear>
      %scaleB = tt.load %scaleBPtr {ttig.block_io = "row_major"} : tensor<128x2x!tt.ptr<i8>, #linear1>
      %d = tt.dot_scaled %a, %b scale %scaleB, %acc_in lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #dot0> * tensor<32x128xi8, #linear>, tensor<128x2xi8, #linear1> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    }
    tt.return %acc : tensor<128x128xf32, #mma>
  }

  // COM: The same with B loaded in a blocked layout and converted to the linear one.
  // CHECK-LABEL: tt.func public @emulated_bf16_fp4_converted(
  // CHECK-SAME:      %[[DESC_A:.*]]: !tt.tensordesc<128x64xbf16>, %[[DESC_B:.*]]: !tt.tensordesc<32x128xi8>
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         scf.for
  // CHECK:           ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK:           ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:           tt.dot_scaled
  // CHECK-NOT:       ttig.descriptor_prefetch
  tt.func public @emulated_bf16_fp4_converted(%descA: !tt.tensordesc<128x64xbf16>, %descB: !tt.tensordesc<32x128xi8>, %offM: i32, %offN: i32, %K: i32, %scaleBPtr: tensor<128x2x!tt.ptr<i8>, #linear1>) -> tensor<128x128xf32, #mma> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %acc = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%acc_in = %cst) -> (tensor<128x128xf32, #mma>) : i32 {
      %a = tt.descriptor_load %descA[%offM, %k] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #dot0>
      %b0 = tt.descriptor_load %descB[%k, %offN] {ttig.block_io = "row_major"} : !tt.tensordesc<32x128xi8> -> tensor<32x128xi8, #blocked>
      %b = ttg.convert_layout %b0 : tensor<32x128xi8, #blocked> -> tensor<32x128xi8, #linear>
      %scaleB = tt.load %scaleBPtr {ttig.block_io = "row_major"} : tensor<128x2x!tt.ptr<i8>, #linear1>
      %d = tt.dot_scaled %a, %b scale %scaleB, %acc_in lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #dot0> * tensor<32x128xi8, #linear>, tensor<128x2xi8, #linear1> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    }
    tt.return %acc : tensor<128x128xf32, #mma>
  }
}

// -----

// COM: A value in a linear layout is only followed to a tt.dot_scaled: the B of this tt.dot reaches it through a
// COM: conversion to a linear layout, so its load is not prefetched as a dot operand, while A's is.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 32], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], lane = [[0, 2], [0, 4], [0, 8], [0, 16]], warp = [[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func public @dot_through_linear(
  // CHECK-SAME:      %[[DESC_A:.*]]: !tt.tensordesc<128x64xbf16>, %[[DESC_B:.*]]: !tt.tensordesc<64x128xbf16>
  // CHECK-NOT:     ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK-NOT:     ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK-NOT:     ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:         scf.for
  // CHECK-NOT:       ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:           ttig.descriptor_prefetch %[[DESC_A]]
  // CHECK-NOT:       ttig.descriptor_prefetch %[[DESC_B]]
  // CHECK:           tt.dot
  // CHECK-NOT:       ttig.descriptor_prefetch
  tt.func public @dot_through_linear(%descA: !tt.tensordesc<128x64xbf16>, %descB: !tt.tensordesc<64x128xbf16>, %offM: i32, %offN: i32, %K: i32) -> tensor<128x128xf32, #mma> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %acc = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%acc_in = %cst) -> (tensor<128x128xf32, #mma>) : i32 {
      %a = tt.descriptor_load %descA[%offM, %k] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #dot0>
      %bb = tt.descriptor_load %descB[%k, %offN] {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked>
      %bl = ttg.convert_layout %bb : tensor<64x128xbf16, #blocked> -> tensor<64x128xbf16, #linear>
      %b = ttg.convert_layout %bl : tensor<64x128xbf16, #linear> -> tensor<64x128xbf16, #dot1>
      %d = tt.dot %a, %b, %acc_in : tensor<128x64xbf16, #dot0> * tensor<64x128xbf16, #dot1> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    }
    tt.return %acc : tensor<128x128xf32, #mma>
  }
}
