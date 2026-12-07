// RUN: triton-opt %s -split-input-file -tritonintelgpu-reduce-variable-liveness=grf-mode=512 -cse | FileCheck %s --check-prefixes=CHECK,SINK
// RUN: triton-opt %s -split-input-file -tritonintelgpu-reduce-variable-liveness="disable-in-loop-sink=true grf-mode=512" -cse | FileCheck %s --check-prefixes=CHECK,NOSINK
// RUN: triton-opt %s -split-input-file -tritonintelgpu-reduce-variable-liveness=grf-mode=512 | FileCheck %s --check-prefix=NOCSE

// COM: grf-mode=512 with no `ttig.grf_register_size` (the 32-byte fallback) gives
// COM: 512 * 32 / 16 = 1024 B/lane at "ttg.threads-per-warp" = 16: the budget the
// COM: peaks quoted below are compared with.

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @matmul_kernel_small_tensor(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @matmul_kernel_small_tensor
    // COM: This test verifies that loads without block_io attribute are rejected by isLoadCandidate.
    %cst = arith.constant dense<0.000000e+00> : tensor<16x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <16x64xf16>
    // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<16x64xf16> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>>
    %1 = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <64x256xf16>
    %2 = tt.descriptor_load %0[%c0_i32, %c0_i32] : !tt.tensordesc<16x64xf16> -> tensor<16x64xf16, #dot0>
    %3 = arith.muli %c64_i32, %c0_i32 : i32
    ttig.descriptor_prefetch %1[%c0_i32, %c0_i32] : !tt.tensordesc<64x256xf16>
    %4:2 = scf.for %arg2 = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%arg3 = %cst, %arg4 = %c0_i32) -> (tensor<16x256xf32, #dpas>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<16x64xf16> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>>
      %7 = arith.addi %arg4, %c64_i32 : i32
      ttig.descriptor_prefetch %1[%7, %c0_i32] : !tt.tensordesc<64x256xf16>
      %8 = tt.descriptor_load %1[%arg4, %c0_i32] : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %9 = tt.dot %2, %8, %arg3, inputPrecision = tf32 : tensor<16x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<16x256xf32, #dpas>
      scf.yield %9, %7 : tensor<16x256xf32, #dpas>, i32
    }
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @matmul_kernel_no_candidate_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @matmul_kernel_no_candidate_load
    // COM: This test checks that loads without block_io attribute are rejected (no candidate loads).
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <128x256xf16>
    // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>>
    %1 = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <256x256xf16>
    %2 = tt.descriptor_load %0[%c0_i32, %c0_i32] : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dot0>
    %3 = arith.muli %c64_i32, %c0_i32 : i32
    ttig.descriptor_prefetch %1[%c0_i32, %c0_i32] : !tt.tensordesc<256x256xf16>
    %4:2 = scf.for %arg2 = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%arg3 = %cst, %arg4 = %c0_i32) -> (tensor<128x256xf32, #dpas>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>>
      %7 = arith.addi %arg4, %c64_i32 : i32
      ttig.descriptor_prefetch %1[%7, %c0_i32] : !tt.tensordesc<256x256xf16>
      %8 = tt.descriptor_load %1[%arg4, %c0_i32] : !tt.tensordesc<256x256xf16> -> tensor<256x256xf16, #dot1>
      %9 = tt.dot %2, %8, %arg3, inputPrecision = tf32 : tensor<128x256xf16, #dot0> * tensor<256x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %9, %7 : tensor<128x256xf32, #dpas>, i32
    }
    tt.return
  }
}


// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32], [0, 64], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [0, 0], [0, 0], [0, 0]], block = []}>
module attributes {ttig.min_sg_size = 16 : i32, ttig.support_bfloat16_conversion, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io, ttig.target_arch = "spir64", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  tt.func @_attn_fwd(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: f32, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    // CHECK-LABEL:   tt.func @_attn_fwd
    // COM: This test checks that the Q matrix load is moved inside the loop for the attention kernel.
    %c8192_i64 = arith.constant 8192 : i64
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 1.44269502 : f32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<512x128xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id z : i32
    %2 = arith.extsi %1 : i32 to i64
    %3 = arith.muli %2, %c8192_i64 : i64
    %4 = tt.addptr %arg0, %3 : !tt.ptr<f16>, i64
    %5 = arith.muli %0, %c128_i32 : i32
    // Q descriptor (row_major)
    %6 = tt.make_tensor_descriptor %4, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <512x128xf16>
    %7 = tt.addptr %arg2, %3 : !tt.ptr<f16>, i64
    // V descriptor (row_major)
    %8 = tt.make_tensor_descriptor %7, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %9 = tt.addptr %arg1, %3 : !tt.ptr<f16>, i64
    // K descriptor (row_major descriptor, transposed with tt.trans after the load)
    %10 = tt.make_tensor_descriptor %9, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %11 = tt.addptr %arg5, %3 : !tt.ptr<f32>, i64
    // Output descriptor (row_major): shape [128, 64], strides [64, 1]
    %12 = tt.make_tensor_descriptor %11, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f32>, <512x128xf32>
    %13 = arith.mulf %arg3, %cst : f32
    // CHECK:      %[[OFFSET0:.*]] = arith.muli {{.*}}, {{.*}} : i32
    // CHECK:      ttig.descriptor_prefetch %{{.*}}[%[[OFFSET0]], %{{.*}}] {{.*}} : !tt.tensordesc<512x128xf16>
    // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<512x128xf16>
    %14 = tt.descriptor_load %6[%5, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %15 = tt.splat %13 : f32 -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %16 = tt.splat %13 : f32 -> tensor<512x128xf32, #mma>
    %17:4 = scf.for %arg6 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg7 = %cst_0, %arg8 = %cst_2, %arg9 = %cst_1, %arg10 = %c0_i32) -> (tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<512x128xf32, #mma>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK:  tt.descriptor_load %{{.*}}[%[[OFFSET0]], %{{.*}}] {{.*}} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>>
      %bt1 = tt.descriptor_load %10[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
      %21 = tt.trans %bt1 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %22 = tt.dot %14, %21, %cst_2, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<512x128xf32, #mma>
      %23 = "tt.reduce"(%22) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.maxnumf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %24 = arith.mulf %23, %15 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %25 = arith.maxnumf %arg9, %24 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %26 = arith.mulf %22, %16 : tensor<512x128xf32, #mma>
      %27 = tt.expand_dims %25 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<512x1xf32, #mma>
      %28 = tt.broadcast %27 : tensor<512x1xf32, #mma> -> tensor<512x128xf32, #mma>
      %29 = arith.subf %26, %28 : tensor<512x128xf32, #mma>
      %30 = math.exp2 %29 : tensor<512x128xf32, #mma>
      %31 = "tt.reduce"(%30) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.addf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %32 = arith.subf %arg9, %25 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %33 = math.exp2 %32 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %34 = arith.mulf %arg7, %33 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %35 = arith.addf %34, %31 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %36 = tt.expand_dims %33 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<512x1xf32, #mma>
      %37 = tt.broadcast %36 : tensor<512x1xf32, #mma> -> tensor<512x128xf32, #mma>
      %38 = arith.mulf %arg8, %37 : tensor<512x128xf32, #mma>
      %39 = tt.descriptor_load %8[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %40 = arith.truncf %30 : tensor<512x128xf32, #mma> to tensor<512x128xf16, #mma>
      %41 = ttg.convert_layout %40 : tensor<512x128xf16, #mma> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %42 = tt.dot %41, %39, %38, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<512x128xf32, #mma>
      %43 = arith.addi %arg10, %c64_i32 : i32
      scf.yield %35, %42, %25, %43 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<512x128xf32, #mma>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>>, i32
    }
    %18 = tt.expand_dims %17#0 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<512x1xf32, #mma>
    %19 = tt.broadcast %18 : tensor<512x1xf32, #mma> -> tensor<512x128xf32, #mma>
    %20 = arith.divf %17#1, %19 : tensor<512x128xf32, #mma>
    tt.descriptor_store %12[%5, %c0_i32], %20 : !tt.tensordesc<512x128xf32>, tensor<512x128xf32, #mma>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS1:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#mma1 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32], [0, 64], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [0, 0], [0, 0], [0, 0]], block = []}>
module attributes {ttig.min_sg_size = 16 : i32, ttig.support_bfloat16_conversion, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io, ttig.target_arch = "spir64", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  tt.func @_attn_fwd_other_use_before_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: f32, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    // CHECK-LABEL:   tt.func @_attn_fwd_other_use_before_loop
    // COM: This test checks that a load is not moved
    // COM: if the data is used by a second user before the loop.
    // COM: The dot result seeds the loop accumulator, so the dot, Q's other user, stays.
    %c8192_i64 = arith.constant 8192 : i64
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 1.44269502 : f32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<512x128xf32, #mma1>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id z : i32
    %2 = arith.extsi %1 : i32 to i64
    %3 = arith.muli %2, %c8192_i64 : i64
    %4 = tt.addptr %arg0, %3 : !tt.ptr<f16>, i64
    %5 = arith.muli %0, %c128_i32 : i32
    // Q descriptor (row_major): original shape [128, 64], strides [64, 1]
    %6 = tt.make_tensor_descriptor %4, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <512x128xf16>
    %7 = tt.addptr %arg2, %3 : !tt.ptr<f16>, i64
    // V descriptor (row_major): original shape [128, 64], strides [64, 1]
    %8 = tt.make_tensor_descriptor %7, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %9 = tt.addptr %arg1, %3 : !tt.ptr<f16>, i64
    // K descriptor (row_major descriptor, transposed with tt.trans after the load)
    // Original col-major: shape [64, 128], strides [1, 64] → transposed row-major: shape [128, 64], strides [64, 1]
    %10 = tt.make_tensor_descriptor %9, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %11 = tt.addptr %arg5, %3 : !tt.ptr<f32>, i64
    // Output descriptor (row_major): shape [128, 64], strides [64, 1]
    %12 = tt.make_tensor_descriptor %11, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f32>, <512x128xf32>
    %13 = arith.mulf %arg3, %cst : f32
    // CHECK-NOT:  ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<512x128xf16>
    // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS1]], kWidth = 1}>>
    %14 = tt.descriptor_load %6[%5, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 1}>>
    %15 = tt.splat %13 : f32 -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
    %16 = tt.splat %13 : f32 -> tensor<512x128xf32, #mma1>
    %bt2 = tt.descriptor_load %10[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
    %100 = tt.trans %bt2 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 2}>>
    %101 = tt.dot %14, %100, %cst_2, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 2}>> -> tensor<512x128xf32, #mma1>
    %17:4 = scf.for %arg6 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg7 = %cst_0, %arg8 = %101, %arg9 = %cst_1, %arg10 = %c0_i32) -> (tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>, tensor<512x128xf32, #mma1>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS1]], kWidth = 1}>>
      %bt3 = tt.descriptor_load %10[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
      %21 = tt.trans %bt3 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 2}>>
      %22 = tt.dot %14, %21, %cst_2, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 2}>> -> tensor<512x128xf32, #mma1>
      %23 = "tt.reduce"(%22) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.maxnumf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma1>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %24 = arith.mulf %23, %15 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %25 = arith.maxnumf %arg9, %24 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %26 = arith.mulf %22, %16 : tensor<512x128xf32, #mma1>
      %27 = tt.expand_dims %25 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>> -> tensor<512x1xf32, #mma1>
      %28 = tt.broadcast %27 : tensor<512x1xf32, #mma1> -> tensor<512x128xf32, #mma1>
      %29 = arith.subf %26, %28 : tensor<512x128xf32, #mma1>
      %30 = math.exp2 %29 : tensor<512x128xf32, #mma1>
      %31 = "tt.reduce"(%30) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.addf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma1>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %32 = arith.subf %arg9, %25 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %33 = math.exp2 %32 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %34 = arith.mulf %arg7, %33 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %35 = arith.addf %34, %31 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>
      %36 = tt.expand_dims %33 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>> -> tensor<512x1xf32, #mma1>
      %37 = tt.broadcast %36 : tensor<512x1xf32, #mma1> -> tensor<512x128xf32, #mma1>
      %38 = arith.mulf %arg8, %37 : tensor<512x128xf32, #mma1>
      %39 = tt.descriptor_load %8[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 2}>>
      %40 = arith.truncf %30 : tensor<512x128xf32, #mma1> to tensor<512x128xf16, #mma1>
      %41 = ttg.convert_layout %40 : tensor<512x128xf16, #mma1> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 1}>>
      %42 = tt.dot %41, %39, %38, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 2}>> -> tensor<512x128xf32, #mma1>
      %43 = arith.addi %arg10, %c64_i32 : i32
      scf.yield %35, %42, %25, %43 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>, tensor<512x128xf32, #mma1>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>>, i32
    }
    %18 = tt.expand_dims %17#0 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma1}>> -> tensor<512x1xf32, #mma1>
    %19 = tt.broadcast %18 : tensor<512x1xf32, #mma1> -> tensor<512x128xf32, #mma1>
    %20 = arith.divf %17#1, %19 : tensor<512x128xf32, #mma1>
    tt.descriptor_store %12[%5, %c0_i32], %20 : !tt.tensordesc<512x128xf32>, tensor<512x128xf32, #mma1>
    tt.return
  }
}


// -----

// CHECK: #[[$DPAS2:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#mma2 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32], [0, 64], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [0, 0], [0, 0], [0, 0]], block = []}>
module attributes {ttig.min_sg_size = 16 : i32, ttig.support_bfloat16_conversion, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io, ttig.target_arch = "spir64", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  tt.func @_attn_fwd_other_use_after_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: f32, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    // CHECK-LABEL:   tt.func @_attn_fwd_other_use_after_loop
    // COM: This test checks that a load is moved inside the loop and after it,
    // COM: if the data is used by a second user after the loop.
    %c8192_i64 = arith.constant 8192 : i64
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 1.44269502 : f32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<512x128xf32, #mma2>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id z : i32
    %2 = arith.extsi %1 : i32 to i64
    %3 = arith.muli %2, %c8192_i64 : i64
    %4 = tt.addptr %arg0, %3 : !tt.ptr<f16>, i64
    %5 = arith.muli %0, %c128_i32 : i32
    // Q descriptor (row_major): original shape [128, 64], strides [64, 1]
    %6 = tt.make_tensor_descriptor %4, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <512x128xf16>
    %7 = tt.addptr %arg2, %3 : !tt.ptr<f16>, i64
    // V descriptor (row_major): original shape [128, 64], strides [64, 1]
    %8 = tt.make_tensor_descriptor %7, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %9 = tt.addptr %arg1, %3 : !tt.ptr<f16>, i64
    // K descriptor (row_major descriptor, transposed with tt.trans after the load)
    %10 = tt.make_tensor_descriptor %9, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %11 = tt.addptr %arg5, %3 : !tt.ptr<f32>, i64
    // Output descriptor (row_major): shape [128, 64], strides [64, 1]
    %12 = tt.make_tensor_descriptor %11, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f32>, <512x128xf32>
    %13 = arith.mulf %arg3, %cst : f32
    // CHECK:      ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<512x128xf16>
    // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<512x128xf16>
    %14 = tt.descriptor_load %6[%5, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 1}>>
    %15 = tt.splat %13 : f32 -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
    %16 = tt.splat %13 : f32 -> tensor<512x128xf32, #mma2>
    %17:4 = scf.for %arg6 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg7 = %cst_0, %arg8 = %cst_2, %arg9 = %cst_1, %arg10 = %c0_i32) -> (tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>, tensor<512x128xf32, #mma2>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS2]], kWidth = 1}>>
      %bt4 = tt.descriptor_load %10[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
      %21 = tt.trans %bt4 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 2}>>
      %22 = tt.dot %14, %21, %cst_2, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 2}>> -> tensor<512x128xf32, #mma2>
      %23 = "tt.reduce"(%22) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.maxnumf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma2>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %24 = arith.mulf %23, %15 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %25 = arith.maxnumf %arg9, %24 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %26 = arith.mulf %22, %16 : tensor<512x128xf32, #mma2>
      %27 = tt.expand_dims %25 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>> -> tensor<512x1xf32, #mma2>
      %28 = tt.broadcast %27 : tensor<512x1xf32, #mma2> -> tensor<512x128xf32, #mma2>
      %29 = arith.subf %26, %28 : tensor<512x128xf32, #mma2>
      %30 = math.exp2 %29 : tensor<512x128xf32, #mma2>
      %31 = "tt.reduce"(%30) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.addf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma2>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %32 = arith.subf %arg9, %25 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %33 = math.exp2 %32 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %34 = arith.mulf %arg7, %33 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %35 = arith.addf %34, %31 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>
      %36 = tt.expand_dims %33 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>> -> tensor<512x1xf32, #mma2>
      %37 = tt.broadcast %36 : tensor<512x1xf32, #mma2> -> tensor<512x128xf32, #mma2>
      %38 = arith.mulf %arg8, %37 : tensor<512x128xf32, #mma2>
      %39 = tt.descriptor_load %8[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 2}>>
      %40 = arith.truncf %30 : tensor<512x128xf32, #mma2> to tensor<512x128xf16, #mma2>
      %41 = ttg.convert_layout %40 : tensor<512x128xf16, #mma2> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 1}>>
      %42 = tt.dot %41, %39, %38, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 2}>> -> tensor<512x128xf32, #mma2>
      %43 = arith.addi %arg10, %c64_i32 : i32
      scf.yield %35, %42, %25, %43 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>, tensor<512x128xf32, #mma2>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>>, i32
    }
    // CHECK:  scf.yield
    // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS2]], kWidth = 1}>>
    %bt5 = tt.descriptor_load %10[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
    %100 = tt.trans %bt5 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 2}>>
    %101 = tt.dot %14, %100, %cst_2, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 2}>> -> tensor<512x128xf32, #mma2>
    tt.descriptor_store %12[%5, %c0_i32], %101 : !tt.tensordesc<512x128xf32>, tensor<512x128xf32, #mma2>
    %18 = tt.expand_dims %17#0 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma2}>> -> tensor<512x1xf32, #mma2>
    %19 = tt.broadcast %18 : tensor<512x1xf32, #mma2> -> tensor<512x128xf32, #mma2>
    %20 = arith.divf %17#1, %19 : tensor<512x128xf32, #mma2>
    tt.descriptor_store %12[%5, %c0_i32], %20 : !tt.tensordesc<512x128xf32>, tensor<512x128xf32, #mma2>
    tt.return
  }
}


// -----

// CHECK: #[[$DPAS3:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#mma3 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32], [0, 64], [32, 0], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 0], [0, 0], [0, 0]], block = []}>
module attributes {ttig.min_sg_size = 16 : i32, ttig.support_bfloat16_conversion, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io, ttig.target_arch = "spir64", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  tt.func @_attn_fwd_with_block_pointers_causal(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: f32, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    // CHECK-LABEL:   tt.func @_attn_fwd_with_block_pointers_causal
    // COM: This test checks that the Q matrix load is moved inside the two loop bodies
    // COM: when it is used by two users in two different loops
    %cst = arith.constant dense<1.000000e+00> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
    %cst_0 = arith.constant dense<0xFF800000> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma3>
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %c16777216_i64 = arith.constant 16777216 : i64
    %c1048576_i64 = arith.constant 1048576 : i64
    %c128_i32 = arith.constant 128 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %c8192_i64 = arith.constant 8192 : i64
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant 1.44269502 : f32
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma3>
    %cst_4 = arith.constant dense<-1.000000e+06> : tensor<128x128xf32, #mma3>
    %0 = tt.get_program_id z : i32
    %1 = tt.get_program_id x : i32
    %2 = tt.get_program_id y : i32
    %3 = arith.extsi %1 : i32 to i64
    %4 = arith.muli %3, %c16777216_i64 : i64
    %5 = arith.extsi %2 : i32 to i64
    %6 = arith.muli %5, %c1048576_i64 : i64
    %7 = arith.addi %4, %6 : i64
    %8 = tt.addptr %arg0, %7 : !tt.ptr<f16>, i64
    %9 = arith.muli %0, %c128_i32 : i32
    // Q descriptor (row_major): original shape [8192, 128], strides [128, 1]
    %10 = tt.make_tensor_descriptor %8, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <128x128xf16>
    %11 = tt.addptr %arg2, %7 : !tt.ptr<f16>, i64
    // V descriptor (row_major): original shape [8192, 128], strides [128, 1]
    %12 = tt.make_tensor_descriptor %11, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <128x128xf16>
    %13 = tt.addptr %arg1, %7 : !tt.ptr<f16>, i64
    // K descriptor (row_major descriptor, transposed with tt.trans after the load)
    // Original col-major: shape [128, 8192], strides [1, 128] → transposed row-major: shape [8192, 128], strides [128, 1]
    %14 = tt.make_tensor_descriptor %13, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <128x128xf16>
    %15 = tt.addptr %arg5, %7 : !tt.ptr<f32>, i64
    // Output descriptor (row_major): shape [8192, 128], strides [128, 1]
    %16 = tt.make_tensor_descriptor %15, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] : <f32>, <128x128xf32>
    %17 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #mma3}>>
    %18 = tt.splat %9 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #mma3}>>
    %19 = arith.addi %18, %17 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #mma3}>>
    %20 = arith.mulf %arg3, %cst_2 : f32
    %21 = tt.descriptor_load %10[%9, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>>
    // CHECK:      ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<128x128xf16>
    // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS3]], kWidth = 1}>>
    %22 = tt.splat %20 : f32 -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
    %23 = tt.splat %20 : f32 -> tensor<128x128xf32, #mma3>
    %24 = arith.cmpi sgt, %9, %c0_i32 : i32
    scf.if %24 {
      ttig.descriptor_prefetch %14[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
      ttig.descriptor_prefetch %12[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
    }
    %27:4 = scf.for %arg6 = %c0_i32 to %9 step %c64_i32 iter_args(%arg7 = %cst, %arg8 = %cst_1, %arg9 = %cst_0, %arg10 = %c0_i32) -> (tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, tensor<128x128xf32, #mma3>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS3]], kWidth = 1}>>
      %44 = arith.subi %9, %c64_i32 : i32
      %45 = arith.cmpi slt, %arg6, %44 : i32
      %next_idx = arith.addi %arg10, %c64_i32 : i32
      scf.if %45 {
        ttig.descriptor_prefetch %14[%next_idx, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
        ttig.descriptor_prefetch %12[%next_idx, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
      }
      %bt6 = tt.descriptor_load %14[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
      %50 = tt.trans %bt6 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>>
      %51 = tt.descriptor_load %12[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>>
      %52 = tt.dot %21, %50, %cst_3, inputPrecision = tf32 : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>> -> tensor<128x128xf32, #mma3>
      %53 = "tt.reduce"(%52) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %72 = arith.maxnumf %arg12, %arg13 : f32
        tt.reduce.return %72 : f32
      }) : (tensor<128x128xf32, #mma3>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %54 = arith.mulf %53, %22 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %55 = arith.maxnumf %arg9, %54 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %56 = arith.mulf %52, %23 : tensor<128x128xf32, #mma3>
      %57 = tt.expand_dims %55 {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>> -> tensor<128x1xf32, #mma3>
      %58 = tt.broadcast %57 : tensor<128x1xf32, #mma3> -> tensor<128x128xf32, #mma3>
      %59 = arith.subf %56, %58 : tensor<128x128xf32, #mma3>
      %60 = math.exp2 %59 : tensor<128x128xf32, #mma3>
      %61 = "tt.reduce"(%60) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %72 = arith.addf %arg12, %arg13 : f32
        tt.reduce.return %72 : f32
      }) : (tensor<128x128xf32, #mma3>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %62 = arith.subf %arg9, %55 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %63 = math.exp2 %62 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %64 = arith.mulf %arg7, %63 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %65 = arith.addf %64, %61 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %66 = tt.expand_dims %63 {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>> -> tensor<128x1xf32, #mma3>
      %67 = tt.broadcast %66 : tensor<128x1xf32, #mma3> -> tensor<128x128xf32, #mma3>
      %68 = arith.mulf %arg8, %67 : tensor<128x128xf32, #mma3>
      %69 = arith.truncf %60 : tensor<128x128xf32, #mma3> to tensor<128x128xf16, #mma3>
      %70 = ttg.convert_layout %69 : tensor<128x128xf16, #mma3> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>>
      %71 = tt.dot %70, %51, %68, inputPrecision = tf32 : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>> -> tensor<128x128xf32, #mma3>
      scf.yield %65, %71, %55, %next_idx : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, tensor<128x128xf32, #mma3>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, i32
    }
    %28 = arith.muli %0, %c128_i32 {tt.divisibility = dense<128> : tensor<1xi32>} : i32
    %29 = arith.addi %0, %c1_i32 : i32
    %30 = arith.muli %29, %c128_i32 : i32
    // Between loops: K and V start at row index %28
    %33 = tt.expand_dims %19 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #mma3}>> -> tensor<128x1xi32, #mma3>
    %34 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #mma3}>>
    %35 = tt.expand_dims %34 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #mma3}>> -> tensor<1x128xi32, #mma3>
    %36 = tt.broadcast %33 : tensor<128x1xi32, #mma3> -> tensor<128x128xi32, #mma3>
    %37 = arith.cmpi slt, %28, %30 : i32
    scf.if %37 {
      ttig.descriptor_prefetch %14[%28, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
      ttig.descriptor_prefetch %12[%28, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
    }
    %40:4 = scf.for %arg6 = %28 to %30 step %c64_i32 iter_args(%arg7 = %27#0, %arg8 = %27#1, %arg9 = %27#2, %arg10 = %28) -> (tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, tensor<128x128xf32, #mma3>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, i32)  : i32 {
      // CHECK:  scf.for
      // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS3]], kWidth = 1}>>
      %44 = arith.subi %30, %c64_i32 : i32
      %45 = arith.cmpi slt, %arg6, %44 : i32
      %next_idx2 = arith.addi %arg10, %c64_i32 : i32
      scf.if %45 {
        ttig.descriptor_prefetch %14[%next_idx2, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
        ttig.descriptor_prefetch %12[%next_idx2, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16>
      }
      %bt7 = tt.descriptor_load %14[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
      %50 = tt.trans %bt7 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>>
      %51 = tt.descriptor_load %12[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>>
      %52 = tt.dot %21, %50, %cst_3, inputPrecision = tf32 : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>> -> tensor<128x128xf32, #mma3>
      %53 = tt.splat %arg6 : i32 -> tensor<1x128xi32, #mma3>
      %54 = arith.addi %53, %35 : tensor<1x128xi32, #mma3>
      %55 = tt.broadcast %54 : tensor<1x128xi32, #mma3> -> tensor<128x128xi32, #mma3>
      %56 = arith.cmpi sge, %36, %55 : tensor<128x128xi32, #mma3>
      %57 = arith.mulf %52, %23 : tensor<128x128xf32, #mma3>
      %58 = arith.select %56, %cst_3, %cst_4 : tensor<128x128xi1, #mma3>, tensor<128x128xf32, #mma3>
      %59 = arith.addf %57, %58 : tensor<128x128xf32, #mma3>
      %60 = "tt.reduce"(%59) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %77 = arith.maxnumf %arg12, %arg13 : f32
        tt.reduce.return %77 : f32
      }) : (tensor<128x128xf32, #mma3>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %61 = arith.maxnumf %arg9, %60 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %62 = tt.expand_dims %61 {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>> -> tensor<128x1xf32, #mma3>
      %63 = tt.broadcast %62 : tensor<128x1xf32, #mma3> -> tensor<128x128xf32, #mma3>
      %64 = arith.subf %59, %63 : tensor<128x128xf32, #mma3>
      %65 = math.exp2 %64 : tensor<128x128xf32, #mma3>
      %66 = "tt.reduce"(%65) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %77 = arith.addf %arg12, %arg13 : f32
        tt.reduce.return %77 : f32
      }) : (tensor<128x128xf32, #mma3>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %67 = arith.subf %arg9, %61 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %68 = math.exp2 %67 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %69 = arith.mulf %arg7, %68 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %70 = arith.addf %69, %66 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>
      %71 = tt.expand_dims %68 {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>> -> tensor<128x1xf32, #mma3>
      %72 = tt.broadcast %71 : tensor<128x1xf32, #mma3> -> tensor<128x128xf32, #mma3>
      %73 = arith.mulf %arg8, %72 : tensor<128x128xf32, #mma3>
      %74 = arith.truncf %65 : tensor<128x128xf32, #mma3> to tensor<128x128xf16, #mma3>
      %75 = ttg.convert_layout %74 : tensor<128x128xf16, #mma3> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>>
      %76 = tt.dot %75, %51, %73, inputPrecision = tf32 : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 2}>> -> tensor<128x128xf32, #mma3>
      scf.yield %70, %76, %61, %next_idx2 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, tensor<128x128xf32, #mma3>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #mma3}>>, i32
    }
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS4:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#mma4 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32], [0, 64], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [0, 0], [0, 0], [0, 0]], block = []}>
module attributes {ttig.min_sg_size = 16 : i32, ttig.support_bfloat16_conversion, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io, ttig.target_arch = "spir64", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  tt.func @_attn_fwd_other_use_in_preceding_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: f32, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    // CHECK-LABEL:   tt.func @_attn_fwd_other_use_in_preceding_loop
    // COM: A single Q load feeds a user nested in a loop that PRECEDES the dot
    // COM: loop. This is the shape of causal attention, where one Q load feeds a
    // COM: dot in each of two sibling loops. The load is still rematerialized
    // COM: inside the dot loop, but the user in the preceding loop must keep
    // COM: using the original load: a copy placed after the dot loop would not
    // COM: dominate it, which used to produce invalid IR ("operand #0 does not
    // COM: dominate this use").
    %c8192_i64 = arith.constant 8192 : i64
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 1.44269502 : f32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<512x128xf32, #mma4>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id z : i32
    %2 = arith.extsi %1 : i32 to i64
    %3 = arith.muli %2, %c8192_i64 : i64
    %4 = tt.addptr %arg0, %3 : !tt.ptr<f16>, i64
    %5 = arith.muli %0, %c128_i32 : i32
    // Q descriptor (row_major)
    %6 = tt.make_tensor_descriptor %4, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <512x128xf16>
    %7 = tt.addptr %arg2, %3 : !tt.ptr<f16>, i64
    // V descriptor (row_major)
    %8 = tt.make_tensor_descriptor %7, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %9 = tt.addptr %arg1, %3 : !tt.ptr<f16>, i64
    // K descriptor (row_major descriptor, transposed with tt.trans after the load)
    %10 = tt.make_tensor_descriptor %9, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <128x128xf16>
    %11 = tt.addptr %arg5, %3 : !tt.ptr<f32>, i64
    // Output descriptor (row_major): shape [128, 64], strides [64, 1]
    %12 = tt.make_tensor_descriptor %11, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f32>, <512x128xf32>
    %13 = arith.mulf %arg3, %cst : f32
    // COM: The preceding loop stores to shared memory; a global store would block the sink.
    %scratch = ttg.local_alloc : () -> !ttg.memdesc<512x128xf32, #shared, #smem, mutable>
    %14 = tt.descriptor_load %6[%5, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<512x128xf16> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>>
    %15 = tt.splat %13 : f32 -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
    %16 = tt.splat %13 : f32 -> tensor<512x128xf32, #mma4>
    // CHECK:      ttig.descriptor_prefetch %{{.*}} : !tt.tensordesc<512x128xf16>
    // COM: The original load is kept, for the user in the preceding loop.
    // CHECK:      %[[ORIG:.*]] = tt.descriptor_load %{{.*}} : !tt.tensordesc<512x128xf16>
    // CHECK:      scf.for
    // CHECK:        ttg.convert_layout %[[ORIG]]
    scf.for %arg11 = %c0_i32 to %c128_i32 step %c64_i32  : i32 {
      %cvt = ttg.convert_layout %14 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>> -> tensor<512x128xf16, #mma4>
      %ext = arith.extf %cvt : tensor<512x128xf16, #mma4> to tensor<512x128xf32, #mma4>
      ttg.local_store %ext, %scratch : tensor<512x128xf32, #mma4> -> !ttg.memdesc<512x128xf32, #shared, #smem, mutable>
    }
    // COM: The dot loop still gets its own copy of the load ...
    // CHECK:      scf.for
    // CHECK:        tt.descriptor_load %{{.*}} : !tt.tensordesc<512x128xf16>
    // COM: ... and no copy is emitted after the loops.
    // CHECK-NOT:  tt.descriptor_load %{{.*}} : !tt.tensordesc<512x128xf16>
    %17:4 = scf.for %arg6 = %c0_i32 to %c128_i32 step %c64_i32 iter_args(%arg7 = %cst_0, %arg8 = %cst_2, %arg9 = %cst_1, %arg10 = %c0_i32) -> (tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>, tensor<512x128xf32, #mma4>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>, i32)  : i32 {
      %bt8 = tt.descriptor_load %10[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #linear_t0>
      %21 = tt.trans %bt8 {order = array<i32: 1, 0>} : tensor<128x128xf16, #linear_t0> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 2}>>
      %22 = tt.dot %14, %21, %cst_2, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 2}>> -> tensor<512x128xf32, #mma4>
      %23 = "tt.reduce"(%22) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.maxnumf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma4>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %24 = arith.mulf %23, %15 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %25 = arith.maxnumf %arg9, %24 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %26 = arith.mulf %22, %16 : tensor<512x128xf32, #mma4>
      %27 = tt.expand_dims %25 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>> -> tensor<512x1xf32, #mma4>
      %28 = tt.broadcast %27 : tensor<512x1xf32, #mma4> -> tensor<512x128xf32, #mma4>
      %29 = arith.subf %26, %28 : tensor<512x128xf32, #mma4>
      %30 = math.exp2 %29 : tensor<512x128xf32, #mma4>
      %31 = "tt.reduce"(%30) <{axis = 1 : i32}> ({
      ^bb0(%arg12: f32, %arg13: f32):
        %45 = arith.addf %arg12, %arg13 : f32
        tt.reduce.return %45 : f32
      }) : (tensor<512x128xf32, #mma4>) -> tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %32 = arith.subf %arg9, %25 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %33 = math.exp2 %32 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %34 = arith.mulf %arg7, %33 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %35 = arith.addf %34, %31 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>
      %36 = tt.expand_dims %33 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>> -> tensor<512x1xf32, #mma4>
      %37 = tt.broadcast %36 : tensor<512x1xf32, #mma4> -> tensor<512x128xf32, #mma4>
      %38 = arith.mulf %arg8, %37 : tensor<512x128xf32, #mma4>
      %39 = tt.descriptor_load %8[%arg10, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x128xf16> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 2}>>
      %40 = arith.truncf %30 : tensor<512x128xf32, #mma4> to tensor<512x128xf16, #mma4>
      %41 = ttg.convert_layout %40 : tensor<512x128xf16, #mma4> -> tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>>
      %42 = tt.dot %41, %39, %38, inputPrecision = tf32 : tensor<512x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 2}>> -> tensor<512x128xf32, #mma4>
      %43 = arith.addi %arg10, %c64_i32 : i32
      scf.yield %35, %42, %25, %43 : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>, tensor<512x128xf32, #mma4>, tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>>, i32
    }
    %18 = tt.expand_dims %17#0 {axis = 1 : i32} : tensor<512xf32, #ttg.slice<{dim = 1, parent = #mma4}>> -> tensor<512x1xf32, #mma4>
    %19 = tt.broadcast %18 : tensor<512x1xf32, #mma4> -> tensor<512x128xf32, #mma4>
    %20 = arith.divf %17#1, %19 : tensor<512x128xf32, #mma4>
    tt.descriptor_store %12[%5, %c0_i32], %20 : !tt.tensordesc<512x128xf32>, tensor<512x128xf32, #mma4>
    tt.return
  }
}

// -----

// COM: One load feeding the A operand of two dots in the same loop must be sunk
// COM: exactly once: the single sunk copy is shared by both dots. `-cse` would
// COM: fold a second clone into the first, so the NOCSE run checks the count. The
// COM: `ttg.local_store` writes shared memory, so it does not block the sink.
#dpas5 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_5 = #ttg.dot_op<{opIdx = 0, parent = #dpas5, kWidth=1}>
#dot1_5 = #ttg.dot_op<{opIdx = 1, parent = #dpas5, kWidth=2}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @shared_load_sunk_once(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @shared_load_sunk_once
    // NOCSE-LABEL:   tt.func @shared_load_sunk_once
    // NOCSE:         scf.for
    // NOCSE:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // NOCSE-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // NOCSE:         scf.yield
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas5>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <256x128xf16>
    %1 = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <128x256xf16>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<256x256xf32, #shared, #smem, mutable>
    // CHECK:      ttig.descriptor_prefetch %{{.*}}[%c0_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    %3 = tt.descriptor_load %0[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dot0_5>
    %4:2 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c128_i32 iter_args(%arg4 = %cst, %arg5 = %c0_i32) -> (tensor<256x256xf32, #dpas5>, i32)  : i32 {
      // CHECK:      scf.for
      // CHECK:      tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
      // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
      %5 = arith.addi %arg5, %c128_i32 : i32
      %6 = tt.descriptor_load %1[%arg5, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dot1_5>
      %7 = tt.dot %3, %6, %arg4, inputPrecision = tf32 : tensor<256x128xf16, #dot0_5> * tensor<128x256xf16, #dot1_5> -> tensor<256x256xf32, #dpas5>
      ttg.local_store %7, %2 : tensor<256x256xf32, #dpas5> -> !ttg.memdesc<256x256xf32, #shared, #smem, mutable>
      %8 = tt.dot %3, %6, %7, inputPrecision = tf32 : tensor<256x128xf16, #dot0_5> * tensor<128x256xf16, #dot1_5> -> tensor<256x256xf32, #dpas5>
      scf.yield %8, %5 : tensor<256x256xf32, #dpas5>, i32
    }
    tt.return
  }
}

// -----

// COM: Two loads of the *same* descriptor at *different* offsets denote two
// COM: different tiles. Each sunk load needs its own prefetch, so the prefetch
// COM: bookkeeping must be keyed on the descriptor *and* the indices, not on the
// COM: descriptor alone.
#dpas5 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_5 = #ttg.dot_op<{opIdx = 0, parent = #dpas5, kWidth=1}>
#dot1_5 = #ttg.dot_op<{opIdx = 1, parent = #dpas5, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @same_desc_two_offsets(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @same_desc_two_offsets
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas5>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <256x128xf16>
    %1 = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <128x256xf16>
    %out = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <256x256xf32>
    // CHECK:      ttig.descriptor_prefetch %[[DESC:.*]][%c0_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:      ttig.descriptor_prefetch %[[DESC]][%c128_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x128xf16>
    %2 = tt.descriptor_load %0[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dot0_5>
    %3 = tt.descriptor_load %0[%c128_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dot0_5>
    %4:2 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c128_i32 iter_args(%arg4 = %cst, %arg5 = %c0_i32) -> (tensor<256x256xf32, #dpas5>, i32)  : i32 {
      // CHECK:      scf.for
      // CHECK:      tt.descriptor_load %{{.*}}[%c0_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x128xf16>
      // CHECK:      tt.descriptor_load %{{.*}}[%c128_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x128xf16>
      %5 = arith.addi %arg5, %c128_i32 : i32
      %6 = tt.descriptor_load %1[%arg5, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dot1_5>
      %7 = tt.dot %2, %6, %arg4, inputPrecision = tf32 : tensor<256x128xf16, #dot0_5> * tensor<128x256xf16, #dot1_5> -> tensor<256x256xf32, #dpas5>
      %8 = tt.dot %3, %6, %7, inputPrecision = tf32 : tensor<256x128xf16, #dot0_5> * tensor<128x256xf16, #dot1_5> -> tensor<256x256xf32, #dpas5>
      scf.yield %8, %5 : tensor<256x256xf32, #dpas5>, i32
    }
    tt.descriptor_store %out[%c0_i32, %c0_i32], %4#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas5>
    tt.return
  }
}

// -----

// COM: One load feeding *both* operands of a single dot (the B operand through an
// COM: in-loop layout conversion). Both operands must end up reading the single
// COM: sunk copy, and the original load must not survive: if only one operand were
// COM: rewired the load would stay live across the loop and the transform would be
// COM: a pure loss (an added load and prefetch for no relief).
#dpas7 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_7 = #ttg.dot_op<{opIdx = 0, parent = #dpas7, kWidth=1}>
#dot1_7 = #ttg.dot_op<{opIdx = 1, parent = #dpas7, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @one_load_feeds_both_operands(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @one_load_feeds_both_operands
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas7>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <256x256xf16>
    %out = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <256x256xf32>
    // CHECK:      ttig.descriptor_prefetch %{{.*}}[%c0_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x256xf16>
    // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<256x256xf16>
    %1 = tt.descriptor_load %0[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x256xf16> -> tensor<256x256xf16, #dot0_7>
    %2:2 = scf.for %arg2 = %c0_i32 to %c128_i32 step %c128_i32 iter_args(%arg3 = %cst, %arg4 = %c0_i32) -> (tensor<256x256xf32, #dpas7>, i32)  : i32 {
      // CHECK:      scf.for
      // CHECK:      %[[SUNK:.*]] = tt.descriptor_load {{.*}} : !tt.tensordesc<256x256xf16>
      // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<256x256xf16>
      // CHECK:      tt.dot
      %3 = arith.addi %arg4, %c128_i32 : i32
      %4 = ttg.convert_layout %1 : tensor<256x256xf16, #dot0_7> -> tensor<256x256xf16, #dot1_7>
      %5 = tt.dot %1, %4, %arg3, inputPrecision = tf32 : tensor<256x256xf16, #dot0_7> * tensor<256x256xf16, #dot1_7> -> tensor<256x256xf32, #dpas7>
      scf.yield %5, %3 : tensor<256x256xf32, #dpas7>, i32
    }
    tt.descriptor_store %out[%c0_i32, %c0_i32], %2#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas7>
    tt.return
  }
}

// -----

// COM: A load with a user nested in a region *inside* the loop (here an `scf.if`
// COM: body) must not be sunk. `moveOperand` only rewires users sitting directly in
// COM: the loop body block, and a copy placed after the loop does not dominate a use
// COM: inside it, so the original load would stay live across the whole loop:
// COM: sinking would add a load and a prefetch and relieve nothing. The user writes
// COM: only shared memory, so the write check does not keep the load in place.
#dpas8 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_8 = #ttg.dot_op<{opIdx = 0, parent = #dpas8, kWidth=1}>
#dot1_8 = #ttg.dot_op<{opIdx = 1, parent = #dpas8, kWidth=2}>
#shared8 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem8 = #ttg.shared_memory
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @nested_use_in_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @nested_use_in_loop
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas8>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <256x128xf16>
    %1 = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <128x256xf16>
    %out = tt.make_tensor_descriptor %arg3, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <256x256xf32>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<256x128xf16, #shared8, #smem8, mutable>
    // CHECK-NOT:  ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:      tt.descriptor_load %{{.*}}[%c0_i32, %c0_i32] {{.*}} : !tt.tensordesc<256x128xf16>
    %3 = tt.descriptor_load %0[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dot0_8>
    %4:2 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c128_i32 iter_args(%arg5 = %cst, %arg6 = %c0_i32) -> (tensor<256x256xf32, #dpas8>, i32)  : i32 {
      // CHECK:      scf.for
      // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
      %5 = arith.addi %arg6, %c128_i32 : i32
      %6 = arith.cmpi slt, %arg6, %c128_i32 : i32
      scf.if %6 {
        ttg.local_store %3, %buf : tensor<256x128xf16, #dot0_8> -> !ttg.memdesc<256x128xf16, #shared8, #smem8, mutable>
      }
      %7 = tt.descriptor_load %1[%arg6, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dot1_8>
      %8 = tt.dot %3, %7, %arg5, inputPrecision = tf32 : tensor<256x128xf16, #dot0_8> * tensor<128x256xf16, #dot1_8> -> tensor<256x256xf32, #dpas8>
      scf.yield %8, %5 : tensor<256x256xf32, #dpas8>, i32
    }
    tt.descriptor_store %out[%c0_i32, %c0_i32], %4#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas8>
    tt.return
  }
}

// -----

// COM: The loop's own ops are under budget but its scf.if body is over; the load
// COM: is sunk only if peakPressure descends into the if.
// CHECK-LABEL: tt.func @loop_pressure_hidden_in_nested_if
#dpas9 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_9 = #ttg.dot_op<{opIdx = 0, parent = #dpas9, kWidth=1}>
#dot1_9 = #ttg.dot_op<{opIdx = 1, parent = #dpas9, kWidth=2}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @loop_pressure_hidden_in_nested_if(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i1) {
    %cst = arith.constant dense<0.000000e+00> : tensor<8x16xf32, #dpas9>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <8x64xf16>
    %1 = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <64x16xf16>
    %2 = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x128xf32>
    // COM: The if stores to shared memory; a global store in the loop would block the sink.
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf32, #shared, #smem, mutable>
    // CHECK:      ttig.descriptor_prefetch %{{.*}}[%c0_i32, %c0_i32] {{.*}} : !tt.tensordesc<8x64xf16>
    // CHECK-NOT:  tt.descriptor_load {{.*}} : !tt.tensordesc<8x64xf16>
    %3 = tt.descriptor_load %0[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<8x64xf16> -> tensor<8x64xf16, #dot0_9>
    %4 = scf.for %arg4 = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%arg5 = %cst) -> (tensor<8x16xf32, #dpas9>) : i32 {
      // CHECK:  scf.for
      // COM: The sunk copy of %3.
      // CHECK:  tt.descriptor_load {{.*}} : !tt.tensordesc<8x64xf16>
      %5 = tt.descriptor_load %1[%c0_i32, %c0_i32] : !tt.tensordesc<64x16xf16> -> tensor<64x16xf16, #dot1_9>
      %6 = tt.dot %3, %5, %arg5, inputPrecision = tf32 : tensor<8x64xf16, #dot0_9> * tensor<64x16xf16, #dot1_9> -> tensor<8x16xf32, #dpas9>
      scf.if %arg3 {
        %7 = tt.descriptor_load %2[%c0_i32, %c0_i32] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked9>
        %8 = tt.descriptor_load %2[%c0_i32, %c0_i32] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked9>
        %9 = arith.addf %7, %8 : tensor<64x128xf32, #blocked9>
        ttg.local_store %9, %buf : tensor<64x128xf32, #blocked9> -> !ttg.memdesc<64x128xf32, #shared, #smem, mutable>
      }
      scf.yield %6 : tensor<8x16xf32, #dpas9>
    }
    tt.return
  }
}

// -----

// COM: Peak 1472 B/lane, above the 1024 B/lane budget, with both kinds of candidate:
// COM: %late is loaded in the loop (the in-loop sink moves it down to its dot), %a
// COM: before it (`moveOperand` prefetches it there and reloads it in the loop).
// COM: disable-in-loop-sink must leave %late in place and change nothing else.
#dpas9 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#dot0_9 = #ttg.dot_op<{opIdx = 0, parent = #dpas9, kWidth = 1}>
#dot1_9 = #ttg.dot_op<{opIdx = 1, parent = #dpas9, kWidth = 2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 0], [0, 0], [0, 0]], block = []}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @in_loop_and_loop_invariant_candidates(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @in_loop_and_loop_invariant_candidates
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas9>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    // CHECK:      %[[DESC_A:.*]] = tt.make_tensor_descriptor %arg0
    // CHECK:      %[[DESC_B:.*]] = tt.make_tensor_descriptor %arg1
    %desc_a = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_b = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_c = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x64xf32>
    // CHECK:      ttig.descriptor_prefetch %[[DESC_B]][%c0_i32, %c0_i32]
    // CHECK-NOT:  tt.descriptor_load
    // CHECK:      scf.for
    // NOSINK-NEXT: tt.descriptor_load %[[DESC_A]]
    // CHECK-NEXT: tt.descriptor_load %[[DESC_B]][%c0_i32, %{{.*}}]
    // CHECK-NEXT: tt.trans
    // CHECK-NEXT: %[[SUNK:.*]] = tt.descriptor_load %[[DESC_B]][%c0_i32, %c0_i32]
    // CHECK-NEXT: %[[CVT:.*]] = ttg.convert_layout %[[SUNK]]
    // CHECK-NEXT: tt.dot %[[CVT]]
    // SINK-NEXT:  tt.descriptor_load %[[DESC_A]]
    // CHECK-NEXT: tt.dot %[[SUNK]]
    %a = tt.descriptor_load %desc_b[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot0_9>
    %r:2 = scf.for %iv = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%acc0 = %cst, %acc1 = %cst) -> (tensor<64x64xf32, #dpas9>, tensor<64x64xf32, #dpas9>) : i32 {
      %late = tt.descriptor_load %desc_a[%iv, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot1_9>
      %bt9 = tt.descriptor_load %desc_b[%c0_i32, %iv] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #linear_t0>
      %b = tt.trans %bt9 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #linear_t0> -> tensor<64x64xbf16, #dot1_9>
      %d0 = tt.dot %a, %b, %acc0, inputPrecision = tf32 : tensor<64x64xbf16, #dot0_9> * tensor<64x64xbf16, #dot1_9> -> tensor<64x64xf32, #dpas9>
      %d1 = tt.dot %a, %late, %acc1, inputPrecision = tf32 : tensor<64x64xbf16, #dot0_9> * tensor<64x64xbf16, #dot1_9> -> tensor<64x64xf32, #dpas9>
      scf.yield %d0, %d1 : tensor<64x64xf32, #dpas9>, tensor<64x64xf32, #dpas9>
    }
    tt.descriptor_store %desc_c[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<64x64xf32>, tensor<64x64xf32, #dpas9>
    tt.descriptor_store %desc_c[%c64_i32, %c0_i32], %r#1 : !tt.tensordesc<64x64xf32>, tensor<64x64xf32, #dpas9>
    tt.return
  }
}

// -----

// COM: The range %late's sink would remove, [%late, %d), peaks in the scf.if's
// COM: else branch, which yields its sum (a store would block the sink). Every
// COM: top-level point is under the 1024 B/lane budget, the branch is over: sink.
#dpas10 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#dot0_10 = #ttg.dot_op<{opIdx = 0, parent = #dpas10, kWidth = 1}>
#dot1_10 = #ttg.dot_op<{opIdx = 1, parent = #dpas10, kWidth = 2}>
#blocked10 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @in_loop_sink_sees_region_peak_in_range(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i1) {
    // CHECK-LABEL:   tt.func @in_loop_sink_sees_region_peak_in_range
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas10>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    // CHECK:      %[[DESC_A:.*]] = tt.make_tensor_descriptor %arg0
    // CHECK:      %[[DESC_B:.*]] = tt.make_tensor_descriptor %arg1
    %desc_a = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_b = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_c = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x128xf32>
    %desc_d = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x64xf32>
    %desc_s = tt.make_tensor_descriptor %arg2, [%c0_i32], [%c0_i64] : <f32>, <64xf32>
    // CHECK:      scf.for
    // NOSINK-NEXT: tt.descriptor_load %[[DESC_B]]
    // CHECK-NEXT: scf.if
    // CHECK:      tt.descriptor_load %[[DESC_A]]
    // SINK-NEXT:  tt.descriptor_load %[[DESC_B]]
    // CHECK-NEXT: tt.dot
    %r:2 = scf.for %iv = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%acc = %cst, %sacc = %cst_0) -> (tensor<64x64xf32, #dpas10>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>) : i32 {
      %late = tt.descriptor_load %desc_b[%c0_i32, %iv] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot1_10>
      %s = scf.if %arg3 -> (tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>) {
        scf.yield %sacc : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>
      } else {
        %x = tt.descriptor_load %desc_c[%iv, %c0_i32] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked10>
        %y = tt.descriptor_load %desc_c[%c0_i32, %iv] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked10>
        %z = arith.addf %x, %y : tensor<64x128xf32, #blocked10>
        %sum = "tt.reduce"(%z) <{axis = 1 : i32}> ({
        ^bb0(%lhs: f32, %rhs: f32):
          %add = arith.addf %lhs, %rhs : f32
          tt.reduce.return %add : f32
        }) : (tensor<64x128xf32, #blocked10>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>
        scf.yield %sum : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>
      }
      %a = tt.descriptor_load %desc_a[%iv, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot0_10>
      %d = tt.dot %a, %late, %acc, inputPrecision = tf32 : tensor<64x64xbf16, #dot0_10> * tensor<64x64xbf16, #dot1_10> -> tensor<64x64xf32, #dpas10>
      scf.yield %d, %s : tensor<64x64xf32, #dpas10>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>
    }
    tt.descriptor_store %desc_d[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<64x64xf32>, tensor<64x64xf32, #dpas10>
    tt.descriptor_store %desc_s[%c0_i32], %r#1 : !tt.tensordesc<64xf32>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked10}>>
    tt.return
  }
}

// -----

// COM: The same hot scf.if, now %late's first use: the sink stops before it, so
// COM: its peak is outside the range and %late stays. The addi keeps the
// COM: range non-empty (a load right before its first use is skipped); %s#1
// COM: keeps the in-if use alive through RVL's dead-op cleanup.
#dpas11 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#dot0_11 = #ttg.dot_op<{opIdx = 0, parent = #dpas11, kWidth = 1}>
#dot1_11 = #ttg.dot_op<{opIdx = 1, parent = #dpas11, kWidth = 2}>
#blocked11 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @in_loop_sink_ignores_region_peak_past_first_use(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i1) {
    // CHECK-LABEL:   tt.func @in_loop_sink_ignores_region_peak_past_first_use
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas11>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %desc_a = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_b = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_c = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x128xf32>
    %desc_d = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x64xf32>
    %desc_s = tt.make_tensor_descriptor %arg2, [%c0_i32], [%c0_i64] : <f32>, <64xf32>
    // CHECK:      scf.for
    // CHECK-NEXT: tt.descriptor_load
    // CHECK-NEXT: arith.addi
    // CHECK-NEXT: scf.if
    %r:2 = scf.for %iv = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%acc = %cst, %sacc = %cst_0) -> (tensor<64x64xf32, #dpas11>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>) : i32 {
      %late = tt.descriptor_load %desc_b[%c0_i32, %iv] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot1_11>
      %next = arith.addi %iv, %c64_i32 : i32
      %s:2 = scf.if %arg3 -> (tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>, tensor<64x64xbf16, #dot1_11>) {
        %x = tt.descriptor_load %desc_c[%iv, %c0_i32] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked11>
        %y = tt.descriptor_load %desc_c[%c0_i32, %iv] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked11>
        %z = arith.addf %x, %y : tensor<64x128xf32, #blocked11>
        %sum = "tt.reduce"(%z) <{axis = 1 : i32}> ({
        ^bb0(%lhs: f32, %rhs: f32):
          %add = arith.addf %lhs, %rhs : f32
          tt.reduce.return %add : f32
        }) : (tensor<64x128xf32, #blocked11>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>
        %u = arith.negf %late : tensor<64x64xbf16, #dot1_11>
        scf.yield %sum, %u : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>, tensor<64x64xbf16, #dot1_11>
      } else {
        scf.yield %sacc, %late : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>, tensor<64x64xbf16, #dot1_11>
      }
      %a = tt.descriptor_load %desc_a[%next, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot0_11>
      %d = tt.dot %a, %s#1, %acc, inputPrecision = tf32 : tensor<64x64xbf16, #dot0_11> * tensor<64x64xbf16, #dot1_11> -> tensor<64x64xf32, #dpas11>
      scf.yield %d, %s#0 : tensor<64x64xf32, #dpas11>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>
    }
    tt.descriptor_store %desc_d[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<64x64xf32>, tensor<64x64xf32, #dpas11>
    tt.descriptor_store %desc_s[%c0_i32], %r#1 : !tt.tensordesc<64xf32>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked11}>>
    tt.return
  }
}

// -----

// COM: Each case below loads a dot operand before the loop. A global write in the
// COM: loop, or between the load and the loop, may change that tile, so the load
// COM: stays: no prefetch, no copy. So does a barrier that orders global memory
// COM: (@global_read_barrier_in_loop). Controls where the sink fires:
// COM: @split_barriers_in_loop, @barriers_without_global_effect_in_loop and
// COM: @store_after_loop_use_after; @store_between_operand_loads sinks only B.

// COM: In-place store to the A tile inside the loop, after the dot.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_in_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @store_in_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: @store_in_loop plus split barriers: skipping them must not skip the store.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_in_loop_with_split_barriers(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @store_in_loop_with_split_barriers(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %bar = triton_gen.split_barrier_arrive
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
      triton_gen.split_barrier_wait %bar
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: Store to the A tile between the load and the loop.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_before_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @store_before_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_store {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: A plain tt.store through a second pointer argument that may alias %a.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @plain_store_in_loop_other_arg(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %a2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @plain_store_in_loop_other_arg(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %one = arith.constant 1.000000e+00 : f16
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      tt.store %a2, %one : !tt.ptr<f16>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: No store: only a ttg.barrier all, which orders global writes, precedes the loop.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @barrier_before_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @barrier_before_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         ttg.barrier
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    ttg.barrier all
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: The store sits in a region nested in the loop body.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_in_nested_region_in_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1) {
    // CHECK-LABEL: tt.func @store_in_nested_region_in_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      scf.if %cond {
        tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
      }
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: An scf.if holding the loop stores to the A tile before it: the write is on
// COM: the load-to-loop path but not in the loop's block.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_in_region_holding_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1) {
    // CHECK-LABEL: tt.func @store_in_region_holding_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.if
    // CHECK:         tt.descriptor_store {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %res = scf.if %cond -> (tensor<256x256xf32, #dpas>) {
      tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
      %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
        %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
        %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
        %kn = arith.addi %k, %c128_i32 : i32
        scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
      }
      scf.yield %r#0 : tensor<256x256xf32, #dpas>
    } else {
      scf.yield %acc0 : tensor<256x256xf32, #dpas>
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %res : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: The dot loop is nested in an outer loop that stores to the A tile after the
// COM: inner loop: from the second outer iteration on, that store runs between the
// COM: load and every copy the move would place in the inner loop.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_after_loop_in_enclosing_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @store_after_loop_in_enclosing_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    scf.for %o = %c0_i32 to %c256_i32 step %c128_i32 : i32 {
      %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
        %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
        %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
        %kn = arith.addi %k, %c128_i32 : i32
        scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
      }
      tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
      tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
    }
    tt.return
  }
}

// -----

// COM: Control: split barriers, which the pipeliner adds with use_barrier=True, do
// COM: not count as writes, so the sink still fires.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @split_barriers_in_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @split_barriers_in_loop(
    // CHECK:         ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK:         triton_gen.split_barrier_arrive
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    // CHECK:         triton_gen.split_barrier_wait
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %bar = triton_gen.split_barrier_arrive
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      triton_gen.split_barrier_wait %bar
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: Control: barriers that order only shared memory do not count.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @barriers_without_global_effect_in_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @barriers_without_global_effect_in_loop(
    // CHECK:         ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK:         ttg.barrier none
    // CHECK:         ttg.barrier local{{$}}
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      ttg.barrier none
      ttg.barrier local
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: A barrier with global_read makes the reads before it complete before other
// COM: threads pass it, so it orders them before those threads' later writes: the
// COM: A load stays before the loop.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @global_read_barrier_in_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @global_read_barrier_in_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK:         ttg.barrier local|global_read
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      ttg.barrier local|global_read
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: Control: the store comes after the loop and after the post-loop copy, so the
// COM: sink still fires and the post-loop dot reads that copy.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_after_loop_use_after(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @store_after_loop_use_after(
    // CHECK:         ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.for
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         scf.yield
    // CHECK:         %[[COPY:.*]] = tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_store {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot %[[COPY]],
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %ones = arith.constant dense<1.000000e+00> : tensor<256x128xf16, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %tb = tt.descriptor_load %db[%k, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    %tb2 = tt.descriptor_load %db[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
    tt.descriptor_store %da[%c0_i32, %c0_i32], %ones : !tt.tensordesc<256x128xf16>, tensor<256x128xf16, #dpas>
    %e = tt.dot %ta, %tb2, %r#0, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %e : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: Two pre-loop loads with a store between them: the check is per load, so the
// COM: A load (before the store) stays in place while the B load (after it) is sunk.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @store_between_operand_loads(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @store_between_operand_loads(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_store {{.*}} : !tt.tensordesc<256x256xf32>
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<128x256xf16>
    // CHECK:         ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<128x256xf16>
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<128x256xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<128x256xf16>
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x128xf16>
    // CHECK:         tt.dot
    %acc0 = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c256_i64 = arith.constant 256 : i64
    %da = tt.make_tensor_descriptor %a, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <256x128xf16>
    %db = tt.make_tensor_descriptor %b, [%c128_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <128x256xf16>
    %dc = tt.make_tensor_descriptor %c, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : <f32>, <256x256xf32>
    %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x128xf16> -> tensor<256x128xf16, #dotA>
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %acc0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    %tb = tt.descriptor_load %db[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<128x256xf16> -> tensor<128x256xf16, #dotB>
    %r:2 = scf.for %iv = %c0_i32 to %c256_i32 step %c128_i32 iter_args(%acc = %acc0, %k = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %d = tt.dot %ta, %tb, %acc, inputPrecision = tf32 : tensor<256x128xf16, #dotA> * tensor<128x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      %kn = arith.addi %k, %c128_i32 : i32
      scf.yield %d, %kn : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: @one_load_feeds_both_operands with a store in the loop: the load is checked
// COM: once for both operands, and neither operand may read an in-loop copy.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @one_load_feeds_both_operands_store_in_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: tt.func @one_load_feeds_both_operands_store_in_loop(
    // CHECK-NOT:     ttig.descriptor_prefetch {{.*}} : !tt.tensordesc<256x256xf16>
    // CHECK:         tt.descriptor_load {{.*}} : !tt.tensordesc<256x256xf16>
    // CHECK:         scf.for
    // CHECK-NOT:     tt.descriptor_load {{.*}} : !tt.tensordesc<256x256xf16>
    // CHECK:         tt.dot
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #dpas>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f16>, <256x256xf16>
    %out = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <256x256xf32>
    %1 = tt.descriptor_load %0[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<256x256xf16> -> tensor<256x256xf16, #dotA>
    %2:2 = scf.for %arg2 = %c0_i32 to %c128_i32 step %c128_i32 iter_args(%arg3 = %cst, %arg4 = %c0_i32) -> (tensor<256x256xf32, #dpas>, i32)  : i32 {
      %3 = arith.addi %arg4, %c128_i32 : i32
      %4 = ttg.convert_layout %1 : tensor<256x256xf16, #dotA> -> tensor<256x256xf16, #dotB>
      %5 = tt.dot %1, %4, %arg3, inputPrecision = tf32 : tensor<256x256xf16, #dotA> * tensor<256x256xf16, #dotB> -> tensor<256x256xf32, #dpas>
      tt.descriptor_store %out[%c0_i32, %c0_i32], %5 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
      scf.yield %5, %3 : tensor<256x256xf32, #dpas>, i32
    }
    tt.descriptor_store %out[%c0_i32, %c0_i32], %2#0 : !tt.tensordesc<256x256xf32>, tensor<256x256xf32, #dpas>
    tt.return
  }
}

// -----

// COM: As @in_loop_and_loop_invariant_candidates, with %a transposed after its load
// COM: and %b not: `moveOperand` reloads %a in the loop together with its tt.trans.
#dpas9 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#dot0_9 = #ttg.dot_op<{opIdx = 0, parent = #dpas9, kWidth = 1}>
#dot1_9 = #ttg.dot_op<{opIdx = 1, parent = #dpas9, kWidth = 2}>
#linear_a = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 8], [0, 16], [0, 32]], block = []}>
module attributes {ttig.support_2d_block_io, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @loop_invariant_transposed_candidate(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL:   tt.func @loop_invariant_transposed_candidate
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas9>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    // CHECK:      %[[DESC_A:.*]] = tt.make_tensor_descriptor %arg0
    // CHECK:      %[[DESC_B:.*]] = tt.make_tensor_descriptor %arg1
    %desc_a = tt.make_tensor_descriptor %arg0, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_b = tt.make_tensor_descriptor %arg1, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <bf16>, <64x64xbf16>
    %desc_c = tt.make_tensor_descriptor %arg2, [%c0_i32, %c0_i32], [%c0_i64, %c0_i64] : <f32>, <64x64xf32>
    // CHECK:      ttig.descriptor_prefetch %[[DESC_B]][%c0_i32, %c0_i32]
    // CHECK-NOT:  tt.descriptor_load
    // CHECK:      scf.for
    // NOSINK-NEXT: tt.descriptor_load %[[DESC_A]]
    // CHECK-NEXT: tt.descriptor_load %[[DESC_B]][%c0_i32, %{{.*}}]
    // CHECK-NEXT: %[[SUNK:.*]] = tt.descriptor_load %[[DESC_B]][%c0_i32, %c0_i32]
    // CHECK-NEXT: %[[SUNK_T:.*]] = tt.trans %[[SUNK]]
    // CHECK-NEXT: %[[CVT:.*]] = ttg.convert_layout %[[SUNK_T]]
    // CHECK-NEXT: tt.dot %[[CVT]]
    // SINK-NEXT:  tt.descriptor_load %[[DESC_A]]
    // CHECK-NEXT: tt.dot %[[SUNK_T]]
    %a_l = tt.descriptor_load %desc_b[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #linear_a>
    %a = tt.trans %a_l {order = array<i32: 1, 0>} : tensor<64x64xbf16, #linear_a> -> tensor<64x64xbf16, #dot0_9>
    %r:2 = scf.for %iv = %c0_i32 to %c64_i32 step %c64_i32 iter_args(%acc0 = %cst, %acc1 = %cst) -> (tensor<64x64xf32, #dpas9>, tensor<64x64xf32, #dpas9>) : i32 {
      %late = tt.descriptor_load %desc_a[%iv, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot1_9>
      %b = tt.descriptor_load %desc_b[%c0_i32, %iv] {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #dot1_9>
      %d0 = tt.dot %a, %b, %acc0, inputPrecision = tf32 : tensor<64x64xbf16, #dot0_9> * tensor<64x64xbf16, #dot1_9> -> tensor<64x64xf32, #dpas9>
      %d1 = tt.dot %a, %late, %acc1, inputPrecision = tf32 : tensor<64x64xbf16, #dot0_9> * tensor<64x64xbf16, #dot1_9> -> tensor<64x64xf32, #dpas9>
      scf.yield %d0, %d1 : tensor<64x64xf32, #dpas9>, tensor<64x64xf32, #dpas9>
    }
    tt.descriptor_store %desc_c[%c0_i32, %c0_i32], %r#0 : !tt.tensordesc<64x64xf32>, tensor<64x64xf32, #dpas9>
    tt.descriptor_store %desc_c[%c64_i32, %c0_i32], %r#1 : !tt.tensordesc<64x64xf32>, tensor<64x64xf32, #dpas9>
    tt.return
  }
}
