// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s --check-prefix=LOWER

// COM: `ttig.dot_b_load_one_k_step` (the `dot_b_load_one_k_step` kernel option)
// COM: caps the rows of a non-transposed 2D block load of a DPAS B operand at
// COM: the K depth of one DPAS instruction: 16 for f16, 32 for i8, 8 for tf32.

// COM: f16 B without the attribute: two 32-row VNNI loads.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @dot_b_f16_default
  // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @dot_b_f16_default(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x64xf16>
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: The same load with the attribute: four 16-row VNNI loads.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.dot_b_load_one_k_step"} {
  // CHECK-LABEL: @dot_b_f16_one_k_step
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 16, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @dot_b_f16_one_k_step(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x64xf16>
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: A B operand loaded through pointers: the 2D block load the pass makes
// COM: takes one K step as its surface height, as the LLVM lowering tiles it.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.dot_b_load_one_k_step"} {
  // CHECK-LABEL: @dot_b_f16_from_ptr_one_k_step
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 16, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  // LOWER-LABEL: @dot_b_f16_from_ptr_one_k_step
  // LOWER: %[[HEIGHT:.*]] = arith.constant 16 : i32
  // LOWER: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[HEIGHT]], %{{.*}} {row_major}
  tt.func public @dot_b_f16_from_ptr_one_k_step(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x64xf16, #dot1> {
    %pitch = arith.constant dense<64> : tensor<32x1xi32, #dot1>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #dot1}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #dot1}>> -> tensor<32x1xi32, #dot1>
    %j = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x64xi32, #dot1>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #dot1>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #dot1> -> tensor<32x64xi32, #dot1>
    %cb = tt.broadcast %j2 : tensor<1x64xi32, #dot1> -> tensor<32x64xi32, #dot1>
    %off = arith.addi %rb, %cb : tensor<32x64xi32, #dot1>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #dot1>
    %ptrs = tt.addptr %base, %off : tensor<32x64x!tt.ptr<f16>, #dot1>, tensor<32x64xi32, #dot1>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x64x!tt.ptr<f16>, #dot1>
    tt.return %v : tensor<32x64xf16, #dot1>
  }
}

// -----

// COM: An A operand keeps its 32-row loads.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 4], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.dot_b_load_one_k_step"} {
  // CHECK-LABEL: @dot_a_f16_unchanged
  // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @dot_a_f16_unchanged(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major} : !tt.ptr<f16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: A transposed (column-major) B load keeps its 32-row tiles.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.dot_b_load_one_k_step"} {
  // CHECK-LABEL: @dot_b_column_major_unchanged
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 8, tile_height = 32, v_blocks = 1, transpose = true, vnni_transform = false, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @dot_b_column_major_unchanged(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {column_major} : !tt.ptr<f16> -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: i8 B: one K step is 32 rows, so the loads keep their 32 rows.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 32], B = [32, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=4}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.dot_b_load_one_k_step"} {
  // CHECK-LABEL: @dot_b_i8_one_k_step
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 8, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @dot_b_i8_one_k_step(%arg0: !tt.ptr<i8>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major} : !tt.ptr<i8> -> tensor<64x64xi8, #dot1>
    tt.return
  }
}

// -----

// COM: tf32 B: one K step is 8 rows, so the one 32-row load becomes four.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.dot_b_load_one_k_step"} {
  // CHECK-LABEL: @dot_b_tf32_one_k_step
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 16, tile_height = 8, v_blocks = 1, transpose = false, vnni_transform = false, cache_control = Default}
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @dot_b_tf32_one_k_step(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major} : !tt.ptr<f32> -> tensor<32x32xf32, #dot1>
    tt.return
  }
}
