// RUN: env TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefixes=CHECK,DPAS-LAYOUT
// RUN: env TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=1 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefixes=CHECK,ALL-LAYOUT

// COM: Interleaved column/row lane bits do not match 2D block IO's delivery order.
#interleaved = #ttg.linear<{register = [[0, 8], [2, 0], [4, 0]], lane = [[0, 1], [1, 0], [0, 2], [0, 4]], warp = [], block = []}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @descriptor_load_interleaved_lanes
  // CHECK-NOT: triton_gen.2Dblockload
  // CHECK: triton_gen.predicated_load
  // CHECK-NOT: triton_gen.2Dblockload
  // CHECK: llvm.return
  tt.func public @descriptor_load_interleaved_lanes(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<8x16xf16, #interleaved> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c64], [%c64_i64, %c1_i64] : <f16>, <8x16xf16>
    %result = tt.descriptor_load %desc[%c0, %c0] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<8x16xf16> -> tensor<8x16xf16, #interleaved>
    tt.return %result : tensor<8x16xf16, #interleaved>
  }
}

// -----

// Test: MakeTensorDescOp lowers to LLVM struct packing and
// DescriptorLoadOp with dot_op A encoding generates 2D block loads.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_dot_a
  tt.func public @descriptor_load_dot_a(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    // Verify struct packing for MakeTensorDescOp:
    //   struct { i64 shape[2], i64 stride[2], ptr<1> base }
    // CHECK: llvm.insertvalue {{.*}}[0] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK: llvm.insertvalue {{.*}}[1] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK: llvm.insertvalue {{.*}}[2] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK: llvm.insertvalue {{.*}}[3] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK: llvm.insertvalue {{.*}}[4] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // Verify 2D block loads are generated for dot A operand.
    // For DPAS A with f16: tile_height=8, tile_width=16, v_blocks=2.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Descriptor load with NaN padding generates 2D block load + NaN select.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_nan_padding
  tt.func public @descriptor_load_nan_padding(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] {padding = 2 : i32} : <f16>, <64x32xf16>
    // CHECK: triton_gen.2Dblockload
    // CHECK: llvm.select
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major", ttig.desc_padding = 2 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Regression test for rank-reducing descriptor load. The descriptor has
// COM: rank 3 while the load result has rank 2. This used to assert in
// COM: ConvertTritonIntelGPUToLLVM descriptor unpacking.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32,
                   "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_rank_reducing_row_major
  // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
  tt.func public @descriptor_load_rank_reducing_row_major(
      %arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32,
      %arg5: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64

    %desc = tt.make_tensor_descriptor %arg0, [%c1_i32, %arg1, %arg2], [%arg3, %c32_i64, %c1_i64] : <f16>, <1x64x32xf16>
    %load = tt.descriptor_load %desc[%c0_i32, %arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// Test: Descriptor load pre-applies 64-byte alignment compensation when the
// column descriptor index is non-zero. This prevents LLVM CSE from factoring
// out a suboptimal common subexpression across operand loads.

#dpas_align = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_align = #ttg.dot_op<{opIdx = 0, parent = #dpas_align, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_pre_alignment_nonzero_col
  tt.func public @descriptor_load_pre_alignment_nonzero_col(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>

    // Verify base pointer alignment: ptr & ~0x3f (clear lower 6 bits).
    // CHECK: %[[ADDR:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr<1> to i64
    // CHECK: %[[ALIGNED_ADDR:.*]] = llvm.and %[[ADDR]], {{.*}} : i64
    // CHECK: %[[ALIGNED_PTR:.*]] = llvm.inttoptr %[[ALIGNED_ADDR]] : i64 to !llvm.ptr<1>

    // Verify offset extraction and column index adjustment.
    // CHECK: %[[OFFSET_BYTES:.*]] = llvm.and %[[ADDR]], {{.*}} : i64
    // CHECK: %[[OFFSET_I32:.*]] = llvm.trunc %[[OFFSET_BYTES]] : i64 to i32
    // CHECK: %[[MISALIGN_ELEMS:.*]] = llvm.udiv %[[OFFSET_I32]]
    // CHECK: %[[ADJ_BASE_WIDTH:.*]] = llvm.add {{.*}}, %[[OFFSET_I32]]
    // CHECK: %[[ADJ_COL:.*]] = llvm.add %{{.*}}, %[[MISALIGN_ELEMS]]

    // Verify both 2D block loads use the aligned pointer and adjusted width.
    // CHECK: triton_gen.2Dblockload %[[ALIGNED_PTR]], %[[ADJ_BASE_WIDTH]]
    // CHECK: triton_gen.2Dblockload %[[ALIGNED_PTR]], %[[ADJ_BASE_WIDTH]]

    // Both indices are non-zero runtime values, so pre-alignment is applied.
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0_align>
    tt.return
  }
}

// -----

// Test: Descriptor load skips pre-alignment when the column descriptor index
// is a known constant zero. This preserves the natural expression tree that
// LLVM optimizes well (matching the block pointer lowering path).

#dpas_noalign = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0_noalign = #ttg.dot_op<{opIdx = 0, parent = #dpas_noalign, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_no_pre_alignment_zero_col
  tt.func public @descriptor_load_no_pre_alignment_zero_col(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>

    // Column index is constant 0: no pre-alignment should be applied.
    // The base pointer should be passed directly to the 2D block load
    // (alignment handled later by computeAlignedBasePtrWidthAndOffset in
    // TritonGEN lowering). No llvm.inttoptr (alignment) should appear
    // between the base extraction and the 2D block loads.
    // CHECK: %[[BASE:.*]] = llvm.extractvalue {{.*}}[4]
    // CHECK-NOT: llvm.inttoptr
    // CHECK: triton_gen.2Dblockload %[[BASE]]
    // CHECK: triton_gen.2Dblockload %[[BASE]]
    %load = tt.descriptor_load %desc[%arg4, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0_noalign>
    tt.return
  }
}

// -----

// Test: DescriptorLoadOp with dot_op B encoding generates 2D block loads
// with VNNI transform.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_dot_b_vnni
  tt.func public @descriptor_load_dot_b_vnni(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x64xf16>
    // For DPAS B with f16: tile_height=32, tile_width=16, v_blocks=1, vnni_transform=true.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// Test: DescriptorLoadOp with f32 element type and dot_op A encoding.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_f32_dot_a
  tt.func public @descriptor_load_f32_dot_a(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f32>, <64x32xf32>
    // For DPAS A with f32: tile_height=8, tile_width=8, v_blocks=2.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 8, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf32> -> tensor<64x32xf32, #dot0>
    tt.return
  }
}

// -----

// Negative test: Missing ttig.support_2d_block_io attribute should prevent
// 2D block load generation, falling back to scalar gather loads.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @descriptor_load_no_2d_block_io_attr
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @descriptor_load_no_2d_block_io_attr(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.desc_padding = 1 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// Negative test: Blocked encoding (non-DPAS) should prevent 2D block load
// generation, falling back to scalar gather loads.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_blocked_no_block_io
  // DPAS-LAYOUT-NOT: triton_gen.2Dblockload
  // ALL-LAYOUT-COUNT-32: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 1, v_blocks = 1, transpose = false, vnni_transform = false, cache_control = Default}
  tt.func public @descriptor_load_blocked_no_block_io(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #blocked>
    tt.return
  }
}

// -----

// Negative test: Non-contiguous inner stride (stride[1] != 1) should prevent
// 2D block load generation, falling back to scalar gather loads.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_non_unit_inner_stride
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @descriptor_load_non_unit_inner_stride(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c2_i64 = arith.constant 2 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c2_i64] : <f16>, <64x32xf16>
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.desc_padding = 1 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// Negative test: Dynamic (non-constant) inner stride should prevent
// 2D block load generation, falling back to scalar gather loads.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_dynamic_inner_stride
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @descriptor_load_dynamic_inner_stride(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %arg5: i32, %arg6: i32) {
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %arg4] : <f16>, <64x32xf16>
    %load = tt.descriptor_load %desc[%arg5, %arg6] {ttig.desc_padding = 1 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// Test: DescriptorLoadOp feeds into tt.dot, verifying the full matmul pattern.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_matmul
  tt.func public @descriptor_load_matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i64, %arg6: i64) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %C = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas>
    %descA = tt.make_tensor_descriptor %arg0, [%arg2, %arg4], [%arg5, %c1_i64] : <f16>, <64x32xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg4, %arg3], [%arg6, %c1_i64] : <f16>, <32x64xf16>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %A = tt.descriptor_load %descA[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %B = tt.descriptor_load %descB[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #dot1>
    // CHECK-COUNT-8: triton_gen.dpas {{.*}} {pa = f16, pb = f16, rc = 8}
    %D = tt.dot %A, %B, %C, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x64xf16, #dot1> -> tensor<64x64xf32, #dpas>
    %0 = ttg.convert_layout %D : tensor<64x64xf32, #dpas> -> tensor<64x64xf32, #blocked>
    tt.return
  }
}

// -----

// Test: Matmul with a transposed B descriptor load.  B is stored in memory as
// [N, K] row-major (N rows, K contiguous columns).  The load reads the [N, K]
// block and tt.trans makes it tensor<KxN, dot1>.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_column_major_matmul
  tt.func public @descriptor_load_column_major_matmul(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i64, %arg6: i64) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %C = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas>
    // A descriptor: [M=64, K=32] row-major.
    %descA = tt.make_tensor_descriptor %arg0, [%arg2, %arg4], [%arg5, %c1_i64] : <f16>, <64x32xf16>
    // B descriptor: [N=64, K=32] row-major (B stored transposed as N rows, K cols).
    %descB = tt.make_tensor_descriptor %arg1, [%arg3, %arg4], [%arg6, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %A = tt.descriptor_load %descA[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    // Load B as [N=64, K=32] and transpose it to tensor<32x64, dot1>.
    // With opsPerChan = 2 (f16), two elements are packed into i32, so elem_size_in_bits = 32.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, {{.*}}transpose = true, vnni_transform = false, cache_control = Default}
    %bt1 = tt.descriptor_load %descB[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #linear_t0>
    %B = tt.trans %bt1 {order = array<i32: 1, 0>} : tensor<64x32xf16, #linear_t0> -> tensor<32x64xf16, #dot1>
    // CHECK-COUNT-8: triton_gen.dpas {{.*}} {pa = f16, pb = f16, rc = 8}
    %D = tt.dot %A, %B, %C, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x64xf16, #dot1> -> tensor<64x64xf32, #dpas>
    %0 = ttg.convert_layout %D : tensor<64x64xf32, #dpas> -> tensor<64x64xf32, #blocked>
    tt.return
  }
}

// -----

// Test: DescriptorLoadOp transposed by tt.trans generates 2D block loads with
// transpose=true.
// The descriptor holds data row-major (stride-1 on last dim) with shape [N, K].

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_column_major
  tt.func public @descriptor_load_column_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32 {tt.divisibility = 2 : i32}) {
    %c1_i64 = arith.constant 1 : i64
    // Row-major descriptor: shape [N, K], strides [K_stride, 1], block <64x32>.
    // The load produces a transposed result tensor<32x64, dot1>.
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // For a transposed DPAS B f16: should generate transposed 2D block loads.
    // With opsPerChan = 2, two f16 elements are packed into i32 for the transposed
    // block load, hence elem_size_in_bits = 32.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, {{.*}}transpose = true, vnni_transform = false, cache_control = Default}
    %bt2 = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #linear_t0>
    %load = tt.trans %bt2 {order = array<i32: 1, 0>} : tensor<64x32xf16, #linear_t0> -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// Test: DescriptorLoadOp transposed by tt.trans with f32 element type generates
// 2D block loads with transpose=true, for an f32 dot_op B operand where
// opsPerChan = 1 (no VNNI packing is needed).

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=1}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [32, 0], [0, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_column_major_f32
  tt.func public @descriptor_load_column_major_f32(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    // B stored as [N=64, K=32] row-major in memory (N rows, K contiguous cols).
    // The descriptor shape is [N, K]; the surface width reflects K (the fast
    // dimension) and height reflects N.
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f32>, <64x32xf32>
    // For a transposed DPAS B f32: transposed block loads, elem_size = 32.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, {{.*}}transpose = true, vnni_transform = false, cache_control = Default}
    %bt3 = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf32> -> tensor<64x32xf32, #linear_t0>
    %load = tt.trans %bt3 {order = array<i32: 1, 0>} : tensor<64x32xf32, #linear_t0> -> tensor<32x64xf32, #dot1>
    tt.return
  }
}

// -----

// Test: Transposed DescriptorLoadOp with ttig.one_matrix_per_load attribute
// generates transposed 2D block loads with smaller tile_height (16 instead of 32).
// This verifies that the descriptor load path respects the one_matrix_per_load
// attribute, matching the block pointer load behavior.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_column_major_one_matrix_per_load
  tt.func public @descriptor_load_column_major_one_matrix_per_load(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32 {tt.divisibility = 2 : i32}) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x64xf16>
    // With one_matrix_per_load, tile_height should be 16 (not doubled to 32).
    // CHECK-COUNT-8: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 8, tile_height = 16, v_blocks = 1, transpose = true, vnni_transform = false, cache_control = Default}
    %bt4 = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32, ttig.one_matrix_per_load} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #linear_t0>
    %load = tt.trans %bt4 {order = array<i32: 1, 0>} : tensor<32x64xf16, #linear_t0> -> tensor<64x32xf16, #dot1>
    tt.return
  }
}

// -----

// Test: DescriptorLoadOp with row_major block_io attribute and dot_op B encoding
// generates standard (non-transposed) 2D block loads with VNNI transform.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_explicit_row_major
  tt.func public @descriptor_load_explicit_row_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32, %arg5: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x64xf16>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %load = tt.descriptor_load %desc[%arg4, %arg5] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: The blocked layout with threadsPerWarp = [8, 2, 1], order = [1, 2, 0] defines a tile on dimensions 0 and 1.
// COM: However, only dimension 2 is contiguous in memory, so a transposed block load is not legal for this layout.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [8, 2, 1], warpsPerCTA = [64, 1, 1], order = [1, 2, 0]}>
module attributes {"ttg.num-warps" = 64 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @kernel_trans(
  // CHECK: llvm.load
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @kernel_trans(%arg0: !tt.tensordesc<32x2x16xf32>, %idx: i32) -> tensor<32x2x16xf32, #blocked> {
    %0 = tt.descriptor_load %arg0[%idx, %idx, %idx] {ttig.block_io = "row_major"} : !tt.tensordesc<32x2x16xf32> -> tensor<32x2x16xf32, #blocked>
    tt.return %0 : tensor<32x2x16xf32, #blocked>
  }
}

// -----

// COM: Test rank-3 descriptor load lowering to 2D block loads.
// COM: The batch dimension (dim 0) is folded into the base pointer via GEP
// COM: with stride multiplication; inner 2 dims use 2D block loads as usual.

// COM: Rank-3 row-major descriptor load with dot operand A encoding.
// COM: Shape 4x64x32xf16: 4 batch slices * 2 loads per slice = 8 loads.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_rank3_dot_a
  tt.func public @descriptor_load_rank3_dot_a(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %arg6: i32, %arg7: i32, %arg8: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <4x64x32xf16>
    // CHECK-COUNT-8: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %load = tt.descriptor_load %desc[%arg6, %arg7, %arg8] {ttig.block_io = "row_major"} : !tt.tensordesc<4x64x32xf16> -> tensor<4x64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Rank-3 row-major descriptor load with dot operand B encoding.
// COM: Shape 4x32x64xf16: 4 batch slices * 2 loads per slice = 8 loads.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_rank3_dot_b
  tt.func public @descriptor_load_rank3_dot_b(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %arg6: i32, %arg7: i32, %arg8: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <4x32x64xf16>
    // CHECK-COUNT-8: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %load = tt.descriptor_load %desc[%arg6, %arg7, %arg8] {ttig.block_io = "row_major"} : !tt.tensordesc<4x32x64xf16> -> tensor<4x32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: Rank-3 descriptor load transposed by tt.trans. The descriptor has shape
// COM: [2, 64, 32] and the tt.trans result has inner dims transposed: [2, 32, 64].
// COM: Since 2D block IO only supports rank-2 tensors, the lowering falls back
// COM: to the gather path using llvm.getelementptr.
#blocked3d = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
#blocked_t0 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 16, 1], warpsPerCTA = [1, 1, 8], order = [1, 2, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: llvm.func spir_kernelcc @descriptor_load_rank3_column_major(
  // CHECK-NOT: triton_gen.2Dblockload
  // CHECK: llvm.getelementptr
  tt.func public @descriptor_load_rank3_column_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %arg6: i32, %arg7: i32, %arg8: i32) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <2x64x32xf16>
    %bt5 = tt.descriptor_load %desc[%arg6, %arg7, %arg8] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<2x64x32xf16> -> tensor<2x64x32xf16, #blocked_t0>
    %load = tt.trans %bt5 {order = array<i32: 0, 2, 1>} : tensor<2x64x32xf16, #blocked_t0> -> tensor<2x32x64xf16, #blocked3d>
    tt.return
  }
}

// -----

// COM: Rank-3 descriptor load whose lanes leave the row dim open. The two warps
// COM: split dim 1, so its only register base has stride 2, while the batch dim
// COM: owns a unit-stride one. A descriptor can only tile its inner two dims, so
// COM: the row dim stays on dim 1 (one row per message) instead of moving to the
// COM: batch dim, which would drop the load to the gather path.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 2, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_rank3_inner_row_dim
  tt.func public @descriptor_load_rank3_inner_row_dim(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %arg6: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <2x4x16xf16>
    // DPAS-LAYOUT-NOT: triton_gen.2Dblockload
    // ALL-LAYOUT-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 1, v_blocks = 1, transpose = false, vnni_transform = false, cache_control = Default}
    // ALL-LAYOUT-NOT: triton_gen.2Dblockload
    %load = tt.descriptor_load %desc[%arg6, %c0_i32, %c0_i32] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<2x4x16xf16> -> tensor<2x4x16xf16, #blocked>
    tt.return
  }
}

// -----

// COM: Rank-3 descriptor load whose batch dim would give a taller tile (32
// COM: rows) than the inner dim 1 (2 rows). A pointer load takes the batch dim;
// COM: a descriptor can only tile its inner two dims, so it takes dim 1 and
// COM: still lowers to 2D block reads.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @descriptor_load_rank3_taller_batch_dim
  tt.func public @descriptor_load_rank3_taller_batch_dim(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %arg6: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <32x2x128xf16>
    // DPAS-LAYOUT-NOT: triton_gen.2Dblockload
    // ALL-LAYOUT-COUNT-32: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 16, tile_height = 2, v_blocks = 1, transpose = false, vnni_transform = false, cache_control = Default}
    // ALL-LAYOUT-NOT: triton_gen.2Dblockload
    %load = tt.descriptor_load %desc[%arg6, %c0_i32, %c0_i32] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x2x128xf16> -> tensor<32x2x128xf16, #blocked>
    tt.return
  }
}
