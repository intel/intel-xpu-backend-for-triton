// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s --implicit-check-not=tt.descriptor_load --implicit-check-not=tt.trans

// COM: Descriptor-based load with block_io attribute should be converted to
// COM: ttig.2d_block_load with surface params from make_tensor_descriptor.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @tensor_descriptor_load
  tt.func @tensor_descriptor_load(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.extract_desc
    // CHECK: %[[ELEM_BYTES:.*]] = arith.constant 2 : i32
    // CHECK: %[[WIDTH:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: %[[BW:.*]] = arith.muli %[[WIDTH]], %[[ELEM_BYTES]]
    // CHECK: %[[HEIGHT:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: %[[STRIDE:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: %[[BP:.*]] = arith.muli %[[STRIDE]], %[[ELEM_BYTES]]
    // CHECK: ttig.2d_block_load %{{.*}}, %[[BW]], %[[HEIGHT]], %[[BP]][%{{.*}}, %{{.*}}] {row_major}
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: A descriptor load transposed by tt.trans folds into a column_major
// COM: ttig.2d_block_load, which tells the LLVM lowering to use transposed block
// COM: reads. Surface params are the same as row_major (they describe physical
// COM: memory layout).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_column_major
  tt.func @descriptor_load_column_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) -> tensor<32x64xf16, #dot1> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.extract_desc
    // CHECK: %[[ELEM_BYTES:.*]] = arith.constant 2 : i32
    // CHECK: %[[WIDTH:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: %[[BW:.*]] = arith.muli %[[WIDTH]], %[[ELEM_BYTES]]
    // CHECK: %[[HEIGHT:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: %[[STRIDE:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: %[[BP:.*]] = arith.muli %[[STRIDE]], %[[ELEM_BYTES]]
    // CHECK: ttig.2d_block_load %{{.*}}, %[[BW]], %[[HEIGHT]], %[[BP]][%{{.*}}, %{{.*}}] {column_major}
    %bt1 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #linear_t0>
    %0 = tt.trans %bt1 {order = array<i32: 1, 0>} : tensor<64x32xf16, #linear_t0> -> tensor<32x64xf16, #dot1>
    tt.return %0 : tensor<32x64xf16, #dot1>
  }
}

// -----

// COM: Descriptor load with NaN padding. The pass sets the pad_nan attribute
// COM: on the ttig.2d_block_load op so the LLVM lowering builds boundary
// COM: masks and fills out-of-bounds elements with NaN.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pad_nan
  tt.func @descriptor_load_pad_nan(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] {padding = 2 : i32} : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    // CHECK-SAME: {row_major, pad_nan}
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major", ttig.desc_padding = 2 : i32} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: 3D descriptor load with batch dimension. The leading batch index should
// COM: be folded into the base pointer via tt.addptr, and the inner-2 dims
// COM: produce the 2D block load surface params.
// COM: The result layout also spans the batch dim, so the op must additionally
// COM: carry that dim's real stride in `batch_strides` — the surface params
// COM: describe a single tile plane and cannot express it (issue #7882).
// COM: Because the descriptor rank is > 2 the op also carries one `batch_offsets`
// COM: and one `batch_shapes` entry per descriptor batch dim, to bound-check the
// COM: batch axis (issue #7922).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_batch
  tt.func @descriptor_load_batch(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %batch_idx: i32) -> tensor<2x64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <2x64x32xf16>
    // CHECK: %[[SHAPE0:.*]] = ttig.extract_desc %{{.*}}[0] : <2x64x32xf16> -> i64
    // CHECK: %[[STRIDE0:.*]] = ttig.extract_desc %{{.*}}[3] : <2x64x32xf16> -> i64
    // CHECK: %[[BATCH_EXT:.*]] = arith.extsi %arg6 : i32 to i64
    // CHECK: %[[BATCH_OFF:.*]] = arith.muli %[[BATCH_EXT]], %[[STRIDE0]]
    // CHECK: %[[ADJ_PTR:.*]] = tt.addptr %{{.*}}, %[[BATCH_OFF]]
    // CHECK: %[[SHAPE0_I32:.*]] = arith.trunci %[[SHAPE0]] : i64 to i32
    // CHECK: ttig.2d_block_load %[[ADJ_PTR]]
    // CHECK-SAME: batch_strides{{\[}}%[[STRIDE0]]{{\]}}
    // CHECK-SAME: batch_offsets{{\[}}%arg6{{\]}}
    // CHECK-SAME: batch_shapes{{\[}}%[[SHAPE0_I32]]{{\]}}
    // CHECK-SAME: {row_major}
    %0 = tt.descriptor_load %desc[%batch_idx, %c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<2x64x32xf16> -> tensor<2x64x32xf16, #dot0>
    tt.return %0 : tensor<2x64x32xf16, #dot0>
  }
}

// -----

// COM: 3D descriptor load transposed by tt.trans. The fold swaps only the inner
// COM: two dims (<2x64x32> -> <2x32x64>), so the
// COM: batch dim is still leading and still needs its own stride, plus its own
// COM: `batch_offsets`/`batch_shapes` entry (issue #7922).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
#linear_t0 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 32, 0], [1, 0, 0]], lane = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0]], warp = [[0, 16, 0], [0, 0, 0], [0, 0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_batch_column_major
  tt.func @descriptor_load_batch_column_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %batch_idx: i32) -> tensor<2x32x64xf16, #dot1> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <2x64x32xf16>
    // CHECK: %[[SHAPE0:.*]] = ttig.extract_desc %{{.*}}[0] : <2x64x32xf16> -> i64
    // CHECK: %[[STRIDE0:.*]] = ttig.extract_desc %{{.*}}[3] : <2x64x32xf16> -> i64
    // CHECK: %[[BATCH_EXT:.*]] = arith.extsi %arg6 : i32 to i64
    // CHECK: %[[BATCH_OFF:.*]] = arith.muli %[[BATCH_EXT]], %[[STRIDE0]]
    // CHECK: %[[ADJ_PTR:.*]] = tt.addptr %{{.*}}, %[[BATCH_OFF]]
    // CHECK: %[[SHAPE0_I32:.*]] = arith.trunci %[[SHAPE0]] : i64 to i32
    // CHECK: ttig.2d_block_load %[[ADJ_PTR]]
    // CHECK-SAME: batch_strides{{\[}}%[[STRIDE0]]{{\]}}
    // CHECK-SAME: batch_offsets{{\[}}%arg6{{\]}}
    // CHECK-SAME: batch_shapes{{\[}}%[[SHAPE0_I32]]{{\]}}
    // CHECK-SAME: {column_major}
    %bt2 = tt.descriptor_load %desc[%batch_idx, %c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<2x64x32xf16> -> tensor<2x64x32xf16, #linear_t0>
    %0 = tt.trans %bt2 {order = array<i32: 0, 2, 1>} : tensor<2x64x32xf16, #linear_t0> -> tensor<2x32x64xf16, #dot1>
    tt.return %0 : tensor<2x32x64xf16, #dot1>
  }
}

// -----

// COM: Rank-reducing descriptor load. The descriptor has rank 3 (with a leading
// COM: size-1 batch dim) but the result tensor has rank 2. The batch index is
// COM: folded into the base pointer via tt.addptr.
// COM: Because the result rank is 2 the batch dim is NOT spanned by the result
// COM: layout, so `batch_strides` stays EMPTY while `batch_offsets`/`batch_shapes`
// COM: are still emitted for the bounds check (issue #7922).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_rank_reducing
  tt.func @descriptor_load_rank_reducing(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %batch_idx: i32) -> tensor<64x32xf16, #dot0> {
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32_i64 = arith.constant 32 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c1_i32, %arg1, %arg2], [%arg3, %c32_i64, %c1_i64] : <f16>, <1x64x32xf16>
    // CHECK: %[[SHAPE0:.*]] = ttig.extract_desc %{{.*}}[0] : <1x64x32xf16> -> i64
    // CHECK: ttig.extract_desc
    // CHECK: %[[BATCH_EXT:.*]] = arith.extsi %arg4 : i32 to i64
    // CHECK: %[[BATCH_OFF:.*]] = arith.muli %[[BATCH_EXT]], %{{.*}}
    // CHECK: %[[ADJ_PTR:.*]] = tt.addptr %{{.*}}, %[[BATCH_OFF]]
    // CHECK: %[[SHAPE0_I32:.*]] = arith.trunci %[[SHAPE0]] : i64 to i32
    // CHECK: ttig.2d_block_load %[[ADJ_PTR]]
    // CHECK-SAME: batch_offsets{{\[}}%arg4{{\]}}
    // CHECK-SAME: batch_shapes{{\[}}%[[SHAPE0_I32]]{{\]}}
    // CHECK-SAME: {row_major}
    %0 = tt.descriptor_load %desc[%batch_idx, %c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Loop-carried descriptor: the descriptor is rebuilt each iteration with
// COM: an advanced base pointer. The pass must use ttig.extract_desc on the
// COM: loop-body descriptor value (%arg5), NOT the pre-loop MakeTensorDescOp.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_loop_carried
  tt.func @descriptor_load_loop_carried(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %N: i32) -> tensor<64x32xf16, #dot0> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc_init = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // The extract_desc must be on %arg5 (the loop-carried descriptor),
    // not on %desc_init. (%arg5 is the induction var, %arg6 is the iter_arg).
    // CHECK: scf.for
    // CHECK: ttig.extract_desc %arg6
    // CHECK: ttig.2d_block_load
    %result = scf.for %i = %c0_i32 to %N step %c1_i32 iter_args(%desc = %desc_init) -> (!tt.tensordesc<64x32xf16>) : i32 {
      %load = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
      // Advance: rebuild descriptor with a new base pointer.
      %new_base = tt.addptr %arg0, %c16_i64 : !tt.ptr<f16>, i64
      %new_desc = tt.make_tensor_descriptor %new_base, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %new_desc : !tt.tensordesc<64x32xf16>
    }
    // Load from the final descriptor outside the loop.
    %final_load = tt.descriptor_load %result[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %final_load : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Descriptor load with ttig.one_matrix_per_load attribute. The pass must
// COM: read and propagate this attribute to the resulting ttig.2d_block_load op.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_one_matrix_per_load
  tt.func @descriptor_load_one_matrix_per_load(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) -> tensor<32x64xf16, #dot1> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    // CHECK-SAME: {column_major}
    // CHECK-SAME: ttig.one_matrix_per_load
    %bt3 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major", ttig.one_matrix_per_load} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #linear_t0>
    %0 = tt.trans %bt3 {order = array<i32: 1, 0>} : tensor<64x32xf16, #linear_t0> -> tensor<32x64xf16, #dot1>
    tt.return %0 : tensor<32x64xf16, #dot1>
  }
}

// -----

// COM: Test case for regression where a transposed tt.descriptor_load with dot_op A encoding was not
// COM: generating the correct triton_gen.2Dblockload instruction.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [2, 1]}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_column_major_dota
  tt.func @descriptor_load_column_major_dota(%k: !tt.ptr<bf16>, %T_3: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c64_i32 = arith.constant 64 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i32 = arith.constant 128 : i32
    %c4096_i64 = arith.constant 4096 : i64

    %k_desc = tt.make_tensor_descriptor %k, [%T_3, %c128_i32], [%c4096_i64, %c1_i64] : <bf16>, <64x64xbf16>
    // CHECK: ttig.2d_block_load
    // CHECK-SAME: {column_major}
    %bt4 = tt.descriptor_load %k_desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #linear_t0>
    %b_k = tt.trans %bt4 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #linear_t0> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>

    tt.return
  }
}

// -----

// COM: Rank-4 descriptor load, rank-reducing to 2. With two batch dims the operand
// COM: ORDER becomes observable: both lists must be outermost-first, so that entry i
// COM: of each describes the same descriptor dim (issue #7922). The dims are distinct
// COM: SSA values so a reversed list cannot match.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_two_batch_dims
  tt.func @descriptor_load_two_batch_dims(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i64, %bi0: i32, %bi1: i32) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32_i64 = arith.constant 32 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3, %arg4], [%arg5, %arg5, %c32_i64, %c1_i64] : <f16>, <1x1x64x32xf16>
    // CHECK: %[[SHAPE0:.*]] = ttig.extract_desc %{{.*}}[0] : <1x1x64x32xf16> -> i64
    // CHECK: %[[SHAPE1:.*]] = ttig.extract_desc %{{.*}}[1] : <1x1x64x32xf16> -> i64
    // CHECK: %[[S0:.*]] = arith.trunci %[[SHAPE0]] : i64 to i32
    // CHECK: %[[S1:.*]] = arith.trunci %[[SHAPE1]] : i64 to i32
    // CHECK: ttig.2d_block_load
    // COM: `AttrSizedOperandSegments` must not leak its attribute into printed IR.
    // CHECK-NOT: operandSegmentSizes
    // CHECK-SAME: batch_offsets{{\[}}%arg6, %arg7{{\]}}
    // CHECK-SAME: batch_shapes{{\[}}%[[S0]], %[[S1]]{{\]}}
    // CHECK-SAME: {row_major}
    %0 = tt.descriptor_load %desc[%bi0, %bi1, %c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<1x1x64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Positive twin of @if_divergent_padding in
// COM: test/TritonIntelGPU/LowerTo2DBlockLoad/descriptor-load-divergent-padding.mlir: the two scf.if
// COM: candidates agree on PAD_NAN, so consistentPadding() yields it and the
// COM: conversion proceeds. `pad_nan` on the emitted op is the part that
// COM: matters -- it shows the padding *value* survived the trace, not merely
// COM: that some conversion happened.
// COM:
// COM: The pairing with @if_divergent_padding is what makes both cases meaningful,
// COM: and the asymmetry between them is deliberate rather than a gap:
// COM:
// COM: (a) In the normal pipeline the divergent twin is unreachable -- such a load
// COM:     is expanded to pointers before TTGIR exists, so refusing the 2D block
// COM:     path there is correct and complete. This consistent case is the one the
// COM:     pipeline actually produces, and it must keep its fast path; that is the
// COM:     over-eviction guard. Its counterpart on the expansion side is
// COM:     @if_consistent_padding in
// COM:     test/Triton/Intel/rewrite-tensor-descriptor-to-pointer.mlir, which
// COM:     asserts the same "do not evict a consistent descriptor" contract one
// COM:     stage earlier.
// COM:
// COM: (b) For standalone hand-written TTGIR, the divergent twin is additionally
// COM:     rejected outright by the fallback lowering instead of silently
// COM:     defaulting to PAD_ZERO (issue #8102). Nothing about
// COM:     that hardening may touch THIS case: a consistent PAD_NAN provenance must
// COM:     still reach ttig.2d_block_load with `pad_nan`.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @if_consistent_padding
  tt.func @if_consistent_padding(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: i32, %arg3: i32, %arg4: i64, %cond: i1) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<64x32xf16>) {
      %d1 = tt.make_tensor_descriptor %arg0, [%arg2, %arg3], [%arg4, %c1_i64] {padding = 2 : i32} : <f16>, <64x32xf16>
      scf.yield %d1 : !tt.tensordesc<64x32xf16>
    } else {
      %d2 = tt.make_tensor_descriptor %arg1, [%arg2, %arg3], [%arg4, %c1_i64] {padding = 2 : i32} : <f16>, <64x32xf16>
      scf.yield %d2 : !tt.tensordesc<64x32xf16>
    }
    // CHECK: ttig.2d_block_load
    // CHECK-SAME: {row_major, pad_nan}
    // CHECK-NOT: tt.descriptor_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: A load with another user keeps its tt.trans.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_trans_other_use
  tt.func @descriptor_load_trans_other_use(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) -> (tensor<32x64xf16, #dot1>, tensor<64x32xf16, #linear>) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: %[[LOAD:.*]] = ttig.2d_block_load {{.*}} {row_major}
    // CHECK: tt.trans %[[LOAD]]
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #linear>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x32xf16, #linear> -> tensor<32x64xf16, #dot1>
    tt.return %1, %0 : tensor<32x64xf16, #dot1>, tensor<64x32xf16, #linear>
  }
}

// -----

// COM: A tt.trans that is not an inner-dims transpose is kept, even when its
// COM: result type could be loaded transposed: the 2D block load can only
// COM: transpose the inner two dims.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
#linear_o = #ttg.linear<{register = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0], [0, 0, 32], [0, 1, 0]], lane = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8]], warp = [[0, 0, 16], [0, 0, 0], [0, 0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_trans_outer_dims
  tt.func @descriptor_load_trans_outer_dims(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %batch_idx: i32) -> tensor<2x32x64xf16, #dot1> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <32x2x64xf16>
    // CHECK: %[[LOAD:.*]] = ttig.2d_block_load {{.*}} {row_major}
    // CHECK: tt.trans %[[LOAD]] {order = array<i32: 1, 0, 2>}
    %0 = tt.descriptor_load %desc[%batch_idx, %c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x2x64xf16> -> tensor<32x2x64xf16, #linear_o>
    %1 = tt.trans %0 {order = array<i32: 1, 0, 2>} : tensor<32x2x64xf16, #linear_o> -> tensor<2x32x64xf16, #dot1>
    tt.return %1 : tensor<2x32x64xf16, #dot1>
  }
}
