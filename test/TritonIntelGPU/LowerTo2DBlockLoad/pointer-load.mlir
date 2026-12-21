// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s --implicit-check-not=tt.load

// COM: Row-major pointer-based load with broadcast (stride=0). The pass
// COM: converts this to ttig.2d_block_load_from_ptr, retaining the full
// COM: pointer tensor.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @tensor_of_pointers_load
  tt.func @tensor_of_pointers_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    // CHECK: %[[P:.*]] = arith.constant 128 : i32
    // CHECK: %[[H:.*]] = arith.constant 1 : i32
    // CHECK: %[[W:.*]] = arith.constant 32 : i32
    // CHECK: ttig.2d_block_load_from_ptr %4, %[[P]], %[[H]], %[[W]] {row_major}
    %5 = tt.load %4 {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %5 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Column-major pointer load. The memory_layout is set to column_major,
// COM: which tells the LLVM lowering to use transposed block reads.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @pointer_load_column_major
  tt.func @pointer_load_column_major(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x64xf16, #dot1> {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x64xi32, #dot1>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x64x!tt.ptr<f16>, #dot1>
    %3 = tt.addptr %2, %1 : tensor<1x64x!tt.ptr<f16>, #dot1>, tensor<1x64xi32, #dot1>
    %4 = tt.broadcast %3 : tensor<1x64x!tt.ptr<f16>, #dot1> -> tensor<32x64x!tt.ptr<f16>, #dot1>
    // CHECK: %[[P:.*]] = arith.constant 128 : i32
    // CHECK: %[[H:.*]] = arith.constant 1 : i32
    // CHECK: %[[W:.*]] = arith.constant 32 : i32
    // CHECK: ttig.2d_block_load_from_ptr %4, %[[P]], %[[H]], %[[W]] {column_major}
    %5 = tt.load %4 {ttig.block_io = "column_major"} : tensor<32x64x!tt.ptr<f16>, #dot1>
    tt.return %5 : tensor<32x64xf16, #dot1>
  }
}

// -----

// COM: Masked pointer load with both mask and other. Both are forwarded
// COM: to the ttig.2d_block_load_from_ptr op. The mask is a constant true
// COM: (uniform constancy) which satisfies the 2D block I/O tile constraints.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @masked_pointer_load_with_other
  tt.func @masked_pointer_load_with_other(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: i1) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %mask = tt.splat %arg1 : i1 -> tensor<64x32xi1, #dot0>
    // CHECK: ttig.2d_block_load_from_ptr
    %7 = tt.load %4, %mask, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %7 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Masked pointer load WITHOUT an explicit 'other' value. The pass must
// COM: synthesize a zero splat so the verifier constraint (other required when
// COM: mask is present) is satisfied. The mask is a uniform splat which has
// COM: sufficient constancy for 2D block I/O.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @masked_pointer_load_no_other
  tt.func @masked_pointer_load_no_other(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: i1) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %mask = tt.splat %arg1 : i1 -> tensor<64x32xi1, #dot0>
    // CHECK: %[[ZERO_CST:.*]] = arith.constant 0.000000e+00 : f16
    // CHECK: %[[ZERO_SPLAT:.*]] = tt.splat %[[ZERO_CST]]
    // CHECK: ttig.2d_block_load_from_ptr
    %7 = tt.load %4, %mask {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %7 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Pointer load with 1D->2D reshape stride attribute. The pass reads the
// COM: stride from ttig.block_io_stride to compute pitch, skips tile validation,
// COM: and propagates the attribute to the output op.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @pointer_load_1d_reshape_stride
  tt.func @pointer_load_1d_reshape_stride(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    // CHECK: %[[P:.*]] = arith.constant 512 : i32
    // CHECK: %[[H:.*]] = arith.constant 64 : i32
    // CHECK: %[[W:.*]] = arith.constant 64 : i32
    // CHECK: ttig.2d_block_load_from_ptr %4, %[[P]], %[[H]], %[[W]] {row_major} {ttig.block_io_stride = 256 : i64}
    %5 = tt.load %4 {ttig.block_io = "row_major", ttig.block_io_stride = 256 : i64} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %5 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Rank-3 pointer load where getBlockIOTileSize assigns rowDim to a batch
// COM: dimension (dim 0). The pass must still convert it — the downstream
// COM: lowering handles batch dims by folding them into the base pointer.
#linear = #ttg.linear<{register = [[1, 0, 0], [2, 0, 0], [0, 0, 16], [0, 0, 32], [0, 0, 64]], lane = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8]], warp = [[0, 0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @rank3_batch_dim_load
  tt.func @rank3_batch_dim_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<4x1x128xf16, #linear> {
    %0 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<4x1x128x!tt.ptr<f16>, #linear>
    // CHECK: ttig.2d_block_load_from_ptr
    %1 = tt.load %0 {ttig.block_io = "row_major"} : tensor<4x1x128x!tt.ptr<f16>, #linear>
    tt.return %1 : tensor<4x1x128xf16, #linear>
  }
}

// -----

// COM: Pointer load with ttig.one_matrix_per_load attribute. The pass must
// COM: propagate this attribute to the resulting ttig.2d_block_load_from_ptr.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @pointer_load_one_matrix_per_load
  tt.func @pointer_load_one_matrix_per_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    // CHECK: ttig.2d_block_load_from_ptr
    // CHECK-SAME: ttig.one_matrix_per_load
    %5 = tt.load %4 {ttig.block_io = "row_major", ttig.one_matrix_per_load} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %5 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Non-broadcast transposed pointer load. Memory is column-major
// COM: (contiguous in dim 0), with a valid pitch along dim 1. This exercises
// COM: the transpose pitch fix: pitch must use colDim (the non-contiguous
// COM: memory direction) instead of rowDim.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @non_broadcast_column_major
  tt.func @non_broadcast_column_major(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x64xf16, #dot1> {
    // Build ptr[i, j] = arg0 + i + j * 128  (stride[0]=1, stride[1]=128)
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #dot1}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #dot1}>> -> tensor<32x1xi32, #dot1>
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x64xi32, #dot1>
    %cst_stride = arith.constant dense<128> : tensor<1x64xi32, #dot1>
    %4 = arith.muli %3, %cst_stride : tensor<1x64xi32, #dot1>
    %5 = tt.broadcast %1 : tensor<32x1xi32, #dot1> -> tensor<32x64xi32, #dot1>
    %6 = tt.broadcast %4 : tensor<1x64xi32, #dot1> -> tensor<32x64xi32, #dot1>
    %7 = arith.addi %5, %6 : tensor<32x64xi32, #dot1>
    %8 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #dot1>
    %9 = tt.addptr %8, %7 : tensor<32x64x!tt.ptr<f16>, #dot1>, tensor<32x64xi32, #dot1>
    // CHECK: %[[P:.*]] = arith.constant 256 : i32
    // CHECK: ttig.2d_block_load_from_ptr %9, %[[P]], %{{.*}}, %{{.*}} {column_major}
    %10 = tt.load %9 {ttig.block_io = "column_major"} : tensor<32x64x!tt.ptr<f16>, #dot1>
    tt.return %10 : tensor<32x64xf16, #dot1>
  }
}

// -----

// COM: Row-major pointer load whose row stride (`lda`) is a runtime scalar,
// COM: as in grouped GEMM. StrideAnalysis cannot fold it to a constant, but it
// COM: recovers the SSA value, so the pass feeds `lda * elemSize` as the pitch
// COM: operand (rather than a materialized arith.constant).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @runtime_row_stride
  tt.func @runtime_row_stride(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda: i32 {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    // Build ptr[i, j] = arg0 + i * lda + j  (row-major, runtime row stride lda).
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %lda_splat = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %lda_splat : tensor<64x1xi32, #dot0>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %colb = tt.broadcast %3 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %ptr = tt.addptr %base, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // CHECK: %[[C2:.*]] = arith.constant 2 : i32
    // CHECK: %[[PITCH:.*]] = arith.muli %{{.*}}, %[[C2]] : i32
    // COM: The runtime pitch is checked when the kernel runs, as a constant
    // COM: one is at compile time; an invalid one takes the original load.
    // CHECK: %[[PB:.*]] = arith.muli %{{.*}}, %{{.*}} : i64
    // COM: At least the 64-byte row.
    // CHECK: arith.cmpi sge, %[[PB]], %c64_i64 : i64
    // CHECK: arith.cmpi sle, %[[PB]], %c16777216_i64 : i64
    // CHECK: %[[LOW:.*]] = arith.andi %[[PB]], %c15_i64 : i64
    // CHECK: arith.cmpi eq, %[[LOW]], %c0_i64 : i64
    // CHECK: arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK-NEXT: %[[OK:.*]] = arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK: %[[H:.*]] = arith.constant 8 : i32
    // CHECK: %[[W:.*]] = arith.constant 32 : i32
    // CHECK: scf.if %[[OK]]
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[PITCH]], %[[H]], %[[W]] {row_major}
    // CHECK: } else {
    // CHECK-NEXT: tt.load {{[^{]*}} : tensor
    %5 = tt.load %ptr {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %5 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: The runtime pitch check follows the target's pitch alignment: 4 bytes
// COM: here (`ttig.2d_block_io_pitch_alignment`), 16 above.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: tt.func @runtime_row_stride_pitch_align4
  tt.func @runtime_row_stride_pitch_align4(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda: i32 {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    // Build ptr[i, j] = arg0 + i * lda + j  (row-major, runtime row stride lda).
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %lda_splat = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %lda_splat : tensor<64x1xi32, #dot0>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %colb = tt.broadcast %3 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %ptr = tt.addptr %base, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // CHECK: %[[PB:.*]] = arith.muli %{{.*}}, %{{.*}} : i64
    // CHECK: arith.cmpi sge, %[[PB]], %c64_i64 : i64
    // CHECK: arith.cmpi sle, %[[PB]], %c16777216_i64 : i64
    // CHECK-NOT: %c15_i64
    // CHECK: %[[LOW:.*]] = arith.andi %[[PB]], %c3_i64 : i64
    // CHECK: arith.cmpi eq, %[[LOW]], %c0_i64 : i64
    // CHECK: scf.if
    // CHECK: ttig.2d_block_load_from_ptr
    // CHECK: } else {
    // CHECK-NEXT: tt.load {{[^{]*}} : tensor
    %5 = tt.load %ptr {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %5 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Grouped GEMM advances the pointer inside the K-loop, so the load sees a
// COM: loop-carried iter-arg. The runtime stride (`lda`) is loop-invariant, so
// COM: the dataflow fixpoint still recovers it. The in-loop load carries no
// COM: `ttig.block_io_checked_pitch_dim`: nothing checked its pitch before the
// COM: loop, and a check here would put an `scf.if` in the loop, so it stays a
// COM: `tt.load`. MaterializeBlockPointer marks the loads of a loop it versions
// COM: on the pitch (`checked_pitch_dim_loop` below). The load after the loop
// COM: is guarded by its own check.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @loop_carried_runtime_stride
  tt.func @loop_carried_runtime_stride(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda: i32 {tt.divisibility = 16 : i32}, %lb: index, %ub: index, %step: index) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %lda_splat = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %lda_splat : tensor<64x1xi32, #dot0>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %colb = tt.broadcast %3 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %ptr0 = tt.addptr %base, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %cst32 = arith.constant dense<32> : tensor<64x32xi32, #dot0>
    // CHECK: scf.for
    // CHECK-NEXT: tt.load %{{.*}} {ttig.block_io = "row_major"} : tensor
    // CHECK-NOT: scf.if
    // CHECK: scf.yield
    // CHECK: scf.if
    // CHECK: ttig.2d_block_load_from_ptr
    // CHECK: } else {
    // CHECK-NEXT: tt.load {{[^{]*}} : tensor
    %res = scf.for %i = %lb to %ub step %step iter_args(%p = %ptr0) -> (tensor<64x32x!tt.ptr<f16>, #dot0>) {
      %ld = tt.load %p {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
      %pn = tt.addptr %p, %cst32 : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.yield %pn : tensor<64x32x!tt.ptr<f16>, #dot0>
    }
    %final = tt.load %res {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %final : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: A load in a loop MaterializeBlockPointer versioned on its pitch: its
// COM: `ttig.block_io_checked_pitch_dim` is the tile's pitch dim, so the load
// COM: lowers to a block load with the runtime pitch and no check of its own.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @checked_pitch_dim_loop
  tt.func @checked_pitch_dim_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda: i32, %lb: index, %ub: index, %step: index) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %lda_splat = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %lda_splat : tensor<64x1xi32, #dot0>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %colb = tt.broadcast %3 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %ptr0 = tt.addptr %base, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %cst32 = arith.constant dense<32> : tensor<64x32xi32, #dot0>
    // CHECK: scf.for
    // CHECK-NOT: scf.if
    // CHECK-NOT: arith.cmpi
    // CHECK: %[[PITCH:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
    // CHECK-NOT: scf.if
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[PITCH]], %{{.*}}, %{{.*}} {row_major}
    // CHECK-NOT: tt.load
    // CHECK: scf.yield
    %z = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %res:2 = scf.for %i = %lb to %ub step %step iter_args(%p = %ptr0, %acc = %z) -> (tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>) {
      %ld = tt.load %p {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x32x!tt.ptr<f16>, #dot0>
      %sum = arith.addf %acc, %ld : tensor<64x32xf16, #dot0>
      %pn = tt.addptr %p, %cst32 : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.yield %pn, %sum : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>
    }
    tt.return %res#1 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Loop fusion (tl.range(..., flatten=True)) carries the pointer through an
// COM: iter-arg with a poison init and rebuilds it under `scf.if` on the first
// COM: iteration. Here the row stride is loaded in every iteration, so this
// COM: iteration's stride is not the pitch of the pointer rebuilt on the first
// COM: one, and the load is left alone (issue #8687).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @fused_loop_loop_variant_stride
  tt.func @fused_loop_loop_variant_stride(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %ldas: !tt.ptr<i32>, %n: i32) -> tensor<64x32xf16, #dot0> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %poison = ub.poison : tensor<64x32x!tt.ptr<f16>, #dot0>
    %cst_init = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    // CHECK: scf.for
    // CHECK: tt.load %{{.*}} : !tt.ptr<i32>
    // CHECK-NOT: ttig.2d_block_load_from_ptr
    // CHECK: tt.load %{{.*}} {ttig.block_io = "row_major"}
    %res:2 = scf.for %i = %c0_i32 to %n step %c1_i32 iter_args(%p = %poison, %acc = %cst_init) -> (tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>) : i32 {
      %ldap = tt.addptr %ldas, %i : !tt.ptr<i32>, i32
      %lda = tt.load %ldap : !tt.ptr<i32>
      %first = arith.cmpi eq, %i, %c0_i32 : i32
      %q = scf.if %first -> (tensor<64x32x!tt.ptr<f16>, #dot0>) {
        %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
        %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
        %lda_splat = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
        %row = arith.muli %1, %lda_splat : tensor<64x1xi32, #dot0>
        %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
        %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
        %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
        %colb = tt.broadcast %3 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
        %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
        %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
        %ptr0 = tt.addptr %base, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
        scf.yield %ptr0 : tensor<64x32x!tt.ptr<f16>, #dot0>
      } else {
        scf.yield %p : tensor<64x32x!tt.ptr<f16>, #dot0>
      }
      %ld = tt.load %q {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
      scf.yield %q, %ld : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>
    }
    tt.return %res#1 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Regression test for issue #8565. A row-only mask `rows[:, None] <
// COM: bound` with a runtime bound no longer falls back to a masked gather:
// COM: this pass drops the mask/other for a dynamic base_height operand
// COM: (`max(0, bound - rowBase)`, unit-tested in ComputeRowLimitHeightTest).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask
  tt.func @row_limit_mask(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32, %bound: i32) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    // ptr[i, j] = arg0 + i * 32 (row dim must vary, not be broadcast; the
    // column dim is left degenerate since this pattern doesn't care about it).
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // rows = row_base + arange(0, 64); rows_valid = rows < bound.
    %5 = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %8 = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %9 = arith.cmpi slt, %6, %8 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %10 = tt.expand_dims %9 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    %12 = tt.load %4, %11, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: i64 counterpart of @row_limit_mask (issue #8565, Helion computes the
// COM: row index in int64). `bound - rowBase` may overflow i64, so the height
// COM: is `(bound <=s rowBase) ? 0 : minui(bound - rowBase, 64)`, with no
// COM: sign extension of the already-i64 operands.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_i64
  // CHECK-SAME: %[[ROW_BASE:[^:]*]]: i64, %[[BOUND:[^:]*]]: i64
  tt.func @row_limit_mask_i64(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i64, %bound: i64) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // rows = row_base + sext(arange(0, 64)); rows_valid = rows < bound.
    %r0_64 = arith.extsi %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %5 = tt.splat %row_base : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %r0_64 : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %8 = tt.splat %bound : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %9 = arith.cmpi slt, %6, %8 : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %10 = tt.expand_dims %9 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // CHECK-NOT: arith.extsi %[[BOUND]]
    // CHECK-NOT: arith.extsi %[[ROW_BASE]]
    // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i64
    // CHECK-DAG: %[[EXTENT:.*]] = arith.constant 64 : i64
    // CHECK-DAG: %[[EMPTY:.*]] = arith.cmpi sle, %[[BOUND]], %[[ROW_BASE]] : i64
    // CHECK-DAG: %[[DIFF:.*]] = arith.subi %[[BOUND]], %[[ROW_BASE]] : i64
    // CHECK: %[[MIN:.*]] = arith.minui %[[DIFF]], %[[EXTENT]] : i64
    // CHECK: %[[SEL:.*]] = arith.select %[[EMPTY]], %[[ZERO]], %[[MIN]] : i64
    // CHECK: %[[H:.*]] = arith.trunci %[[SEL]] : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    %12 = tt.load %4, %11, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: An i32 row index zero-extended to i64 after the add is not a row-limit
// COM: pattern: the base would lose its zero extension (0x80000000 is +2^31
// COM: there, but -2^31 sign-extended), and the height would be wrong.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_i32_base_zext_i64
  tt.func @row_limit_mask_i32_base_zext_i64(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32, %bound: i64) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %5 = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %r6_64 = arith.extui %6 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %8 = tt.splat %bound : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %9 = arith.cmpi slt, %r6_64, %8 : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %10 = tt.expand_dims %9 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // CHECK-NOT: arith.minui
    // CHECK-NOT: arith.minsi
    // CHECK: %[[ONE:.*]] = arith.constant 1 : i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[ONE]], %{{.*}}, %{{.*}}, %{{.*}} {row_major}
    // CHECK-NOT: ttig.block_io_runtime_row_limit
    %12 = tt.load %4, %11, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: An unsigned compare on an i64 row index is still not a row-limit
// COM: pattern: no runtime base_height, the mask and `other` are forwarded to
// COM: a per-row (base_height = 1) block load instead.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_i64_unsigned
  tt.func @row_limit_mask_i64_unsigned(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i64, %bound: i64) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %r0_64 = arith.extsi %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %5 = tt.splat %row_base : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %r0_64 : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %8 = tt.splat %bound : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %9 = arith.cmpi ult, %6, %8 : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %10 = tt.expand_dims %9 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // CHECK-NOT: arith.minui
    // CHECK: %[[ONE:.*]] = arith.constant 1 : i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[ONE]], %{{.*}}, %{{.*}}, %{{.*}} {row_major}
    // CHECK-NOT: ttig.block_io_runtime_row_limit
    %12 = tt.load %4, %11, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: A row-limit mask ANDed with two uniform conjuncts, here scalar flags
// COM: splatted to the mask's shape: both are kept, ANDed, as the mask
// COM: operand, and the row bound still becomes base_height.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_uniform_conjuncts
  tt.func @row_limit_mask_uniform_conjuncts(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32, %bound: i32, %g0: i1, %g1: i1) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %5 = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %8 = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %9 = arith.cmpi slt, %6, %8 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %10 = tt.expand_dims %9 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // CHECK-DAG: %[[G0:.*]] = tt.splat %arg3 : i1
    // CHECK-DAG: %[[G1:.*]] = tt.splat %arg4 : i1
    %s0 = tt.splat %g0 : i1 -> tensor<64x32xi1, #dot0>
    %s1 = tt.splat %g1 : i1 -> tensor<64x32xi1, #dot0>
    %m0 = arith.andi %s0, %11 : tensor<64x32xi1, #dot0>
    %mask = arith.andi %m0, %s1 : tensor<64x32xi1, #dot0>
    // CHECK: %[[M:.*]] = arith.andi %[[G0]], %[[G1]]
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}}, %[[M]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    %12 = tt.load %4, %mask, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Companion negative case for the row-limit mask test above: the column
// COM: bound is an opaque runtime scalar, so the width granularity the message
// COM: needs (2 elements for f16) is not provable and the load keeps its mask.
// COM: See `boundary_check_mask` below for the same shape with a bound the
// COM: `tt.divisibility` hint makes provable.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_and_col_limit_mask
  tt.func @row_and_col_limit_mask(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_bound: i32, %col_bound: i32) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %5 = tt.splat %col_bound : i32 -> tensor<1x32xi32, #dot0>
    %6 = arith.cmpi slt, %3, %5 : tensor<1x32xi32, #dot0>
    %7 = tt.broadcast %6 : tensor<1x32xi1, #dot0> -> tensor<64x32xi1, #dot0>
    %9 = tt.splat %row_bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %10 = arith.cmpi slt, %0, %9 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %11 = tt.expand_dims %10 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %12 = tt.broadcast %11 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    %mask = arith.andi %7, %12 : tensor<64x32xi1, #dot0>
    // CHECK: tt.load
    %13 = tt.load %4, %mask, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %13 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: The mask `RewriteTensorDescriptorToPointer` emits for an expanded
// COM: descriptor load: a per-dimension boundary check with i64 descriptor
// COM: shapes as bounds, a lower bound on the pitch dim, and other=0. Both
// COM: bounds become surface clamps, so no mask operand is left.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @boundary_check_mask
  tt.func @boundary_check_mask(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                               %rows: i32, %cols: i32 {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    // Tile origin from the program id, so both bases are provably >= 0.
    %pid = tt.get_program_id x : i32
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %offm = arith.muli %pid, %c64_i32 : i32
    %offk = arith.muli %pid, %c32_i32 : i32
    %zero = arith.constant dense<0> : tensor<64x1xi64, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %rows64 = arith.extsi %rows : i32 to i64
    %cols64 = arith.extsi %cols : i32 to i64
    %offm64 = arith.extsi %offm : i32 to i64
    %offk64 = arith.extsi %offk : i32 to i64

    // row index = offm + arange(0, 64), col index = offk + arange(0, 32)
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %re = arith.extsi %r : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %rb = tt.splat %offm64 : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %ri = arith.addi %rb, %re : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>>
    %ri2d = tt.expand_dims %ri {axis = 1 : i32} : tensor<64xi64, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi64, #dot0>
    %c = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %ce = arith.extsi %c : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #dot0}>>
    %cb = tt.splat %offk64 : i64 -> tensor<32xi64, #ttg.slice<{dim = 0, parent = #dot0}>>
    %ci = arith.addi %cb, %ce : tensor<32xi64, #ttg.slice<{dim = 0, parent = #dot0}>>
    %ci2d = tt.expand_dims %ci {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi64, #dot0>

    // mask = (row >= 0 && row < rows) && (col < cols)
    %lo = arith.cmpi sge, %ri2d, %zero : tensor<64x1xi64, #dot0>
    %rs = tt.splat %rows64 : i64 -> tensor<64x1xi64, #dot0>
    %hi = arith.cmpi slt, %ri2d, %rs : tensor<64x1xi64, #dot0>
    %rowmask = arith.andi %lo, %hi : tensor<64x1xi1, #dot0>
    %rowmask2d = tt.broadcast %rowmask : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    %cs = tt.splat %cols64 : i64 -> tensor<1x32xi64, #dot0>
    %colmask = arith.cmpi slt, %ci2d, %cs : tensor<1x32xi64, #dot0>
    %colmask2d = tt.broadcast %colmask : tensor<1x32xi1, #dot0> -> tensor<64x32xi1, #dot0>
    %mask = arith.andi %rowmask2d, %colmask2d : tensor<64x32xi1, #dot0>

    // ptr[i, j] = arg0 + i * 32 + j
    %row = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %rowoff = arith.muli %row, %cst_stride : tensor<64x1xi32, #dot0>
    %rowoffb = tt.broadcast %rowoff : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %col = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %coloffb = tt.broadcast %col : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %off = arith.addi %rowoffb, %coloffb : tensor<64x32xi32, #dot0>
    %bp = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %ptr = tt.addptr %bp, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>

    // COM: Both clamps are relative to the tensor: base_height is
    // COM: clamp(rows - offm, 0, 64) rows and base_width is
    // COM: clamp(cols - offk, 0, 32) elements, in bytes. No mask is left.
    // COM: The bounds are i64, so both take computeRowLimitHeight's
    // COM: overflow-safe form.
    // CHECK: %[[RCLAMP:.*]] = arith.minui %{{.*}}, %c64_i64 : i64
    // CHECK: %[[RSEL:.*]] = arith.select %{{.*}}, %{{.*}}, %[[RCLAMP]] : i64
    // CHECK: %[[H:.*]] = arith.trunci %[[RSEL]] : i64 to i32
    // CHECK: %[[CCLAMP:.*]] = arith.minui %{{.*}}, %c32_i64 : i64
    // CHECK: %[[CSEL:.*]] = arith.select %{{.*}}, %{{.*}}, %[[CCLAMP]] : i64
    // CHECK: %[[CELEMS:.*]] = arith.trunci %[[CSEL]] : i64 to i32
    // CHECK: %[[W:.*]] = arith.muli %[[CELEMS]], %c2_i32 : i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %[[W]] {row_major} {ttig.block_io_runtime_col_limit, ttig.block_io_runtime_row_limit}
    %v = tt.load %ptr, %mask, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %v : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: A row-limit mask that also carries the lower bound
// COM: `RewriteTensorDescriptorToPointer` emits, `rows >= 0`. The base is a
// COM: program-id multiple, so it cannot be negative and the lower bound is
// COM: vacuous: the mask becomes base_height, with no mask operand left.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_lower_bound
  tt.func @row_limit_mask_lower_bound(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bound: i32) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %zero = arith.constant dense<0> : tensor<64x1xi32, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %pid = tt.get_program_id x : i32
    %c64_i32 = arith.constant 64 : i32
    %row_base = arith.muli %pid, %c64_i32 : i32
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // rows = row_base + arange(0, 64), with the AND on the expanded rows as
    // RewriteTensorDescriptorToPointer emits it; mask = rows >= 0 && rows < bound.
    %5 = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %rows = tt.expand_dims %6 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %lo = arith.cmpi sge, %rows, %zero : tensor<64x1xi32, #dot0>
    %8 = tt.splat %bound : i32 -> tensor<64x1xi32, #dot0>
    %hi = arith.cmpi slt, %rows, %8 : tensor<64x1xi32, #dot0>
    %10 = arith.andi %lo, %hi : tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {row_major} {ttig.block_io_runtime_row_limit}
    %12 = tt.load %4, %11, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Same mask, but the row base is an opaque argument. A row before the
// COM: tensor is read like any other, so the `rows >= 0` conjunct can only be
// COM: dropped when the base is provably non-negative; here it is not and the
// COM: mask stays.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_lower_bound_unproven_base
  tt.func @row_limit_mask_lower_bound_unproven_base(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bound: i32, %row_base: i32) -> tensor<64x32xf16, #dot0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %zero = arith.constant dense<0> : tensor<64x1xi32, #dot0>
    %cst_stride = arith.constant dense<32> : tensor<64x1xi32, #dot0>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %row = arith.muli %1, %cst_stride : tensor<64x1xi32, #dot0>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %4 = tt.addptr %base, %rowb : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %5 = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %6 = arith.addi %5, %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %rows = tt.expand_dims %6 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %lo = arith.cmpi sge, %rows, %zero : tensor<64x1xi32, #dot0>
    %8 = tt.splat %bound : i32 -> tensor<64x1xi32, #dot0>
    %hi = arith.cmpi slt, %rows, %8 : tensor<64x1xi32, #dot0>
    %10 = arith.andi %lo, %hi : tensor<64x1xi1, #dot0>
    %11 = tt.broadcast %10 : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    // COM: The mask is kept as an operand (the last two operands are mask and
    // COM: other) and no runtime-limit attribute is set.
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {row_major} :
    %12 = tt.load %4, %11, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %12 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Rank-3 row-limit mask ANDed with a batch-only predicate (degenerate
// COM: along M and K): the row half still becomes `base_height`, and the
// COM: batch half survives as `extraPred`, forwarded as mask/other.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#sK = #ttg.slice<{dim = 2, parent = #dot0}>
#sM = #ttg.slice<{dim = 1, parent = #dot0}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_rank3_batch_pred
  tt.func @row_limit_mask_rank3_batch_pred(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32 {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 16 : i32}, %batch_bound: i32 {tt.divisibility = 16 : i32}) -> tensor<4x64x32xf16, #dot0> {
    %zero = arith.constant dense<0.000000e+00> : tensor<4x64x32xf16, #dot0>
    %c32 = arith.constant dense<32> : tensor<1x64x1xi32, #dot0>
    // ptr[b, i, j] = arg0 + i * 32 + j; batch addressing is irrelevant here,
    // so every batch reads the same 64x32 slice.
    %rb = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %rm = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %ema = tt.expand_dims %rm {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi32, #sK>
    %em = tt.expand_dims %ema {axis = 2 : i32} : tensor<1x64xi32, #sK> -> tensor<1x64x1xi32, #dot0>
    %om = arith.muli %em, %c32 : tensor<1x64x1xi32, #dot0>
    %rk = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #sM}>>
    %eka = tt.expand_dims %rk {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #sM}>> -> tensor<1x32xi32, #sM>
    %ek = tt.expand_dims %eka {axis = 1 : i32} : tensor<1x32xi32, #sM> -> tensor<1x1x32xi32, #dot0>
    %bm = tt.broadcast %om : tensor<1x64x1xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %bk = tt.broadcast %ek : tensor<1x1x32xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %off = arith.addi %bm, %bk : tensor<4x64x32xi32, #dot0>
    %ps = tt.splat %arg0 : !tt.ptr<f16> -> tensor<4x64x32x!tt.ptr<f16>, #dot0>
    %ptr = tt.addptr %ps, %off : tensor<4x64x32x!tt.ptr<f16>, #dot0>, tensor<4x64x32xi32, #dot0>
    // rows = row_base + arange(0, 64) < bound; batch = arange(0, 4) < batch_bound.
    %rbase = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rows = arith.addi %rbase, %rm : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %boundsplat = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rowcmp = arith.cmpi slt, %rows, %boundsplat : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rc1 = tt.expand_dims %rowcmp {axis = 0 : i32} : tensor<64xi1, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi1, #sK>
    %rc2 = tt.expand_dims %rc1 {axis = 2 : i32} : tensor<1x64xi1, #sK> -> tensor<1x64x1xi1, #dot0>
    %rowmask = tt.broadcast %rc2 : tensor<1x64x1xi1, #dot0> -> tensor<4x64x32xi1, #dot0>
    %bboundsplat = tt.splat %batch_bound : i32 -> tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %batchcmp = arith.cmpi slt, %rb, %bboundsplat : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %bc1 = tt.expand_dims %batchcmp {axis = 1 : i32} : tensor<4xi1, #ttg.slice<{dim = 1, parent = #sK}>> -> tensor<4x1xi1, #sK>
    %bc2 = tt.expand_dims %bc1 {axis = 2 : i32} : tensor<4x1xi1, #sK> -> tensor<4x1x1xi1, #dot0>
    // CHECK: %[[BATCHMASK:.*]] = tt.broadcast %{{.*}} : tensor<4x1x1xi1, #{{.*}}> -> tensor<4x64x32xi1, #{{.*}}>
    %batchmask = tt.broadcast %bc2 : tensor<4x1x1xi1, #dot0> -> tensor<4x64x32xi1, #dot0>
    %mask = arith.andi %rowmask, %batchmask : tensor<4x64x32xi1, #dot0>
    // Runtime height (not fixed), with the batch predicate forwarded as
    // mask/other instead of folded into or blocking base_height.
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}}, %[[BATCHMASK]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<4x64x32x!tt.ptr<f16>, #dot0>
    tt.return %v : tensor<4x64x32xf16, #dot0>
  }
}

// -----

// COM: Same as @row_limit_mask_rank3_sunk_and, but with the AND sunk below
// COM: the final broadcast, as `tt-reorder-broadcast` leaves it:
// COM: broadcast(and(broadcast(row), broadcast(batch))). `extraPred` is then
// COM: narrow, and is broadcast to the full shape straight from its innermost
// COM: source before being forwarded as mask/other.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#sK = #ttg.slice<{dim = 2, parent = #dot0}>
#sM = #ttg.slice<{dim = 1, parent = #dot0}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_rank3_sunk_and
  tt.func @row_limit_mask_rank3_sunk_and(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32 {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 16 : i32}, %batch_bound: i32 {tt.divisibility = 16 : i32}) -> tensor<4x64x32xf16, #dot0> {
    %zero = arith.constant dense<0.000000e+00> : tensor<4x64x32xf16, #dot0>
    %c32 = arith.constant dense<32> : tensor<1x64x1xi32, #dot0>
    // ptr[b, i, j] = arg0 + i * 32 + j; batch addressing is irrelevant here,
    // so every batch reads the same 64x32 slice.
    %rb = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %rm = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %ema = tt.expand_dims %rm {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi32, #sK>
    %em = tt.expand_dims %ema {axis = 2 : i32} : tensor<1x64xi32, #sK> -> tensor<1x64x1xi32, #dot0>
    %om = arith.muli %em, %c32 : tensor<1x64x1xi32, #dot0>
    %rk = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #sM}>>
    %eka = tt.expand_dims %rk {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #sM}>> -> tensor<1x32xi32, #sM>
    %ek = tt.expand_dims %eka {axis = 1 : i32} : tensor<1x32xi32, #sM> -> tensor<1x1x32xi32, #dot0>
    %bm = tt.broadcast %om : tensor<1x64x1xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %bk = tt.broadcast %ek : tensor<1x1x32xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %off = arith.addi %bm, %bk : tensor<4x64x32xi32, #dot0>
    %ps = tt.splat %arg0 : !tt.ptr<f16> -> tensor<4x64x32x!tt.ptr<f16>, #dot0>
    %ptr = tt.addptr %ps, %off : tensor<4x64x32x!tt.ptr<f16>, #dot0>, tensor<4x64x32xi32, #dot0>
    // rows = row_base + arange(0, 64) < bound; batch = arange(0, 4) < batch_bound.
    %rbase = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rows = arith.addi %rbase, %rm : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %boundsplat = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rowcmp = arith.cmpi slt, %rows, %boundsplat : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rc1 = tt.expand_dims %rowcmp {axis = 0 : i32} : tensor<64xi1, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi1, #sK>
    %rc2 = tt.expand_dims %rc1 {axis = 2 : i32} : tensor<1x64xi1, #sK> -> tensor<1x64x1xi1, #dot0>
    %rowb = tt.broadcast %rc2 : tensor<1x64x1xi1, #dot0> -> tensor<4x64x1xi1, #dot0>
    %bboundsplat = tt.splat %batch_bound : i32 -> tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %batchcmp = arith.cmpi slt, %rb, %bboundsplat : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %bc1 = tt.expand_dims %batchcmp {axis = 1 : i32} : tensor<4xi1, #ttg.slice<{dim = 1, parent = #sK}>> -> tensor<4x1xi1, #sK>
    %bc2 = tt.expand_dims %bc1 {axis = 2 : i32} : tensor<4x1xi1, #sK> -> tensor<4x1x1xi1, #dot0>
    %batchb = tt.broadcast %bc2 : tensor<4x1x1xi1, #dot0> -> tensor<4x64x1xi1, #dot0>
    %and = arith.andi %rowb, %batchb : tensor<4x64x1xi1, #dot0>
    %mask = tt.broadcast %and : tensor<4x64x1xi1, #dot0> -> tensor<4x64x32xi1, #dot0>
    // CHECK: %[[BATCHMASK:.*]] = tt.broadcast %{{.*}} : tensor<4x1x1xi1, #{{.*}}> -> tensor<4x64x32xi1, #{{.*}}>
    // Runtime height (not fixed), with the batch predicate forwarded as
    // mask/other instead of folded into or blocking base_height.
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}}, %[[BATCHMASK]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<4x64x32x!tt.ptr<f16>, #dot0>
    tt.return %v : tensor<4x64x32xf16, #dot0>
  }
}

// -----

// COM: @row_limit_mask_rank3_sunk_and with a scalar flag ANDed on top: the
// COM: narrow batch predicate is broadcast to the full shape and ANDed with
// COM: the flag's splat into the mask operand.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#sK = #ttg.slice<{dim = 2, parent = #dot0}>
#sM = #ttg.slice<{dim = 1, parent = #dot0}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_rank3_sunk_and_flag
  tt.func @row_limit_mask_rank3_sunk_and_flag(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32 {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 16 : i32}, %batch_bound: i32 {tt.divisibility = 16 : i32}, %flag: i1) -> tensor<4x64x32xf16, #dot0> {
    %zero = arith.constant dense<0.000000e+00> : tensor<4x64x32xf16, #dot0>
    %c32 = arith.constant dense<32> : tensor<1x64x1xi32, #dot0>
    // ptr[b, i, j] = arg0 + i * 32 + j; batch addressing is irrelevant here,
    // so every batch reads the same 64x32 slice.
    %rb = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %rm = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %ema = tt.expand_dims %rm {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi32, #sK>
    %em = tt.expand_dims %ema {axis = 2 : i32} : tensor<1x64xi32, #sK> -> tensor<1x64x1xi32, #dot0>
    %om = arith.muli %em, %c32 : tensor<1x64x1xi32, #dot0>
    %rk = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #sM}>>
    %eka = tt.expand_dims %rk {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #sM}>> -> tensor<1x32xi32, #sM>
    %ek = tt.expand_dims %eka {axis = 1 : i32} : tensor<1x32xi32, #sM> -> tensor<1x1x32xi32, #dot0>
    %bm = tt.broadcast %om : tensor<1x64x1xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %bk = tt.broadcast %ek : tensor<1x1x32xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %off = arith.addi %bm, %bk : tensor<4x64x32xi32, #dot0>
    %ps = tt.splat %arg0 : !tt.ptr<f16> -> tensor<4x64x32x!tt.ptr<f16>, #dot0>
    %ptr = tt.addptr %ps, %off : tensor<4x64x32x!tt.ptr<f16>, #dot0>, tensor<4x64x32xi32, #dot0>
    // rows = row_base + arange(0, 64) < bound; batch = arange(0, 4) < batch_bound.
    %rbase = tt.splat %row_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rows = arith.addi %rbase, %rm : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %boundsplat = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rowcmp = arith.cmpi slt, %rows, %boundsplat : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rc1 = tt.expand_dims %rowcmp {axis = 0 : i32} : tensor<64xi1, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi1, #sK>
    %rc2 = tt.expand_dims %rc1 {axis = 2 : i32} : tensor<1x64xi1, #sK> -> tensor<1x64x1xi1, #dot0>
    %rowb = tt.broadcast %rc2 : tensor<1x64x1xi1, #dot0> -> tensor<4x64x1xi1, #dot0>
    %bboundsplat = tt.splat %batch_bound : i32 -> tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %batchcmp = arith.cmpi slt, %rb, %bboundsplat : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %bc1 = tt.expand_dims %batchcmp {axis = 1 : i32} : tensor<4xi1, #ttg.slice<{dim = 1, parent = #sK}>> -> tensor<4x1xi1, #sK>
    %bc2 = tt.expand_dims %bc1 {axis = 2 : i32} : tensor<4x1xi1, #sK> -> tensor<4x1x1xi1, #dot0>
    %batchb = tt.broadcast %bc2 : tensor<4x1x1xi1, #dot0> -> tensor<4x64x1xi1, #dot0>
    %and = arith.andi %rowb, %batchb : tensor<4x64x1xi1, #dot0>
    %bmask = tt.broadcast %and : tensor<4x64x1xi1, #dot0> -> tensor<4x64x32xi1, #dot0>
    // CHECK: %[[FLAG:.*]] = tt.splat %arg4 : i1
    %sflag = tt.splat %flag : i1 -> tensor<4x64x32xi1, #dot0>
    %mask = arith.andi %bmask, %sflag : tensor<4x64x32xi1, #dot0>
    // CHECK: %[[BATCHMASK:.*]] = tt.broadcast %{{.*}} : tensor<4x1x1xi1, #{{.*}}> -> tensor<4x64x32xi1, #{{.*}}>
    // CHECK: %[[M:.*]] = arith.andi %[[BATCHMASK]], %[[FLAG]]
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}}, %[[M]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<4x64x32x!tt.ptr<f16>, #dot0>
    tt.return %v : tensor<4x64x32xf16, #dot0>
  }
}

// -----

// COM: Column-major counterpart of @row_limit_mask: the pitch dim is dim 1
// COM: here, and the pitch operand must still come from `lda`, not the bound.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_column_major
  tt.func @row_limit_mask_column_major(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda: i32 {tt.divisibility = 16 : i32}, %col_base: i32, %bound: i32) -> tensor<32x64xf16, #dot1> {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #dot1>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #dot1}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #dot1}>> -> tensor<32x1xi32, #dot1>
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x64xi32, #dot1>
    %lda_splat = tt.splat %lda : i32 -> tensor<1x64xi32, #dot1>
    %col = arith.muli %3, %lda_splat : tensor<1x64xi32, #dot1>
    %rowb = tt.broadcast %1 : tensor<32x1xi32, #dot1> -> tensor<32x64xi32, #dot1>
    %colb = tt.broadcast %col : tensor<1x64xi32, #dot1> -> tensor<32x64xi32, #dot1>
    %off = arith.addi %rowb, %colb : tensor<32x64xi32, #dot1>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #dot1>
    %4 = tt.addptr %base, %off : tensor<32x64x!tt.ptr<f16>, #dot1>, tensor<32x64xi32, #dot1>
    %5 = tt.splat %col_base : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %6 = arith.addi %5, %2 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %7 = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %8 = arith.cmpi slt, %6, %7 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<64xi1, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x64xi1, #dot1>
    %10 = tt.broadcast %9 : tensor<1x64xi1, #dot1> -> tensor<32x64xi1, #dot1>
    // Pitch must still come from `lda`, not get confused with the bound.
    // CHECK: %[[PITCH:.*]] = arith.muli %arg1, %{{.*}} : i32
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[PITCH]], %[[H]], %{{.*}} {column_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    // CHECK: } else {
    // CHECK-NEXT: tt.load {{[^{]*}} : tensor
    %11 = tt.load %4, %10, %cst {ttig.block_io = "column_major"} : tensor<32x64x!tt.ptr<f16>, #dot1>
    tt.return %11 : tensor<32x64xf16, #dot1>
  }
}

// -----

// COM: B-operand K-tail mask: `offs_k[:, None] < K - k * BLOCK_K`. offs_k is
// COM: a bare arange (no row base); the bound is a computed scalar, not a
// COM: bare splat argument.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_b_operand_k_tail
  tt.func @row_limit_mask_b_operand_k_tail(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda: i32 {tt.divisibility = 16 : i32}, %k_total: i32, %k_block_offset: i32) -> tensor<64x32xf16, #dot1> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot1>
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot1}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot1}>> -> tensor<64x1xi32, #dot1>
    %lda_splat = tt.splat %lda : i32 -> tensor<64x1xi32, #dot1>
    %row = arith.muli %1, %lda_splat : tensor<64x1xi32, #dot1>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x32xi32, #dot1>
    %rowb = tt.broadcast %row : tensor<64x1xi32, #dot1> -> tensor<64x32xi32, #dot1>
    %colb = tt.broadcast %3 : tensor<1x32xi32, #dot1> -> tensor<64x32xi32, #dot1>
    %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot1>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot1>
    %4 = tt.addptr %base, %off : tensor<64x32x!tt.ptr<f16>, #dot1>, tensor<64x32xi32, #dot1>
    %5 = arith.subi %k_total, %k_block_offset : i32
    %6 = tt.splat %5 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot1}>>
    %7 = arith.cmpi slt, %0, %6 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot1}>>
    %8 = tt.expand_dims %7 {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot1}>> -> tensor<64x1xi1, #dot1>
    %9 = tt.broadcast %8 : tensor<64x1xi1, #dot1> -> tensor<64x32xi1, #dot1>
    // Confirms the matcher accepts a computed bound and a bare arange.
    // CHECK: %[[KREM:.*]] = arith.subi %arg2, %arg3 : i32
    // CHECK: %[[H:.*]] = arith.trunci %{{.*}} : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %{{.*}}, %[[H]], %{{.*}} {row_major}
    // CHECK-SAME: ttig.block_io_runtime_row_limit
    // CHECK: } else {
    // CHECK-NEXT: tt.load {{[^{]*}} : tensor
    %10 = tt.load %4, %9, %cst {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot1>
    tt.return %10 : tensor<64x32xf16, #dot1>
  }
}

// -----

// COM: Regression test: a rank-3 row-limit mask whose bounded dim (dim 1) is
// COM: NOT the dim getBlockIOLoadTileSize picks as the tile's pitch dim (dim
// COM: 0, a batch dim, with no register packing). Folding the bound into
// COM: base_height would apply it to the wrong dim, so the pass must fall
// COM: back to per-element masking. Dim 0 is left a pure broadcast (no
// COM: address term): the bug is about tile dim selection, not addressing.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_wrong_pitch_dim
  tt.func @row_limit_mask_wrong_pitch_dim(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_base: i32 {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 16 : i32}) -> tensor<2x8x64xf16, #blocked> {
    %zero = arith.constant dense<0.000000e+00> : tensor<2x8x64xf16, #blocked>
    %c64 = arith.constant dense<64> : tensor<1x8x1xi32, #blocked>
    %r1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x8xi32, #s2>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x8xi32, #s2> -> tensor<1x8x1xi32, #blocked>
    %o1 = arith.muli %e1, %c64 : tensor<1x8x1xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x8x1xi32, #blocked> -> tensor<2x8x64xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<2x8x64x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %ps, %b1 : tensor<2x8x64x!tt.ptr<f16>, #blocked>, tensor<2x8x64xi32, #blocked>
    %rb = tt.splat %row_base : i32 -> tensor<8xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %rows = arith.addi %rb, %r1 : tensor<8xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %bs = tt.splat %bound : i32 -> tensor<8xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %cmp = arith.cmpi slt, %rows, %bs : tensor<8xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %m1 = tt.expand_dims %cmp {axis = 0 : i32} : tensor<8xi1, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x8xi1, #s2>
    %m2 = tt.expand_dims %m1 {axis = 2 : i32} : tensor<1x8xi1, #s2> -> tensor<1x8x1xi1, #blocked>
    %mask = tt.broadcast %m2 : tensor<1x8x1xi1, #blocked> -> tensor<2x8x64xi1, #blocked>
    // CHECK: ttig.2d_block_load_from_ptr
    // CHECK-SAME: %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}
    // CHECK-NOT: ttig.block_io_runtime_row_limit
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<2x8x64x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<2x8x64xf16, #blocked>
  }
}

// -----

// COM: A rank-3 column-only boundary mask, in a layout whose tallest tile takes
// COM: its rows from the batch dim 0 (height 32) rather than dim 1 (height 2).
// COM: base_width clamps the contiguous dim either way, so the tile keeps
// COM: its 32 rows.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
#s1 = #ttg.slice<{dim = 1, parent = #blocked}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @col_limit_mask_rank3_batch_rows
  tt.func @col_limit_mask_rank3_batch_rows(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %col_bound: i32 {tt.divisibility = 16 : i32}) -> tensor<32x2x128xf16, #blocked> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x2x128xf16, #blocked>
    %c256 = arith.constant dense<256> : tensor<32x1x1xi32, #blocked>
    %c128 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>> -> tensor<32x1xi32, #s2>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #s2> -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %c256 : tensor<32x1x1xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x2xi32, #s2>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #s2> -> tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %c128 : tensor<1x2x1xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>> -> tensor<1x128xi32, #s1>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #s1> -> tensor<1x1x128xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %off01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %off01, %b2 : tensor<32x2x128xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %ps, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    %cb = tt.splat %col_bound : i32 -> tensor<1x1x128xi32, #blocked>
    %cmp = arith.cmpi slt, %e2, %cb : tensor<1x1x128xi32, #blocked>
    %mask = tt.broadcast %cmp : tensor<1x1x128xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    // CHECK-DAG: %[[PITCH:.*]] = arith.constant 512 : i32
    // CHECK-DAG: %[[H:.*]] = arith.constant 32 : i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[PITCH]], %[[H]], %{{[^ ]*}} {row_major} {ttig.block_io_runtime_col_limit} : (tensor<32x2x128x!tt.ptr<f16>, #blocked>, i32, i32, i32) -> tensor<32x2x128xf16, #blocked>
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }
}

// -----

// COM: As above, with a batch-dim predicate (`nb` of unknown divisibility)
// COM: ANDed in. It is not absorbed: it is forwarded as the mask, and the LLVM
// COM: lowering sizes its tile with its axis info, which gives dim 0 a
// COM: constancy of 1. This pass sizes the tile with it too, so both put the
// COM: rows on dim 1: height 2 with dim 1's pitch (256 bytes), not dim 0's.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
#s1 = #ttg.slice<{dim = 1, parent = #blocked}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @col_limit_mask_rank3_batch_pred
  tt.func @col_limit_mask_rank3_batch_pred(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %col_bound: i32 {tt.divisibility = 16 : i32}, %nb: i32) -> tensor<32x2x128xf16, #blocked> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x2x128xf16, #blocked>
    %c256 = arith.constant dense<256> : tensor<32x1x1xi32, #blocked>
    %c128 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>> -> tensor<32x1xi32, #s2>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #s2> -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %c256 : tensor<32x1x1xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x2xi32, #s2>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #s2> -> tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %c128 : tensor<1x2x1xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>> -> tensor<1x128xi32, #s1>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #s1> -> tensor<1x1x128xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %off01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %off01, %b2 : tensor<32x2x128xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %ps, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    %cb = tt.splat %col_bound : i32 -> tensor<1x1x128xi32, #blocked>
    %cmp = arith.cmpi slt, %e2, %cb : tensor<1x1x128xi32, #blocked>
    %cmask = tt.broadcast %cmp : tensor<1x1x128xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    %nbs = tt.splat %nb : i32 -> tensor<32x1x1xi32, #blocked>
    %bcmp = arith.cmpi slt, %e0, %nbs : tensor<32x1x1xi32, #blocked>
    %bmask = tt.broadcast %bcmp : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    %mask = arith.andi %bmask, %cmask : tensor<32x2x128xi1, #blocked>
    // CHECK: %[[BM:.*]] = tt.broadcast %{{.*}} : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %c256_i32{{[_0-9]*}}, %c2_i32{{[_0-9]*}}, %{{[^,]*}}, %[[BM]], %{{[^ ]*}} {row_major} {ttig.block_io_runtime_col_limit} : (tensor<32x2x128x!tt.ptr<f16>, #blocked>, i32, i32, i32, tensor<32x2x128xi1, #blocked>, tensor<32x2x128xf16, #blocked>) -> tensor<32x2x128xf16, #blocked>
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }
}

// -----

// COM: The same batch-dim predicate with a row bound on dim 1 in place of the
// COM: column bound. With the predicate the tile puts its rows on dim 1, but
// COM: dim 1 has only 2 rows: a 2-row tile costs more than the masked path's
// COM: one-row messages, so the load keeps the whole mask (masked fallback,
// COM: one row per message).
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
#s1 = #ttg.slice<{dim = 1, parent = #blocked}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_rank3_dim1_batch_pred
  tt.func @row_limit_mask_rank3_dim1_batch_pred(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_bound: i32, %nb: i32) -> tensor<32x2x128xf16, #blocked> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x2x128xf16, #blocked>
    %c256 = arith.constant dense<256> : tensor<32x1x1xi32, #blocked>
    %c128 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>> -> tensor<32x1xi32, #s2>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #s2> -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %c256 : tensor<32x1x1xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x2xi32, #s2>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #s2> -> tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %c128 : tensor<1x2x1xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>> -> tensor<1x128xi32, #s1>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #s1> -> tensor<1x1x128xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %off01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %off01, %b2 : tensor<32x2x128xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %ps, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    %rb = tt.splat %row_bound : i32 -> tensor<1x2x1xi32, #blocked>
    %cmp = arith.cmpi slt, %e1, %rb : tensor<1x2x1xi32, #blocked>
    %cmask = tt.broadcast %cmp : tensor<1x2x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    %nbs = tt.splat %nb : i32 -> tensor<32x1x1xi32, #blocked>
    %bcmp = arith.cmpi slt, %e0, %nbs : tensor<32x1x1xi32, #blocked>
    %bmask = tt.broadcast %bcmp : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    %mask = arith.andi %bmask, %cmask : tensor<32x2x128xi1, #blocked>
    // CHECK: %[[M:.*]] = arith.andi %{{.*}}, %{{.*}} : tensor<32x2x128xi1, #blocked>
    // CHECK-NOT: arith.minsi
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %c256_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %{{[^,]*}}, %[[M]], %{{[^ ]*}} {row_major} :
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }
}

// -----

// COM: Same with 4 rows on dim 1: a 4-row tile is worth it, so the row bound
// COM: becomes `base_height` and the batch predicate is forwarded as the mask.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
#s1 = #ttg.slice<{dim = 1, parent = #blocked}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_limit_mask_rank3_dim1_batch_pred_4rows
  tt.func @row_limit_mask_rank3_dim1_batch_pred_4rows(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %row_bound: i32, %nb: i32) -> tensor<32x4x128xf16, #blocked> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x4x128xf16, #blocked>
    %c512 = arith.constant dense<512> : tensor<32x1x1xi32, #blocked>
    %c128 = arith.constant dense<128> : tensor<1x4x1xi32, #blocked>
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>> -> tensor<32x1xi32, #s2>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #s2> -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %c512 : tensor<32x1x1xi32, #blocked>
    %r1 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x4xi32, #s2>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x4xi32, #s2> -> tensor<1x4x1xi32, #blocked>
    %o1 = arith.muli %e1, %c128 : tensor<1x4x1xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>> -> tensor<1x128xi32, #s1>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #s1> -> tensor<1x1x128xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x4x128xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x4x1xi32, #blocked> -> tensor<32x4x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x4x128xi32, #blocked>
    %off01 = arith.addi %b0, %b1 : tensor<32x4x128xi32, #blocked>
    %off = arith.addi %off01, %b2 : tensor<32x4x128xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x4x128x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %ps, %off : tensor<32x4x128x!tt.ptr<f16>, #blocked>, tensor<32x4x128xi32, #blocked>
    %rb = tt.splat %row_bound : i32 -> tensor<1x4x1xi32, #blocked>
    %cmp = arith.cmpi slt, %e1, %rb : tensor<1x4x1xi32, #blocked>
    %cmask = tt.broadcast %cmp : tensor<1x4x1xi1, #blocked> -> tensor<32x4x128xi1, #blocked>
    %nbs = tt.splat %nb : i32 -> tensor<32x1x1xi32, #blocked>
    %bcmp = arith.cmpi slt, %e0, %nbs : tensor<32x1x1xi32, #blocked>
    %bmask = tt.broadcast %bcmp : tensor<32x1x1xi1, #blocked> -> tensor<32x4x128xi1, #blocked>
    %mask = arith.andi %bmask, %cmask : tensor<32x4x128xi1, #blocked>
    // CHECK: %[[BM:.*]] = tt.broadcast %{{.*}} : tensor<32x1x1xi1, #blocked> -> tensor<32x4x128xi1, #blocked>
    // CHECK: %[[RB:.*]] = arith.extsi %{{.*}} : i32 to i64
    // CHECK: %[[LO:.*]] = arith.maxsi %[[RB]], %c0_i64 : i64
    // CHECK: %[[CL:.*]] = arith.minsi %[[LO]], %c4_i64 : i64
    // CHECK: %[[H:.*]] = arith.trunci %[[CL]] : i64 to i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %c256_i32{{[_0-9]*}}, %[[H]], %{{[^,]*}}, %[[BM]], %{{[^ ]*}} {row_major} {ttig.block_io_runtime_row_limit}
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<32x4x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x4x128xf16, #blocked>
  }
}

// -----

// COM: As above, with the batch-dim predicate ANDed with a uniform flag
// COM: before the broadcast. `collectConjuncts` looks through the broadcast,
// COM: so the leftover conjuncts are two 32x1x1 values, not of mask type. Each
// COM: is constant along the broadcast dims 1 and 2, so the tile still puts
// COM: its rows on dim 1 (height 2, dim 1's 256-byte pitch).
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
#s1 = #ttg.slice<{dim = 1, parent = #blocked}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @col_limit_mask_rank3_narrow_batch_pred
  tt.func @col_limit_mask_rank3_narrow_batch_pred(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %col_bound: i32 {tt.divisibility = 16 : i32}, %nb: i32, %flag: i1) -> tensor<32x2x128xf16, #blocked> {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x2x128xf16, #blocked>
    %c256 = arith.constant dense<256> : tensor<32x1x1xi32, #blocked>
    %c128 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>> -> tensor<32x1xi32, #s2>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #s2> -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %c256 : tensor<32x1x1xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #s2}>> -> tensor<1x2xi32, #s2>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #s2> -> tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %c128 : tensor<1x2x1xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #s1}>> -> tensor<1x128xi32, #s1>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #s1> -> tensor<1x1x128xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %off01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %off01, %b2 : tensor<32x2x128xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %ps, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    %cb = tt.splat %col_bound : i32 -> tensor<1x1x128xi32, #blocked>
    %cmp = arith.cmpi slt, %e2, %cb : tensor<1x1x128xi32, #blocked>
    %cmask = tt.broadcast %cmp : tensor<1x1x128xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    %nbs = tt.splat %nb : i32 -> tensor<32x1x1xi32, #blocked>
    %bcmp = arith.cmpi slt, %e0, %nbs : tensor<32x1x1xi32, #blocked>
    %fs = tt.splat %flag : i1 -> tensor<32x1x1xi1, #blocked>
    %narrow = arith.andi %bcmp, %fs : tensor<32x1x1xi1, #blocked>
    %bmask = tt.broadcast %narrow : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    %mask = arith.andi %bmask, %cmask : tensor<32x2x128xi1, #blocked>
    // COM: The two leftover conjuncts are broadcast and ANDed into the mask.
    // CHECK: arith.constant 256 : i32
    // CHECK: %[[B0:.*]] = tt.broadcast %{{.*}} : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    // CHECK-NEXT: %[[B1:.*]] = tt.broadcast %{{.*}} : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    // CHECK-NEXT: %[[BM:.*]] = arith.andi %[[B0]], %[[B1]] : tensor<32x2x128xi1, #blocked>
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %c256_i32{{[_0-9]*}}, %c2_i32{{[_0-9]*}}, %{{[^,]*}}, %[[BM]], %{{[^ ]*}} {row_major} {ttig.block_io_runtime_col_limit}
    %v = tt.load %ptr, %mask, %zero {ttig.block_io = "row_major"} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }
}

// -----

// COM: Env var TRITON_INTEL_ONE_MATRIX_PER_LOAD_BT=1 forces the attribute on
// COM: all loads, even those without it originally.
// RUN: env TRITON_INTEL_ONE_MATRIX_PER_LOAD_BT=1 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s --check-prefix=ENV-CHECK
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // ENV-CHECK-LABEL: tt.func @pointer_load_env_override
  tt.func @pointer_load_env_override(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    // ENV-CHECK: ttig.2d_block_load_from_ptr
    // ENV-CHECK-SAME: ttig.one_matrix_per_load
    %5 = tt.load %4 {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %5 : tensor<64x32xf16, #dot0>
  }
}

// -----

// COM: Same as @masked_pointer_load_no_other with packed fp4 elements. fp4e2m1x2
// COM: has no constants of its own, so the zero padding is an i8 zero splat
// COM: bitcast to the load type.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @masked_pointer_load_no_other_fp4x2
  tt.func @masked_pointer_load_no_other_fp4x2(%arg0: !tt.ptr<!tt.fp4e2m1x2> {tt.divisibility = 16 : i32}, %arg1: i1) -> tensor<64x32x!tt.fp4e2m1x2, #dot0> {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<!tt.fp4e2m1x2> -> tensor<1x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0> -> tensor<64x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>
    %mask = tt.splat %arg1 : i1 -> tensor<64x32xi1, #dot0>
    // CHECK: %[[ZERO_CST:.*]] = arith.constant 0 : i8
    // CHECK: %[[ZERO_SPLAT:.*]] = tt.splat %[[ZERO_CST]] : i8 -> tensor<64x32xi8
    // CHECK: %[[OTHER:.*]] = tt.bitcast %[[ZERO_SPLAT]] : {{.*}} -> tensor<64x32x!tt.fp4e2m1x2
    // CHECK: ttig.2d_block_load_from_ptr {{.*}}, %[[OTHER]] {row_major}
    %7 = tt.load %4, %mask {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>
    tt.return %7 : tensor<64x32x!tt.fp4e2m1x2, #dot0>
  }
}

// -----

// COM: Rank-3 pointer load whose lanes leave the row dim open. Dim 1 owns one
// COM: unit-stride register base (2 rows) and dim 0 five (32 rows). The row dim
// COM: is the one that gives the tallest tile, dim 0, so the pitch is its
// COM: stride (256 x 2 B) and the height its extent: taking dim 1 instead needs
// COM: 16x the messages.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @rank3_tallest_row_dim
  tt.func @rank3_tallest_row_dim(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x2x128xf16, #blocked> {
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<32x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<32x1x1xi32, #blocked>
    %s0 = arith.constant dense<256> : tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %s0 : tensor<32x1x1xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<1x2x1xi32, #blocked>
    %s1 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %s1 : tensor<1x2x1xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>> -> tensor<1x128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1x1x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %a01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %a01, %b2 : tensor<32x2x128xi32, #blocked>
    %p = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %p, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    // CHECK: %[[P:.*]] = arith.constant 512 : i32
    // CHECK: %[[H:.*]] = arith.constant 32 : i32
    // CHECK: %[[W:.*]] = arith.constant 64 : i32
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[P]], %[[H]], %[[W]] {row_major}
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }

  // COM: Same with a runtime stride on dim 0. The tile takes its pitch from
  // COM: dim 0, a batch dim MaterializeBlockPointer did not check, so the pitch
  // COM: (e.g. 258 x 2 B, not a multiple of 16) is checked when the kernel runs.
  // CHECK-LABEL: tt.func @rank3_tallest_row_dim_runtime_batch_stride
  // CHECK-SAME: %[[BS:[a-z0-9_]+]]: i32)
  tt.func @rank3_tallest_row_dim_runtime_batch_stride(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bs: i32) -> tensor<32x2x128xf16, #blocked> {
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<32x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<32x1x1xi32, #blocked>
    %s0 = tt.splat %bs : i32 -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %s0 : tensor<32x1x1xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<1x2x1xi32, #blocked>
    %s1 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %s1 : tensor<1x2x1xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>> -> tensor<1x128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1x1x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %a01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %a01, %b2 : tensor<32x2x128xi32, #blocked>
    %p = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %p, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    // CHECK: %[[P:.*]] = arith.muli %[[BS]], %{{.*}} : i32
    // CHECK: %[[BS64:.*]] = arith.extsi %[[BS]] : i32 to i64
    // CHECK: %[[PB:.*]] = arith.muli %[[BS64]], %{{.*}} : i64
    // CHECK: %[[LOW:.*]] = arith.andi %[[PB]], %c15_i64 : i64
    // CHECK: arith.cmpi eq, %[[LOW]], %c0_i64 : i64
    // CHECK: arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK-NEXT: %[[OK:.*]] = arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK: scf.if %[[OK]]
    // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[P]], %{{.*}}, %{{.*}} {row_major}
    // CHECK: } else {
    // CHECK-NEXT: tt.load {{[^{]*}} : tensor
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }
  // COM: Same, as in a loop MaterializeBlockPointer versioned on the pitch of
  // COM: dim 1 (`ttig.block_io_checked_pitch_dim = 1`): the tile takes its
  // COM: pitch from dim 0, which was not checked, and a check here would put
  // COM: the fallback load inside the loop, so the load is left as it is.
  // CHECK-LABEL: tt.func @rank3_checked_pitch_dim_mismatch
  tt.func @rank3_checked_pitch_dim_mismatch(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bs: i32) -> tensor<32x2x128xf16, #blocked> {
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<32x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<32x1x1xi32, #blocked>
    %s0 = tt.splat %bs : i32 -> tensor<32x1x1xi32, #blocked>
    %o0 = arith.muli %e0, %s0 : tensor<32x1x1xi32, #blocked>
    %b0 = tt.broadcast %o0 : tensor<32x1x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %r1 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %e1a = tt.expand_dims %r1 {axis = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %e1 = tt.expand_dims %e1a {axis = 2 : i32} : tensor<1x2xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<1x2x1xi32, #blocked>
    %s1 = arith.constant dense<128> : tensor<1x2x1xi32, #blocked>
    %o1 = arith.muli %e1, %s1 : tensor<1x2x1xi32, #blocked>
    %b1 = tt.broadcast %o1 : tensor<1x2x1xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %r2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %e2a = tt.expand_dims %r2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>> -> tensor<1x128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %e2 = tt.expand_dims %e2a {axis = 1 : i32} : tensor<1x128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1x1x128xi32, #blocked>
    %b2 = tt.broadcast %e2 : tensor<1x1x128xi32, #blocked> -> tensor<32x2x128xi32, #blocked>
    %a01 = arith.addi %b0, %b1 : tensor<32x2x128xi32, #blocked>
    %off = arith.addi %a01, %b2 : tensor<32x2x128xi32, #blocked>
    %p = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x2x128x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %p, %off : tensor<32x2x128x!tt.ptr<f16>, #blocked>, tensor<32x2x128xi32, #blocked>
    // CHECK-NOT: scf.if
    // CHECK-NOT: ttig.2d_block_load_from_ptr
    // CHECK: tt.load %{{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 1 : i32}
    // CHECK-NOT: ttig.2d_block_load_from_ptr
    %v = tt.load %ptrs {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 1 : i32} : tensor<32x2x128x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x2x128xf16, #blocked>
  }
}
