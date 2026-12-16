// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// COM: Test that ttig.2d_block_load with dot_op A encoding generates
// COM: triton_gen.2Dblockload instructions.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_dot_a
  tt.func public @block_load_dot_a(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // For DPAS A with f16: tile_height=8, tile_width=16, v_blocks=2.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major} : !tt.ptr<f16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test that ttig.2d_block_load with pad_nan generates block loads
// COM: followed by NaN select for out-of-bounds elements.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_pad_nan
  tt.func public @block_load_pad_nan(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload
    // CHECK: llvm.select
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major, pad_nan} : !tt.ptr<f16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test column-major block load with pad_nan. Exercises the dim-swap in
// COM: the NaN mask path (surfaceColDim/surfaceRowDim differ from row_major).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_column_major_pad_nan
  tt.func public @block_load_column_major_pad_nan(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload {{.*}} transpose = true
    // CHECK: llvm.select
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {column_major, pad_nan} : !tt.ptr<f16> -> tensor<32x32xf16, #dot1>
    tt.return
  }
}

// -----

// COM: Test column-major (transposed) block load with dot_op B encoding.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_column_major
  tt.func public @block_load_column_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload {{.*}} transpose = true
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {column_major} : !tt.ptr<f16> -> tensor<32x32xf16, #dot1>
    tt.return
  }
}

// -----

// COM: Test ttig.2d_block_load_from_ptr (pointer-tensor based) generates
// COM: triton_gen.2Dblockload instructions.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr
  tt.func public @block_load_from_ptr(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 1 : i32
    // COM: The pointer is broadcast along the rows (base_height 1), so the two messages that
    // COM: differ only in their row read the same data: one 2D block load serves both.
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK: llvm.return
    %width = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width {row_major} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test ttig.2d_block_load_from_ptr with a sub-64-byte base_width. The
// COM: per-warp base_width (16 cols * 2 bytes = 32) is below the HW minimum,
// COM: so the lowering must floor the adjusted base_width to 64 bytes via
// COM: umax before emitting triton_gen.2Dblockload (see verifier constraint
// COM: "base width should be >= 64").
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_small_base_width
  tt.func public @block_load_from_ptr_small_base_width(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x16xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x16x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x16x!tt.ptr<f16>, #dot0>, tensor<1x16xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x16x!tt.ptr<f16>, #dot0> -> tensor<64x16x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 128 : i32
    %height = arith.constant 1 : i32
    // CHECK: %[[C64:.*]] = llvm.mlir.constant(64 : i32) : i32
    // CHECK: llvm.intr.umax(%{{.*}}, %[[C64]]) : (i32, i32) -> i32
    // CHECK: triton_gen.2Dblockload
    %width_1 = arith.constant 32 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_1 {row_major} : (tensor<64x16x!tt.ptr<f16>, #dot0>, i32, i32, i32) -> tensor<64x16xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test ttig.2d_block_load_from_ptr with mask generates block loads
// COM: with predicated out-of-bounds handling (select with other).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_masked
  tt.func public @block_load_from_ptr_masked(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %true = arith.constant dense<true> : tensor<64x32xi1, #dot0>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 8 : i32
    // CHECK: llvm.select {{.*}} : i1, i32
    // CHECK: triton_gen.2Dblockload
    // CHECK: llvm.select
    %width_2 = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_2, %true, %cst {row_major} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32, tensor<64x32xi1, #dot0>, tensor<64x32xf16, #dot0>) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test ttig.2d_block_load_from_ptr with stride=0 (broadcast). The
// COM: base_height=1 triggers row replication via shufflevector.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_broadcast
  tt.func public @block_load_from_ptr_broadcast(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 1 : i32
    // CHECK: triton_gen.2Dblockload
    // CHECK: llvm.shufflevector
    %width_3 = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_3 {row_major} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: A stride=0 (broadcast) load whose row mask changes between the two
// COM: messages of a warp (%lo is a multiple of 16, so each 8-row message has
// COM: one predicate). The messages share one 2D block load, predicated on the
// COM: OR of their predicates, and each message selects its own rows with its
// COM: own predicate, so a message whose rows are masked off gets `other`.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_broadcast_masked_rows
  tt.func public @block_load_from_ptr_broadcast_masked_rows(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lo: i32 {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %lo_splat = tt.splat %lo : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %in_rows = arith.cmpi sge, %rows, %lo_splat : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %in_rows_2d = tt.expand_dims %in_rows {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %mask = tt.broadcast %in_rows_2d : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    %other = arith.constant dense<3.000000e+00> : tensor<64x32xf16, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 1 : i32
    %width = arith.constant 64 : i32
    // CHECK: [[PRED0:%.*]] = llvm.trunc {{.*}} : i8 to i1
    // CHECK: [[PRED1:%.*]] = llvm.trunc {{.*}} : i8 to i1
    // CHECK: [[ANY:%.*]] = llvm.or [[PRED0]], [[PRED1]] : i1
    // CHECK: [[Y:%.*]] = llvm.select [[ANY]], {{.*}} : i1, i32
    // CHECK: triton_gen.2Dblockload {{.*}}, [[Y]] {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK: llvm.select [[PRED0]], {{.*}} : i1, vector<8xf16>
    // CHECK: llvm.select [[PRED0]], {{.*}} : i1, vector<8xf16>
    // CHECK: llvm.select [[PRED1]], {{.*}} : i1, vector<8xf16>
    // CHECK: llvm.select [[PRED1]], {{.*}} : i1, vector<8xf16>
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK: llvm.return
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width, %mask, %other {row_major} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32, tensor<64x32xi1, #dot0>, tensor<64x32xf16, #dot0>) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: As above with a zero `other`, which the lowering drops (isZeroFillConst):
// COM: each message selects between the shared load and an explicit zero with
// COM: its own predicate, rather than relying on the hardware's out-of-bounds
// COM: fill, since the shared load may have read for the other message.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_broadcast_masked_rows_zero_other
  tt.func public @block_load_from_ptr_broadcast_masked_rows_zero_other(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lo: i32 {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %lo_splat = tt.splat %lo : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %in_rows = arith.cmpi sge, %rows, %lo_splat : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %in_rows_2d = tt.expand_dims %in_rows {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi1, #dot0>
    %mask = tt.broadcast %in_rows_2d : tensor<64x1xi1, #dot0> -> tensor<64x32xi1, #dot0>
    %other = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 1 : i32
    %width = arith.constant 64 : i32
    // CHECK: [[ANY:%.*]] = llvm.or [[PRED0:%.*]], [[PRED1:%.*]] : i1
    // CHECK: [[ZERO:%.*]] = llvm.mlir.constant(0.000000e+00 : f16) : f16
    // CHECK: [[Y:%.*]] = llvm.select [[ANY]], {{.*}} : i1, i32
    // CHECK: triton_gen.2Dblockload {{.*}}, [[Y]] {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK-COUNT-7: llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK: [[Z0:%.*]] = llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK-NEXT: llvm.select [[PRED0]], {{%.*}}, [[Z0]] : i1, vector<8xf16>
    // CHECK-COUNT-7: llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK: [[Z1:%.*]] = llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK-NEXT: llvm.select [[PRED0]], {{%.*}}, [[Z1]] : i1, vector<8xf16>
    // CHECK-COUNT-7: llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK: [[Z2:%.*]] = llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK-NEXT: llvm.select [[PRED1]], {{%.*}}, [[Z2]] : i1, vector<8xf16>
    // CHECK-COUNT-7: llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK: [[Z3:%.*]] = llvm.insertelement [[ZERO]], {{%.*}}[{{%.*}} : i32] : vector<8xf16>
    // CHECK-NEXT: llvm.select [[PRED1]], {{%.*}}, [[Z3]] : i1, vector<8xf16>
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK: llvm.return
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width, %mask, %other {row_major} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32, tensor<64x32xi1, #dot0>, tensor<64x32xf16, #dot0>) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Messages at equal offsets in every dim share one load and one address:
// COM: the 16 registers that replicate this [1, 64] DPAS row (#8829) would
// COM: otherwise each shuffle the address and re-read the same row.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 4], repCluster = [2, 1], A = [16, 16], B = [16, 16], C = [16, 16]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [16, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_replicated_row
  tt.func public @block_load_from_ptr_replicated_row(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %col: i32) {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %1 = tt.splat %col : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %2 = arith.addi %1, %0 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x64xi32, #mma>
    %4 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x64x!tt.ptr<bf16>, #mma>
    %5 = tt.addptr %4, %3 : tensor<1x64x!tt.ptr<bf16>, #mma>, tensor<1x64xi32, #mma>
    %pitch = arith.constant 192 : i32
    %height = arith.constant 1 : i32
    %width = arith.constant 32 : i32
    // CHECK: llvm.call spir_funccc @_Z17sub_group_shufflelj
    // CHECK-NOT: @_Z17sub_group_shufflelj
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 1, v_blocks = 1
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK-NOT: @_Z17sub_group_shufflelj
    // CHECK: llvm.return
    %6 = ttig.2d_block_load_from_ptr %5, %pitch, %height, %width {row_major} : (tensor<1x64x!tt.ptr<bf16>, #mma>, i32, i32, i32) -> tensor<1x64xbf16, #mma>
    tt.return
  }

  // COM: A non-broadcast load of single-row messages also has base_height 1,
  // COM: but its messages read different rows (w and w + 16): no shared load.
  // CHECK-LABEL: @block_load_from_ptr_single_row_messages
  tt.func @block_load_from_ptr_single_row_messages(%ptrs: tensor<32x16x!tt.ptr<bf16>, #blocked>, %pitch: i32, %width: i32) {
    %height = arith.constant 1 : i32
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} tile_height = 1,
    %0 = ttig.2d_block_load_from_ptr %ptrs, %pitch, %height, %width {row_major} : (tensor<32x16x!tt.ptr<bf16>, #blocked>, i32, i32, i32) -> tensor<32x16xbf16, #blocked>
    tt.return
  }

  // COM: Copies of one message share its predicate, so a predicated descriptor
  // COM: load keeps its NaN padding instead of the broadcast-row zero fill.
  // CHECK-LABEL: @block_load_replicated_row_pad_nan
  tt.func public @block_load_replicated_row_pad_nan(%arg0: !tt.ptr<bf16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    // CHECK: llvm.select {{.*}} : vector<1xi1>, vector<1xbf16>
    // CHECK-NOT: triton_gen.2Dblockload
    // CHECK: llvm.return
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_offsets[%arg6] batch_shapes[%arg7] {row_major, pad_nan} : !tt.ptr<bf16> -> tensor<1x64xbf16, #mma>
    tt.return
  }
}

// -----

// COM: Runtime (non-foldable) base_height; the tile splits into 2 sub-tile
// COM: messages (row offsets 0, 8). The CHECK-NOT on message 1 (scoped to
// COM: the icmp, not the sub, so it isn't shadowed by CHECK-NOT's
// COM: exclusive-of-next-match rule) catches a row/col offset swap.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_row_limit_runtime
  tt.func public @block_load_from_ptr_row_limit_runtime(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %height: i32) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    // Column offset, bound so the row-limit sub below can be checked to use
    // a *different* value (catches a row/col offset swap).
    // CHECK: %[[NEGX0:.*]] = llvm.sub %{{.*}}, %[[COLOFF0:.*]] : i32
    // CHECK: llvm.getelementptr %{{.*}}[%[[NEGX0]]]
    // CHECK-NOT: llvm.sub %arg1, %[[COLOFF0]] : i32
    // CHECK: %[[PRED0:.*]] = llvm.icmp "sgt" %[[LOCAL0:.*]], %{{.*}} : i32
    // CHECK: %[[HEIGHT0:.*]] = llvm.intr.smax(%[[LOCAL0]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: %[[Y0:.*]] = llvm.select %[[PRED0]], %{{.*}}, %[[HEIGHT0]] : i1, i32
    // CHECK: triton_gen.2Dblockload %{{.*}}, %{{.*}}, %[[HEIGHT0]], %{{.*}}, %{{.*}}, %[[Y0]] {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    // COM: Message 2 runs the same code path; a terser check suffices here.
    // CHECK: %[[LOCAL1:.*]] = llvm.sub %arg1, %{{.*}} : i32
    // CHECK: llvm.icmp "sgt" %[[LOCAL1]], %{{.*}} : i32
    // CHECK: llvm.intr.smax(%[[LOCAL1]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    %width_4 = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_4 {row_major} {ttig.block_io_runtime_row_limit} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Column-major (transpose) counterpart of @..._runtime: the pitch dim
// COM: is colDim, so blockRowIdx/blockColIdx swap relative to row-major.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_row_limit_column_major
  tt.func public @block_load_from_ptr_row_limit_column_major(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %height: i32) {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot1}>> -> tensor<1x64xi32, #dot1>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x64x!tt.ptr<f16>, #dot1>
    %3 = tt.addptr %2, %1 : tensor<1x64x!tt.ptr<f16>, #dot1>, tensor<1x64xi32, #dot1>
    %4 = tt.broadcast %3 : tensor<1x64x!tt.ptr<f16>, #dot1> -> tensor<32x64x!tt.ptr<f16>, #dot1>
    %pitch = arith.constant 64 : i32
    // CHECK: %[[LOCAL0:.*]] = llvm.sub %arg1, %{{.*}} : i32
    // CHECK: %[[PRED0:.*]] = llvm.icmp "sgt" %[[LOCAL0]], %{{.*}} : i32
    // CHECK: %[[HEIGHT0:.*]] = llvm.intr.smax(%[[LOCAL0]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: %[[Y0:.*]] = llvm.select %[[PRED0]], %{{.*}}, %[[HEIGHT0]] : i1, i32
    // CHECK: triton_gen.2Dblockload %{{.*}}, %{{.*}}, %[[HEIGHT0]], %{{.*}}, %{{.*}}, %[[Y0]] {{.*}} transpose = true
    %width_5 = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_5 {column_major} {ttig.block_io_runtime_row_limit} : (tensor<32x64x!tt.ptr<f16>, #dot1>, i32, i32, i32) -> tensor<32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: Row-limit height combined with a mask/other (matchRowLimitMask's
// COM: leftover extraPred) must AND both into the same per-message pred.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_row_limit_with_mask
  tt.func public @block_load_from_ptr_row_limit_with_mask(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %height: i32, %pred: i1) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %mask = tt.splat %pred : i1 -> tensor<64x32xi1, #dot0>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    // CHECK: %[[LOCAL0:.*]] = llvm.sub %arg1, %{{.*}} : i32
    // CHECK: %[[PRED0:.*]] = llvm.icmp "sgt" %[[LOCAL0]], %{{.*}} : i32
    // CHECK: %[[HEIGHT0:.*]] = llvm.intr.smax(%[[LOCAL0]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: %[[MASKPRED0:.*]] = llvm.trunc %{{.*}} : i8 to i1
    // CHECK: %[[AND0:.*]] = llvm.and %[[PRED0]], %[[MASKPRED0]] : i1
    // CHECK: %[[Y0:.*]] = llvm.select %[[AND0]], %{{.*}}, %[[HEIGHT0]] : i1, i32
    // CHECK: triton_gen.2Dblockload %{{.*}}, %{{.*}}, %[[HEIGHT0]], %{{.*}}, %{{.*}}, %[[Y0]]
    %width_6 = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_6, %mask, %cst {row_major} {ttig.block_io_runtime_row_limit} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32, tensor<64x32xi1, #dot0>, tensor<64x32xf16, #dot0>) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: base_height folds to constant 1; row-limit must still take the
// COM: icmp/smax path on both messages, not the stride=0 broadcast path.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_row_limit_const_one
  tt.func public @block_load_from_ptr_row_limit_const_one(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 1 : i32
    // CHECK: llvm.icmp "sgt" %[[SUB0:.*]], %{{.*}} : i32
    // CHECK: %[[HEIGHT0:.*]] = llvm.intr.smax(%[[SUB0]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: triton_gen.2Dblockload %{{.*}}, %{{.*}}, %[[HEIGHT0]], %{{.*}}, %{{.*}}, %{{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    // CHECK: llvm.icmp "sgt" %[[SUB1:.*]], %{{.*}} : i32
    // CHECK: %[[HEIGHT1:.*]] = llvm.intr.smax(%[[SUB1]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: triton_gen.2Dblockload %{{.*}}, %{{.*}}, %[[HEIGHT1]], %{{.*}}, %{{.*}}, %{{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    // CHECK-NOT: llvm.insertelement
    %width_7 = arith.constant 64 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_7 {row_major} {ttig.block_io_runtime_row_limit} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: A column-limit `base_width` is not widened per message (no umax); under
// COM: 64 bytes the origin moves left by the shortfall instead.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_col_limit_runtime
  tt.func public @block_load_from_ptr_col_limit_runtime(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %width: i32) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<f16>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<f16>, #dot0> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 8 : i32
    // CHECK: %[[SHORT:.*]] = llvm.sub %{{.*}}, %arg1 : i32
    // CHECK: %[[SHORTB:.*]] = llvm.intr.smax(%[[SHORT]], %{{.*}}) : (i32, i32) -> i32
    // CHECK: %[[SHORTE:.*]] = llvm.udiv %[[SHORTB]], %{{.*}} : i32
    // CHECK: %[[X:.*]] = llvm.add %{{.*}}, %[[SHORTE]] : i32
    // CHECK: %[[W:.*]] = llvm.add %arg1, %[[SHORTB]] : i32
    // CHECK: %[[NEGX:.*]] = llvm.sub %{{.*}}, %[[X]] : i32
    // CHECK: llvm.getelementptr %{{.*}}[%[[NEGX]]]
    // CHECK-NOT: llvm.intr.umax
    // CHECK: triton_gen.2Dblockload %{{.*}}, %[[W]], %{{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width {row_major} {ttig.block_io_runtime_col_limit} : (tensor<64x32x!tt.ptr<f16>, #dot0>, i32, i32, i32) -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: A row mask of constancy 4 clamps the operand-C tile to 4 rows; the
// COM: 8x16 C-instruction message is only used when the clamped tile holds it.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_dpas_c_row_constancy
  tt.func public @block_load_from_ptr_dpas_c_row_constancy(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<8x32xf16, #dpas>
    %c4 = arith.constant dense<4> : tensor<8xi32, #ttg.slice<{dim = 1, parent = #dpas}>>
    %c8 = arith.constant dense<8> : tensor<8xi32, #ttg.slice<{dim = 1, parent = #dpas}>>
    %ld = arith.constant dense<32> : tensor<8x1xi32, #dpas>
    %r = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #dpas}>>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #dpas}>> -> tensor<8x1xi32, #dpas>
    %ro = arith.muli %r2, %ld : tensor<8x1xi32, #dpas>
    %rob = tt.broadcast %ro : tensor<8x1xi32, #dpas> -> tensor<8x32xi32, #dpas>
    %c = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dpas}>>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dpas}>> -> tensor<1x32xi32, #dpas>
    %cob = tt.broadcast %c2 : tensor<1x32xi32, #dpas> -> tensor<8x32xi32, #dpas>
    %off = arith.addi %rob, %cob : tensor<8x32xi32, #dpas>
    %ps = tt.splat %arg0 : !tt.ptr<f16> -> tensor<8x32x!tt.ptr<f16>, #dpas>
    %ptr = tt.addptr %ps, %off : tensor<8x32x!tt.ptr<f16>, #dpas>, tensor<8x32xi32, #dpas>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 8 : i32
    %width = arith.constant 64 : i32
    %m4 = arith.cmpi slt, %r, %c4 : tensor<8xi32, #ttg.slice<{dim = 1, parent = #dpas}>>
    %m4e = tt.expand_dims %m4 {axis = 1 : i32} : tensor<8xi1, #ttg.slice<{dim = 1, parent = #dpas}>> -> tensor<8x1xi1, #dpas>
    %mask4 = tt.broadcast %m4e : tensor<8x1xi1, #dpas> -> tensor<8x32xi1, #dpas>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 4, v_blocks = 2,
    %v4 = ttig.2d_block_load_from_ptr %ptr, %pitch, %height, %width, %mask4, %cst {row_major} : (tensor<8x32x!tt.ptr<f16>, #dpas>, i32, i32, i32, tensor<8x32xi1, #dpas>, tensor<8x32xf16, #dpas>) -> tensor<8x32xf16, #dpas>
    %m8 = arith.cmpi slt, %r, %c8 : tensor<8xi32, #ttg.slice<{dim = 1, parent = #dpas}>>
    %m8e = tt.expand_dims %m8 {axis = 1 : i32} : tensor<8xi1, #ttg.slice<{dim = 1, parent = #dpas}>> -> tensor<8x1xi1, #dpas>
    %mask8 = tt.broadcast %m8e : tensor<8x1xi1, #dpas> -> tensor<8x32xi1, #dpas>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 1,
    // CHECK-NOT: triton_gen.2Dblockload
    %v8 = ttig.2d_block_load_from_ptr %ptr, %pitch, %height, %width, %mask8, %cst {row_major} : (tensor<8x32x!tt.ptr<f16>, #dpas>, i32, i32, i32, tensor<8x32xi1, #dpas>, tensor<8x32xf16, #dpas>) -> tensor<8x32xf16, #dpas>
    tt.return
  }
}

// -----

// COM: Test ttig.2d_block_load_from_ptr with 1D->2D reshape stride attribute.
// COM: The blocked encoding + ttig.block_io_stride triggers the manual tile
// COM: construction path in the LLVM lowering.
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_1d_reshape
  tt.func public @block_load_from_ptr_1d_reshape(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x16x!tt.ptr<f16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<1x16x!tt.ptr<f16>, #blocked>, tensor<1x16xi32, #blocked>
    %4 = tt.broadcast %3 : tensor<1x16x!tt.ptr<f16>, #blocked> -> tensor<64x16x!tt.ptr<f16>, #blocked>
    %pitch = arith.constant 128 : i32
    %height = arith.constant 64 : i32
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 1, transpose = false, vnni_transform = false, cache_control = Default}
    %width_8 = arith.constant 32 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width_8 {row_major} {ttig.block_io_stride = 64 : i64} : (tensor<64x16x!tt.ptr<f16>, #blocked>, i32, i32, i32) -> tensor<64x16xf16, #blocked>
    tt.return
  }
}

// -----

// COM: Test that ttig.extract_desc lowers to llvm.extractvalue from the
// COM: descriptor struct at the given index.
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @extract_desc_fields
  tt.func public @extract_desc_fields(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: llvm.extractvalue {{.*}}[0] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    %0 = ttig.extract_desc %desc[0] : <64x32xf16> -> i64
    // CHECK: llvm.extractvalue {{.*}}[2] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    %1 = ttig.extract_desc %desc[2] : <64x32xf16> -> i64
    // CHECK: llvm.extractvalue {{.*}}[4] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    %2 = ttig.extract_desc %desc[4] : <64x32xf16> -> !tt.ptr<f16>
    tt.return
  }
}

// -----

// COM: Test a rank-3 (batched) block load. The 2D surface params describe one
// COM: tile plane, so the step between batch slices must come from the
// COM: batch_strides operand. Re-deriving it as base_height * (base_pitch /
// COM: elem_bytes) reads the wrong slice for any non-densely-packed
// COM: descriptor (issue #7882).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_batch_rank3
  tt.func public @block_load_batch_rank3(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i64, %arg7: i32, %arg8: i32) {
    // CHECK: %[[BOFF:.*]] = llvm.mul %{{.*}}, %arg6 : i64
    // CHECK: %[[BPTR:.*]] = llvm.getelementptr %{{.*}}{{\[}}%[[BOFF]]{{\]}} : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f16
    // COM: The batch offset is folded into the base pointer, which re-bases the
    // COM: 2D surface and so escapes the hardware's base_width x base_height
    // COM: clamp. It must be bounds-checked against the descriptor's declared
    // COM: extent instead (issue #7922). The compares are signed because a
    // COM: negative declared extent must not read as a huge unsigned bound.
    // CHECK: %[[IDX:.*]] = llvm.add %arg7, %{{.*}} : i32
    // CHECK-DAG: %[[GE0:.*]] = llvm.icmp "sge" %[[IDX]], %{{.*}} : i32
    // CHECK-DAG: %[[LT:.*]] = llvm.icmp "slt" %[[IDX]], %arg8 : i32
    // CHECK: %[[PRED:.*]] = llvm.and %[[GE0]], %[[LT]]
    // COM: A failing check pushes the Y coordinate past base_height, so the
    // COM: hardware returns the zero padding instead of reading the surface.
    // CHECK: llvm.select %[[PRED]]
    // CHECK: triton_gen.2Dblockload %[[BPTR]]
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_strides[%arg6] batch_offsets[%arg7] batch_shapes[%arg8] {row_major} : !tt.ptr<f16> -> tensor<2x64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test a rank-4 block load: each leading dim gets its own stride, applied
// COM: outermost-first as a chain of GEPs. A single shared stride (the #7882
// COM: behaviour) would make the outer batch dim off by the inner dim's extent.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8, 1], threadsPerWarp = [1, 1, 1, 16], warpsPerCTA = [2, 2, 2, 1], order = [3, 2, 1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_batch_rank4
  tt.func public @block_load_batch_rank4(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i64, %arg7: i64, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) {
    // CHECK: %[[B0:.*]] = llvm.mul %{{.*}}, %arg6 : i64
    // CHECK: %[[P0:.*]] = llvm.getelementptr %{{.*}}{{\[}}%[[B0]]{{\]}} : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f16
    // COM: Each batch dim is bounds-checked against ITS OWN declared extent,
    // COM: interleaved with the GEP chain: dim 0 against %arg10, dim 1 against
    // COM: %arg11. Checking both against one extent would be an indexing bug
    // COM: (issue #7922).
    // CHECK: %[[LT0:.*]] = llvm.icmp "slt" %{{.*}}, %arg10 : i32
    // CHECK: %[[PRED0:.*]] = llvm.and %{{.*}}, %[[LT0]] : i1
    // CHECK: %[[B1:.*]] = llvm.mul %{{.*}}, %arg7 : i64
    // CHECK: %[[P1:.*]] = llvm.getelementptr %[[P0]]{{\[}}%[[B1]]{{\]}} : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f16
    // CHECK: %[[LT1:.*]] = llvm.icmp "slt" %{{.*}}, %arg11 : i32
    // CHECK: %[[PRED1:.*]] = llvm.and %{{.*}}, %[[LT1]] : i1
    // COM: Both dimensions must gate the load, so their predicates are ANDed.
    // CHECK: %[[PRED:.*]] = llvm.and %[[PRED0]], %[[PRED1]] : i1
    // CHECK: llvm.select %[[PRED]]
    // CHECK: triton_gen.2Dblockload %[[P1]]
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_strides[%arg6, %arg7] batch_offsets[%arg8, %arg9] batch_shapes[%arg10, %arg11] {row_major} : !tt.ptr<f16> -> tensor<2x2x16x16xf16, #blocked>
    tt.return
  }
}

// -----

// COM: Test a rank-3 column-major (transposed) block load. The batch stride is
// COM: independent of the inner-two-dim memory layout.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_batch_rank3_column_major
  tt.func public @block_load_batch_rank3_column_major(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i64, %arg7: i32, %arg8: i32) {
    // CHECK: %[[BOFF:.*]] = llvm.mul %{{.*}}, %arg6 : i64
    // CHECK: %[[BPTR:.*]] = llvm.getelementptr %{{.*}}{{\[}}%[[BOFF]]{{\]}} : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f16
    // CHECK: triton_gen.2Dblockload %[[BPTR]]
    // CHECK-SAME: transpose = true
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_strides[%arg6] batch_offsets[%arg7] batch_shapes[%arg8] {column_major} : !tt.ptr<f16> -> tensor<2x32x64xf16, #dot1>
    tt.return
  }
}

// -----

// COM: Test a MIXED rank-reducing block load: the descriptor is rank 4 but the
// COM: result is rank 3, so descriptor batch dim 0 is dropped while dim 1 is still
// COM: spanned by the result layout. Both indices are folded into the base pointer
// COM: and so escape the hardware surface clamp (issue #7922), but they need
// COM: different checks: the dropped dim is uniform across sub-tiles, the retained
// COM: one is not. This is the only case where `batch_offsets`/`batch_shapes` are
// COM: indexed at a non-zero `rankDelta`, so it is what pins that mapping.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_batch_mixed_rank_reducing
  tt.func public @block_load_batch_mixed_rank_reducing(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i64, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) {
    // COM: Dropped dim 0: no sub-tile offset is added, so its index is compared
    // COM: directly against its own extent.
    // CHECK: llvm.icmp "slt" %arg7, %arg9 : i32
    // COM: Retained dim 1 is offset by the sub-tile and checked against ITS extent.
    // COM: Reading either operand list at the wrong `rankDelta` would compare
    // COM: against %arg7/%arg9 here and silently bound the wrong dimension.
    // CHECK: %[[IDX:.*]] = llvm.add %arg8, %{{.*}} : i32
    // CHECK: llvm.icmp "slt" %[[IDX]], %arg10 : i32
    // CHECK: llvm.select
    // CHECK: triton_gen.2Dblockload
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_strides[%arg6] batch_offsets[%arg7, %arg8] batch_shapes[%arg9, %arg10] {row_major} : !tt.ptr<f16> -> tensor<2x64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test subgroup-size=32 DotOp-B block load lowers with VNNI transform.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 32, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [16, 16], B = [16, 16], C = [16, 16]}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_dot_b_subgroup32_vnni
  tt.func public @block_load_dot_b_subgroup32_vnni(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major} : !tt.ptr<f16> -> tensor<128x32xf16, #dot>
    tt.return
  }
}

// -----

// COM: Test subgroup-size=32 DotOp-B bf8 block load lowers with VNNI transform.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 32, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [16, 32], B = [32, 16], C = [16, 16]}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 4}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_dot_b_subgroup32_vnni_bf8
  tt.func public @block_load_dot_b_subgroup32_vnni_bf8(%arg0: !tt.ptr<f8E5M2>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 8, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major} : !tt.ptr<f8E5M2> -> tensor<128x32xf8E5M2, #dot>
    tt.return
  }
}

// -----

// COM: Test subgroup-size=32 DotOp-B column-major (transposed) block load with
// COM: f16/opsPerChan=2. The old width-comparison check rejected this because
// COM: dpasInstShapeB()[1]=16 != threadsPerWarp=32. The new linear-layout check
// COM: correctly accepts it.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 32, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [16, 16], B = [16, 16], C = [16, 16]}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_dot_b_subgroup32_transpose
  tt.func public @block_load_dot_b_subgroup32_transpose(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload {{.*}} transpose = true
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {column_major} : !tt.ptr<f16> -> tensor<32x32xf16, #dot>
    tt.return
  }
}

// -----

// COM: Test pad_nan on a rank-3 (batched) block load. The NaN mask must bound the
// COM: batch dim by the descriptor's declared extent at the descriptor's index,
// COM: not by the tile extent at index 0 (issue #7922). All NaN-mask IR is emitted
// COM: before any address IR, so a compare against the declared extent %arg8 that
// COM: precedes the batch-stride multiply can only come from the mask.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_batch_rank3_pad_nan
  tt.func public @block_load_batch_rank3_pad_nan(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i64, %arg7: i32, %arg8: i32) {
    // COM: Bounding by the tile extent instead would never reference %arg8 here.
    // CHECK: %[[EXT:.*]] = llvm.trunc %arg8
    // CHECK: llvm.icmp "slt" %{{.*}}, %[[EXT]] : i32
    // CHECK: triton_gen.2Dblockload
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_strides[%arg6] batch_offsets[%arg7] batch_shapes[%arg8] {row_major, pad_nan} : !tt.ptr<f16> -> tensor<2x64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: Test pad_nan on a rank-reducing block load. The dropped batch dim has no
// COM: result dimension for the NaN mask to iterate, so its bounds check must be
// COM: ANDed into every mask element instead (issue #7922). Without this, an
// COM: out-of-range batch index yields zeros rather than NaN.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_batch_rank_reducing_pad_nan
  tt.func public @block_load_batch_rank_reducing_pad_nan(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    // CHECK: %[[LT:.*]] = llvm.icmp "slt" %arg6, %arg7 : i32
    // CHECK: %[[DROP:.*]] = llvm.and %{{.*}}, %[[LT]] : i1
    // CHECK: llvm.and %[[DROP]], %{{.*}} : i1
    // CHECK: triton_gen.2Dblockload
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] batch_offsets[%arg6] batch_shapes[%arg7] {row_major, pad_nan} : !tt.ptr<f16> -> tensor<64x32xf16, #dot0>
    tt.return
  }
}

// -----

// COM: A masked ttig.2d_block_load_from_ptr whose `other` is a zero bitcast to
// COM: packed fp4 (the zero padding LowerTo2DBlockLoad builds for fp4e2m1x2) is
// COM: lowered like an i8 zero splat: the block load fills zeros, so there is no
// COM: per-element select with `other` after each load.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 32], B = [32, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_masked_fp4x2_zero_other
  // CHECK: triton_gen.2Dblockload
  // CHECK-NOT: llvm.select {{.*}} : i1, vector<16xi8>
  // CHECK: triton_gen.2Dblockload
  // CHECK-NOT: llvm.select {{.*}} : i1, vector<16xi8>
  // CHECK: llvm.return
  tt.func public @block_load_from_ptr_masked_fp4x2_zero_other(%arg0: !tt.ptr<!tt.fp4e2m1x2> {tt.divisibility = 16 : i32}, %m: i1) -> tensor<64x32x!tt.fp4e2m1x2, #dot0> {
    %zero = arith.constant dense<0> : tensor<64x32xi8, #dot0>
    %other = tt.bitcast %zero : tensor<64x32xi8, #dot0> -> tensor<64x32x!tt.fp4e2m1x2, #dot0>
    %mask = tt.splat %m : i1 -> tensor<64x32xi1, #dot0>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %2 = tt.splat %arg0 : !tt.ptr<!tt.fp4e2m1x2> -> tensor<1x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>, tensor<1x32xi32, #dot0>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0> -> tensor<64x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>
    %pitch = arith.constant 64 : i32
    %height = arith.constant 8 : i32
    %width = arith.constant 32 : i32
    %5 = ttig.2d_block_load_from_ptr %4, %pitch, %height, %width, %mask, %other {row_major} : (tensor<64x32x!tt.ptr<!tt.fp4e2m1x2>, #dot0>, i32, i32, i32, tensor<64x32xi1, #dot0>, tensor<64x32x!tt.fp4e2m1x2, #dot0>) -> tensor<64x32x!tt.fp4e2m1x2, #dot0>
    tt.return %5 : tensor<64x32x!tt.fp4e2m1x2, #dot0>
  }
}

// -----

// COM: pad_nan on a packed fp4 block load: e2m1 has no NaN encoding, so the
// COM: out-of-bounds elements are filled with zero bits, as for a host-side
// COM: descriptor, instead of a NaN of a float type.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 32], B = [32, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_pad_nan_fp4x2
  tt.func public @block_load_pad_nan_fp4x2(%arg0: !tt.ptr<!tt.fp4e2m1x2>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
    // CHECK: triton_gen.2Dblockload
    // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(dense<0> : vector<16xi8>) : vector<16xi8>
    // CHECK: llvm.select %{{.*}}, %{{.*}}, %[[ZERO]] : vector<16xi1>, vector<16xi8>
    %0 = ttig.2d_block_load %arg0, %arg1, %arg2, %arg3[%arg4, %arg5] {row_major, pad_nan} : !tt.ptr<!tt.fp4e2m1x2> -> tensor<64x32x!tt.fp4e2m1x2, #dot0>
    tt.return
  }
}

// -----

// COM: Rank-3 ttig.2d_block_load_from_ptr whose lanes leave the row dim open:
// COM: dim 1 owns one unit-stride register base and dim 0 five. The tile takes
// COM: the row dim with the tallest tile, dim 0, so the 32x2x128 load is 2
// COM: messages of 32 rows rather than 32 messages of 2 rows.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: @block_load_from_ptr_rank3_tallest_row_dim
  tt.func public @block_load_from_ptr_rank3_tallest_row_dim(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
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
    %pitch = arith.constant 512 : i32
    %height = arith.constant 32 : i32
    %width = arith.constant 64 : i32
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = false, cache_control = Default}
    // CHECK-NOT: triton_gen.2Dblockload
    %v = ttig.2d_block_load_from_ptr %ptrs, %pitch, %height, %width {row_major} : (tensor<32x2x128x!tt.ptr<f16>, #blocked>, i32, i32, i32) -> tensor<32x2x128xf16, #blocked>
    tt.return
  }
}

// -----

// COM: The load LowerTo2DBlockLoad emits for a column-only boundary mask with a
// COM: batch-dim predicate ANDed in (pointer-load.mlir,
// COM: `col_limit_mask_rank3_batch_pred`): the predicate is forwarded as the
// COM: mask, and its constancy of 1 along dim 0 keeps the rows on dim 1, as
// COM: the 256-byte pitch (dim 1's) assumes. Without the mask the layout's
// COM: tallest tile takes 32 rows from dim 0.
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 0, 1]}>
#s1 = #ttg.slice<{dim = 1, parent = #blocked}>
#s2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @block_load_from_ptr_batch_pred
  tt.func @block_load_from_ptr_batch_pred(%ptrs: tensor<32x2x128x!tt.ptr<f16>, #blocked>, %nb: i32, %width: i32) {
    %pitch = arith.constant 256 : i32
    %height = arith.constant 2 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<32x2x128xf16, #blocked>
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>>
    %e0a = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #s2}>> -> tensor<32x1xi32, #s2>
    %e0 = tt.expand_dims %e0a {axis = 2 : i32} : tensor<32x1xi32, #s2> -> tensor<32x1x1xi32, #blocked>
    %nbs = tt.splat %nb : i32 -> tensor<32x1x1xi32, #blocked>
    %cmp = arith.cmpi slt, %e0, %nbs : tensor<32x1x1xi32, #blocked>
    %mask = tt.broadcast %cmp : tensor<32x1x1xi1, #blocked> -> tensor<32x2x128xi1, #blocked>
    // CHECK: %[[PITCH:.*]] = llvm.mlir.constant(256 : i32) : i32
    // CHECK-NOT: tile_height = 32,
    // CHECK: triton_gen.2Dblockload %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[PITCH]], {{.*}} tile_height = 2,
    // CHECK-NOT: tile_height = 32,
    // CHECK: llvm.return
    %v = ttig.2d_block_load_from_ptr %ptrs, %pitch, %height, %width, %mask, %zero {row_major} {ttig.block_io_runtime_col_limit} : (tensor<32x2x128x!tt.ptr<f16>, #blocked>, i32, i32, i32, tensor<32x2x128xi1, #blocked>, tensor<32x2x128xf16, #blocked>) -> tensor<32x2x128xf16, #blocked>
    tt.return
  }
}
