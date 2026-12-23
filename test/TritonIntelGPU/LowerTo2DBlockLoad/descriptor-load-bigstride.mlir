// RUN: env TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD=0 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: @descriptor_load_xe3p_pitch
  tt.func @descriptor_load_xe3p_pitch(%base: !tt.ptr<f16>) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c2540 = arith.constant 2540 : i32
    %stride = arith.constant 2540 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c2540], [%stride, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    // CHECK-NOT: tt.descriptor_load
    %v = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %v : tensor<64x32xf16, #dot0>
  }

  // CHECK-LABEL: @pointer_load_pitch_5080
  tt.func @pointer_load_pitch_5080(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x32xf16, #dot0> {
    %rows = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %cols = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %stride = arith.constant dense<2540> : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %rowoff = arith.muli %rows, %stride : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %rb = tt.broadcast %r : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %cb = tt.broadcast %c : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %off = arith.addi %rb, %cb : tensor<64x32xi32, #dot0>
    %ptr = tt.splat %base : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %ptrs = tt.addptr %ptr, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // CHECK: %[[PITCH:.*]] = arith.constant 5080 : i32
    // CHECK: ttig.2d_block_load_from_ptr {{.*}}, %[[PITCH]],
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<64x32x!tt.ptr<f16>, #dot0>
    tt.return %v : tensor<64x32xf16, #dot0>
  }
}

// -----

// Regression tests for the surface-parameter bounds check in the
// descriptor→2Dblockload lowering (companion to
// test/TritonIntelGPU/prefetch-bigstride.mlir; see
// intel/intel-xpu-backend-for-triton#7334 and #8071).
//
// The 2Dblockload HW encodes base_width (bytes), base_height (rows) and
// base_pitch (bytes) as 24-bit "value - 1" fields, so each must lie in
// [1, 2^24]. Unless the module advertises a base alignment of at most 4 bytes
// (ttig.2d_block_io_base_alignment), the lowering later adds up to 63 bytes of
// base misalignment to base_width, so width must also stay <= 2^24 - 63
// (Cases 5, 22 and 23). For every candidate tt.make_tensor_descriptor, the
// transform emits no 2D block load, and lowers the tt.descriptor_load to a
// tt.load instead, if a field that is a compile-time constant falls outside
// that range:
//   width  = shape[descRank-1] * elemBytes   (the column dim)
//   height = shape[descRank-2]               (the row dim)
//   pitch  = stride[descRank-2] * elemBytes  (the row dim)
// An operand is a compile-time constant only if getFoldedConstantValue
// resolves it to a literal constant op; it does not evaluate arithmetic, so
// e.g. an arith.addi of two arith.constants is a runtime value. Runtime values
// are trusted. The byte products are overflow-safe, so a stride whose product
// wraps int64 back into range is still rejected. The batch dims of a
// rank-reducing descriptor are not surface fields and are not range-checked
// (Case 16). Each negative case with a direct tt.make_tensor_descriptor also
// checks that the 2D attempt emitted no IR before bailing (no stray
// ttig.extract_desc); through control flow the tt.load lowering itself reads
// the descriptor fields with ttig.extract_desc.
//
// From Case 3 on, at most one width/height/pitch operand is a compile-time
// constant (the field under test; none in Case 16) and the others are runtime
// arguments. So are the remaining operands, except the innermost stride
// (always %c1_i64) and the batch extent of the rank-reducing cases (plus the
// batch stride in Case 16). A check on the wrong operand therefore fails the
// test.

// Case 1: descriptor pitch stride = 2^30 f16 elements → byte pitch = 2^31,
// which exceeds 2^24. `%big_stride` is an `arith.constant`, which the
// transform's `getFoldedConstantValue` can inspect. Expected: no
// ttig.2d_block_load emitted, and the load lowered to a tt.load.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pitch_overflow_f16
  tt.func @descriptor_load_pitch_overflow_f16(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    // Pitch stride: 2^30 f16 elements. Byte pitch = 2^30 * 2 = 2^31 (> 2^24).
    %big_stride = arith.constant 1073741824 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%big_stride, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 2 (control): pitch stride = 64 f16 elements → byte pitch = 128,
// well within [1, 2^24]. Confirms the guard does not fire for legitimate strides.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_control_f16
  tt.func @descriptor_load_control_f16(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %stride = arith.constant 64 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%stride, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 3: height = 2^24 rows, the largest value the 24-bit field encodes; the upper bound is inclusive.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_height_max_f16
  tt.func @descriptor_load_height_max_f16(%arg0: !tt.ptr<f16>, %argW: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %height = arith.constant 16777216 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%height, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 4: height = 1 row, the smallest legal value; the lower bound is inclusive.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_height_one_f16
  tt.func @descriptor_load_height_one_f16(%arg0: !tt.ptr<f16>, %argW: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %height = arith.constant 1 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%height, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 5: width = 8388576 f16 elements = 2^24 - 64 B, the largest legal f16 width when the base may need 64-byte
// alignment compensation (no ttig.2d_block_io_base_alignment attribute): it leaves room for the up to 63 bytes the
// lowering adds.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_width_max_f16
  tt.func @descriptor_load_width_max_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %width = arith.constant 8388576 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %width], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 6 (control): f32 pitch stride 64 = 256 B is in range; baseline for the f32 pitch cases (and the value Case 12 wraps to).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pitch_control_f32
  tt.func @descriptor_load_pitch_control_f32(%arg0: !tt.ptr<f32>, %argH: i32, %argW: i32) -> tensor<64x32xf32, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %stride = arith.constant 64 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%stride, %c1_i64] : <f32>, <64x32xf32>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf32> -> tensor<64x32xf32, #dot0>
    tt.return %0 : tensor<64x32xf32, #dot0>
  }
}

// -----

// Case 7: f32 pitch stride 2^22 = 2^24 B, the largest legal pitch; with Case 11 this pins the 4-byte element scale.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pitch_max_f32
  tt.func @descriptor_load_pitch_max_f32(%arg0: !tt.ptr<f32>, %argH: i32, %argW: i32) -> tensor<64x32xf32, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %stride = arith.constant 4194304 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%stride, %c1_i64] : <f32>, <64x32xf32>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf32> -> tensor<64x32xf32, #dot0>
    tt.return %0 : tensor<64x32xf32, #dot0>
  }
}

// -----

// Case 8: height = 2^24 + 1 rows, one past what the 24-bit value - 1 field can encode.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_height_over_f16
  tt.func @descriptor_load_height_over_f16(%arg0: !tt.ptr<f16>, %argW: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %height = arith.constant 16777217 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%height, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 9: width = (2^23 + 1) f16 elements = 2^24 + 2 B, past the 24-bit field itself.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_width_over_f16
  tt.func @descriptor_load_width_over_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %width = arith.constant 8388609 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %width], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 10: pitch = 0 B is below the lower bound; the value - 1 field would wrap it to 2^24 - 1.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pitch_zero_f16
  tt.func @descriptor_load_pitch_zero_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argW: i32) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %stride = arith.constant 0 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%stride, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 11: f32 pitch stride 2^22 + 1 = 2^24 + 4 B, just past the byte bound; with Case 7 this pins the 4-byte element scale.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pitch_over_f32
  tt.func @descriptor_load_pitch_over_f32(%arg0: !tt.ptr<f32>, %argH: i32, %argW: i32) -> tensor<64x32xf32, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %stride = arith.constant 4194305 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%stride, %c1_i64] : <f32>, <64x32xf32>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf32> -> tensor<64x32xf32, #dot0>
    tt.return %0 : tensor<64x32xf32, #dot0>
  }
}

// -----

// Case 12: f32 pitch stride 2^62 + 64; stride * 4 wraps int64 to exactly 256 B (in range, cf. Case 6), so only an overflow-safe product rejects it.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_pitch_i64_wrap_f32
  tt.func @descriptor_load_pitch_i64_wrap_f32(%arg0: !tt.ptr<f32>, %argH: i32, %argW: i32) -> tensor<64x32xf32, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %stride = arith.constant 4611686018427387968 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%stride, %c1_i64] : <f32>, <64x32xf32>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf32> -> tensor<64x32xf32, #dot0>
    tt.return %0 : tensor<64x32xf32, #dot0>
  }
}

// -----

// Case 13: rank-reducing load (1x64x32 desc -> 64x32 result); the height is desc dim 1 (= 2^24 + 1), not dim 0 (the valid batch of 1).
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_rank_reducing_height_over_f16
  tt.func @descriptor_load_rank_reducing_height_over_f16(%arg0: !tt.ptr<f16>, %argW: i32, %argB: i64, %argP: i64, %b: i32) -> tensor<64x32xf16, #dot0> {
    %c16777217_i32 = arith.constant 16777217 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%c1_i32, %c16777217_i32, %argW], [%argB, %argP, %c1_i64] : <f16>, <1x64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%b, %c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<1x64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 14: scf.if yields one of two descriptors and only the then-branch one has height 0; every candidate must be checked.
// Candidates are collected LIFO (findAllMakeTensorDescOps pops the else-yield first), so this case catches a check that
// inspects only the first candidate.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_if_bad_then_f16
  tt.func @descriptor_load_if_bad_then_f16(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %cond: i1) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<64x32xf16>) {
      %d1 = tt.make_tensor_descriptor %arg0, [%c0_i32, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d1 : !tt.tensordesc<64x32xf16>
    } else {
      %d2 = tt.make_tensor_descriptor %arg1, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d2 : !tt.tensordesc<64x32xf16>
    }
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 15: mirror of Case 14 with the height-0 descriptor in the else-branch, so the test does not depend on candidate order.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_if_bad_else_f16
  tt.func @descriptor_load_if_bad_else_f16(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %cond: i1) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<64x32xf16>) {
      %d1 = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d1 : !tt.tensordesc<64x32xf16>
    } else {
      %d2 = tt.make_tensor_descriptor %arg1, [%c0_i32, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d2 : !tt.tensordesc<64x32xf16>
    }
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 16: rank-reducing load (1x64x32 desc -> 64x32 result) with batch extent 2^24 + 1 and batch stride 2^40 f16 elements;
// width, height and pitch are runtime values, so the load must convert. Batch dims are not surface fields and are not
// range-checked: the batch stride is folded into the base pointer and the batch extent is passed as batch_shapes.
// This catches field indices that use the result rank instead of descRank throughout: the height check would then read
// the batch extent and bail. Case 13 cannot catch that uniform variant, because its mutated width index reads the bad
// height (2^24 + 1) and bails for the wrong reason. It also catches a pitch index that drops the (descRank - 2) offset,
// which would read the 2^40 batch stride.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_rank_reducing_big_batch_f16
  tt.func @descriptor_load_rank_reducing_big_batch_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %b: i32) -> tensor<64x32xf16, #dot0> {
    %c16777217_i32 = arith.constant 16777217 : i32
    %c1099511627776_i64 = arith.constant 1099511627776 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%c16777217_i32, %argH, %argW], [%c1099511627776_i64, %argP, %c1_i64] : <f16>, <1x64x32xf16>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%b, %c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 17: as Case 14, but for pitch: only the then-branch descriptor has pitch stride 0, so the pitch check must also
// inspect every candidate.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_if_bad_pitch_then_f16
  tt.func @descriptor_load_if_bad_pitch_then_f16(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %cond: i1) -> tensor<64x32xf16, #dot0> {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<64x32xf16>) {
      %d1 = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%c0_i64, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d1 : !tt.tensordesc<64x32xf16>
    } else {
      %d2 = tt.make_tensor_descriptor %arg1, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d2 : !tt.tensordesc<64x32xf16>
    }
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 18: mirror of Case 17 with the pitch-0 descriptor in the else-branch.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_if_bad_pitch_else_f16
  tt.func @descriptor_load_if_bad_pitch_else_f16(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %cond: i1) -> tensor<64x32xf16, #dot0> {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<64x32xf16>) {
      %d1 = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d1 : !tt.tensordesc<64x32xf16>
    } else {
      %d2 = tt.make_tensor_descriptor %arg1, [%argH, %argW], [%c0_i64, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %d2 : !tt.tensordesc<64x32xf16>
    }
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 19: scf.for with the load on the loop-carried descriptor inside the body. The iter_arg traces to both the
// (valid) init and the yielded descriptor, which has height 0, so the load must bail.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_for_iter_arg_bad_yield_height_f16
  tt.func @descriptor_load_for_iter_arg_bad_yield_height_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %N: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc_init = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %result = scf.for %i = %c0_i32 to %N step %c1_i32 iter_args(%desc = %desc_init) -> (!tt.tensordesc<64x32xf16>) : i32 {
      %load = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
      %new_desc = tt.make_tensor_descriptor %arg0, [%c0_i32, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %new_desc : !tt.tensordesc<64x32xf16>
    }
    tt.return
  }
}

// -----

// Case 20: scf.for with the load on the loop result after the loop. The result traces to the yielded descriptor,
// which has width 0, so the load must bail.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_for_result_bad_yield_width_f16
  tt.func @descriptor_load_for_result_bad_yield_width_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %N: i32) -> tensor<64x32xf16, #dot0> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc_init = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
    %result = scf.for %i = %c0_i32 to %N step %c1_i32 iter_args(%desc = %desc_init) -> (!tt.tensordesc<64x32xf16>) : i32 {
      %new_desc = tt.make_tensor_descriptor %arg0, [%argH, %c0_i32], [%argP, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %new_desc : !tt.tensordesc<64x32xf16>
    }
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %0 = tt.descriptor_load %result[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 21: scf.while with the load on the after-region argument. It traces through scf.condition to the
// before-region argument, and from there to the (valid) init and the after-region yield, which has pitch stride 0.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_while_bad_yield_pitch_f16
  tt.func @descriptor_load_while_bad_yield_pitch_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argW: i32, %argP: i64, %cond: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %desc_init = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %res = scf.while (%d = %desc_init) : (!tt.tensordesc<64x32xf16>) -> !tt.tensordesc<64x32xf16> {
      scf.condition(%cond) %d : !tt.tensordesc<64x32xf16>
    } do {
    ^bb0(%d2: !tt.tensordesc<64x32xf16>):
      %load = tt.descriptor_load %d2[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
      %new_desc = tt.make_tensor_descriptor %arg0, [%argH, %argW], [%c0_i64, %c1_i64] : <f16>, <64x32xf16>
      scf.yield %new_desc : !tt.tensordesc<64x32xf16>
    }
    tt.return
  }
}

// -----

// Case 22: width = 8388577 f16 elements = 2^24 - 62 B, the first f16 width past Case 5. It fits the 24-bit field, but
// not once the lowering adds up to 63 bytes of base misalignment, so the load must bail.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_width_no_align_room_f16
  tt.func @descriptor_load_width_no_align_room_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %width = arith.constant 8388577 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %width], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK-NOT: ttig.extract_desc
    // CHECK: tt.load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}

// -----

// Case 23: width = 2^23 f16 elements = 2^24 B on a module whose base alignment requirement is 4 bytes, so the lowering
// adds no misalignment and the full inclusive 2^24 bound applies.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.2d_block_io_base_alignment = 4 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @descriptor_load_width_max_align4_f16
  tt.func @descriptor_load_width_max_align4_f16(%arg0: !tt.ptr<f16>, %argH: i32, %argP: i64) -> tensor<64x32xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %width = arith.constant 8388608 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%argH, %width], [%argP, %c1_i64] : <f16>, <64x32xf16>
    // CHECK: ttig.2d_block_load
    %0 = tt.descriptor_load %desc[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    tt.return %0 : tensor<64x32xf16, #dot0>
  }
}
