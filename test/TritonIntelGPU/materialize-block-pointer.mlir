// RUN: triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer | FileCheck %s
// RUN: env TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD=0 triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer --tritonintelgpu-lower-to-2d-block-load | FileCheck %s --check-prefix=LOWER
// RUN: env TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING=1 triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer | FileCheck %s --check-prefix=NOVER

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_base_alignment = 4 : i32, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: @cri_batch_lowering
  // LOWER-LABEL: @cri_batch_lowering
  tt.func @cri_batch_lowering(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x32xf32, #dot0> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c2049_i64 = arith.constant 2049 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%c2049_i64, %c64_i64, %c1_i64] : <f32>, <1x32x32xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    // LOWER: ttig.2d_block_load
    %v = tt.descriptor_load %desc[%c1, %c0, %c2] : !tt.tensordesc<1x32x32xf32> -> tensor<32x32xf32, #dot0>
    tt.return %v : tensor<32x32xf32, #dot0>
  }
}

// -----

// COM: An unpadded FP16 row pitch of 5080 bytes is aligned on CRI.
#pitch_blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_base_alignment = 4 : i32, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: @xe3p_pitch
  tt.func @xe3p_pitch(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c2540 = arith.constant 2540 : i32
    %c2540_i64 = arith.constant 2540 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c2540], [%c2540_i64, %c1_i64] : <f16>, <32x64xf16>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c0, %c0] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #pitch_blocked>
    // CHECK: tt.descriptor_store {{.*}}ttig.block_io = "row_major"
    tt.descriptor_store %desc[%c0, %c0], %v : !tt.tensordesc<32x64xf16>, tensor<32x64xf16, #pitch_blocked>

    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #pitch_blocked}>>
    %stride = tt.splat %c2540 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>>
    %offsets = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>>
    %r = tt.expand_dims %offsets {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>> -> tensor<32x1xi32, #pitch_blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #pitch_blocked}>> -> tensor<1x64xi32, #pitch_blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #pitch_blocked> -> tensor<32x64xi32, #pitch_blocked>
    %cb = tt.broadcast %c : tensor<1x64xi32, #pitch_blocked> -> tensor<32x64xi32, #pitch_blocked>
    %off = arith.addi %rb, %cb : tensor<32x64xi32, #pitch_blocked>
    %ptr = tt.splat %base : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>, #pitch_blocked>
    %ptrs = tt.addptr %ptr, %off : tensor<32x64x!tt.ptr<f16>, #pitch_blocked>, tensor<32x64xi32, #pitch_blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %p = tt.load %ptrs : tensor<32x64x!tt.ptr<f16>, #pitch_blocked>
    // CHECK: tt.store {{.*}}ttig.block_io = "row_major"
    tt.store %ptrs, %p : tensor<32x64x!tt.ptr<f16>, #pitch_blocked>
    tt.return
  }
}

// -----

// COM: Materialization checks logical base alignment independently of pitch.
#pitch_blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_base_alignment = 64 : i32, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: @pitch4_base64_batch4
  tt.func @pitch4_base64_batch4(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %batch_stride = arith.constant 2049 : i64
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    // CHECK: tt.return
    %v = tt.descriptor_load %desc[%c1, %c0, %c2] {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return %v : tensor<32x8xf32, #pitch_blocked>
  }

  // CHECK-LABEL: @pitch4_base64_aligned_batch
  tt.func @pitch4_base64_aligned_batch(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %batch_stride = arith.constant 2048 : i64
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c1, %c0, %c2] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_store {{.*}}ttig.block_io = "row_major"
    tt.descriptor_store %desc[%c1, %c0, %c0], %v : !tt.tensordesc<1x32x8xf32>, tensor<32x8xf32, #pitch_blocked>
    tt.return %v : tensor<32x8xf32, #pitch_blocked>
  }

  // CHECK-LABEL: @pitch4_base64_unknown_batch_stride
  tt.func @pitch4_base64_unknown_batch_stride(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %batch_stride: i64) -> tensor<32x8xf32, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return %v : tensor<32x8xf32, #pitch_blocked>
  }

  // CHECK-LABEL: @pitch4_base64_four_byte_base
  tt.func @pitch4_base64_four_byte_base(%base: !tt.ptr<f32> {tt.divisibility = 4 : i32}) -> tensor<32x8xf32, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %batch_stride = arith.constant 2048 : i64
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return %v : tensor<32x8xf32, #pitch_blocked>
  }
}

// -----

// COM: Legacy materialization accepts 4-byte bases and batch strides.
#pitch_blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#batch_blocked = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_base_alignment = 64 : i32, ttig.2d_block_io_pitch_alignment = 16 : i32} {
  // CHECK-LABEL: @legacy_base_and_batch
  tt.func @legacy_base_and_batch(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %base4: !tt.ptr<f32> {tt.divisibility = 4 : i32}) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s65 = arith.constant 65 : i64
    %s2049 = arith.constant 2049 : i64
    %s2052 = arith.constant 2052 : i64
    %good = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%s2052, %s64, %s1] : <f32>, <1x32x8xf32>
    %batch4 = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%s2049, %s64, %s1] : <f32>, <1x32x8xf32>
    %base4_desc = tt.make_tensor_descriptor %base4, [%c2, %c32, %c64], [%s2052, %s64, %s1] : <f32>, <1x32x8xf32>
    %bad_pitch = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%s2052, %s65, %s1] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %a = tt.descriptor_load %good[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_store {{.*}}ttig.block_io = "row_major"
    tt.descriptor_store %good[%c1, %c0, %c0], %a : !tt.tensordesc<1x32x8xf32>, tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %b = tt.descriptor_load %batch4[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_store {{.*}}ttig.block_io = "row_major"
    tt.descriptor_store %batch4[%c1, %c0, %c0], %b : !tt.tensordesc<1x32x8xf32>, tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %c = tt.descriptor_load %base4_desc[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %zero = tt.descriptor_load %batch4[%c0, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_load {{.*}} {ttig.desc_padding = 1 : i32}
    %d = tt.descriptor_load %bad_pitch[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return
  }

  // CHECK-LABEL: @legacy_batch4_nonzero_column
  tt.func @legacy_batch4_nonzero_column(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2049 = arith.constant 2049 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%s2049, %s64, %s1] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c1, %c0, %c2] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return %v : tensor<32x8xf32, #pitch_blocked>
  }

  // CHECK-LABEL: @legacy_rank2_base
  tt.func @legacy_rank2_base(%base8: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %base4: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %base_unknown: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %aligned = tt.make_tensor_descriptor %base8, [%c32, %c64], [%s64, %s1] : <f32>, <32x8xf32>
    %unaligned = tt.make_tensor_descriptor %base4, [%c32, %c64], [%s64, %s1] : <f32>, <32x8xf32>
    %unknown = tt.make_tensor_descriptor %base_unknown, [%c32, %c64], [%s64, %s1] : <f32>, <32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %a = tt.descriptor_load %aligned[%c0, %c0] : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %b = tt.descriptor_load %unaligned[%c0, %c0] : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_store {{.*}}ttig.block_io = "row_major"
    tt.descriptor_store %unaligned[%c0, %c0], %b : !tt.tensordesc<32x8xf32>, tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %c = tt.descriptor_load %unknown[%c0, %c0] : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return
  }

  // CHECK-LABEL: @legacy_retained_batch_stride
  tt.func @legacy_retained_batch_stride(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2049 = arith.constant 2049 : i64
    %s2052 = arith.constant 2052 : i64
    %bad = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%s2049, %s64, %s1] : <f32>, <2x32x8xf32>
    %good = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%s2052, %s64, %s1] : <f32>, <2x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %a = tt.descriptor_load %bad[%c0, %c0, %c0] : !tt.tensordesc<2x32x8xf32> -> tensor<2x32x8xf32, #batch_blocked>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %b = tt.descriptor_load %good[%c0, %c0, %c0] : !tt.tensordesc<2x32x8xf32> -> tensor<2x32x8xf32, #batch_blocked>
    tt.return
  }

  // CHECK-LABEL: @legacy_pointer_base
  tt.func @legacy_pointer_base(%base4: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %base8: !tt.ptr<f32> {tt.divisibility = 8 : i32}) {
    %c64 = arith.constant 64 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #pitch_blocked}>>
    %stride = tt.splat %c64 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #pitch_blocked}>> -> tensor<32x1xi32, #pitch_blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #pitch_blocked}>> -> tensor<1x64xi32, #pitch_blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #pitch_blocked> -> tensor<32x64xi32, #pitch_blocked>
    %cb = tt.broadcast %c : tensor<1x64xi32, #pitch_blocked> -> tensor<32x64xi32, #pitch_blocked>
    %off = arith.addi %rb, %cb : tensor<32x64xi32, #pitch_blocked>
    %p4 = tt.splat %base4 : !tt.ptr<f32> -> tensor<32x64x!tt.ptr<f32>, #pitch_blocked>
    %p8 = tt.splat %base8 : !tt.ptr<f32> -> tensor<32x64x!tt.ptr<f32>, #pitch_blocked>
    %ptr4 = tt.addptr %p4, %off : tensor<32x64x!tt.ptr<f32>, #pitch_blocked>, tensor<32x64xi32, #pitch_blocked>
    %ptr8 = tt.addptr %p8, %off : tensor<32x64x!tt.ptr<f32>, #pitch_blocked>, tensor<32x64xi32, #pitch_blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %a = tt.load %ptr4 : tensor<32x64x!tt.ptr<f32>, #pitch_blocked>
    // CHECK: tt.store {{.*}}ttig.block_io = "row_major"
    tt.store %ptr4, %a : tensor<32x64x!tt.ptr<f32>, #pitch_blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %b = tt.load %ptr8 : tensor<32x64x!tt.ptr<f32>, #pitch_blocked>
    // CHECK: tt.store {{.*}}ttig.block_io = "row_major"
    tt.store %ptr8, %b : tensor<32x64x!tt.ptr<f32>, #pitch_blocked>
    tt.return
  }

  // COM: The fast-axis divisibility includes every batch's row start.
  // COM: An unknown or odd batch stride cannot prove 4-byte alignment.
  // CHECK-LABEL: @legacy_pointer_runtime_batch_alignment
  tt.func @legacy_pointer_runtime_batch_alignment(%base16: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %base8: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %aligned_stride: i32 {tt.divisibility = 16 : i32}, %unknown_stride: i32) {
    %batches = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %cols = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 0, parent = #batch_blocked}>}>>
    %stride = tt.splat %aligned_stride : i32 -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %unknown = tt.splat %unknown_stride : i32 -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %odd = arith.constant dense<2049> : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %s64 = arith.constant dense<64> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %bg = arith.muli %batches, %stride : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %bu = arith.muli %batches, %unknown : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %bo = arith.muli %batches, %odd : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %rowoff = arith.muli %rows, %s64 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %bga = tt.expand_dims %bg {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %bua = tt.expand_dims %bu {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %boa = tt.expand_dims %bo {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %ra = tt.expand_dims %rowoff {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<1x32xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %bg3 = tt.expand_dims %bga {axis = 2 : i32} : tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<2x1x1xi32, #batch_blocked>
    %bu3 = tt.expand_dims %bua {axis = 2 : i32} : tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<2x1x1xi32, #batch_blocked>
    %bo3 = tt.expand_dims %boa {axis = 2 : i32} : tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<2x1x1xi32, #batch_blocked>
    %r = tt.expand_dims %ra {axis = 2 : i32} : tensor<1x32xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<1x32x1xi32, #batch_blocked>
    %ca = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 0, parent = #batch_blocked}>}>> -> tensor<1x64xi32, #ttg.slice<{dim = 0, parent = #batch_blocked}>>
    %c = tt.expand_dims %ca {axis = 0 : i32} : tensor<1x64xi32, #ttg.slice<{dim = 0, parent = #batch_blocked}>> -> tensor<1x1x64xi32, #batch_blocked>
    %bgb = tt.broadcast %bg3 : tensor<2x1x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %bub = tt.broadcast %bu3 : tensor<2x1x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %bob = tt.broadcast %bo3 : tensor<2x1x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %rb = tt.broadcast %r : tensor<1x32x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %cb = tt.broadcast %c : tensor<1x1x64xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %rc = arith.addi %rb, %cb : tensor<2x32x64xi32, #batch_blocked>
    %good = arith.addi %bgb, %rc : tensor<2x32x64xi32, #batch_blocked>
    %uncertain = arith.addi %bub, %rc : tensor<2x32x64xi32, #batch_blocked>
    %bad = arith.addi %bob, %rc : tensor<2x32x64xi32, #batch_blocked>
    %p16 = tt.splat %base16 : !tt.ptr<f16> -> tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    %p8 = tt.splat %base8 : !tt.ptr<i8> -> tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    %g16 = tt.addptr %p16, %good : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    %u16 = tt.addptr %p16, %uncertain : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    %b16 = tt.addptr %p16, %bad : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    %g8 = tt.addptr %p8, %good : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    %u8 = tt.addptr %p8, %uncertain : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    %b8 = tt.addptr %p8, %bad : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"} : tensor<2x32x64x!tt.ptr<f16>
    %vg16 = tt.load %g16 : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    // CHECK: tt.store {{.*}} {ttig.block_io = "row_major"} : tensor<2x32x64x!tt.ptr<f16>
    tt.store %g16, %vg16 : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    // CHECK: tt.load {{[^{}]*}} : tensor<2x32x64x!tt.ptr<f16>
    %vu16 = tt.load %u16 : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    // CHECK: tt.store {{[^{}]*}} : tensor<2x32x64x!tt.ptr<f16>
    tt.store %u16, %vu16 : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    // CHECK: tt.load {{[^{}]*}} : tensor<2x32x64x!tt.ptr<f16>
    %vb16 = tt.load %b16 : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    // CHECK: tt.store {{[^{}]*}} : tensor<2x32x64x!tt.ptr<f16>
    tt.store %b16, %vb16 : tensor<2x32x64x!tt.ptr<f16>, #batch_blocked>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"} : tensor<2x32x64x!tt.ptr<i8>
    %vg8 = tt.load %g8 : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    // CHECK: tt.store {{.*}} {ttig.block_io = "row_major"} : tensor<2x32x64x!tt.ptr<i8>
    tt.store %g8, %vg8 : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    // CHECK: tt.load {{[^{}]*}} : tensor<2x32x64x!tt.ptr<i8>
    %vu8 = tt.load %u8 : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    // CHECK: tt.store {{[^{}]*}} : tensor<2x32x64x!tt.ptr<i8>
    tt.store %u8, %vu8 : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    // CHECK: tt.load {{[^{}]*}} : tensor<2x32x64x!tt.ptr<i8>
    %vb8 = tt.load %b8 : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    // CHECK: tt.store {{[^{}]*}} : tensor<2x32x64x!tt.ptr<i8>
    tt.store %b8, %vb8 : tensor<2x32x64x!tt.ptr<i8>, #batch_blocked>
    tt.return
  }

  // CHECK-LABEL: @legacy_pointer_batch_stride
  tt.func @legacy_pointer_batch_stride(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %batches = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %cols = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 0, parent = #batch_blocked}>}>>
    %s2049 = arith.constant dense<2049> : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %s2052 = arith.constant dense<2052> : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %s64 = arith.constant dense<64> : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %batch4 = arith.muli %batches, %s2049 : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %batch8 = arith.muli %batches, %s2052 : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %rowoff = arith.muli %rows, %s64 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>>
    %b4a = tt.expand_dims %batch4 {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %b8a = tt.expand_dims %batch8 {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %ra = tt.expand_dims %rowoff {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #batch_blocked}>}>> -> tensor<1x32xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>>
    %b4 = tt.expand_dims %b4a {axis = 2 : i32} : tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<2x1x1xi32, #batch_blocked>
    %b8 = tt.expand_dims %b8a {axis = 2 : i32} : tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<2x1x1xi32, #batch_blocked>
    %r = tt.expand_dims %ra {axis = 2 : i32} : tensor<1x32xi32, #ttg.slice<{dim = 2, parent = #batch_blocked}>> -> tensor<1x32x1xi32, #batch_blocked>
    %ca = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 0, parent = #batch_blocked}>}>> -> tensor<1x64xi32, #ttg.slice<{dim = 0, parent = #batch_blocked}>>
    %c = tt.expand_dims %ca {axis = 0 : i32} : tensor<1x64xi32, #ttg.slice<{dim = 0, parent = #batch_blocked}>> -> tensor<1x1x64xi32, #batch_blocked>
    %bb4 = tt.broadcast %b4 : tensor<2x1x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %bb8 = tt.broadcast %b8 : tensor<2x1x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %rb = tt.broadcast %r : tensor<1x32x1xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %cb = tt.broadcast %c : tensor<1x1x64xi32, #batch_blocked> -> tensor<2x32x64xi32, #batch_blocked>
    %rc = arith.addi %rb, %cb : tensor<2x32x64xi32, #batch_blocked>
    %off4 = arith.addi %bb4, %rc : tensor<2x32x64xi32, #batch_blocked>
    %off8 = arith.addi %bb8, %rc : tensor<2x32x64xi32, #batch_blocked>
    %p = tt.splat %base : !tt.ptr<f32> -> tensor<2x32x64x!tt.ptr<f32>, #batch_blocked>
    %ptr4 = tt.addptr %p, %off4 : tensor<2x32x64x!tt.ptr<f32>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    %ptr8 = tt.addptr %p, %off8 : tensor<2x32x64x!tt.ptr<f32>, #batch_blocked>, tensor<2x32x64xi32, #batch_blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %a = tt.load %ptr4 : tensor<2x32x64x!tt.ptr<f32>, #batch_blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %b = tt.load %ptr8 : tensor<2x32x64x!tt.ptr<f32>, #batch_blocked>
    tt.return
  }
}

// -----

// COM: The same batched descriptor can use 2D block IO without compensation.
#pitch_blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_base_alignment = 4 : i32, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: @pitch4_base4_batch
  tt.func @pitch4_base4_batch(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %batch_stride = arith.constant 2049 : i64
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f32>, <1x32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c1, %c0, %c2] : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    tt.return %v : tensor<32x8xf32, #pitch_blocked>
  }

  // CHECK-LABEL: @pitch4_base4_rank2
  tt.func @pitch4_base4_rank2(%base: !tt.ptr<f32> {tt.divisibility = 4 : i32}) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %desc = tt.make_tensor_descriptor %base, [%c32, %c64], [%s64, %s1] : <f32>, <32x8xf32>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c0, %c0] : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #pitch_blocked>
    // CHECK: tt.descriptor_store {{.*}}ttig.block_io = "row_major"
    tt.descriptor_store %desc[%c0, %c0], %v : !tt.tensordesc<32x8xf32>, tensor<32x8xf32, #pitch_blocked>
    tt.return
  }

  // CHECK-LABEL: @pitch4_base4_unaligned_batch
  tt.func @pitch4_base4_unaligned_batch(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x8xf16, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %batch_stride = arith.constant 2049 : i64
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f16>, <1x32x8xf16>
    // CHECK: tt.descriptor_load {{.*}} {ttig.desc_padding = 1 : i32}
    // CHECK: tt.descriptor_store {{.*}} {ttig.desc_padding = 1 : i32} : !tt.tensordesc
    // CHECK: tt.return
    %v = tt.descriptor_load %desc[%c1, %c0, %c0] : !tt.tensordesc<1x32x8xf16> -> tensor<32x8xf16, #pitch_blocked>
    tt.descriptor_store %desc[%c1, %c0, %c0], %v : !tt.tensordesc<1x32x8xf16>, tensor<32x8xf16, #pitch_blocked>
    tt.return %v : tensor<32x8xf16, #pitch_blocked>
  }

  // CHECK-LABEL: @pitch4_base4_unused_batch
  tt.func @pitch4_base4_unused_batch(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x8xf16, #pitch_blocked> {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %batch_stride = arith.constant 2049 : i64
    %row_stride = arith.constant 64 : i64
    %unit_stride = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c2, %c32, %c64], [%batch_stride, %row_stride, %unit_stride] : <f16>, <1x32x8xf16>
    // CHECK: tt.descriptor_load {{.*}}ttig.block_io = "row_major"
    %v = tt.descriptor_load %desc[%c0, %c0, %c0] : !tt.tensordesc<1x32x8xf16> -> tensor<32x8xf16, #pitch_blocked>
    tt.return %v : tensor<32x8xf16, #pitch_blocked>
  }
}

// -----

#pitch_blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @legacy_pitch
  tt.func @legacy_pitch(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c2540 = arith.constant 2540 : i32
    %c2540_i64 = arith.constant 2540 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c2540], [%c2540_i64, %c1_i64] : <f16>, <32x64xf16>
    // CHECK: tt.descriptor_load
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %v = tt.descriptor_load %desc[%c0, %c0] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #pitch_blocked>
    tt.return
  }
}

// -----

#pitch_blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_base_alignment = 4 : i32, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: @xe3p_unaligned_pitch
  tt.func @xe3p_unaligned_pitch(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c2541 = arith.constant 2541 : i32
    %c2541_i64 = arith.constant 2541 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c2541], [%c2541_i64, %c1_i64] : <f16>, <32x64xf16>
    // CHECK: tt.descriptor_load
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %v = tt.descriptor_load %desc[%c0, %c0] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #pitch_blocked>
    tt.return
  }
}

// -----

// COM: Ensure pointers with strides [0, 1]/[1, 0] are considered row/column major respectively.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  tt.func public @tensor_of_ptr(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<bf16>, #blocked>, tensor<1x32xi32, #blocked>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<bf16>, #blocked> -> tensor<256x32x!tt.ptr<bf16>, #blocked>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4 : tensor<256x32x!tt.ptr<bf16>, #blocked>

    %6 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %7 = tt.expand_dims %6 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<256x1xi32, #blocked>
    %8 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x1x!tt.ptr<bf16>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<256x1x!tt.ptr<bf16>, #blocked>, tensor<256x1xi32, #blocked>
    %10 = tt.broadcast %9 : tensor<256x1x!tt.ptr<bf16>, #blocked> -> tensor<256x32x!tt.ptr<bf16>, #blocked>
    // CHECK: tt.load {{.*}} {ttig.block_io = "column_major"}
    tt.load %10 : tensor<256x32x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

// -----

// COM: Ensure tt.contiguity hint recovers stride after remsi, enabling block IO.
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @contiguity_hint_enables_block_io
  tt.func public @contiguity_hint_enables_block_io(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %range_row = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %c8 = arith.constant dense<8> : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %row_rem = arith.remsi %range_row, %c8 {tt.contiguity = dense<128> : tensor<1xi32>} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>

    %c32 = arith.constant dense<32> : tensor<128x1xi32, #blocked2>
    %row_exp = tt.expand_dims %row_rem {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<128x1xi32, #blocked2>
    %row_off = arith.muli %row_exp, %c32 : tensor<128x1xi32, #blocked2>
    %row_off_bc = tt.broadcast %row_off : tensor<128x1xi32, #blocked2> -> tensor<128x32xi32, #blocked2>

    %range_col = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %col_exp = tt.expand_dims %range_col {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>> -> tensor<1x32xi32, #blocked2>
    %col_off_bc = tt.broadcast %col_exp : tensor<1x32xi32, #blocked2> -> tensor<128x32xi32, #blocked2>

    %offsets = arith.addi %row_off_bc, %col_off_bc : tensor<128x32xi32, #blocked2>
    %ptr_splat = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<128x32x!tt.ptr<bf16>, #blocked2>
    %ptrs = tt.addptr %ptr_splat, %offsets : tensor<128x32x!tt.ptr<bf16>, #blocked2>, tensor<128x32xi32, #blocked2>

    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %ptrs : tensor<128x32x!tt.ptr<bf16>, #blocked2>
    tt.return
  }
}

// -----

// COM: Row-major masked tensor-of-pointer load should get block_io attribute.
#blocked3 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_row_major_load
  tt.func public @masked_row_major_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked3}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked3}>> -> tensor<1x32xi32, #blocked3>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>, #blocked3>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<bf16>, #blocked3>, tensor<1x32xi32, #blocked3>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<bf16>, #blocked3> -> tensor<256x32x!tt.ptr<bf16>, #blocked3>
    %mask = arith.constant dense<true> : tensor<256x32xi1, #blocked3>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked3>
    tt.return
  }
}

// -----

// COM: Column-major masked tensor-of-pointer load should get block_io attribute.
#blocked4 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_column_major_load
  tt.func public @masked_column_major_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<256x1xi32, #blocked4>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x1x!tt.ptr<bf16>, #blocked4>
    %3 = tt.addptr %2, %1 : tensor<256x1x!tt.ptr<bf16>, #blocked4>, tensor<256x1xi32, #blocked4>
    %4 = tt.broadcast %3 : tensor<256x1x!tt.ptr<bf16>, #blocked4> -> tensor<256x32x!tt.ptr<bf16>, #blocked4>
    %mask = arith.constant dense<true> : tensor<256x32xi1, #blocked4>
    // CHECK: tt.load {{.*}} {ttig.block_io = "column_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked4>
    tt.return
  }
}

// -----

// COM: Negative case - masked 1D load should NOT get block_io attribute (rank < 2).
#blocked5 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [16], warpsPerCTA = [32], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_1d_load_no_block_io
  tt.func public @masked_1d_load_no_block_io(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked5>
    %1 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked5>
    %2 = tt.addptr %1, %0 : tensor<256x!tt.ptr<bf16>, #blocked5>, tensor<256xi32, #blocked5>
    %mask = arith.constant dense<true> : tensor<256xi1, #blocked5>
    // CHECK-NOT: ttig.block_io
    tt.load %2, %mask : tensor<256x!tt.ptr<bf16>, #blocked5>
    tt.return
  }
}

// -----

// COM: Negative case - masked load with non-contiguous pattern should NOT get block_io attribute.
#blocked6 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_non_contiguous_no_block_io
  tt.func public @masked_non_contiguous_no_block_io(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    // Create strided (non-contiguous) access pattern
    %c2 = arith.constant 2 : i32
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked6}>>
    %c2_tensor = tt.splat %c2 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked6}>>
    %strided = arith.muli %0, %c2_tensor : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked6}>>
    %1 = tt.expand_dims %strided {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked6}>> -> tensor<1x32xi32, #blocked6>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>, #blocked6>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<bf16>, #blocked6>, tensor<1x32xi32, #blocked6>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<bf16>, #blocked6> -> tensor<256x32x!tt.ptr<bf16>, #blocked6>
    %mask = arith.constant dense<true> : tensor<256x32xi1, #blocked6>
    // CHECK-NOT: ttig.block_io
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked6>
    tt.return
  }
}

// -----

// COM: The row bound is an opaque runtime scalar (mask constancy 1), but it's
// COM: a pure row-limit pattern (`row < bound`) with a compile-time pointer
// COM: stride (not broadcast), so ttgi::matchRowLimitMask permits block IO
// COM: and the LLVM lowering expresses the bound as base_height (issue #8565).
#blocked7 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_opaque_row_bound_load
  tt.func public @masked_opaque_row_bound_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %m_size = tt.load %arg1 : !tt.ptr<i32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>> -> tensor<1x32xi32, #blocked7>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi32, #blocked7>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi32, #blocked7>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked7>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %col_off_bc = tt.broadcast %1 : tensor<1x32xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi32, #blocked7>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked7>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked7>, tensor<256x32xi32, #blocked7>
    %7 = tt.splat %m_size : i32 -> tensor<256x1xi32, #blocked7>
    %8 = arith.cmpi slt, %6, %7 : tensor<256x1xi32, #blocked7>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked7> -> tensor<256x32xi1, #blocked7>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked7>
    tt.return
  }
}

// -----

// COM: The same opaque row bound ANDed with two scalar flags (`tt.splat`s of
// COM: an i1). Both are uniform, so the mask is still a row-limit pattern and
// COM: block IO is permitted, as LowerTo2DBlockLoad will absorb it.
#blocked7 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_opaque_row_bound_uniform_conjuncts_load
  tt.func public @masked_opaque_row_bound_uniform_conjuncts_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %f0: i1, %f1: i1) {
    %m_size = tt.load %arg1 : !tt.ptr<i32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>> -> tensor<1x32xi32, #blocked7>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi32, #blocked7>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi32, #blocked7>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked7>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %col_off_bc = tt.broadcast %1 : tensor<1x32xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi32, #blocked7>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked7>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked7>, tensor<256x32xi32, #blocked7>
    %7 = tt.splat %m_size : i32 -> tensor<256x1xi32, #blocked7>
    %8 = arith.cmpi slt, %6, %7 : tensor<256x1xi32, #blocked7>
    %rowmask = tt.broadcast %8 : tensor<256x1xi1, #blocked7> -> tensor<256x32xi1, #blocked7>
    %s0 = tt.splat %f0 : i1 -> tensor<256x32xi1, #blocked7>
    %s1 = tt.splat %f1 : i1 -> tensor<256x32xi1, #blocked7>
    %m0 = arith.andi %rowmask, %s0 : tensor<256x32xi1, #blocked7>
    %mask = arith.andi %m0, %s1 : tensor<256x32xi1, #blocked7>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked7>
    tt.return
  }
}

// -----

// COM: The `rows >= 0 && rows < bound` mask `RewriteTensorDescriptorToPointer`
// COM: emits, with a program-id multiple as the row base: the lower bound is
// COM: vacuous at the load, so the mask is still a row-limit pattern.
#blocked7 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_row_bound_vacuous_lower_bound_load
  tt.func public @masked_row_bound_vacuous_lower_bound_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %bound: i32) {
    %pid = tt.get_program_id x : i32
    %c256_i32 = arith.constant 256 : i32
    %row_base = arith.muli %pid, %c256_i32 : i32
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>> -> tensor<1x32xi32, #blocked7>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi32, #blocked7>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi32, #blocked7>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked7>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %col_off_bc = tt.broadcast %1 : tensor<1x32xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi32, #blocked7>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked7>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked7>, tensor<256x32xi32, #blocked7>
    %rb = tt.splat %row_base : i32 -> tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %ri = arith.addi %rb, %5 : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %rows = tt.expand_dims %ri {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi32, #blocked7>
    %zero = arith.constant dense<0> : tensor<256x1xi32, #blocked7>
    %lo = arith.cmpi sge, %rows, %zero : tensor<256x1xi32, #blocked7>
    %7 = tt.splat %bound : i32 -> tensor<256x1xi32, #blocked7>
    %hi = arith.cmpi slt, %rows, %7 : tensor<256x1xi32, #blocked7>
    %8 = arith.andi %lo, %hi : tensor<256x1xi1, #blocked7>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked7> -> tensor<256x32xi1, #blocked7>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked7>
    tt.return
  }
}

// -----

// COM: Same mask with an opaque row base that `tl.assume(row_base >= 0)`
// COM: (an `llvm.intr.assume`) ahead of the load proves non-negative.
#blocked7 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_row_bound_assumed_lower_bound_load
  tt.func public @masked_row_bound_assumed_lower_bound_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %bound: i32, %row_base: i32) {
    %c0_i32 = arith.constant 0 : i32
    %nonneg = arith.cmpi sge, %row_base, %c0_i32 : i32
    llvm.intr.assume %nonneg : i1
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>> -> tensor<1x32xi32, #blocked7>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi32, #blocked7>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi32, #blocked7>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked7>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %col_off_bc = tt.broadcast %1 : tensor<1x32xi32, #blocked7> -> tensor<256x32xi32, #blocked7>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi32, #blocked7>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked7>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked7>, tensor<256x32xi32, #blocked7>
    %rb = tt.splat %row_base : i32 -> tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %ri = arith.addi %rb, %5 : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %rows = tt.expand_dims %ri {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi32, #blocked7>
    %zero = arith.constant dense<0> : tensor<256x1xi32, #blocked7>
    %lo = arith.cmpi sge, %rows, %zero : tensor<256x1xi32, #blocked7>
    %7 = tt.splat %bound : i32 -> tensor<256x1xi32, #blocked7>
    %hi = arith.cmpi slt, %rows, %7 : tensor<256x1xi32, #blocked7>
    %8 = arith.andi %lo, %hi : tensor<256x1xi1, #blocked7>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked7> -> tensor<256x32xi1, #blocked7>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked7>
    tt.return
  }
}

// -----

// COM: i64 counterpart of @masked_opaque_row_bound_load, the form Helion's
// COM: grouped GEMM emits (issue #8565): rows = (group_start + tile_off) in
// COM: i64 plus a sign-extended arange, compared against an i32 bound
// COM: sign-extended to i64. The row offsets feeding the pointer are i64 too.
#blocked7 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_opaque_row_bound_load_i64
  tt.func public @masked_opaque_row_bound_load_i64(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %tile_m: i32) {
    %c256_i32 = arith.constant 256 : i32
    %c1_i32 = arith.constant 1 : i32
    %group_start = tt.load %arg1 : !tt.ptr<i32>
    %end_ptr = tt.addptr %arg1, %c1_i32 : !tt.ptr<i32>, i32
    %group_end = tt.load %end_ptr : !tt.ptr<i32>
    %tile_off = arith.muli %tile_m, %c256_i32 : i32
    %tile_off64 = arith.extsi %tile_off : i32 to i64
    %group_start64 = arith.extsi %group_start : i32 to i64
    %row_base64 = arith.addi %group_start64, %tile_off64 : i64
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>>
    %1 = arith.extsi %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked7}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked7}>>
    %2 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked7}>> -> tensor<1x32xi64, #blocked7>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %r5_64 = arith.extsi %5 : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked7}>> to tensor<256xi64, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %base_splat = tt.splat %row_base64 : i64 -> tensor<256xi64, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %rows = arith.addi %base_splat, %r5_64 : tensor<256xi64, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %6 = tt.expand_dims %rows {axis = 1 : i32} : tensor<256xi64, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi64, #blocked7>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi64, #blocked7>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi64, #blocked7>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi64, #blocked7> -> tensor<256x32xi64, #blocked7>
    %col_off_bc = tt.broadcast %2 : tensor<1x32xi64, #blocked7> -> tensor<256x32xi64, #blocked7>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi64, #blocked7>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked7>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked7>, tensor<256x32xi64, #blocked7>
    %group_end64 = arith.extsi %group_end : i32 to i64
    %bound = tt.splat %group_end64 : i64 -> tensor<256xi64, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %cmp = arith.cmpi slt, %rows, %bound : tensor<256xi64, #ttg.slice<{dim = 1, parent = #blocked7}>>
    %8 = tt.expand_dims %cmp {axis = 1 : i32} : tensor<256xi1, #ttg.slice<{dim = 1, parent = #blocked7}>> -> tensor<256x1xi1, #blocked7>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked7> -> tensor<256x32xi1, #blocked7>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked7>
    tt.return
  }
}

// -----

// COM: Both dims bounded, as `RewriteTensorDescriptorToPointer` emits: the
// COM: column bound's granularity is provable (`tt.divisibility` on the bound,
// COM: a program-id multiple for the base), and so is the base's sign, so
// COM: ttgi::matchBoundaryCheckMask permits block IO and the lowering
// COM: expresses the bounds as base_height/base_width.
#blocked8 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_both_dims_bounded_load
  tt.func public @masked_both_dims_bounded_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: i32, %cols: i32 {tt.divisibility = 16 : i32}) {
    %pid = tt.get_program_id x : i32
    %c32_i32 = arith.constant 32 : i32
    %offk = arith.muli %pid, %c32_i32 : i32
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked8}>>
    %col_base = tt.splat %offk : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked8}>>
    %col_idx = arith.addi %col_base, %0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked8}>>
    %1 = tt.expand_dims %col_idx {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked8}>> -> tensor<1x32xi32, #blocked8>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked8}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked8}>> -> tensor<256x1xi32, #blocked8>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi32, #blocked8>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked8>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked8> -> tensor<256x32xi32, #blocked8>
    %col_off_bc = tt.broadcast %1 : tensor<1x32xi32, #blocked8> -> tensor<256x32xi32, #blocked8>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi32, #blocked8>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked8>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked8>, tensor<256x32xi32, #blocked8>
    %7 = tt.splat %rows : i32 -> tensor<256x1xi32, #blocked8>
    %8 = arith.cmpi slt, %6, %7 : tensor<256x1xi32, #blocked8>
    %row_mask = tt.broadcast %8 : tensor<256x1xi1, #blocked8> -> tensor<256x32xi1, #blocked8>
    %9 = tt.splat %cols : i32 -> tensor<1x32xi32, #blocked8>
    %10 = arith.cmpi slt, %1, %9 : tensor<1x32xi32, #blocked8>
    %col_mask = tt.broadcast %10 : tensor<1x32xi1, #blocked8> -> tensor<256x32xi1, #blocked8>
    %mask = arith.andi %row_mask, %col_mask : tensor<256x32xi1, #blocked8>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked8>
    tt.return
  }
}

// -----

// COM: (Opaque bound, so only the exclusion in matchRowLimitMask keeps
// COM: block IO off; if the plumbing broke, this would start matching.)
// COM: Same mask shape, but the pointer is broadcast (stride zero) along the
// COM: bounded dim, so matchRowLimitMask excludes it and the ordinary
// COM: constancy check rejects the opaque bound.
#blocked9 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_broadcast_row_no_block_io
  tt.func public @masked_broadcast_row_no_block_io(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %m_size = tt.load %arg1 : !tt.ptr<i32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked9}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked9}>> -> tensor<1x32xi32, #blocked9>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>, #blocked9>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<bf16>, #blocked9>, tensor<1x32xi32, #blocked9>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<bf16>, #blocked9> -> tensor<256x32x!tt.ptr<bf16>, #blocked9>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked9}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked9}>> -> tensor<256x1xi32, #blocked9>
    %7 = tt.splat %m_size : i32 -> tensor<256x1xi32, #blocked9>
    %8 = arith.cmpi slt, %6, %7 : tensor<256x1xi32, #blocked9>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked9> -> tensor<256x32xi1, #blocked9>
    // CHECK-NOT: ttig.block_io
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked9>
    tt.return
  }
}

// -----

// COM: The same mask shape as above, but the row bound is known to be a multiple
// COM: of 16, so the mask is uniform over a 16-row tile and block IO is kept.
#blocked8 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_divisible_row_bound_load
  tt.func public @masked_divisible_row_bound_load(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %m_size: i32 {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked8}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked8}>> -> tensor<1x32xi32, #blocked8>
    %2 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>, #blocked8>
    %3 = tt.addptr %2, %1 : tensor<1x32x!tt.ptr<bf16>, #blocked8>, tensor<1x32xi32, #blocked8>
    %4 = tt.broadcast %3 : tensor<1x32x!tt.ptr<bf16>, #blocked8> -> tensor<256x32x!tt.ptr<bf16>, #blocked8>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked8}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked8}>> -> tensor<256x1xi32, #blocked8>
    %7 = tt.splat %m_size : i32 -> tensor<256x1xi32, #blocked8>
    %8 = arith.cmpi slt, %6, %7 : tensor<256x1xi32, #blocked8>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked8> -> tensor<256x32xi1, #blocked8>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked8>
    tt.return
  }
}

// -----

// COM: (Opaque bound, so only the exclusion in matchRowLimitMask keeps
// COM: block IO off; if the plumbing broke, this would start matching.)
// COM: Same mask shape as masked_opaque_row_bound_load, but the mask bounds
// COM: the memory-contiguous (column) dim instead of the pitch (row) dim.
// COM: matchRowLimitMask only accepts a bound along the pitch dim.
#blocked11 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @masked_contig_bound_no_block_io
  tt.func public @masked_contig_bound_no_block_io(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %m_size = tt.load %arg1 : !tt.ptr<i32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked11}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked11}>> -> tensor<1x32xi32, #blocked11>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked11}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked11}>> -> tensor<256x1xi32, #blocked11>
    %cst_stride = arith.constant dense<64> : tensor<256x1xi32, #blocked11>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked11>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked11> -> tensor<256x32xi32, #blocked11>
    %col_off_bc = tt.broadcast %1 : tensor<1x32xi32, #blocked11> -> tensor<256x32xi32, #blocked11>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x32xi32, #blocked11>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x32x!tt.ptr<bf16>, #blocked11>
    %4 = tt.addptr %base, %off : tensor<256x32x!tt.ptr<bf16>, #blocked11>, tensor<256x32xi32, #blocked11>
    %9 = tt.splat %m_size : i32 -> tensor<1x32xi32, #blocked11>
    %10 = arith.cmpi slt, %1, %9 : tensor<1x32xi32, #blocked11>
    %mask = tt.broadcast %10 : tensor<1x32xi1, #blocked11> -> tensor<256x32xi1, #blocked11>
    // CHECK-NOT: ttig.block_io
    tt.load %4, %mask : tensor<256x32x!tt.ptr<bf16>, #blocked11>
    tt.return
  }
}

// -----

// COM: 3D regular pointer.
#blocked = #ttg.blocked<{sizePerThread = [1, 4, 4], threadsPerWarp = [1, 4, 8], warpsPerCTA = [2, 2, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  tt.func public @_helion_bmm(%A: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<786432> : tensor<2x1x1xi32, #blocked>
    %cst_0 = arith.constant dense<768> : tensor<1x32x1xi32, #blocked>
    %cst_1 = arith.constant dense<393216> : tensor<2x1x1xi32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = arith.remsi %0, %c8_i32 : i32
    %2 = arith.divsi %0, %c8_i32 : i32
    %3 = arith.remsi %2, %c16_i32 : i32
    %4 = arith.divsi %0, %c128_i32 : i32
    %5 = arith.muli %1, %c2_i32 : i32
    %6 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %7 = tt.splat %5 : i32 -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %8 = arith.addi %7, %6 : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %9 = arith.muli %3, %c32_i32 : i32
    %10 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %11 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %12 = tt.splat %9 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %13 = arith.addi %12, %10 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %14 = arith.muli %4, %c32_i32 : i32
    %15 = tt.splat %14 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %16 = arith.addi %15, %11 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %17 = tt.expand_dims %8 {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %18 = tt.expand_dims %17 {axis = 2 : i32} : tensor<2x1xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<2x1x1xi32, #blocked>
    %19 = arith.muli %18, %cst_1 : tensor<2x1x1xi32, #blocked>
    %20 = tt.expand_dims %13 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>> -> tensor<1x32xi32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %21 = tt.expand_dims %20 {axis = 2 : i32} : tensor<1x32xi32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<1x32x1xi32, #blocked>
    %22 = arith.muli %21, %cst_0 : tensor<1x32x1xi32, #blocked>
    %23 = tt.broadcast %19 : tensor<2x1x1xi32, #blocked> -> tensor<2x32x1xi32, #blocked>
    %24 = tt.broadcast %22 : tensor<1x32x1xi32, #blocked> -> tensor<2x32x1xi32, #blocked>
    %25 = arith.addi %23, %24 : tensor<2x32x1xi32, #blocked>
    %26 = tt.broadcast %25 : tensor<2x32x1xi32, #blocked> -> tensor<2x32x32xi32, #blocked>
    %27 = tt.splat %A : !tt.ptr<f16> -> tensor<2x32x32x!tt.ptr<f16>, #blocked>
    %28 = arith.muli %18, %cst : tensor<2x1x1xi32, #blocked>
    %29 = tt.expand_dims %16 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>> -> tensor<1x32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %30 = tt.expand_dims %29 {axis = 1 : i32} : tensor<1x32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1x1x32xi32, #blocked>
    %31 = tt.splat %c0_i32 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %32 = tt.splat %c0_i32 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %33 = arith.addi %31, %11 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>>
    %34 = arith.addi %32, %10 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 2, parent = #blocked}>}>>
    %35 = tt.expand_dims %33 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #ttg.slice<{dim = 1, parent = #blocked}>}>> -> tensor<1x32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %36 = tt.expand_dims %35 {axis = 1 : i32} : tensor<1x32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1x1x32xi32, #blocked>
    %37 = tt.broadcast %36 : tensor<1x1x32xi32, #blocked> -> tensor<2x32x32xi32, #blocked>
    %38 = arith.addi %26, %37 : tensor<2x32x32xi32, #blocked>
    %39 = tt.addptr %27, %38 : tensor<2x32x32x!tt.ptr<f16>, #blocked>, tensor<2x32x32xi32, #blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %40 = tt.load %39 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<2x32x32x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store {{.*}} {ttig.block_io = "row_major"}
    tt.store %39, %40 : tensor<2x32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}


// -----

// COM: Ensure offsets derived from a loop induction variable preserve divisibility for block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_var
  tt.func public @offset_loop_var(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %w_g_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %w_fc_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %b_g_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %b_fc_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %y_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %N: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %k = %c0_i32 to %K step %c64_i32 : i32 {
      // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
      %x = tt.descriptor_load %desc[%c128_i32, %k] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
    }
    tt.return
  }
}

// -----
// COM: A non-divisible loop step must not enable block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_var_indivisible
  tt.func public @offset_loop_var_indivisible(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c3_i32 = arith.constant 3 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %k = %c0_i32 to %K step %c3_i32 : i32 {
      // CHECK-NOT: ttig.block_io
      %x = tt.descriptor_load %desc[%c128_i32, %k] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
    }
    tt.return
  }
}

// -----
// COM: The persistent GEMM shape (issue #8993): the induction variable of a K loop nested in a
// COM: tile loop, with a divisible lower bound and step, must enable block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_nested_loop_var
  tt.func public @offset_nested_loop_var(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %i = %c0_i32 to %M step %c64_i32 : i32 {
      scf.for %k = %c0_i32 to %K step %c64_i32 : i32 {
        // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
        %x = tt.descriptor_load %desc[%c128_i32, %k] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      }
    }
    tt.return
  }
}

// -----
// COM: A nested loop whose lower bound is the enclosing loop's induction variable: the
// COM: divisibility of the inner variable follows from the outer loop's bounds, and a
// COM: divisible outer step must enable block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_nested_loop_var_outer_lb
  tt.func public @offset_nested_loop_var_outer_lb(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %i = %c0_i32 to %K step %c64_i32 : i32 {
      scf.for %k = %i to %K step %c64_i32 : i32 {
        // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
        %x = tt.descriptor_load %desc[%c128_i32, %k] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      }
    }
    tt.return
  }
}

// -----
// COM: A descriptor rebuilt in a nested loop whose stride-one extent is the inner
// COM: induction variable, started at the outer one. Unlike the index, the extent is
// COM: checked by ttgi::isDivisible alone, so these two cases pin its nested-loop rule:
// COM: an outer step of 64 keeps every extent a multiple of 64 and must enable block IO.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @extent_nested_loop_var
  tt.func public @extent_nested_loop_var(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    scf.for %i = %c0_i32 to %K step %c64_i32 : i32 {
      scf.for %w = %i to %K step %c64_i32 : i32 {
        %desc = tt.make_tensor_descriptor %x_ptr, [%M, %w], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
        // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
        %x = tt.descriptor_load %desc[%c128_i32, %c0_i32] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      }
    }
    tt.return
  }
}

// -----
// COM: As above, but the outer loop steps by 3, so the extent is odd on every other outer
// COM: iteration although the inner step is divisible: block IO must be refused.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @extent_nested_loop_var_outer_lb_indivisible
  tt.func public @extent_nested_loop_var_outer_lb_indivisible(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c3_i32 = arith.constant 3 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    scf.for %i = %c0_i32 to %K step %c3_i32 : i32 {
      scf.for %w = %i to %K step %c64_i32 : i32 {
        %desc = tt.make_tensor_descriptor %x_ptr, [%M, %w], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
        // CHECK: tt.descriptor_load
        // CHECK-NOT: ttig.block_io
        // CHECK-SAME: !tt.tensordesc
        %x = tt.descriptor_load %desc[%c128_i32, %c0_i32] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      }
    }
    tt.return
  }
}

// -----
// COM: A loop-carried offset stepped by a non-divisible amount must not enable block IO:
// COM: the index is odd on every other iteration, and the 2D block message
// COM: requires a 2-element aligned X for 16-bit elements (issue #7990).
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_indivisible
  tt.func public @offset_loop_carried_indivisible(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c3_i32 = arith.constant 3 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %i = %c0_i32 to %K step %c64_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      // CHECK: tt.descriptor_load
      // CHECK-NOT: ttig.block_io
      // CHECK-SAME: !tt.tensordesc
      %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      %next = arith.addi %off, %c3_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: A loop-carried offset stepped by a divisible amount must keep block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_divisible
  tt.func public @offset_loop_carried_divisible(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %i = %c0_i32 to %K step %c64_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
      %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: The stream-K shape (gemm_streamk_benchmark.py): a loop-carried offset whose
// COM: initial value is itself a multiple of the step must keep block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_divisible_mul_init
  tt.func public @offset_loop_carried_divisible_mul_init(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}, %remain_iters: i32) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    %init_off = arith.muli %remain_iters, %c32_i32 : i32
    scf.for %i = %c0_i32 to %K step %c64_i32 iter_args(%off = %init_off) -> (i32) : i32 {
      // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
      %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: The persistent / stream-K shape: a K loop nested in a tile loop must keep block IO
// COM: lowering for its loop-carried offset. Unlike @offset_nested_loop_var the index is an
// COM: iteration argument, not the induction variable.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_nested_loop
  tt.func public @offset_loop_carried_nested_loop(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %tile = %c0_i32 to %M step %c64_i32 : i32 {
      scf.for %i = %c0_i32 to %K step %c64_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
        // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
        %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
        %next = arith.addi %off, %c32_i32 : i32
        scf.yield %next : i32
      }
    }
    tt.return
  }
}

// -----
// COM: A descriptor rebuilt in the loop with a loop-carried stride-one extent that starts at 63
// COM: and advances by 32: the extent is odd on every iteration, so block IO must be refused
// COM: although the increment is divisible. Unlike the index, the extent is checked by
// COM: ttgi::isDivisible alone, with no axis-info check behind it.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @extent_loop_carried_odd_init
  tt.func public @extent_loop_carried_odd_init(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c63_i32 = arith.constant 63 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    scf.for %i = %c0_i32 to %K step %c64_i32 iter_args(%w = %c63_i32) -> (i32) : i32 {
      %desc = tt.make_tensor_descriptor %x_ptr, [%M, %w], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
      // CHECK: tt.descriptor_load
      // CHECK-NOT: ttig.block_io
      // CHECK-SAME: !tt.tensordesc
      %x = tt.descriptor_load %desc[%c128_i32, %c0_i32] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      %next = arith.addi %w, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: 8-bit elements need a 4-element aligned index, so a loop-carried offset stepped
// COM: by 2 must not enable block IO lowering even though 2 is even.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_i8_indivisible
  tt.func public @offset_loop_carried_i8_indivisible(%x_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <i8>, <128x64xi8>
    scf.for %i = %c0_i32 to %K step %c64_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      // CHECK: tt.descriptor_load
      // CHECK-NOT: ttig.block_io
      // CHECK-SAME: !tt.tensordesc
      %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xi8> -> tensor<128x64xi8, #blocked>
      %next = arith.addi %off, %c2_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: A loop-carried offset stepped by a function argument carrying a tt.divisibility
// COM: hint must keep block IO lowering.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_step_divisible_arg
  tt.func public @offset_loop_carried_step_divisible_arg(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %i = %c0_i32 to %M step %c64_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      // CHECK: tt.descriptor_load {{.*}} {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32}
      %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      %next = arith.addi %off, %K : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: A loop-carried offset stepped by an unconstrained runtime value is not provably
// COM: aligned, so block IO must be refused. This is intentional: a kernel that knows
// COM: the step is aligned can say so with tl.multiple_of.
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @offset_loop_carried_runtime_step
  tt.func public @offset_loop_carried_runtime_step(%x_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}, %step: i32) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc_x = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%desc_x, %c1_i64] : <bf16>, <128x64xbf16>
    scf.for %i = %c0_i32 to %M step %c64_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      // CHECK: tt.descriptor_load
      // CHECK-NOT: ttig.block_io
      // CHECK-SAME: !tt.tensordesc
      %x = tt.descriptor_load %desc[%c128_i32, %off] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
      %next = arith.addi %off, %step : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----

// COM: Rank-3 row-limit mask ANDed with a batch-only predicate, with the AND
// COM: sunk below the final broadcast, as `tt-reorder-broadcast` leaves it:
// COM: broadcast(and(broadcast(row), broadcast(batch))). matchRowLimitMask
// COM: looks through the narrow AND, so the load gets block IO and its mask is
// COM: left untouched.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#sK = #ttg.slice<{dim = 2, parent = #dot0}>
#sM = #ttg.slice<{dim = 1, parent = #dot0}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @row_limit_rank3_sunk_and
  tt.func public @row_limit_rank3_sunk_and(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bound: i32, %batch_bound: i32) {
    %zero = arith.constant dense<0.000000e+00> : tensor<4x64x32xf16, #dot0>
    %c32 = arith.constant dense<32> : tensor<1x64x1xi32, #dot0>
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
    %rb1 = tt.expand_dims %rb {axis = 1 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>> -> tensor<4x1xi32, #sK>
    %rb2 = tt.expand_dims %rb1 {axis = 2 : i32} : tensor<4x1xi32, #sK> -> tensor<4x1x1xi32, #dot0>
    %batch_good = arith.constant dense<2048> : tensor<4x1x1xi32, #dot0>
    %batch_bad = arith.constant dense<2049> : tensor<4x1x1xi32, #dot0>
    %bo_good = arith.muli %rb2, %batch_good : tensor<4x1x1xi32, #dot0>
    %bo_bad = arith.muli %rb2, %batch_bad : tensor<4x1x1xi32, #dot0>
    %bo_good_full = tt.broadcast %bo_good : tensor<4x1x1xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %bo_bad_full = tt.broadcast %bo_bad : tensor<4x1x1xi32, #dot0> -> tensor<4x64x32xi32, #dot0>
    %good_ptr = tt.addptr %ptr, %bo_good_full : tensor<4x64x32x!tt.ptr<f16>, #dot0>, tensor<4x64x32xi32, #dot0>
    %bad_ptr = tt.addptr %ptr, %bo_bad_full : tensor<4x64x32x!tt.ptr<f16>, #dot0>, tensor<4x64x32xi32, #dot0>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    %good = tt.load %good_ptr : tensor<4x64x32x!tt.ptr<f16>, #dot0>
    // CHECK: tt.load {{[^{}]*}} : tensor<4x64x32x!tt.ptr<f16>
    %bad = tt.load %bad_ptr : tensor<4x64x32x!tt.ptr<f16>, #dot0>
    %boundsplat = tt.splat %bound : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rowcmp = arith.cmpi slt, %rm, %boundsplat : tensor<64xi32, #ttg.slice<{dim = 0, parent = #sK}>>
    %rc1 = tt.expand_dims %rowcmp {axis = 0 : i32} : tensor<64xi1, #ttg.slice<{dim = 0, parent = #sK}>> -> tensor<1x64xi1, #sK>
    %rc2 = tt.expand_dims %rc1 {axis = 2 : i32} : tensor<1x64xi1, #sK> -> tensor<1x64x1xi1, #dot0>
    %bboundsplat = tt.splat %batch_bound : i32 -> tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %batchcmp = arith.cmpi slt, %rb, %bboundsplat : tensor<4xi32, #ttg.slice<{dim = 1, parent = #sK}>>
    %bc1 = tt.expand_dims %batchcmp {axis = 1 : i32} : tensor<4xi1, #ttg.slice<{dim = 1, parent = #sK}>> -> tensor<4x1xi1, #sK>
    %bc2 = tt.expand_dims %bc1 {axis = 2 : i32} : tensor<4x1xi1, #sK> -> tensor<4x1x1xi1, #dot0>
    // The AND is on [4, 64, 1], below the final broadcast.
    %rowb = tt.broadcast %rc2 : tensor<1x64x1xi1, #dot0> -> tensor<4x64x1xi1, #dot0>
    %batchb = tt.broadcast %bc2 : tensor<4x1x1xi1, #dot0> -> tensor<4x64x1xi1, #dot0>
    %and = arith.andi %rowb, %batchb : tensor<4x64x1xi1, #dot0>
    %mask = tt.broadcast %and : tensor<4x64x1xi1, #dot0> -> tensor<4x64x32xi1, #dot0>
    // CHECK: %[[AND:.*]] = arith.andi {{.*}} : tensor<4x64x1xi1, #{{.*}}>
    // CHECK: %[[MASK:.*]] = tt.broadcast %[[AND]] : tensor<4x64x1xi1, #{{.*}}> -> tensor<4x64x32xi1, #{{.*}}>
    // CHECK: tt.load %{{.*}}, %[[MASK]], %{{.*}} {ttig.block_io = "row_major"}
    %v = tt.load %ptr, %mask, %zero : tensor<4x64x32x!tt.ptr<f16>, #dot0>
    tt.return
  }
}

// -----

// COM: A row-limit mask, but the compile-time row pitch is 32 bytes (< 64), so
// COM: LowerTo2DBlockLoad would reject the load: the bypass must not stamp it.
#blocked10 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 2], warpsPerCTA = [32, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @row_limit_narrow_const_pitch
  tt.func public @row_limit_narrow_const_pitch(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %m_size = tt.load %arg1 : !tt.ptr<i32>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked10}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked10}>> -> tensor<1x16xi32, #blocked10>
    %5 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked10}>>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<256xi32, #ttg.slice<{dim = 1, parent = #blocked10}>> -> tensor<256x1xi32, #blocked10>
    %cst_stride = arith.constant dense<16> : tensor<256x1xi32, #blocked10>
    %row_off = arith.muli %6, %cst_stride : tensor<256x1xi32, #blocked10>
    %row_off_bc = tt.broadcast %row_off : tensor<256x1xi32, #blocked10> -> tensor<256x16xi32, #blocked10>
    %col_off_bc = tt.broadcast %1 : tensor<1x16xi32, #blocked10> -> tensor<256x16xi32, #blocked10>
    %off = arith.addi %row_off_bc, %col_off_bc : tensor<256x16xi32, #blocked10>
    %base = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x16x!tt.ptr<bf16>, #blocked10>
    %4 = tt.addptr %base, %off : tensor<256x16x!tt.ptr<bf16>, #blocked10>, tensor<256x16xi32, #blocked10>
    %7 = tt.splat %m_size : i32 -> tensor<256x1xi32, #blocked10>
    %8 = arith.cmpi slt, %6, %7 : tensor<256x1xi32, #blocked10>
    %mask = tt.broadcast %8 : tensor<256x1xi1, #blocked10> -> tensor<256x16xi1, #blocked10>
    // CHECK-NOT: ttig.block_io
    tt.load %4, %mask : tensor<256x16x!tt.ptr<bf16>, #blocked10>
    tt.return
  }
}

// -----

// COM: A store mask of row constancy 1 (bound 8449) is stamped when the row bound clamps the surface (pitch 320
// COM: bytes); not with base pid * 48, no multiple of 64, nor with pitch 256 < 256 row bytes + 63 for alignment.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [16, 1], order = [1, 0]}>
#rows = #ttg.slice<{dim = 1, parent = #blocked}>
#cols = #ttg.slice<{dim = 0, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @store_row_clamp
  // CHECK: tt.store {{.*}} {ttig.block_io = "row_major"} :
  // CHECK-NEXT: tt.store %{{[0-9]+}}, %arg1, %{{[0-9]+}} :
  // CHECK-NEXT: tt.store %{{[0-9]+}}, %arg1, %{{[0-9]+}} :
  tt.func public @store_row_clamp(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %v: tensor<64x128xf16, #blocked>, %pid: i32) {
    %c48 = arith.constant 48 : i32
    %c64 = arith.constant 64 : i32
    %bound = arith.constant dense<8449> : tensor<64x1xi32, #blocked>
    %s160 = arith.constant dense<160> : tensor<64x1xi32, #blocked>
    %s128 = arith.constant dense<128> : tensor<64x1xi32, #blocked>
    %ar = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rows>
    %ac = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #cols>
    %ec = tt.expand_dims %ac {axis = 0 : i32} : tensor<128xi32, #cols> -> tensor<1x128xi32, #blocked>
    %cb = tt.broadcast %ec : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked>
    %b64 = arith.muli %pid, %c64 : i32
    %sb64 = tt.splat %b64 : i32 -> tensor<64xi32, #rows>
    %r64 = arith.addi %sb64, %ar : tensor<64xi32, #rows>
    %e64 = tt.expand_dims %r64 {axis = 1 : i32} : tensor<64xi32, #rows> -> tensor<64x1xi32, #blocked>
    %k64 = arith.cmpi slt, %e64, %bound : tensor<64x1xi32, #blocked>
    %m64 = tt.broadcast %k64 : tensor<64x1xi1, #blocked> -> tensor<64x128xi1, #blocked>
    %b48 = arith.muli %pid, %c48 : i32
    %sb48 = tt.splat %b48 : i32 -> tensor<64xi32, #rows>
    %r48 = arith.addi %sb48, %ar : tensor<64xi32, #rows>
    %e48 = tt.expand_dims %r48 {axis = 1 : i32} : tensor<64xi32, #rows> -> tensor<64x1xi32, #blocked>
    %k48 = arith.cmpi slt, %e48, %bound : tensor<64x1xi32, #blocked>
    %m48 = tt.broadcast %k48 : tensor<64x1xi1, #blocked> -> tensor<64x128xi1, #blocked>
    %o1 = arith.muli %e64, %s160 : tensor<64x1xi32, #blocked>
    %q1 = tt.addptr %ps, %o1 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %w1 = tt.broadcast %q1 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x128x!tt.ptr<f16>, #blocked>
    %p1 = tt.addptr %w1, %cb : tensor<64x128x!tt.ptr<f16>, #blocked>, tensor<64x128xi32, #blocked>
    %o2 = arith.muli %e48, %s160 : tensor<64x1xi32, #blocked>
    %q2 = tt.addptr %ps, %o2 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %w2 = tt.broadcast %q2 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x128x!tt.ptr<f16>, #blocked>
    %p2 = tt.addptr %w2, %cb : tensor<64x128x!tt.ptr<f16>, #blocked>, tensor<64x128xi32, #blocked>
    %o3 = arith.muli %e64, %s128 : tensor<64x1xi32, #blocked>
    %q3 = tt.addptr %ps, %o3 : tensor<64x1x!tt.ptr<f16>, #blocked>, tensor<64x1xi32, #blocked>
    %w3 = tt.broadcast %q3 : tensor<64x1x!tt.ptr<f16>, #blocked> -> tensor<64x128x!tt.ptr<f16>, #blocked>
    %p3 = tt.addptr %w3, %cb : tensor<64x128x!tt.ptr<f16>, #blocked>, tensor<64x128xi32, #blocked>
    tt.store %p1, %v, %m64 : tensor<64x128x!tt.ptr<f16>, #blocked>
    tt.store %p2, %v, %m48 : tensor<64x128x!tt.ptr<f16>, #blocked>
    tt.store %p3, %v, %m64 : tensor<64x128x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// COM: A store mask of row constancy 1 (bound 8449) is not stamped at a pitch of 2^25 bytes, past the block pitch limit.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#r = #ttg.slice<{dim = 1, parent = #mma}>
#c = #ttg.slice<{dim = 0, parent = #mma}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @store_huge_pitch_row_mask
  // CHECK-NOT: ttig.block_io
  tt.func public @store_huge_pitch_row_mask(%c_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %val: tensor<64x128xf16, #mma>, %pid_m: i32, %pid_n: i32) {
    %cst = arith.constant dense<16777216> : tensor<64x1xi32, #mma>
    %cst_0 = arith.constant dense<512> : tensor<1x128xi32, #mma>
    %cst_1 = arith.constant dense<8449> : tensor<64x1xi32, #mma>
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %accm = arith.muli %pid_m, %c64_i32 : i32
    %accn = arith.muli %pid_n, %c128_i32 : i32
    %rm = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #r>
    %rm_s = tt.splat %accm : i32 -> tensor<64xi32, #r>
    %rm_a = arith.addi %rm_s, %rm : tensor<64xi32, #r>
    %rn = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #c>
    %rn_s = tt.splat %accn : i32 -> tensor<128xi32, #c>
    %rn_a = arith.addi %rn_s, %rn : tensor<128xi32, #c>
    %m2 = tt.expand_dims %rm_a {axis = 1 : i32} : tensor<64xi32, #r> -> tensor<64x1xi32, #mma>
    %mrow = arith.cmpi slt, %m2, %cst_1 : tensor<64x1xi32, #mma>
    %n2 = tt.expand_dims %rn_a {axis = 0 : i32} : tensor<128xi32, #c> -> tensor<1x128xi32, #mma>
    %mcol = arith.cmpi slt, %n2, %cst_0 : tensor<1x128xi32, #mma>
    %mrowb = tt.broadcast %mrow : tensor<64x1xi1, #mma> -> tensor<64x128xi1, #mma>
    %mcolb = tt.broadcast %mcol : tensor<1x128xi1, #mma> -> tensor<64x128xi1, #mma>
    %mask = arith.andi %mrowb, %mcolb : tensor<64x128xi1, #mma>
    %0 = arith.muli %m2, %cst : tensor<64x1xi32, #mma>
    %1 = tt.splat %c_ptr : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #mma>
    %2 = tt.addptr %1, %0 : tensor<64x1x!tt.ptr<f16>, #mma>, tensor<64x1xi32, #mma>
    %3 = tt.broadcast %2 : tensor<64x1x!tt.ptr<f16>, #mma> -> tensor<64x128x!tt.ptr<f16>, #mma>
    %4 = tt.broadcast %n2 : tensor<1x128xi32, #mma> -> tensor<64x128xi32, #mma>
    %5 = tt.addptr %3, %4 : tensor<64x128x!tt.ptr<f16>, #mma>, tensor<64x128xi32, #mma>
    tt.store %5, %val, %mask : tensor<64x128x!tt.ptr<f16>, #mma>
    tt.return
  }
}

// -----

// COM: Nor is a rank-3 store with such a mask: the surface clamp only matches 2D stores.
#b3 = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#s2 = #ttg.slice<{dim = 2, parent = #b3}>
#s1 = #ttg.slice<{dim = 1, parent = #b3}>
#rM = #ttg.slice<{dim = 0, parent = #s2}>
#rN = #ttg.slice<{dim = 0, parent = #s1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @store_rank3_row_mask
  // CHECK-NOT: ttig.block_io
  tt.func public @store_rank3_row_mask(%c_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %val: tensor<2x64x128xf16, #b3>, %pid_m: i32, %pid_n: i32) {
    %cst = arith.constant dense<1024> : tensor<1x64x1xi32, #b3>
    %cst_1 = arith.constant dense<8449> : tensor<1x64x1xi32, #b3>
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %accm = arith.muli %pid_m, %c64_i32 : i32
    %accn = arith.muli %pid_n, %c128_i32 : i32
    %rm = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rM>
    %rm_s = tt.splat %accm : i32 -> tensor<64xi32, #rM>
    %rm_a = arith.addi %rm_s, %rm : tensor<64xi32, #rM>
    %rn = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #rN>
    %rn_s = tt.splat %accn : i32 -> tensor<128xi32, #rN>
    %rn_a = arith.addi %rn_s, %rn : tensor<128xi32, #rN>
    %m2 = tt.expand_dims %rm_a {axis = 0 : i32} : tensor<64xi32, #rM> -> tensor<1x64xi32, #s2>
    %m3 = tt.expand_dims %m2 {axis = 2 : i32} : tensor<1x64xi32, #s2> -> tensor<1x64x1xi32, #b3>
    %mrow = arith.cmpi slt, %m3, %cst_1 : tensor<1x64x1xi32, #b3>
    %n2 = tt.expand_dims %rn_a {axis = 0 : i32} : tensor<128xi32, #rN> -> tensor<1x128xi32, #s1>
    %n3 = tt.expand_dims %n2 {axis = 1 : i32} : tensor<1x128xi32, #s1> -> tensor<1x1x128xi32, #b3>
    %mask = tt.broadcast %mrow : tensor<1x64x1xi1, #b3> -> tensor<2x64x128xi1, #b3>
    %0 = arith.muli %m3, %cst : tensor<1x64x1xi32, #b3>
    %ob = tt.broadcast %0 : tensor<1x64x1xi32, #b3> -> tensor<2x64x128xi32, #b3>
    %nb = tt.broadcast %n3 : tensor<1x1x128xi32, #b3> -> tensor<2x64x128xi32, #b3>
    %off = arith.addi %ob, %nb : tensor<2x64x128xi32, #b3>
    %1 = tt.splat %c_ptr : !tt.ptr<f16> -> tensor<2x64x128x!tt.ptr<f16>, #b3>
    %2 = tt.addptr %1, %off : tensor<2x64x128x!tt.ptr<f16>, #b3>, tensor<2x64x128xi32, #b3>
    tt.store %2, %val, %mask : tensor<2x64x128x!tt.ptr<f16>, #b3>
    tt.return
  }
}

// -----

// COM: An odd f32 column bound is stamped because the column clamp covers it.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#r = #ttg.slice<{dim = 1, parent = #mma}>
#c = #ttg.slice<{dim = 0, parent = #mma}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_predicated_io} {
  // CHECK-LABEL: tt.func @store_col_clamp_odd_f32
  // CHECK: tt.store {{.*}} {ttig.block_io = "row_major"} :
  tt.func @store_col_clamp_odd_f32(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %v: tensor<64x128xf32, #mma>) {
    %ld = arith.constant dense<504> : tensor<64x1xi32, #mma>
    %nb = arith.constant dense<121> : tensor<1x128xi32, #mma>
    %ar = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #r>
    %ac = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #c>
    %er = tt.expand_dims %ar {axis = 1 : i32} : tensor<64xi32, #r> -> tensor<64x1xi32, #mma>
    %ec = tt.expand_dims %ac {axis = 0 : i32} : tensor<128xi32, #c> -> tensor<1x128xi32, #mma>
    %mc = arith.cmpi slt, %ec, %nb : tensor<1x128xi32, #mma>
    %m = tt.broadcast %mc : tensor<1x128xi1, #mma> -> tensor<64x128xi1, #mma>
    %o = arith.muli %er, %ld : tensor<64x1xi32, #mma>
    %b = tt.splat %p : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>, #mma>
    %pr = tt.addptr %b, %o : tensor<64x1x!tt.ptr<f32>, #mma>, tensor<64x1xi32, #mma>
    %pb = tt.broadcast %pr : tensor<64x1x!tt.ptr<f32>, #mma> -> tensor<64x128x!tt.ptr<f32>, #mma>
    %cb = tt.broadcast %ec : tensor<1x128xi32, #mma> -> tensor<64x128xi32, #mma>
    %ptr = tt.addptr %pb, %cb : tensor<64x128x!tt.ptr<f32>, #mma>, tensor<64x128xi32, #mma>
    tt.store %ptr, %v, %m : tensor<64x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

// COM: After loop fusion, a load in the inner loop finds no pitch if its row stride is defined in the tt.flatten loop
// COM: around it (#8687), so that loop loses tt.flatten. The stride is loaded in the outer loop and the nest writes
// COM: no memory, so a copy of the outer loop, built before the nest, checks every pitch ahead of time, and the nest is
// COM: versioned on the result: the copy in the else branch keeps the loads without block IO, and tt.flatten.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @row_stride_in_outer_loop
  tt.func @row_stride_in_outer_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %ldap: !tt.ptr<i32>, %lda_arg: i32 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst2 = arith.constant dense<2> : tensor<64x32xi32, #dot0>
    %cst64 = arith.constant dense<64> : tensor<64x32xi32, #dot0>
    %mr = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %mr1 = tt.expand_dims %mr {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %rows = tt.broadcast %mr1 : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %mc = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %mc1 = tt.expand_dims %mc {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %cols = tt.broadcast %mc1 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %sa = tt.splat %lda_arg : i32 -> tensor<64x32xi32, #dot0>
    %ra = arith.muli %rows, %sa : tensor<64x32xi32, #dot0>
    %offa = arith.addi %ra, %cols : tensor<64x32xi32, #dot0>
    %pa = tt.addptr %base, %offa {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    %rc = arith.muli %rows, %cst64 : tensor<64x32xi32, #dot0>
    %offc = arith.addi %rc, %cols : tensor<64x32xi32, #dot0>
    %pc = tt.addptr %base, %offc {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
    // CHECK: %[[OK:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %true{{.*}}) -> (i1)
    // CHECK: scf.if %[[OK]] {
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK-NOT: tt.flatten
    // CHECK: } else {
    // CHECK-NOT: ttig.block_io
    // CHECK: } {tt.flatten}
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %rl = arith.muli %rows, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %rl, %cols : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %a = tt.load %p : tensor<64x32x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    // COM: Not for a load outside the inner loop (%d), an untagged load (%g), or a row stride defined outside the
    // COM: outer loop (%e, %f) or in the inner loop (%i).
    // CHECK: scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: scf.for
    // CHECK-NEXT: tt.load %{{[a-z0-9_]+}} : tensor<64x32x!tt.ptr<f16>
    // CHECK-NEXT: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK-NEXT: tt.load {{.*}} {ttig.block_io = "row_major"}
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } {tt.flatten}
    // CHECK: } else {
    // CHECK-NOT: ttig.block_io_checked_pitch_dim
    // CHECK: } {tt.flatten}
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %rl = arith.muli %rows, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %rl, %cols : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      %d = tt.load %p : tensor<64x32x!tt.ptr<f16>, #dot0>
      %gap = arith.muli %cols, %cst2 : tensor<64x32xi32, #dot0>
      %offg = arith.addi %rl, %gap : tensor<64x32xi32, #dot0>
      %pg = tt.addptr %base, %offg {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %g = tt.load %pg : tensor<64x32x!tt.ptr<f16>, #dot0>
        %e = tt.load %pa : tensor<64x32x!tt.ptr<f16>, #dot0>
        %f = tt.load %pc : tensor<64x32x!tt.ptr<f16>, #dot0>
        %ldk = tt.load %ldap : !tt.ptr<i32>
        %sk = tt.splat %ldk : i32 -> tensor<64x32xi32, #dot0>
        %rk = arith.muli %rows, %sk : tensor<64x32xi32, #dot0>
        %offk = arith.addi %rk, %cols : tensor<64x32xi32, #dot0>
        %pk = tt.addptr %base, %offk {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
        %i = tt.load %pk : tensor<64x32x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    // COM: Also for a column-major load nested deeper, in a loop under an scf.if in the inner loop, or right under it.
    // CHECK: tt.load {{.*}} {ttig.block_io = "column_major", ttig.block_io_checked_pitch_dim = 1 : i32}
    // CHECK-NOT: tt.flatten
    // CHECK: } else {
    // CHECK-NOT: ttig.block_io
    // CHECK: } {tt.flatten}
    // CHECK: tt.load {{.*}} {ttig.block_io = "column_major", ttig.block_io_checked_pitch_dim = 1 : i32}
    // CHECK-NOT: tt.flatten
    // CHECK: } else {
    // CHECK-NOT: ttig.block_io
    // CHECK: } {tt.flatten}
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %cl = arith.muli %cols, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %cl, %rows : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %cond = arith.cmpi slt, %k, %n : i32
        scf.if %cond {
          scf.for %j = %c0 to %n step %c1 : i32 {
            %a = tt.load %p : tensor<64x32x!tt.ptr<f16>, #dot0>
          }
        }
      }
    } {tt.flatten}
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %cl = arith.muli %cols, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %cl, %rows : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %cond = arith.cmpi slt, %k, %n : i32
        scf.if %cond {
          %a = tt.load %p : tensor<64x32x!tt.ptr<f16>, #dot0>
        }
      }
    } {tt.flatten}
    tt.return
  }

  // COM: These keep tt.flatten, and get no ttig.block_io, because they can't use a runtime pitch: a volatile or .cv
  // COM: load (never a 2D block load), a row narrower than 64 bytes, and a store (a 2D block store takes only a
  // COM: constant pitch). The last loop, a .cg load, can, so it drops tt.flatten.
  // CHECK-LABEL: tt.func @no_runtime_pitch_keeps_flatten
  tt.func @no_runtime_pitch_keeps_flatten(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %ldap: !tt.ptr<i32>, %n: i32, %v: tensor<64x32xf16, #dot0>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %mr = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %mr1 = tt.expand_dims %mr {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
    %rows = tt.broadcast %mr1 : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %mc = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %mc1 = tt.expand_dims %mc {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %cols = tt.broadcast %mc1 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    // CHECK-NOT: ttig.block_io
    // CHECK: } {tt.flatten}
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %rl = arith.muli %rows, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %rl, %cols : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %a = tt.load %p {isVolatile = true} : tensor<64x32x!tt.ptr<f16>, #dot0>
        %b = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = cv, eviction_policy = evict_normal>} : tensor<64x32x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    // CHECK: tt.store
    // CHECK-NOT: ttig.block_io
    // CHECK: } {tt.flatten}
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %rl = arith.muli %rows, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %rl, %cols : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        tt.store %p, %v : tensor<64x32x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    // COM: A 64x16 f16 row is 32 bytes, unmasked, under an all-true mask or under a splat mask.
    // CHECK-COUNT-3: tt.load {{[^{]*}} : tensor<64x16x!tt.ptr<f16>
    // CHECK: } {tt.flatten}
    %mn = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %mn1 = tt.expand_dims %mn {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x16xi32, #dot0>
    %ncols = tt.broadcast %mn1 : tensor<1x16xi32, #dot0> -> tensor<64x16xi32, #dot0>
    %nrows = tt.broadcast %mr1 : tensor<64x1xi32, #dot0> -> tensor<64x16xi32, #dot0>
    %nbase = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x16x!tt.ptr<f16>, #dot0>
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x16xi32, #dot0>
      %rl = arith.muli %nrows, %s : tensor<64x16xi32, #dot0>
      %off = arith.addi %rl, %ncols : tensor<64x16xi32, #dot0>
      %p = tt.addptr %nbase, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x16x!tt.ptr<f16>, #dot0>, tensor<64x16xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %a = tt.load %p : tensor<64x16x!tt.ptr<f16>, #dot0>
        %cond = arith.cmpi slt, %k, %n : i32
        %m = tt.splat %cond : i1 -> tensor<64x16xi1, #dot0>
        %b = tt.load %p, %m : tensor<64x16x!tt.ptr<f16>, #dot0>
        %t1 = arith.constant dense<true> : tensor<64x16xi1, #dot0>
        %c = tt.load %p, %t1 : tensor<64x16x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    // CHECK: cache_modifier = cg{{.*}}ttig.block_io = "row_major"
    // CHECK-NOT: tt.flatten
    // CHECK: } else {
    // CHECK-NOT: ttig.block_io
    // CHECK: } {tt.flatten}
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<64x32xi32, #dot0>
      %rl = arith.muli %rows, %s : tensor<64x32xi32, #dot0>
      %off = arith.addi %rl, %cols : tensor<64x32xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %c = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : tensor<64x32x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    tt.return
  }

  // COM: Column-major, so the row is dim 0: 32 bytes, too narrow for a runtime pitch, while dim 1 is 128 bytes.
  // CHECK-LABEL: tt.func @narrow_column_major_keeps_flatten
  tt.func @narrow_column_major_keeps_flatten(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %ldap: !tt.ptr<i32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %mr = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %mr1 = tt.expand_dims %mr {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<16x1xi32, #dot0>
    %rows = tt.broadcast %mr1 : tensor<16x1xi32, #dot0> -> tensor<16x64xi32, #dot0>
    %mc = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %mc1 = tt.expand_dims %mc {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x64xi32, #dot0>
    %cols = tt.broadcast %mc1 : tensor<1x64xi32, #dot0> -> tensor<16x64xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<16x64x!tt.ptr<f16>, #dot0>
    // CHECK: tt.load %{{[a-z0-9_]+}} : tensor<16x64x!tt.ptr<f16>
    // CHECK: } {tt.flatten}
    scf.for %t = %c0 to %n step %c1 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %s = tt.splat %lda : i32 -> tensor<16x64xi32, #dot0>
      %cl = arith.muli %cols, %s : tensor<16x64xi32, #dot0>
      %off = arith.addi %cl, %rows : tensor<16x64xi32, #dot0>
      %p = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<16x64x!tt.ptr<f16>, #dot0>, tensor<16x64xi32, #dot0>
      scf.for %k = %c0 to %n step %c1 : i32 {
        %a = tt.load %p : tensor<16x64x!tt.ptr<f16>, #dot0>
      }
    } {tt.flatten}
    tt.return
  }
}

// -----

// COM: A runtime row stride with `tt.divisibility = 16` (32-byte pitch for f16)
// COM: is 16-byte aligned. The pointer's own divisibility along the pitch dim
// COM: is only 2 bytes (the column offsets), so it must not be what is checked.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_divisible_load
  tt.func public @runtime_stride_divisible_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"}
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %x_dot = ttg.convert_layout %x : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %x_acc = tt.dot %x_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    tt.return
  }
}

// -----

// COM: The same load with no divisibility on the stride: the rows' start
// COM: addresses (the pointer plus a multiple of the stride) are not provably
// COM: 4-byte aligned, so no block IO.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_unknown_divisibility_load
  tt.func public @runtime_stride_unknown_divisibility_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %x_dot = ttg.convert_layout %x : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %x_acc = tt.dot %x_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    tt.return
  }
}

// -----

// COM: A dot load in a loop whose runtime stride has no divisibility, under a
// COM: 2D `tl.multiple_of` hint on the offsets. The hint does not prove the
// COM: pitch valid, so the loop is versioned on the run-time check as for a
// COM: divisible stride, rather than the load stamped without a check (which
// COM: would leave LowerTo2DBlockLoad to guard it inside the loop).
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_hinted_dot_load
  tt.func public @runtime_stride_hinted_dot_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: %[[S64:.*]] = arith.extsi %{{.*}} : i32 to i64
    // CHECK: %[[PB:.*]] = arith.muli %[[S64]], %{{.*}} : i64
    // CHECK: arith.andi %[[PB]], %{{.*}} : i64
    // CHECK: %{{.*}}:2 = scf.if %{{.*}} -> (tensor<64x64x!tt.ptr<f16>, #{{.*}}>, tensor<64x64xf16, #{{.*}}>) {
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same hinted dot load with `tl.assume` bounds on the stride that
// COM: prove the pitch valid (at least the 128-byte row, at most
// COM: the 24-bit pitch field): no run-time check and no fallback copy, the
// COM: load is stamped as checked. The knob, which only turns off the
// COM: versioning, keeps it.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_hinted_assumed_load
  // NOVER-LABEL: tt.func public @runtime_stride_hinted_assumed_load
  tt.func public @runtime_stride_hinted_assumed_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %lo = arith.constant 64 : i32
    %hi = arith.constant 8388608 : i32
    %ge = arith.cmpi sge, %stride, %lo : i32
    llvm.intr.assume %ge : i1
    %le = arith.cmpi sle, %stride, %hi : i32
    llvm.intr.assume %le : i1
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK-NOT: scf.for
    // CHECK: tt.return
    // NOVER: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // NOVER: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}


// -----

// COM: The run-time pitch check uses the target's pitch alignment, 4 bytes
// COM: here (`ttig.2d_block_io_pitch_alignment`): the pitch's low 2 bits
// COM: are checked, not the low 4.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: tt.func public @runtime_stride_pitch_align4
  tt.func public @runtime_stride_pitch_align4(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: %[[S64:.*]] = arith.extsi %{{.*}} : i32 to i64
    // CHECK: %[[PB:.*]] = arith.muli %[[S64]], %{{.*}} : i64
    // CHECK-NOT: %c15_i64
    // CHECK: arith.andi %[[PB]], %c3_i64 : i64
    // CHECK: scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: With `tl.assume` bounds, a pitch proven a multiple of 4 bytes (the
// COM: offsets are only hinted a multiple of 2 f16 along the rows) is valid
// COM: on a 4-byte pitch-alignment target: stamped with no check or copy.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: tt.func public @runtime_stride_assumed_pitch_align4
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @runtime_stride_assumed_pitch_align4(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %lo = arith.constant 64 : i32
    %hi = arith.constant 8388608 : i32
    %ge = arith.cmpi sge, %stride, %lo : i32
    llvm.intr.assume %ge : i1
    %le = arith.cmpi sle, %stride, %hi : i32
    llvm.intr.assume %le : i1
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[2, 4]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}
// -----

// COM: The same with a lower bound one under the minimum (63 elements: 126 bytes,
// COM: under the 128-byte row): not proven, so the loop is versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_assumed_below_min
  // NOVER-LABEL: tt.func public @runtime_stride_assumed_below_min
  tt.func public @runtime_stride_assumed_below_min(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %lo = arith.constant 63 : i32
    %hi = arith.constant 8388608 : i32
    %ge = arith.cmpi sge, %stride, %lo : i32
    llvm.intr.assume %ge : i1
    %le = arith.cmpi sle, %stride, %hi : i32
    llvm.intr.assume %le : i1
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    // NOVER-NOT: ttig.block_io
    // NOVER: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same with an upper bound one past the 24-bit pitch field (8388609
// COM: elements): not proven, so the loop is versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_assumed_above_max
  // NOVER-LABEL: tt.func public @runtime_stride_assumed_above_max
  tt.func public @runtime_stride_assumed_above_max(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %lo = arith.constant 96 : i32
    %hi = arith.constant 8388609 : i32
    %ge = arith.cmpi sge, %stride, %lo : i32
    llvm.intr.assume %ge : i1
    %le = arith.cmpi sle, %stride, %hi : i32
    llvm.intr.assume %le : i1
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    // NOVER-NOT: ttig.block_io
    // NOVER: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same bounds without the `tl.multiple_of` hint, with a stride known
// COM: to be a multiple of 4 elements only: the rows are 8-byte aligned, which
// COM: the base check takes, but the 16-byte pitch alignment is not proven, so
// COM: the loop is versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_assumed_no_divisibility
  // NOVER-LABEL: tt.func public @runtime_stride_assumed_no_divisibility
  tt.func public @runtime_stride_assumed_no_divisibility(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 4 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %lo = arith.constant 96 : i32
    %hi = arith.constant 8388608 : i32
    %ge = arith.cmpi sge, %stride, %lo : i32
    llvm.intr.assume %ge : i1
    %le = arith.cmpi sle, %stride, %hi : i32
    llvm.intr.assume %le : i1
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    // NOVER-NOT: ttig.block_io
    // NOVER: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same dot load with row offsets that wrap (`r % m`) under a
// COM: `tl.max_contiguous` hint, as triton_kernels writes them. The per-element
// COM: pointers stay in the buffer, while the rows of a block tile, derived from
// COM: its first pointer, would run past it. With a runtime stride the hint is
// COM: not taken as contiguity: no block IO, and the loop is not versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_hinted_contiguity
  tt.func public @runtime_stride_hinted_contiguity(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %m: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %ms = tt.splat %m : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %rw = arith.remsi %r, %ms {tt.contiguity = dense<64> : tensor<1xi32>, tt.divisibility = dense<64> : tensor<1xi32>} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %rw {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same hinted load feeding no dot: block IO gains nothing there, and
// COM: an unchecked runtime pitch would be guarded inside the loop, so the load
// COM: stays as it is and the loop is not versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_hinted_non_dot_load
  tt.func public @runtime_stride_hinted_non_dot_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK-NOT: scf.if
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A dot load whose offsets are truncated to i16 and extended back. With a
// COM: stride of 65536 the rows all wrap to the same addresses, which a 2D
// COM: block read with a 131072-byte pitch would not read: no block IO.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @truncated_offset_load
  tt.func public @truncated_offset_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %s = arith.constant dense<65536> : tensor<64x1xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %t = arith.trunci %off : tensor<64x64xi32, #rt> to tensor<64x64xi16, #rt>
    %e = arith.extsi %t : tensor<64x64xi16, #rt> to tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %e : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %x_dot = ttg.convert_layout %x : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %x_acc = tt.dot %x_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    tt.return
  }
}

// -----

// COM: An aligned runtime stride, but a 16-column f16 row is 32 bytes, below the
// COM: 64 bytes LowerTo2DBlockLoad requires with a runtime pitch: no block IO.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_narrow_row_load
  tt.func public @runtime_stride_narrow_row_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x16xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x16xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x16xi32, #rt> -> tensor<64x16xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x16xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x16x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x16x!tt.ptr<f16>, #rt>, tensor<64x16xi32, #rt>
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x16x!tt.ptr<f16>
    %x = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #rt>
    %x_dot = ttg.convert_layout %x : tensor<64x16xf16, #rt> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %x_acc = tt.dot %x_dot, %dotb16, %dotc : tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    tt.return
  }
}

// -----

// COM: A runtime stride is taken only for a load that feeds a dot operand
// COM: (`feedsDotOperand`), and a store has no result to feed one, so an
// COM: aligned runtime stride does not make a store block IO (its 2D block
// COM: lowering needs a constant pitch anyway).
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_divisible_store
  tt.func public @runtime_stride_divisible_store(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %v: tensor<64x64xf16, #rt>) {
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: tt.store %{{[^ ]+}}, %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    tt.store %ptr, %v : tensor<64x64x!tt.ptr<f16>, #rt>
    tt.return
  }
}

// -----

// COM: Loads in a loop with runtime strides defined outside it. Divisibility
// COM: cannot rule out a stride of 0, a negative one or one past 24 bits, so
// COM: both pitches are checked before the loop and the loop is versioned on
// COM: the checks: block IO (with the checked pitch dim) in the then branch,
// COM: the original loads in the else branch.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_loop_versioned
  // COM: TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING=1 leaves the loop and
  // COM: its loads as they are.
  // NOVER-LABEL: tt.func public @runtime_stride_loop_versioned
  // NOVER-NOT: scf.if
  // NOVER-NOT: ttig.block_io
  // NOVER: tt.return
  // CHECK-SAME: %[[SA:[a-z0-9_]+]]: i32 {tt.divisibility = 16 : i32}, %[[SB:[a-z0-9_]+]]: i32 {tt.divisibility = 16 : i32}
  tt.func public @runtime_stride_loop_versioned(%pa: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %sa: i32 {tt.divisibility = 16 : i32}, %sb: i32 {tt.divisibility = 16 : i32}, %n: i32) -> (tensor<64x64xf16, #rt>, tensor<64x64xf16, #rt>) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ssa = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %roa = arith.muli %re, %ssa : tensor<64x1xi32, #rt>
    %rba = tt.broadcast %roa : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offa = arith.addi %rba, %cb : tensor<64x64xi32, #rt>
    %basea = tt.splat %pa : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptra = tt.addptr %basea, %offa : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %ssb = tt.splat %sb : i32 -> tensor<64x1xi32, #rt>
    %rob = arith.muli %re, %ssb : tensor<64x1xi32, #rt>
    %rbb = tt.broadcast %rob : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offb = arith.addi %rbb, %cb : tensor<64x64xi32, #rt>
    %baseb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptrb = tt.addptr %baseb, %offb : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: %[[A64:.*]] = arith.extsi %[[SA]] : i32 to i64
    // CHECK: %[[APB:.*]] = arith.muli %[[A64]], %{{.*}} : i64
    // CHECK: arith.cmpi sge, %[[APB]], %{{.*}} : i64
    // CHECK: arith.cmpi sle, %[[APB]], %{{.*}} : i64
    // CHECK: arith.andi %[[APB]], %{{.*}} : i64
    // CHECK: %[[B64:.*]] = arith.extsi %[[SB]] : i32 to i64
    // CHECK: %[[BPB:.*]] = arith.muli %[[B64]], %{{.*}} : i64
    // CHECK: arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK-NEXT: %[[OKB:.*]] = arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK-NEXT: %[[OK:.*]] = arith.andi %{{.*}}, %[[OKB]] : i1
    // CHECK-NEXT: %{{.*}}:4 = scf.if %[[OK]]
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %res:4 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptra, %b = %ptrb, %acca = %zero, %accb = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %va = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %va_dot = ttg.convert_layout %va : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %va_acc = tt.dot %va_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %vb = tt.load %b : tensor<64x64x!tt.ptr<f16>, #rt>
      %vb_dot = ttg.convert_layout %vb : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %vb_acc = tt.dot %vb_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acca, %va : tensor<64x64xf16, #rt>
      %nb = arith.addf %accb, %vb : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %bn = tt.addptr %b, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %bn, %na, %nb : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#2, %res#3 : tensor<64x64xf16, #rt>, tensor<64x64xf16, #rt>
  }
}

// -----

// COM: In a loop nest the stride does not change in, the outermost loop is
// COM: versioned, so each branch holds a plain loop nest (e.g. for loop fusion).
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_loop_nest_versioned
  tt.func public @runtime_stride_loop_nest_versioned(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32, %k: i32) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %obase = tt.splat %out : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    // CHECK: arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK-NEXT: %[[OK:.*]] = arith.andi %{{.*}}, %{{.*}} : i1
    // CHECK-NEXT: scf.if %[[OK]] {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK-NOT: scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK: scf.for
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    scf.for %t = %c0 to %n step %c1 : i32 {
      %m = arith.muli %t, %c64 : i32
      %ms = tt.splat %m : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      %rows = arith.addi %ms, %r : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      %re = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
      %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
      %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
      %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
      %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %res:2 = scf.for %i = %c0 to %k step %c1 iter_args(%q = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
        %v = tt.load %q : tensor<64x64x!tt.ptr<f16>, #rt>
        %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
        %qn = tt.addptr %q, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
        scf.yield %qn, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
      }
      %optr = tt.addptr %obase, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      tt.store %optr, %res#1 : tensor<64x64x!tt.ptr<f16>, #rt>
    }
    tt.return
  }
}

// -----

// COM: A stride loaded in every iteration (times 16, so it is 16-aligned)
// COM: changes in the loop. The loop writes no memory, so a copy of it that
// COM: holds only the stride's computation checks every pitch before the loop,
// COM: and the loop is versioned on the result: no check inside the loop.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_loop_variant
  tt.func public @runtime_stride_loop_variant(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    // CHECK: %[[OK:.*]] = scf.for %[[I:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[IN:.*]] = %true) -> (i1)
    // CHECK-NEXT: %[[SP:.*]] = tt.addptr %{{.*}}, %[[I]] : !tt.ptr<i32>, i32
    // CHECK-NEXT: %[[LD:.*]] = tt.load %[[SP]] : !tt.ptr<i32>
    // CHECK-NEXT: %[[S:.*]] = arith.muli %[[LD]], %{{.*}} : i32
    // CHECK-NEXT: %[[S64:.*]] = arith.extsi %[[S]] : i32 to i64
    // CHECK: %[[PB:.*]] = arith.muli %[[S64]], %{{.*}} : i64
    // CHECK: arith.cmpi sge, %[[PB]], %c128_i64
    // CHECK: %[[OUT:.*]] = arith.andi %[[IN]], %{{.*}} : i1
    // CHECK-NEXT: scf.yield %[[OUT]] : i1
    // CHECK: scf.if %[[OK]]
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: scf.if
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: scf.if
    // CHECK: tt.return
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x64xf16, #rt>) : i32 {
      %sp = tt.addptr %strides, %i : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %stride = arith.muli %ld, %c16 : i32
      %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
      %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
      %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
      %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      scf.yield %na : tensor<64x64xf16, #rt>
    }
    tt.return %res : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: Two loads in the inner loop of a nest. The stride of X (%so) is defined
// COM: before the nest: one scalar check. The stride of Y (%si) is loaded per
// COM: outer iteration, and the nest stores, so its values can't be read ahead
// COM: of time. The outermost loop is versioned once, on X's check: two copies
// COM: of the nest, no `scf.if` in either. Y's own nest, the inner loop, is in
// COM: the versioned nest, so Y gets no block IO.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_loop_nest_two_checks
  tt.func public @runtime_stride_loop_nest_two_checks(%px: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %py: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %so: i32 {tt.divisibility = 16 : i32}, %n: i32, %k: i32) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotb32 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %zx = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %zy = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %sxs = tt.splat %so : i32 -> tensor<64x1xi32, #rt>
    %rox = arith.muli %re, %sxs : tensor<64x1xi32, #rt>
    %rbx = tt.broadcast %rox : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offx = arith.addi %rbx, %cb : tensor<64x64xi32, #rt>
    %basex = tt.splat %px : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptrx = tt.addptr %basex, %offx : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %basey = tt.splat %py : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %obase = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    // CHECK: arith.cmpi sge, %{{.*}}, %c128_i64
    // CHECK-NOT: scf.for
    // CHECK: scf.if %{{.*}} {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f16>
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f32>
    // CHECK-NOT: scf.if
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f32>
    // CHECK-NOT: scf.if
    // CHECK-NOT: tt.load
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %sp = tt.addptr %strides, %t : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %si = arith.muli %ld, %c16 : i32
      %sys = tt.splat %si : i32 -> tensor<64x1xi32, #rt>
      %roy = arith.muli %re, %sys : tensor<64x1xi32, #rt>
      %rby = tt.broadcast %roy : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %offy = arith.addi %rby, %cb : tensor<64x64xi32, #rt>
      %ptry = tt.addptr %basey, %offy : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      %res:4 = scf.for %i = %c0 to %k step %c1 iter_args(%qx = %ptrx, %qy = %ptry, %ax = %zx, %ay = %zy) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf16, #rt>, tensor<64x64xf32, #rt>) : i32 {
        %vx = tt.load %qx : tensor<64x64x!tt.ptr<f16>, #rt>
        %vx_dot = ttg.convert_layout %vx : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %vx_acc = tt.dot %vx_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        %vy = tt.load %qy : tensor<64x64x!tt.ptr<f32>, #rt>
        %vy_dot = ttg.convert_layout %vy : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %vy_acc = tt.dot %vy_dot, %dotb32, %dotc : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        %nx = arith.addf %ax, %vx : tensor<64x64xf16, #rt>
        %ny = arith.addf %ay, %vy : tensor<64x64xf32, #rt>
        %qxn = tt.addptr %qx, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
        %qyn = tt.addptr %qy, %step : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
        scf.yield %qxn, %qyn, %nx, %ny : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf16, #rt>, tensor<64x64xf32, #rt>
      }
      %ext = arith.extf %res#2 : tensor<64x64xf16, #rt> to tensor<64x64xf32, #rt>
      %sum = arith.addf %ext, %res#3 : tensor<64x64xf32, #rt>
      %optr = tt.addptr %obase, %offy : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      tt.store %optr, %sum : tensor<64x64x!tt.ptr<f32>, #rt>
    }
    tt.return
  }
}

// -----

// COM: The nest of the previous test with Y's load only: the inspector can't
// COM: run (the nest stores), so the inner loop is the nest, as for a stride
// COM: defined in an `scf.while`: the check and the `scf.if` sit in the outer
// COM: loop's body, after the stride is loaded.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_in_storing_nest
  tt.func public @runtime_stride_in_storing_nest(%py: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32) {
    %dotb32 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %zy = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %basey = tt.splat %py : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %obase = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK: %[[STRIDE:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
    // CHECK: arith.extsi %[[STRIDE]] : i32 to i64
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f32>
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f32>
    // CHECK: tt.store
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %sp = tt.addptr %strides, %t : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %si = arith.muli %ld, %c16 : i32
      %sys = tt.splat %si : i32 -> tensor<64x1xi32, #rt>
      %roy = arith.muli %re, %sys : tensor<64x1xi32, #rt>
      %rby = tt.broadcast %roy : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %offy = arith.addi %rby, %cb : tensor<64x64xi32, #rt>
      %ptry = tt.addptr %basey, %offy : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      %res:2 = scf.for %i = %c0 to %k step %c1 iter_args(%qy = %ptry, %ay = %zy) -> (tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>) : i32 {
        %vy = tt.load %qy : tensor<64x64x!tt.ptr<f32>, #rt>
        %vy_dot = ttg.convert_layout %vy : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %vy_acc = tt.dot %vy_dot, %dotb32, %dotc : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        %ny = arith.addf %ay, %vy_acc : tensor<64x64xf32, #rt>
        %qyn = tt.addptr %qy, %step : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
        scf.yield %qyn, %ny : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>
      }
      %optr = tt.addptr %obase, %offy : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      tt.store %optr, %res#1 : tensor<64x64x!tt.ptr<f32>, #rt>
    }
    tt.return
  }
}

// -----

// COM: X's stride is loaded in the outer loop of a nest that stores, so its
// COM: check would sit in the body of that loop, around the middle loop. Y's
// COM: stride is loaded in an `scf.while` inside the middle loop, so the K
// COM: loop is versioned on Y's check first. Versioning the middle loop too
// COM: would leave X stamped in the K loop's fallback copy, which the middle
// COM: loop's fallback copy then runs with both checks failed: the middle loop
// COM: is not versioned, and X keeps no block IO.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @fallback_nest_around_versioned_nest
  tt.func public @fallback_nest_around_versioned_nest(%px: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %py: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32, %m: i32, %w: i32, %k: i32) {
    %dotb32 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %zy = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %basex = tt.splat %px : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %basey = tt.splat %py : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %obase = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    // CHECK-NOT: block_io{{.*}}!tt.ptr<f16>
    // CHECK: scf.for
    // CHECK-NOT: block_io{{.*}}!tt.ptr<f16>
    // CHECK: scf.for
    // CHECK-NOT: block_io{{.*}}!tt.ptr<f16>
    // CHECK: scf.while
    // CHECK-NOT: block_io{{.*}}!tt.ptr<f16>
    // CHECK: scf.if
    // CHECK-NOT: block_io{{.*}}!tt.ptr<f16>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f32>
    // CHECK-NOT: block_io{{.*}}!tt.ptr<f16>
    // CHECK: } else {
    // CHECK-NOT: block_io
    // CHECK: tt.store
    // CHECK-NOT: scf.if
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %sp = tt.addptr %strides, %t : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %sx = arith.muli %ld, %c16 : i32
      %sxs = tt.splat %sx : i32 -> tensor<64x1xi32, #rt>
      %rox = arith.muli %re, %sxs : tensor<64x1xi32, #rt>
      %rbx = tt.broadcast %rox : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %offx = arith.addi %rbx, %cb : tensor<64x64xi32, #rt>
      %ptrx = tt.addptr %basex, %offx : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %acc = scf.for %j = %c0 to %m step %c1 iter_args(%aj = %zy) -> (tensor<64x64xf32, #rt>) : i32 {
        %wr:2 = scf.while (%iw = %c0, %aw = %aj) : (i32, tensor<64x64xf32, #rt>) -> (i32, tensor<64x64xf32, #rt>) {
          %cond = arith.cmpi slt, %iw, %w : i32
          scf.condition(%cond) %iw, %aw : i32, tensor<64x64xf32, #rt>
        } do {
        ^bb0(%iw2: i32, %aw2: tensor<64x64xf32, #rt>):
          %spy = tt.addptr %strides, %iw2 : !tt.ptr<i32>, i32
          %ldy = tt.load %spy : !tt.ptr<i32>
          %sy = arith.muli %ldy, %c16 : i32
          %sys = tt.splat %sy : i32 -> tensor<64x1xi32, #rt>
          %roy = arith.muli %re, %sys : tensor<64x1xi32, #rt>
          %rby = tt.broadcast %roy : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
          %offy = arith.addi %rby, %cb : tensor<64x64xi32, #rt>
          %ptry = tt.addptr %basey, %offy : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
          %res:3 = scf.for %i = %c0 to %k step %c1 iter_args(%qx = %ptrx, %qy = %ptry, %ai = %aw2) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>) : i32 {
            %vx = tt.load %qx : tensor<64x64x!tt.ptr<f16>, #rt>
            %vy = tt.load %qy : tensor<64x64x!tt.ptr<f32>, #rt>
            %vxf = arith.extf %vx : tensor<64x64xf16, #rt> to tensor<64x64xf32, #rt>
            %vx_dot = ttg.convert_layout %vxf : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
            %vy_dot = ttg.convert_layout %vy : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
            %dx = tt.dot %vx_dot, %dotb32, %dotc : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
            %dy = tt.dot %vy_dot, %dotb32, %dx : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
            %ni = arith.addf %ai, %dy : tensor<64x64xf32, #rt>
            %qxn = tt.addptr %qx, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
            %qyn = tt.addptr %qy, %step : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
            scf.yield %qxn, %qyn, %ni : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>
          }
          %iwn = arith.addi %iw2, %c1 : i32
          scf.yield %iwn, %res#2 : i32, tensor<64x64xf32, #rt>
        }
        scf.yield %wr#1 : tensor<64x64xf32, #rt>
      }
      %optr = tt.addptr %obase, %offx : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      tt.store %optr, %acc : tensor<64x64x!tt.ptr<f32>, #rt>
    }
    tt.return
  }
}

// -----

// COM: Narrowing casts to i1 before the row offsets: the splat side cast
// COM: through `index` to i1 (rows `s & 1` apart), and the offsets
// COM: `row * s` truncated to i1 and extended back. Neither row stride is `s`,
// COM: so neither load is stamped.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_narrowed_splat
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @runtime_stride_narrowed_splat(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %sa: i32, %n: i32) -> tensor<64x64xf32, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ssa = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %ix = arith.index_cast %ssa : tensor<64x1xi32, #rt> to tensor<64x1xindex, #rt>
    %b1 = arith.index_cast %ix : tensor<64x1xindex, #rt> to tensor<64x1xi1, #rt>
    %bz = arith.extui %b1 : tensor<64x1xi1, #rt> to tensor<64x1xi32, #rt>
    %roa = arith.muli %re, %bz : tensor<64x1xi32, #rt>
    %rba = tt.broadcast %roa : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offa = arith.addi %rba, %cb : tensor<64x64xi32, #rt>
    %ptra = tt.addptr %base, %offa {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %ra = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %dotc) -> (tensor<64x64xf32, #rt>) : i32 {
      %v = tt.load %ptra : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %acc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      scf.yield %v_acc : tensor<64x64xf32, #rt>
    }
    tt.return %ra : tensor<64x64xf32, #rt>
  }
  // CHECK-LABEL: tt.func public @runtime_stride_narrowed_offsets
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @runtime_stride_narrowed_offsets(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %sa: i32, %n: i32) -> tensor<64x64xf32, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ssa = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ssa : tensor<64x1xi32, #rt>
    %b1 = arith.trunci %ro : tensor<64x1xi32, #rt> to tensor<64x1xi1, #rt>
    %roa = arith.extui %b1 : tensor<64x1xi1, #rt> to tensor<64x1xi32, #rt>
    %rba = tt.broadcast %roa : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offa = arith.addi %rba, %cb : tensor<64x64xi32, #rt>
    %ptra = tt.addptr %base, %offa {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %ra = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %dotc) -> (tensor<64x64xf32, #rt>) : i32 {
      %v = tt.load %ptra : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %acc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      scf.yield %v_acc : tensor<64x64xf32, #rt>
    }
    tt.return %ra : tensor<64x64xf32, #rt>
  }
}

// -----

// COM: The second loop's stride is a result of the first loop, which is
// COM: versioned too: its check must use the scf.if result, not the result of
// COM: the loop moved into the `then` branch.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_from_versioned_loop
  tt.func public @runtime_stride_from_versioned_loop(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %sa: i32 {tt.divisibility = 16 : i32}, %n: i32) -> (tensor<64x64xf16, #rt>, tensor<64x64xf16, #rt>) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ssa = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %roa = arith.muli %re, %ssa : tensor<64x1xi32, #rt>
    %rba = tt.broadcast %roa : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offa = arith.addi %rba, %cb : tensor<64x64xi32, #rt>
    %ptra = tt.addptr %base, %offa : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: %[[RA:.*]]:2 = scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK: %[[SB:.*]] = arith.extsi %[[RA]]#1 : i32 to i64
    // CHECK: scf.if
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    %ra:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero, %s = %c64) -> (tensor<64x64xf16, #rt>, i32) : i32 {
      %v = tt.load %ptra : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %ns = arith.addi %s, %c64 : i32
      scf.yield %na, %ns : tensor<64x64xf16, #rt>, i32
    }
    %ssb = tt.splat %ra#1 : i32 -> tensor<64x1xi32, #rt>
    %rob = arith.muli %re, %ssb : tensor<64x1xi32, #rt>
    %rbb = tt.broadcast %rob : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offb = arith.addi %rbb, %cb : tensor<64x64xi32, #rt>
    %ptrb = tt.addptr %base, %offb : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %rb = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %ptrb : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      scf.yield %na : tensor<64x64xf16, #rt>
    }
    tt.return %ra#0, %rb : tensor<64x64xf16, #rt>, tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A runtime stride on a dot load that the layout check rejects (the base
// COM: is only 2-byte aligned): no block IO, so the loop is not versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_unaligned_base
  tt.func public @runtime_stride_unaligned_base(%p: !tt.ptr<f16>, %sa: i32 {tt.divisibility = 16 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ssa = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %roa = arith.muli %re, %ssa : tensor<64x1xi32, #rt>
    %rba = tt.broadcast %roa : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offa = arith.addi %rba, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptra = tt.addptr %base, %offa : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: scf.if
    // CHECK: tt.return
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %ptra : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      scf.yield %na : tensor<64x64xf16, #rt>
    }
    tt.return %res : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A runtime-stride load in a loop that only feeds a `tt.reduce`, no dot:
// COM: no block IO, so no pitch check and no versioned loop.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_reduce_only_load
  tt.func public @runtime_stride_reduce_only_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32) -> tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %init = arith.constant dense<0.000000e+00> : tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK-NOT: scf.if
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>, #{{.*}}>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>>) : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %s = "tt.reduce"(%v) <{axis = 1 : i32}> ({
      ^bb0(%a: f16, %b: f16):
        %t = arith.addf %a, %b : f16
        tt.reduce.return %t : f16
      }) : (tensor<64x64xf16, #rt>) -> tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>>
      %na = arith.addf %acc, %s : tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>>
      scf.yield %na : tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>>
    }
    tt.return %res : tensor<64xf16, #ttg.slice<{dim = 1, parent = #rt}>>
  }
}

// -----

// COM: A runtime-stride load that reaches the dot through `tt.trans` is a dot
// COM: operand: the loop is versioned on its pitch.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#rtT = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 4], warpsPerCTA = [1, 8], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_trans_dot_load
  tt.func public @runtime_stride_trans_dot_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %dota = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rtT}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rtT>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %t = tt.trans %v {order = array<i32: 1, 0>} : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #rtT>
      %t_dot = ttg.convert_layout %t : tensor<64x64xf16, #rtT> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rtT}>>
      %acc = tt.dot %dota, %t_dot, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rtT}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rtT}>> -> tensor<64x64xf32, #rtT>
    }
    tt.return
  }
}

// -----

// COM: A column-major load (dim 0 contiguous, runtime stride along dim 1)
// COM: feeding a dot: its pitch dim is 1, checked before the loop.
#cm = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 4], warpsPerCTA = [1, 8], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_column_major_load
  // CHECK-SAME: %[[S:[a-z0-9_]+]]: i32 {tt.divisibility = 16 : i32}
  tt.func public @runtime_stride_column_major_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #cm}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #cm>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #cm}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #cm}>> -> tensor<64x1xi32, #cm>
    %rb = tt.broadcast %re : tensor<64x1xi32, #cm> -> tensor<64x64xi32, #cm>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #cm}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #cm}>> -> tensor<1x64xi32, #cm>
    %ss = tt.splat %stride : i32 -> tensor<1x64xi32, #cm>
    %co = arith.muli %ce, %ss : tensor<1x64xi32, #cm>
    %cb = tt.broadcast %co : tensor<1x64xi32, #cm> -> tensor<64x64xi32, #cm>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #cm>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #cm>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #cm>, tensor<64x64xi32, #cm>
    // CHECK: %[[S64:.*]] = arith.extsi %[[S]] : i32 to i64
    // CHECK: arith.muli %[[S64]], %{{.*}} : i64
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "column_major", ttig.block_io_checked_pitch_dim = 1 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #cm>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #cm> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #cm}>>
      %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #cm}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #cm}>> -> tensor<64x64xf32, #cm>
    }
    tt.return
  }
}

// -----

// COM: An i64 stride is checked as it is, without the `arith.extsi` an i32
// COM: one gets.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_i64_load
  // CHECK-SAME: %[[S:[a-z0-9_]+]]: i64 {tt.divisibility = 16 : i32}
  tt.func public @runtime_stride_i64_load(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i64 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ce64 = arith.extsi %ce : tensor<1x64xi32, #rt> to tensor<1x64xi64, #rt>
    %re64 = arith.extsi %re : tensor<64x1xi32, #rt> to tensor<64x1xi64, #rt>
    %cb = tt.broadcast %ce64 : tensor<1x64xi64, #rt> -> tensor<64x64xi64, #rt>
    %ss = tt.splat %stride : i64 -> tensor<64x1xi64, #rt>
    %ro = arith.muli %re64, %ss : tensor<64x1xi64, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi64, #rt> -> tensor<64x64xi64, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi64, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi64, #rt>
    // CHECK-NOT: arith.extsi %[[S]]
    // CHECK: %[[PB:.*]] = arith.muli %[[S]], %{{.*}} : i64
    // CHECK: arith.cmpi sge, %[[PB]], %{{.*}} : i64
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    }
    tt.return
  }
}

// -----

// COM: A packed fp4 load reaches its dot through the `ttg.fp4_to_fp` that
// COM: AccelerateMatmul puts in when it upcasts the operand: it is a dot
// COM: operand, and the loop is versioned on its pitch.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#rt2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_fp4_upcast_load
  tt.func public @runtime_stride_fp4_upcast_load(%p: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #rt2}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt2>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<i8> -> tensor<64x64x!tt.ptr<i8>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<i8>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<i8>, #rt>
      %u = ttg.fp4_to_fp %v {axis = 1 : i32} : tensor<64x64xi8, #rt> -> tensor<64x128xbf16, #rt2>
      %u_dot = ttg.convert_layout %u : tensor<64x128xbf16, #rt2> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #rt2}>>
      %acc = tt.dot %u_dot, %dotb, %dotc : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #rt2}>> * tensor<128x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #rt2}>> -> tensor<64x64xf32, #rt2>
    }
    tt.return
  }
}

// -----

// COM: A dot load in an `scf.while`: the while loop is versioned on the pitch,
// COM: as an `scf.for` is, rather than the load getting a check per iteration.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_while_loop
  tt.func public @runtime_stride_while_loop(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: %[[R:.*]] = scf.if %{{.*}} -> (i32) {
    // CHECK-NEXT: %[[W:.*]] = scf.while
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: scf.yield %[[W]] : i32
    // CHECK: } else {
    // CHECK-NEXT: %[[WF:.*]] = scf.while
    // CHECK-NOT: ttig.block_io
    // CHECK: scf.yield %[[WF]] : i32
    // CHECK: tt.return %[[R]] : i32
    %res = scf.while (%i = %c0) : (i32) -> i32 {
      %cond = arith.cmpi slt, %i, %n : i32
      scf.condition(%cond) %i : i32
    } do {
    ^bb0(%j: i32):
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %jn = arith.addi %j, %c1 : i32
      scf.yield %jn : i32
    }
    tt.return %res : i32
  }
}

// -----

// COM: The stride is defined in the body of a `tt.flatten` loop. Its values
// COM: are checked before the nest, and the outermost loop is versioned, so no
// COM: `scf.if` sits between the two loops. The loop loses `tt.flatten`
// COM: (#8687: after fusion the load would find no pitch); its copy in the
// COM: fallback, with no stamped load, keeps it.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_in_flatten_nest
  tt.func public @runtime_stride_in_flatten_nest(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    // CHECK: %[[OK:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %true) -> (i1)
    // CHECK: scf.if %[[OK]] {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK-NEXT: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: tt.flatten
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK-NEXT: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK: } {tt.flatten}
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %sp = tt.addptr %strides, %t : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %stride = arith.muli %ld, %c16 : i32
      %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
      %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
      %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
      %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
      %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
      %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
      %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
      %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
      %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.for %i = %c0 to %k step %c1 : i32 {
        %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
        %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      }
    } {tt.flatten}
    tt.return
  }
}

// -----

// COM: The stride is carried from one iteration to the next (an `iter_arg`),
// COM: so its values can't be computed before the loop: no block IO, and the
// COM: loop is not versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_loop_carried
  tt.func public @runtime_stride_loop_carried(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %s0: i32 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK: tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>
    // CHECK-NOT: scf.if
    // CHECK: tt.return
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%stride = %s0) -> (i32) : i32 {
      %s = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
      %ro = arith.muli %re, %s : tensor<64x1xi32, #rt>
      %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
      %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %next = arith.addi %stride, %c16 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----

// COM: The stride is defined under an `scf.if` in the nest: its values can't
// COM: be computed ahead of time, so the outer loop is not versioned. The inner
// COM: loop is, on a check in the `scf.if`, after the stride is loaded.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_under_if_in_nest
  tt.func public @runtime_stride_under_if_in_nest(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.for
    // CHECK: scf.if %{{.*}} {
    // CHECK: %[[STRIDE:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
    // CHECK: arith.extsi %[[STRIDE]] : i32 to i64
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %t = %c0 to %n step %c1 : i32 {
      %cond = arith.cmpi slt, %t, %k : i32
      scf.if %cond {
        %sp = tt.addptr %strides, %t : !tt.ptr<i32>, i32
        %ld = tt.load %sp : !tt.ptr<i32>
        %stride = arith.muli %ld, %c16 : i32
        %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
        %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
        %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
        %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
        %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
        %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
        %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
        %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
        %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
        %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
        %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
        scf.for %i = %c0 to %k step %c1 : i32 {
          %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
          %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
          %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        }
      }
    }
    tt.return
  }
}

// -----

// COM: The stride is defined in the body of an `scf.while`, before the
// COM: `scf.for` the load is in (a grouped GEMM: a `while` over the tiles of
// COM: each problem reads its strides, around the K loop). Its values can't be
// COM: computed before the `scf.while`, so the `scf.for` is the nest: the
// COM: check and the `scf.if` sit in the `scf.while` body.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_in_while_body
  tt.func public @runtime_stride_in_while_body(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.while
    // CHECK: %[[STRIDE:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
    // CHECK: %[[PITCH:.*]] = arith.extsi %[[STRIDE]] : i32 to i64
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    // NOVER-LABEL: tt.func public @runtime_stride_in_while_body
    // NOVER-NOT: scf.if
    // NOVER-NOT: ttig.block_io
    // NOVER: tt.return
    %res = scf.while (%t = %c0) : (i32) -> i32 {
      %cond = arith.cmpi slt, %t, %n : i32
      scf.condition(%cond) %t : i32
    } do {
    ^bb0(%j: i32):
      %sp = tt.addptr %strides, %j : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %stride = arith.muli %ld, %c16 : i32
      %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
      %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
      %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
      %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
      %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
      %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
      %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
      %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
      %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.for %i = %c0 to %k step %c1 : i32 {
        %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
        %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      }
      %jn = arith.addi %j, %c1 : i32
      scf.yield %jn : i32
    }
    tt.return %res : i32
  }
}

// -----

// COM: The same with the load in the `scf.while` body itself: no loop inside
// COM: the `scf.while` to version, so no block IO.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_in_while_body_no_for
  tt.func public @runtime_stride_in_while_body_no_for(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    // CHECK-NOT: scf.if
    // CHECK: scf.while
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    %res = scf.while (%t = %c0) : (i32) -> i32 {
      %cond = arith.cmpi slt, %t, %n : i32
      scf.condition(%cond) %t : i32
    } do {
    ^bb0(%j: i32):
      %sp = tt.addptr %strides, %j : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %stride = arith.muli %ld, %c16 : i32
      %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
      %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
      %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
      %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
      %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
      %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
      %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
      %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
      %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %jn = arith.addi %j, %c1 : i32
      scf.yield %jn : i32
    }
    tt.return %res : i32
  }
}

// -----

// COM: The same `scf.while` inside a loop that is versioned for another load,
// COM: whose stride is defined before it: the copy of the outer loop would hold
// COM: the inner stamped load with no check, so the inner loop is left alone.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_while_in_versioned_nest
  tt.func public @runtime_stride_while_in_versioned_nest(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32, %s0: i32 {tt.divisibility = 16 : i32}, %g: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: scf.while
    // CHECK-NOT: scf.if
    // CHECK-NOT: ttig.block_io
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %o = %c0 to %g step %c1 : i32 {
      %c_o = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
      %ce_o = tt.expand_dims %c_o {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
      %r_o = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      %re_o = tt.expand_dims %r_o {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
      %cb_o = tt.broadcast %ce_o : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
      %ss_o = tt.splat %s0 : i32 -> tensor<64x1xi32, #rt>
      %ro_o = arith.muli %re_o, %ss_o : tensor<64x1xi32, #rt>
      %rb_o = tt.broadcast %ro_o : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %off_o = arith.addi %rb_o, %cb_o : tensor<64x64xi32, #rt>
      %base_o = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
      %ptr_o = tt.addptr %base_o, %off_o : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %v_o = tt.load %ptr_o : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_o_dot = ttg.convert_layout %v_o : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc_o = tt.dot %v_o_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %res = scf.while (%t = %c0) : (i32) -> i32 {
        %cond = arith.cmpi slt, %t, %n : i32
        scf.condition(%cond) %t : i32
      } do {
      ^bb0(%j: i32):
        %sp = tt.addptr %strides, %j : !tt.ptr<i32>, i32
        %ld = tt.load %sp : !tt.ptr<i32>
        %stride = arith.muli %ld, %c16 : i32
        %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
        %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
        %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
        %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
        %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
        %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
        %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
        %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
        %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
        %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
        %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
        scf.for %i = %c0 to %k step %c1 : i32 {
          %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
          %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
          %acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        }
        %jn = arith.addi %j, %c1 : i32
        scf.yield %jn : i32
      }
    }
    tt.return
  }
}

// -----

// COM: A `tt.dot_scaled` operand load with a runtime stride, in a loop: stamped
// COM: and versioned, as for a `tt.dot` operand.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_dot_scaled_load
  tt.func public @runtime_stride_dot_scaled_load(%p: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xbf16, #rt>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<bf16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: scf.if
    // CHECK-NEXT: scf.for
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // CHECK: } else {
    // CHECK-NEXT: scf.for
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<bf16>, #rt>
      %acc = tt.dot_scaled %v, %dotb, %dotc lhs = bf16 rhs = bf16 {fastMath = false} : tensor<64x64xbf16, #rt> * tensor<64x64xbf16, #rt> -> tensor<64x64xf32, #rt>
    }
    tt.return
  }
}

// -----

// COM: The `tl.max_contiguous` hint of `runtime_stride_hinted_contiguity`
// COM: inside an `scf.if` whose result is the row offsets, and on a pointer
// COM: carried through an `scf.while`. Neither hides the hint: no block IO, and
// COM: no loop is versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_hinted_contiguity_regions
  tt.func public @runtime_stride_hinted_contiguity_regions(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {tt.divisibility = 16 : i32}, %m: i32, %n: i32, %flag: i1) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %ms = tt.splat %m : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %rw = scf.if %flag -> (tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>) {
      %w = arith.remsi %r, %ms {tt.contiguity = dense<64> : tensor<1xi32>, tt.divisibility = dense<64> : tensor<1xi32>} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
      scf.yield %w : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    } else {
      scf.yield %r : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    }
    %re = tt.expand_dims %rw {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK-NOT: ttig.block_io
    // CHECK: tt.return
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    }
    %rw2 = arith.remsi %r, %ms {tt.contiguity = dense<64> : tensor<1xi32>, tt.divisibility = dense<64> : tensor<1xi32>} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re2 = tt.expand_dims %rw2 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ro2 = arith.muli %re2, %ss : tensor<64x1xi32, #rt>
    %rb2 = tt.broadcast %ro2 : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off2 = arith.addi %rb2, %cb : tensor<64x64xi32, #rt>
    %ptr2 = tt.addptr %base, %off2 : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %w:2 = scf.while (%a = %ptr2, %j = %c0) : (tensor<64x64x!tt.ptr<f16>, #rt>, i32) -> (tensor<64x64x!tt.ptr<f16>, #rt>, i32) {
      %cond = arith.cmpi slt, %j, %n : i32
      scf.condition(%cond) %a, %j : tensor<64x64x!tt.ptr<f16>, #rt>, i32
    } do {
    ^bb0(%a2: tensor<64x64x!tt.ptr<f16>, #rt>, %j2: i32):
      %v = tt.load %a2 : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %jn = arith.addi %j2, %c1 : i32
      scf.yield %a2, %jn : tensor<64x64x!tt.ptr<f16>, #rt>, i32
    }
    tt.return
  }
}

// -----

// COM: The bounds of `runtime_stride_hinted_assumed_load` on a load outside any
// COM: loop: stamped as checked, so LowerTo2DBlockLoad adds no `scf.if`. The
// COM: knob only turns off the versioning, so it keeps this one.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @runtime_stride_assumed_no_loop
  // NOVER-LABEL: tt.func public @runtime_stride_assumed_no_loop
  tt.func public @runtime_stride_assumed_no_loop(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32) {
    %dotb16 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %lo = arith.constant 96 : i32
    %hi = arith.constant 8388608 : i32
    %ge = arith.cmpi sge, %stride, %lo : i32
    llvm.intr.assume %ge : i1
    %le = arith.cmpi sle, %stride, %hi : i32
    llvm.intr.assume %le : i1
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    // NOVER: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
    %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %acc = tt.dot %v_dot, %dotb16, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    tt.return
  }
}
