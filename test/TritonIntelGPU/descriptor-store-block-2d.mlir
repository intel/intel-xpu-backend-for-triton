// RUN: env TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --convert-scf-to-cf --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --implicit-check-not=llvm.inline_asm --check-prefixes=CHECK,DPAS-LAYOUT
// RUN: env TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=1 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --convert-scf-to-cf --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --implicit-check-not=llvm.inline_asm --check-prefixes=CHECK,ALL-LAYOUT
// RUN: env TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=1 triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer --tritonintelgpu-lower-to-2d-block-load --convert-scf-to-cf --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=MATERIALIZED

// Test that tt.descriptor_store with DPAS encodings is lowered to
// triton_gen.2Dblockstore when the module has "ttig.support_2d_block_io".
// This mirrors test/TritonIntelGPU/blockptr_store.mlir but uses tensor
// descriptors (tt.make_tensor_descriptor / tt.descriptor_store).

// COM: Packed d64 stores need both a packed-aligned X and, when base
// COM: compensation is required, a packed-aligned rebased descriptor base.
#packed = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 4], warpsPerCTA = [16, 1], order = [1, 0]}>
#narrow = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [16, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_predicated_io, ttig.2d_block_io_base_alignment = 64 : i32} {
  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @d64_store_i8_unaligned_base
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @d64_store_i8_unaligned_base
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: triton_gen.predicated_store
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: llvm.return
  tt.func public @d64_store_i8_unaligned_base(%base: !tt.ptr<i8> {tt.divisibility = 4 : i32}) {
    %v = arith.constant dense<1> : tensor<64x128xi8, #narrow>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <i8>, <64x128xi8>
    tt.descriptor_store %d[%c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xi8>, tensor<64x128xi8, #narrow>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_unaligned_base
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_unaligned_base
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: triton_gen.predicated_store
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: llvm.return
  tt.func public @packed_store_unaligned_base(%base: !tt.ptr<f32> {tt.divisibility = 4 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <f32>, <64x128xf32>
    tt.descriptor_store %d[%c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_batch_unaligned
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_batch_unaligned
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: triton_gen.predicated_store
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: llvm.return
  tt.func public @packed_store_batch_unaligned(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %batch = arith.constant 8193 : i64
    %d = tt.make_tensor_descriptor %base, [%c2, %c64, %c128], [%batch, %pitch, %one] : <f32>, <1x64x128xf32>
    tt.descriptor_store %d[%c1, %c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // COM: An even batch index keeps the base aligned despite the odd stride.
  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_batch_aligned
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_batch_aligned
  // MATERIALIZED: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  tt.func public @packed_store_batch_aligned(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %batch_index: i32 {tt.divisibility = 2 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %batch = arith.constant 8193 : i64
    %d = tt.make_tensor_descriptor %base, [%c4, %c64, %c128], [%batch, %pitch, %one] : <f32>, <1x64x128xf32>
    tt.descriptor_store %d[%batch_index, %c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_batch_aligned_stride
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_batch_aligned_stride
  // MATERIALIZED: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  tt.func public @packed_store_batch_aligned_stride(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %batch_index: i32) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %batch = arith.constant 8192 : i64
    %d = tt.make_tensor_descriptor %base, [%c4, %c64, %c128], [%batch, %pitch, %one] : <f32>, <1x64x128xf32>
    tt.descriptor_store %d[%batch_index, %c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_runtime_pitch
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_runtime_pitch
  // MATERIALIZED: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  tt.func public @packed_store_runtime_pitch(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %pitch: i64) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <f32>, <64x128xf32>
    tt.descriptor_store %d[%c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_unknown_batch_stride
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_unknown_batch_stride
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: triton_gen.predicated_store
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: llvm.return
  tt.func public @packed_store_unknown_batch_stride(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %batch: i64) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %d = tt.make_tensor_descriptor %base, [%c2, %c64, %c128], [%batch, %pitch, %one] : <f32>, <1x64x128xf32>
    tt.descriptor_store %d[%c1, %c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_unaligned_x
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_unaligned_x
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: triton_gen.predicated_store
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: llvm.return
  tt.func public @packed_store_unaligned_x(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %x: i32) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <f32>, <64x128xf32>
    tt.descriptor_store %d[%c0, %x], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_aligned_x
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_aligned_x
  // MATERIALIZED: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  tt.func public @packed_store_aligned_x(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 16 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <f32>, <64x128xf32>
    tt.descriptor_store %d[%c0, %x], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // COM: The loop-carried index is not aligned on every iteration.
  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_loop_odd_step
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  tt.func public @packed_store_loop_odd_step(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %lb = arith.constant 0 : index
    %ub = arith.constant 4 : index
    %step = arith.constant 1 : index
    %one_i32 = arith.constant 1 : i32
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <f32>, <64x128xf32>
    %end = scf.for %i = %lb to %ub step %step iter_args(%x = %c0) -> (i32) {
      tt.descriptor_store %d[%c0, %x], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xf32>, tensor<64x128xf32, #packed>
      %next = arith.addi %x, %one_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// -----
// COM: Without compensation, neither a 4-byte base nor a 4-byte batch
// COM: contribution needs to be d64-aligned.
#packed = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 4], warpsPerCTA = [16, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_predicated_io, ttig.2d_block_io_base_alignment = 4 : i32} {
  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_no_compensation
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_no_compensation
  // MATERIALIZED: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  tt.func public @packed_store_no_compensation(%base: !tt.ptr<f32> {tt.divisibility = 4 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %batch = arith.constant 8193 : i64
    %d = tt.make_tensor_descriptor %base, [%c2, %c64, %c128], [%batch, %pitch, %one] : <f32>, <1x64x128xf32>
    tt.descriptor_store %d[%c0, %c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_no_compensation_batch
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_no_compensation_batch
  // MATERIALIZED: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 64
  tt.func public @packed_store_no_compensation_batch(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %batch = arith.constant 8193 : i64
    %d = tt.make_tensor_descriptor %base, [%c2, %c64, %c128], [%batch, %pitch, %one] : <f32>, <1x64x128xf32>
    tt.descriptor_store %d[%c1, %c0, %c0], %v {ttig.block_io = "row_major"} : !tt.tensordesc<1x64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_store_no_compensation_unaligned_x
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  // MATERIALIZED-LABEL: llvm.func spir_kernelcc @packed_store_no_compensation_unaligned_x
  // MATERIALIZED-NOT: triton_gen.2Dblockstore
  // MATERIALIZED: llvm.return
  tt.func public @packed_store_no_compensation_unaligned_x(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %x: i32) {
    %v = arith.constant dense<1.0> : tensor<64x128xf32, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 128 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c128], [%pitch, %one] : <f32>, <64x128xf32>
    tt.descriptor_store %d[%c0, %x], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x128xf32>, tensor<64x128xf32, #packed>
    tt.return
  }
}

// -----
// COM: Even d32 packing needs the column index aligned to the packing.
#packed = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_predicated_io, ttig.2d_block_io_base_alignment = 4 : i32} {
  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_d32_unaligned_x
  // ALL-LAYOUT-NOT: triton_gen.2Dblockstore
  // ALL-LAYOUT: llvm.return
  tt.func public @packed_d32_unaligned_x(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %x: i32) {
    %v = arith.constant dense<1.0> : tensor<64x64xf16, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 64 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c64], [%pitch, %one] : <f16>, <64x64xf16>
    tt.descriptor_store %d[%c0, %x], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xf16>, tensor<64x64xf16, #packed>
    tt.return
  }

  // ALL-LAYOUT-LABEL: llvm.func spir_kernelcc @packed_d32_aligned_x
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}}elem_size_in_bits = 32
  tt.func public @packed_d32_aligned_x(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 2 : i32}) {
    %v = arith.constant dense<1.0> : tensor<64x64xf16, #packed>
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %one = arith.constant 1 : i64
    %pitch = arith.constant 64 : i64
    %d = tt.make_tensor_descriptor %base, [%c64, %c64], [%pitch, %one] : <f16>, <64x64xf16>
    tt.descriptor_store %d[%c0, %x], %v {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xf16>, tensor<64x64xf16, #packed>
    tt.return
  }
}

// -----
// Test 1: f16 dpas layout store — descriptor store produces 2D block stores.
// Mirrors blockptr_store.mlir "matmul_no_scf_with_advance_kernel" (f16).

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: llvm.func spir_kernelcc @store_f16_dpas_tdesc
  tt.func public @store_f16_dpas_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x64xf16, #dpas>
    // 4 warps x 2 warps, repCluster [1,1], C shape [8,16] => 4 stores total.
    // CHECK-COUNT-4: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 1, cache_control = Default}
    tt.descriptor_store %desc[%c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xf16, #dpas>, tensor<64x64xf16, #dpas>
    tt.return
  }
}

// -----
// Test: Rank-reducing descriptor store with block IO.
// Descriptor rank is 3 while source tensor rank is 2.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_dpas_tdesc
  // CHECK-COUNT-4: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 16, tile_width = 32, tile_height = 8, v_blocks = 1, cache_control = Default}
  tt.func public @store_rank_reducing_dpas_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32,
                                                  %arg2: i32, %arg3: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c1_i32, %arg1, %arg2], [%arg3, %c1_i64, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%c0_i32, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }
}

// -----
// Test: Rank-reducing descriptor store without block IO attribute uses generic
// gather/scatter lowering (no 2D block store emitted).

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_generic_tdesc
  // CHECK-NOT: triton_gen.2Dblockstore
  tt.func public @store_rank_reducing_generic_tdesc(%arg0: !tt.ptr<f16>,
                                                     %arg1: i32, %arg2: i32,
                                                     %arg3: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c1_i32, %arg1, %arg2], [%arg3, %c1_i64, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%c0_i32, %c0_i32, %c0_i32], %cst : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }
}

// -----
// Test: Rank-reducing descriptor stores fold each leading index into the base
// and bounds-check it (#8516); a folded unaligned leading stride stays generic.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_batch_index_tdesc
  // CHECK: %[[I:.*]] = llvm.sext %arg4 : i32 to i64
  // CHECK: %[[O:.*]] = llvm.mul %[[I]], %{{.*}} : i64
  // CHECK: %[[P:.*]] = llvm.getelementptr %{{.*}}[%[[O]]]
  // CHECK-DAG: llvm.icmp "sge" %arg4
  // CHECK-DAG: llvm.icmp "slt" %arg4
  // CHECK: triton_gen.2Dblockstore %[[P]],
  tt.func public @store_rank_reducing_batch_index_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4_i32, %arg1, %arg2], [%c1024_i64, %arg3, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%arg4, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }

  // Each dropped dim uses its own stride and its own extent; the load side had
  // both bugs (#7882, #7922).
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_rank4_tdesc
  // CHECK-DAG: %[[SH0:.*]] = llvm.extractvalue %[[DESC:.*]][0] : !llvm.struct<(i64, i64, i64, i64, i64, i64, i64, i64, ptr<1>)>
  // CHECK-DAG: %[[SH1:.*]] = llvm.extractvalue %[[DESC]][1]
  // CHECK-DAG: %[[ST0:.*]] = llvm.extractvalue %[[DESC]][4]
  // CHECK-DAG: %[[ST1:.*]] = llvm.extractvalue %[[DESC]][5]
  // CHECK-DAG: %[[I0:.*]] = llvm.sext %arg5 : i32 to i64
  // CHECK-DAG: %[[O0:.*]] = llvm.mul %[[I0]], %[[ST0]] : i64
  // CHECK-DAG: %[[P0:.*]] = llvm.getelementptr %{{.*}}[%[[O0]]]
  // CHECK-DAG: %[[I1:.*]] = llvm.sext %arg6 : i32 to i64
  // CHECK-DAG: %[[O1:.*]] = llvm.mul %[[I1]], %[[ST1]] : i64
  // CHECK-DAG: %[[P1:.*]] = llvm.getelementptr %[[P0]][%[[O1]]]
  // CHECK-DAG: %[[T0:.*]] = llvm.trunc %[[SH0]] : i64 to i32
  // CHECK-DAG: %[[LT0:.*]] = llvm.icmp "slt" %arg5, %[[T0]] : i32
  // CHECK-DAG: %[[A0:.*]] = llvm.and %{{.*}}, %[[LT0]] : i1
  // CHECK-DAG: %[[T1:.*]] = llvm.trunc %[[SH1]] : i64 to i32
  // CHECK-DAG: %[[LT1:.*]] = llvm.icmp "slt" %arg6, %[[T1]] : i32
  // CHECK-DAG: %[[A1:.*]] = llvm.and %{{.*}}, %[[LT1]] : i1
  // CHECK-DAG: %[[PRED:.*]] = llvm.and %[[A0]], %[[A1]] : i1
  // CHECK-DAG: llvm.select %[[PRED]],
  // CHECK: triton_gen.2Dblockstore %[[P1]],
  tt.func public @store_rank_reducing_rank4_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %c4096_i64 = arith.constant 4096 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3, %arg4], [%c4096_i64, %c1024_i64, %arg7, %c1_i64] : <f16>, <1x1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%arg5, %arg6, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }

  // 1025 f16 elements is 2050 bytes, not a 4-byte multiple: rebasing by it
  // would misalign the 4-byte-aligned base, so the store stays generic.
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_folded_unaligned_stride_generic
  // CHECK-NOT: triton_gen.2Dblockstore
  tt.func public @store_rank_reducing_folded_unaligned_stride_generic(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1025_i64 = arith.constant 1025 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4_i32, %arg1, %arg2], [%c1025_i64, %arg3, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%arg4, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }

  // 1026 f16 elements is 2052 bytes, a 4-byte but not 8-byte multiple.
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_folded_4b_stride
  // CHECK: triton_gen.2Dblockstore
  tt.func public @store_rank_reducing_folded_4b_stride(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1026_i64 = arith.constant 1026 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4_i32, %arg1, %arg2], [%c1026_i64, %arg3, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%arg4, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }

  // A folded 0 index moves nothing, so even an odd stride keeps the block store.
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_folded_zero_index_unaligned_stride
  // CHECK: triton_gen.2Dblockstore
  tt.func public @store_rank_reducing_folded_zero_index_unaligned_stride(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1025_i64 = arith.constant 1025 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4_i32, %arg1, %arg2], [%c1025_i64, %arg3, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%c0_i32, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }

  // A runtime leading stride relies on the block_io tag and keeps the block store.
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_runtime_stride
  // CHECK: triton_gen.2Dblockstore
  tt.func public @store_rank_reducing_runtime_stride(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64, %arg6: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3], [%arg4, %arg5, %c1_i64] : <f16>, <1x32x32xf16, #dpas>
    tt.descriptor_store %desc[%arg6, %c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<1x32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }
}

// -----
// A sub-byte element has no byte stride to prove, so the rebase check rejects
// it as MaterializeBlockPointer does; an 8-bit element keeps the block store.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_byte_block
  // ALL-LAYOUT: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 32
  tt.func public @store_rank_reducing_byte_block(%arg0: !tt.ptr<i8>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %arg5: i32, %arg6: tensor<8x64xi8, #blocked1>) {
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4_i32, %arg1, %arg2], [%arg3, %arg4, %c1_i64] : <i8>, <1x8x64xi8>
    tt.descriptor_store %desc[%arg5, %c0_i32, %c0_i32], %arg6 {ttig.block_io = "row_major"} : !tt.tensordesc<1x8x64xi8>, tensor<8x64xi8, #blocked1>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @store_rank_reducing_sub_byte_generic
  // CHECK-NOT: triton_gen.2Dblockstore
  tt.func public @store_rank_reducing_sub_byte_generic(%arg0: !tt.ptr<i1>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %arg5: i32, %arg6: tensor<8x128xi1, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4_i32, %arg1, %arg2], [%arg3, %arg4, %c1_i64] : <i1>, <1x8x128xi1>
    tt.descriptor_store %desc[%arg5, %c0_i32, %c0_i32], %arg6 {ttig.block_io = "row_major"} : !tt.tensordesc<1x8x128xi1>, tensor<8x128xi1, #blocked>
    tt.return
  }
}

// -----
// Test 2: f32 dpas layout store — f32 element type produces different tile dims.
// Mirrors blockptr_store.mlir f32 variant.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [1, 1], A = [8, 8], B = [8, 16], C = [8, 16]}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL: llvm.func spir_kernelcc @store_f32_dpas_tdesc
  tt.func public @store_f32_dpas_tdesc(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32, %arg3: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f32>, <64x64xf32, #dpas>
    // 8 warps x 4 warps, repCluster [1,1], C shape [8,16] => 32 warps tile 64x64 exactly => 1 store per warp.
    // CHECK-COUNT-1: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 32, tile_width = 16, tile_height = 8, v_blocks = 1, cache_control = Default}
    tt.descriptor_store %desc[%c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xf32, #dpas>, tensor<64x64xf32, #dpas>
    tt.return
  }
}

// -----
// Test 3: Detailed dpas layout descriptor store — verifies tensor descriptor
// struct unpacking and 2D block store payload construction.
// Mirrors blockptr_store.mlir "dpas_layout_2d_store_rep_cluster_4_2" but with
// descriptor struct layout: !llvm.struct<(i64, i64, i64, i64, ptr<1>)> instead
// of block pointer layout: !llvm.struct<(i32, i32, i64, i64, i64, i64, ptr<1>)>.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
// CHECK-LABEL:   llvm.func spir_kernelcc @dpas_tdesc_2d_store(
// CHECK-SAME:    %[[BASE_PTR:.*]]: !llvm.ptr<1> {tt.pointee_type = f16}, %[[SHAPE0_I32:.*]]: i32, %[[SHAPE1_I32:.*]]: i32, %[[STRIDE0:.*]]: i64,
  tt.func public @dpas_tdesc_2d_store(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    // CHECK:           %[[C0:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[C1:.*]] = llvm.mlir.constant(1 : i64) : i64

    // Shapes are sign-extended from i32 to i64 for the descriptor struct.
    // CHECK:           %[[SHAPE0:.*]] = llvm.sext %[[SHAPE0_I32]] : i32 to i64
    // CHECK:           %[[SHAPE1:.*]] = llvm.sext %[[SHAPE1_I32]] : i32 to i64

    // Descriptor struct packing: {shape0, shape1, stride0, stride1, base_ptr}
    // CHECK:           %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[V0:.*]] = llvm.insertvalue %[[SHAPE0]], %[[UNDEF]][0] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[V1:.*]] = llvm.insertvalue %[[SHAPE1]], %[[V0]][1] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[V2:.*]] = llvm.insertvalue %[[STRIDE0]], %[[V1]][2] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[V3:.*]] = llvm.insertvalue %[[C1]], %[[V2]][3] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[DESC:.*]] = llvm.insertvalue %[[BASE_PTR]], %[[V3]][4] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>

    // Subgroup ID for offset computation (appears before descriptor extraction).
    // CHECK:           %[[SGI_RAW:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32

    // Extraction of descriptor fields.
    // CHECK:           %[[EX_SHAPE0:.*]] = llvm.extractvalue %[[DESC]][0] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[EX_SHAPE1:.*]] = llvm.extractvalue %[[DESC]][1] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[EX_STRIDE0:.*]] = llvm.extractvalue %[[DESC]][2] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[EX_STRIDE1:.*]] = llvm.extractvalue %[[DESC]][3] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>
    // CHECK:           %[[EX_BASE:.*]] = llvm.extractvalue %[[DESC]][4] : !llvm.struct<(i64, i64, i64, i64, ptr<1>)>

    // Compute baseWidth (shape1 in bytes): mul in i64 then trunc to i32.
    // CHECK:           %[[ELEM_BYTES_W:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK:           %[[WIDTH_I64:.*]] = llvm.mul %[[EX_SHAPE1]], %[[ELEM_BYTES_W]] : i64
    // CHECK:           %[[BASE_WIDTH:.*]] = llvm.trunc %[[WIDTH_I64]] : i64 to i32

    // Compute baseHeight: trunc shape0 from i64 to i32.
    // CHECK:           %[[BASE_HEIGHT:.*]] = llvm.trunc %[[EX_SHAPE0]] : i64 to i32

    // Compute pitch (stride in bytes): mul in i64 then trunc to i32.
    // CHECK:           %[[ELEM_BYTES_P:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK:           %[[PITCH_I64:.*]] = llvm.mul %[[EX_STRIDE0]], %[[ELEM_BYTES_P]] : i64
    // CHECK:           %[[PITCH:.*]] = llvm.trunc %[[PITCH_I64]] : i64 to i32

    // Offsets from indices (always %c0_i32 here) + linear layout warp offsets.
    // CHECK:           %[[OFF_COL:.*]] = llvm.add %[[C0]], {{.*}} : i32
    // CHECK:           %[[OFF_ROW:.*]] = llvm.add %[[C0]], {{.*}} : i32

    // Compose value vector and insert elements.
    // CHECK:           llvm.mlir.undef : vector<16xf16>
    // CHECK-COUNT-16:  llvm.insertelement %{{[0-9]+}}, %{{[0-9]+}}{{\[}}{{.*}} : i32] : vector<16xf16>

    // The 2D block store: base ptr from descriptor, computed width/height/pitch.
    // CHECK:           triton_gen.2Dblockstore %[[EX_BASE]], %[[BASE_WIDTH]], %[[BASE_HEIGHT]], %[[PITCH]], {{.*}}, %[[OFF_ROW]], {{.*}} {elem_size_in_bits = 16, tile_width = 32, tile_height = 8, v_blocks = 1, cache_control = Default} {triton_gen.genisa_row_layout} : (!llvm.ptr<1>, i32, i32, i32, i32, i32, vector<16xi16>)

    // Remaining 3 stores (repCluster [4,2], two column blocks per 32-wide row => 4 total stores).
    // CHECK-COUNT-3: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 16, tile_width = 32, tile_height = 8, v_blocks = 1, cache_control = Default}
    %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x32xf16, #dpas>
    tt.descriptor_store %desc[%c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
    tt.return
  }
}

// -----
// Test 4: Blocked layout with support_2d_block_io.
// With TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=0, blocked layout should use
// gather path and avoid triton_gen.2Dblockstore.
// With TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=1, blocked layout is allowed
// and lowers to triton_gen.2Dblockstore.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @blocked_layout_store_tdesc
  tt.func public @blocked_layout_store_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
      %cst = arith.constant dense<0.000000e+00> : tensor<64x16xf16, #blocked>
      %c0_i32 = arith.constant 0 : i32
      %c1_i64 = arith.constant 1 : i64
      %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <64x16xf16, #blocked>
      // DPAS-LAYOUT-NOT: triton_gen.2Dblockstore
      // ALL-LAYOUT-COUNT-32: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 1, v_blocks = 1, cache_control = Default}
      tt.descriptor_store %desc[%c0_i32, %c0_i32], %cst {ttig.block_io = "row_major"} : !tt.tensordesc<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>
      tt.return
  }
}

// -----
// Test 5: Negative — dpas encoding WITHOUT support_2d_block_io module attr.
// Without the module attribute, the block IO conversion should not fire.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @no_support_2d_block_io_store_tdesc
  tt.func public @no_support_2d_block_io_store_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
      %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #dpas>
      %c0_i32 = arith.constant 0 : i32
      %c1_i64 = arith.constant 1 : i64
      %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : <f16>, <32x32xf16, #dpas>
      // CHECK-NOT:    triton_gen.2Dblockstore
      tt.descriptor_store %desc[%c0_i32, %c0_i32], %cst : !tt.tensordesc<32x32xf16, #dpas>, tensor<32x32xf16, #dpas>
      tt.return
  }
}

// -----
// Test 6: Negative — non-contiguous inner stride (stride[1] != 1) should
// prevent 2D block store generation.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @non_unit_inner_stride_store_tdesc
  // CHECK-NOT:     triton_gen.2Dblockstore
  tt.func public @non_unit_inner_stride_store_tdesc(%arg0: !tt.ptr<f16>, %arg1: i32, %arg2: i32, %arg3: i64) {
      %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #dpas>
      %c0_i32 = arith.constant 0 : i32
      %c2_i64 = arith.constant 2 : i64
      %desc = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c2_i64] : <f16>, <64x64xf16, #dpas>
      tt.descriptor_store %desc[%c0_i32, %c0_i32], %cst : !tt.tensordesc<64x64xf16, #dpas>, tensor<64x64xf16, #dpas>
      tt.return
  }
}

// -----
// Test 7: Full matmul integration — descriptor loads feed tt.dot, result
// stored via descriptor store producing 2D block stores.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @matmul_descriptor_store
  tt.func public @matmul_descriptor_store(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i64, %arg7: i64, %arg8: i64) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %C = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #dpas>
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <64x32xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <32x64xf16>
    %descD = tt.make_tensor_descriptor %arg2, [%arg3, %arg4], [%arg8, %c1_i64] : <f16>, <64x64xf16, #dpas>
    // Loads for A operand: 4 warps along M, repCluster [1,1], A tile [8,16] => 2 loads.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false, vnni_transform = false, cache_control = Default}
    %A = tt.descriptor_load %descA[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16, #dot0>
    // Loads for B operand: 2 warps along N, repCluster [1,1], B tile [16,16] => 2 loads with VNNI.
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 32, v_blocks = 1, transpose = false, vnni_transform = true, cache_control = Default}
    %B = tt.descriptor_load %descB[%c0_i32, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #dot1>
    // DPAS instructions: 8 total.
    // CHECK-COUNT-8: triton_gen.dpas {{.*}} {pa = f16, pb = f16, rc = 8}
    %D = tt.dot %A, %B, %C, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x64xf16, #dot1> -> tensor<64x64xf16, #dpas>
    // Stores for result: 4 warps x 2 warps, repCluster [1,1], C shape [8,16] => 4 stores.
    // CHECK-COUNT-4: triton_gen.2Dblockstore {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 1, cache_control = Default}
    tt.descriptor_store %descD[%c0_i32, %c0_i32], %D {ttig.block_io = "row_major"} : !tt.tensordesc<64x64xf16, #dpas>, tensor<64x64xf16, #dpas>
    tt.return
  }
}
