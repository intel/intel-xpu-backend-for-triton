// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm --cse | FileCheck %s
// COM: Separate checks cover whole functions for forbidden shuffles and branches.
// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm --cse | FileCheck %s --check-prefixes=PACK,NOBR
// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=MASK
// RUN: env TRITON_INTEL_DISABLE_DESCRIPTOR_GATHER_FAST_PATH=1 triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=DEFAULT --implicit-check-not=triton_gen.sub_group_bitcast_shuffle

// COM: A column offset of one limits f32 addresses to one element per load.
// COM: Redistribution would not reduce the load count, so use per-lane loads.
#scalar = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#rows = #ttg.slice<{dim = 1, parent = #scalar}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_f32_single_element_chunk
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: triton_gen.predicated_load {{.*}} -> i32
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.return
  tt.func public @gather_f32_single_element_chunk(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #rows>) -> tensor<64x64xf32, #scalar> {
    %c1 = arith.constant 1 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1_i64] : <f32>, <1x64xf32>
    %result = ttig.descriptor_gather %desc[%rows, %c1] : (!tt.tensordesc<1x64xf32>, tensor<64xi32, #rows>, i32) -> tensor<64x64xf32, #scalar>
    tt.return %result : tensor<64x64xf32, #scalar>
  }
}

// -----

// COM: Even aligned 64-bit elements cannot combine elements in an 8-byte load.
#scalar = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#rows = #ttg.slice<{dim = 1, parent = #scalar}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_i64_single_element_chunk
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: triton_gen.predicated_load {{.*}} -> i64
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.return
  tt.func public @gather_i64_single_element_chunk(%base: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #rows>) -> tensor<64x64xi64, #scalar> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <i64>, <1x64xi64>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xi64>, tensor<64xi32, #rows>, i32) -> tensor<64x64xi64, #scalar>
    tt.return %result : tensor<64x64xi64, #scalar>
  }
}

// -----

#moe_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 32, warpsPerCTA = [4, 2], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#moe_dot = #ttg.dot_op<{opIdx = 0, parent = #moe_dpas, kWidth = 1}>
#moe_rows = #ttg.slice<{dim = 1, parent = #moe_dot}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  // COM: The packed load's row offsets must be redistributed between registers
  // COM: and lanes without shared memory, even though allocation already ran.
  // CHECK: module attributes {{.*}}ttg.shared = 0 : i32
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg32_row_shuffle
  // DEFAULT-LABEL: llvm.func spir_kernelcc @gather_sg32_row_shuffle
  // DEFAULT: triton_gen.predicated_load {{.*}} -> i16
  // DEFAULT: llvm.return
  // CHECK: llvm.select
  // CHECK: llvm.call spir_funccc @_Z17sub_group_shuffleij
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.bitcast {{.*}} : vector<4xi16> to vector<4xbf16>
  // CHECK: llvm.return
  tt.func public @gather_sg32_row_shuffle(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #moe_rows>, %y: i32 {tt.divisibility = 16 : i32}) -> tensor<128x64xbf16, #moe_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #moe_rows>, i32) -> tensor<128x64xbf16, #moe_dot>
    tt.return %result : tensor<128x64xbf16, #moe_dot>
  }

  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg32_mask_unaligned_shape
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: triton_gen.predicated_load {{.*}} -> i16
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: llvm.return
  tt.func public @gather_sg32_mask_unaligned_shape(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #moe_rows>, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<128x64xbf16, #moe_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c62 = arith.constant 62 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c62], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #moe_rows>, i32) -> tensor<128x64xbf16, #moe_dot>
    tt.return %result : tensor<128x64xbf16, #moe_dot>
  }

  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg32_mask_unaligned_y
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: triton_gen.predicated_load {{.*}} -> i16
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: llvm.return
  tt.func public @gather_sg32_mask_unaligned_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #moe_rows>, %y: i32 {tt.divisibility = 2 : i32}) -> tensor<128x64xbf16, #moe_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #moe_rows>, i32) -> tensor<128x64xbf16, #moe_dot>
    tt.return %result : tensor<128x64xbf16, #moe_dot>
  }
}

// -----

// SG32 VNNI row packing must use per-lane loads until the fast path can
// rearrange its results into the packed row order.
#vnni = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#vnni_rows = #ttg.slice<{dim = 1, parent = #vnni}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_vnni_fallback
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: triton_gen.predicated_load {{.*}} -> i16
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.return
  tt.func public @gather_vnni_fallback(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<8xi32, #vnni_rows>) -> tensor<8x16xf16, #vnni> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x16xf16>, tensor<8xi32, #vnni_rows>, i32) -> tensor<8x16xf16, #vnni>
    tt.return %result : tensor<8x16xf16, #vnni>
  }
}

// -----

// SG32 DPAS A: offset X is the dim-1 slice of the gather result. Each warp
// owns eight rows, while its lanes initially select only two of those rows.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 32, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#rows = #ttg.slice<{dim = 1, parent = #dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg32_dpas_slice_rows
  // CHECK: llvm.call spir_funccc @_Z17sub_group_shuffleij
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg32_dpas_slice_rows(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #rows>) -> tensor<32x64xf16, #dot> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<32xi32, #rows>, i32) -> tensor<32x64xf16, #dot>
    tt.return %result : tensor<32x64xf16, #dot>
  }
}

// -----

// LTS must use per-lane loads instead of the unsupported bitcast shuffle.
#lts_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 32, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#lts_dot = #ttg.dot_op<{opIdx = 0, parent = #lts_dpas, kWidth = 1}>
#lts_rows = #ttg.slice<{dim = 1, parent = #lts_dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.is_lts} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg32_lts
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.load
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.return
  tt.func public @gather_sg32_lts(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #lts_rows>) -> tensor<32x64xf16, #lts_dot> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<32xi32, #lts_rows>, i32) -> tensor<32x64xf16, #lts_dot>
    tt.return %result : tensor<32x64xf16, #lts_dot>
  }
}

// -----

// SG16: each lane loads one 8-byte address from a 4x16 f16 tile.
#small_dpas = #ttig.dpas<{repeatCount = 4, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [4, 16], B = [16, 16], C = [4, 16]}>
#small_dot = #ttg.dot_op<{opIdx = 0, parent = #small_dpas, kWidth = 1}>
#small_rows = #ttg.slice<{dim = 1, parent = #small_dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_one_address
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_one_address(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<16xi32, #small_rows>) -> tensor<16x16xf16, #small_dot> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c16, %c1] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x16xf16>, tensor<16xi32, #small_rows>, i32) -> tensor<16x16xf16, #small_dot>
    tt.return %result : tensor<16x16xf16, #small_dot>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_i32_addresses
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi32> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_i32_addresses(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<16xi32, #small_rows>) -> tensor<16x16xf16, #small_dot> {
    %c2 = arith.constant 2 : i32
    %c256 = arith.constant 256 : i32
    %c16_i32 = arith.constant 16 : i32
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16_i32], [%c16, %c1] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c2] : (!tt.tensordesc<1x16xf16>, tensor<16xi32, #small_rows>, i32) -> tensor<16x16xf16, #small_dot>
    tt.return %result : tensor<16x16xf16, #small_dot>
  }
}

// -----

// SG16 4x16 blocked layout. Aligned y=0
// uses one i64 address per lane; y=2 forces two i32 addresses per lane.
#small_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
#small_blocked_rows = #ttg.slice<{dim = 1, parent = #small_blocked}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_blocked_4x16
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_blocked_4x16(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<4xi32, #small_blocked_rows>) -> tensor<4x16xf16, #small_blocked> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x16xf16>, tensor<4xi32, #small_blocked_rows>, i32) -> tensor<4x16xf16, #small_blocked>
    tt.return %result : tensor<4x16xf16, #small_blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_blocked_4x16_i32
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi32> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_blocked_4x16_i32(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<4xi32, #small_blocked_rows>) -> tensor<4x16xf16, #small_blocked> {
    %c2 = arith.constant 2 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c2] : (!tt.tensordesc<1x16xf16>, tensor<4xi32, #small_blocked_rows>, i32) -> tensor<4x16xf16, #small_blocked>
    tt.return %result : tensor<4x16xf16, #small_blocked>
  }
}

// -----

// SG16 blocked layout with four rows per thread uses one i64 address per lane.
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#rows = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_blocked_four_rows
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_blocked_four_rows(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #rows>) -> tensor<64x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %c4096 = arith.constant 4096 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c4096, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<64xi32, #rows>, i32) -> tensor<64x64xf16, #blocked>
    tt.return %result : tensor<64x64xf16, #blocked>
  }
}

// -----

// Two contiguous f16 values per lane form a packed block-I/O value. Even with
// an aligned descriptor and y = 0, gather uses the per-lane fallback.
#packed = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#packed_rows = #ttg.slice<{dim = 1, parent = #packed}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  tt.func public @gather_packed_fallback(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #packed_rows>) -> tensor<64x64xf16, #packed> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<64xi32, #packed_rows>, i32) -> tensor<64x64xf16, #packed>
    tt.return %result : tensor<64x64xf16, #packed>
  }
}
// CHECK-LABEL: llvm.func spir_kernelcc @gather_packed_fallback
// CHECK: triton_gen.predicated_load {{.*}} -> i32
// CHECK: llvm.return
// PACK-LABEL: llvm.func spir_kernelcc @gather_packed_fallback
// PACK-NOT: triton_gen.sub_group_bitcast_shuffle
// PACK: llvm.return

// -----

// Two rows per thread use 4-byte address chunks for both tile widths.
#issue9130 = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#issue9130_rows = #ttg.slice<{dim = 1, parent = #issue9130}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_issue9130_64
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi32> -> vector<2xi16>
  // CHECK: llvm.return
  tt.func public @gather_issue9130_64(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #issue9130_rows>) -> tensor<64x64xf16, #issue9130> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<64xi32, #issue9130_rows>, i32) -> tensor<64x64xf16, #issue9130>
    tt.return %result : tensor<64x64xf16, #issue9130>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @gather_issue9130_256
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi32> -> vector<2xi16>
  // CHECK: llvm.return
  tt.func public @gather_issue9130_256(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #issue9130_rows>) -> tensor<64x256xf16, #issue9130> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c256_i64 = arith.constant 256 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c256_i64, %c1_i64] : <f16>, <1x256xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x256xf16>, tensor<64xi32, #issue9130_rows>, i32) -> tensor<64x256xf16, #issue9130>
    tt.return %result : tensor<64x256xf16, #issue9130>
  }
}

// -----

// SG16 chooses i64 or i32 chunks according to the proven mask alignment.
#mask_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#mask_dot = #ttg.dot_op<{opIdx = 0, parent = #mask_dpas, kWidth = 1}>
#mask_rows = #ttg.slice<{dim = 1, parent = #mask_dot}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg16_mask_aligned
  // MASK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // MASK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // MASK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
  // MASK: llvm.return
  tt.func public @gather_sg16_mask_aligned(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #mask_rows>, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<128x64xbf16, #mask_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #mask_rows>, i32) -> tensor<128x64xbf16, #mask_dot>
    tt.return %result : tensor<128x64xbf16, #mask_dot>
  }

  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg16_mask_unaligned_shape
  // MASK-COUNT-4: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // MASK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
  // MASK: llvm.return
  tt.func public @gather_sg16_mask_unaligned_shape(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #mask_rows>, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<128x64xbf16, #mask_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c62 = arith.constant 62 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c62], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #mask_rows>, i32) -> tensor<128x64xbf16, #mask_dot>
    tt.return %result : tensor<128x64xbf16, #mask_dot>
  }

  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg16_mask_unaligned_y
  // MASK-COUNT-4: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // MASK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
  // MASK: llvm.return
  tt.func public @gather_sg16_mask_unaligned_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #mask_rows>, %y: i32 {tt.divisibility = 2 : i32}) -> tensor<128x64xbf16, #mask_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #mask_rows>, i32) -> tensor<128x64xbf16, #mask_dot>
    tt.return %result : tensor<128x64xbf16, #mask_dot>
  }
}

// -----

#mask_blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mask_slice = #ttg.slice<{dim = 1, parent = #mask_blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  // MASK-LABEL: llvm.func spir_kernelcc @gather_mask_vectorized_fallback
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: triton_gen.predicated_load {{.*}} -> i32
  // MASK: llvm.bitcast {{.*}} : i32 to vector<2xbf16>
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: llvm.return
  tt.func public @gather_mask_vectorized_fallback(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #mask_slice>) -> tensor<64x128xbf16, #mask_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %c126 = arith.constant 126 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c126], [%c128, %c1] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #mask_slice>, i32) -> tensor<64x128xbf16, #mask_blocked>
    tt.return %result : tensor<64x128xbf16, #mask_blocked>
  }
}

// -----

// The fast path selects an address width whose chunks are entirely in or out
// of bounds. The row and column predicates remain on the per-lane loads.
#fast_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#fast_dot = #ttg.dot_op<{opIdx = 0, parent = #fast_dpas, kWidth = 1}>
#fast_x = #ttg.slice<{dim = 1, parent = #fast_dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func public @gather_aligned(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>, %cols: i32 {tt.divisibility = 16 : i32}, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %cols], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_negative_aligned(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %y = arith.constant -16 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unknown_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>, %y: i32) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i32
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c6] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_shape(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c62 = arith.constant 62 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c62], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_base(%base: !tt.ptr<bf16> {tt.divisibility = 4 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_pitch(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>, %pitch: i64 {tt.divisibility = 2 : i32}) -> tensor<32x64xbf16, #fast_dot> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%pitch, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @gather_aligned
// CHECK: llvm.icmp "ult"
// CHECK: llvm.icmp "ult"
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi64>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_negative_aligned
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi64>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unknown_y
// CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
// CHECK: llvm.cond_br
// CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
// CHECK: llvm.load {{.*}} -> i16
// CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_y
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_shape
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_base
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_pitch
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return

// -----

// -----

// LTS must use per-lane loads instead of the unsupported bitcast shuffle.
#lts_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 32, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#lts_dot = #ttg.dot_op<{opIdx = 0, parent = #lts_dpas, kWidth = 1}>
#lts_rows = #ttg.slice<{dim = 1, parent = #lts_dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.is_lts} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg32_lts
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.load
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: llvm.return
  tt.func public @gather_sg32_lts(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #lts_rows>) -> tensor<32x64xf16, #lts_dot> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<32xi32, #lts_rows>, i32) -> tensor<32x64xf16, #lts_dot>
    tt.return %result : tensor<32x64xf16, #lts_dot>
  }
}

// -----

// SG16: each lane loads one 8-byte address from a 4x16 f16 tile.
#small_dpas = #ttig.dpas<{repeatCount = 4, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [4, 16], B = [16, 16], C = [4, 16]}>
#small_dot = #ttg.dot_op<{opIdx = 0, parent = #small_dpas, kWidth = 1}>
#small_rows = #ttg.slice<{dim = 1, parent = #small_dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_one_address
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_one_address(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<16xi32, #small_rows>) -> tensor<16x16xf16, #small_dot> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c16, %c1] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x16xf16>, tensor<16xi32, #small_rows>, i32) -> tensor<16x16xf16, #small_dot>
    tt.return %result : tensor<16x16xf16, #small_dot>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_i32_addresses
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi32> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_i32_addresses(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<16xi32, #small_rows>) -> tensor<16x16xf16, #small_dot> {
    %c2 = arith.constant 2 : i32
    %c256 = arith.constant 256 : i32
    %c16_i32 = arith.constant 16 : i32
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16_i32], [%c16, %c1] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c2] : (!tt.tensordesc<1x16xf16>, tensor<16xi32, #small_rows>, i32) -> tensor<16x16xf16, #small_dot>
    tt.return %result : tensor<16x16xf16, #small_dot>
  }
}

// -----

// SG16 4x16 blocked layout. Aligned y=0
// uses one i64 address per lane; y=2 forces two i32 addresses per lane.
#small_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
#small_blocked_rows = #ttg.slice<{dim = 1, parent = #small_blocked}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_blocked_4x16
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_blocked_4x16(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<4xi32, #small_blocked_rows>) -> tensor<4x16xf16, #small_blocked> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x16xf16>, tensor<4xi32, #small_blocked_rows>, i32) -> tensor<4x16xf16, #small_blocked>
    tt.return %result : tensor<4x16xf16, #small_blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_blocked_4x16_i32
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi32> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_blocked_4x16_i32(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<4xi32, #small_blocked_rows>) -> tensor<4x16xf16, #small_blocked> {
    %c2 = arith.constant 2 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c2] : (!tt.tensordesc<1x16xf16>, tensor<4xi32, #small_blocked_rows>, i32) -> tensor<4x16xf16, #small_blocked>
    tt.return %result : tensor<4x16xf16, #small_blocked>
  }
}

// -----

// SG16 blocked layout with four rows per thread uses one i64 address per lane.
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#rows = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_sg16_blocked_four_rows
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi64> -> vector<4xi16>
  // CHECK: llvm.return
  tt.func public @gather_sg16_blocked_four_rows(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #rows>) -> tensor<64x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %c4096 = arith.constant 4096 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c4096, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<64xi32, #rows>, i32) -> tensor<64x64xf16, #blocked>
    tt.return %result : tensor<64x64xf16, #blocked>
  }
}

// -----

// Two contiguous f16 values per lane form a packed block-I/O value. Even with
// an aligned descriptor and y = 0, gather uses the per-lane fallback.
#packed = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#packed_rows = #ttg.slice<{dim = 1, parent = #packed}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  tt.func public @gather_packed_fallback(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #packed_rows>) -> tensor<64x64xf16, #packed> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<64xi32, #packed_rows>, i32) -> tensor<64x64xf16, #packed>
    tt.return %result : tensor<64x64xf16, #packed>
  }
}
// CHECK-LABEL: llvm.func spir_kernelcc @gather_packed_fallback
// CHECK: triton_gen.predicated_load {{.*}} -> i32
// CHECK: llvm.return
// PACK-LABEL: llvm.func spir_kernelcc @gather_packed_fallback
// PACK-NOT: triton_gen.sub_group_bitcast_shuffle
// PACK: llvm.return

// -----

// Two rows per thread use 4-byte address chunks for both tile widths.
#issue9130 = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#issue9130_rows = #ttg.slice<{dim = 1, parent = #issue9130}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @gather_issue9130_64
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi32> -> vector<2xi16>
  // CHECK: llvm.return
  tt.func public @gather_issue9130_64(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #issue9130_rows>) -> tensor<64x64xf16, #issue9130> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c64], [%c64_i64, %c1_i64] : <f16>, <1x64xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xf16>, tensor<64xi32, #issue9130_rows>, i32) -> tensor<64x64xf16, #issue9130>
    tt.return %result : tensor<64x64xf16, #issue9130>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @gather_issue9130_256
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<1xi32> -> vector<2xi16>
  // CHECK: llvm.return
  tt.func public @gather_issue9130_256(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #issue9130_rows>) -> tensor<64x256xf16, #issue9130> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c256_i64 = arith.constant 256 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c256_i64, %c1_i64] : <f16>, <1x256xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x256xf16>, tensor<64xi32, #issue9130_rows>, i32) -> tensor<64x256xf16, #issue9130>
    tt.return %result : tensor<64x256xf16, #issue9130>
  }
}

// -----

// SG16 chooses i64 or i32 chunks according to the proven mask alignment.
#mask_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#mask_dot = #ttg.dot_op<{opIdx = 0, parent = #mask_dpas, kWidth = 1}>
#mask_rows = #ttg.slice<{dim = 1, parent = #mask_dot}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg16_mask_aligned
  // MASK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // MASK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
  // MASK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
  // MASK: llvm.return
  tt.func public @gather_sg16_mask_aligned(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #mask_rows>, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<128x64xbf16, #mask_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #mask_rows>, i32) -> tensor<128x64xbf16, #mask_dot>
    tt.return %result : tensor<128x64xbf16, #mask_dot>
  }

  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg16_mask_unaligned_shape
  // MASK-COUNT-4: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // MASK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
  // MASK: llvm.return
  tt.func public @gather_sg16_mask_unaligned_shape(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #mask_rows>, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<128x64xbf16, #mask_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c62 = arith.constant 62 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c62], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #mask_rows>, i32) -> tensor<128x64xbf16, #mask_dot>
    tt.return %result : tensor<128x64xbf16, #mask_dot>
  }

  // MASK-LABEL: llvm.func spir_kernelcc @gather_sg16_mask_unaligned_y
  // MASK-COUNT-4: triton_gen.predicated_load {{.*}} -> vector<1xi32>
  // MASK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
  // MASK: llvm.return
  tt.func public @gather_sg16_mask_unaligned_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<128xi32, #mask_rows>, %y: i32 {tt.divisibility = 2 : i32}) -> tensor<128x64xbf16, #mask_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<128xi32, #mask_rows>, i32) -> tensor<128x64xbf16, #mask_dot>
    tt.return %result : tensor<128x64xbf16, #mask_dot>
  }
}

// -----

#mask_blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mask_slice = #ttg.slice<{dim = 1, parent = #mask_blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  // MASK-LABEL: llvm.func spir_kernelcc @gather_mask_vectorized_fallback
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: triton_gen.predicated_load {{.*}} -> i32
  // MASK: llvm.bitcast {{.*}} : i32 to vector<2xbf16>
  // MASK-NOT: triton_gen.sub_group_bitcast_shuffle
  // MASK: llvm.return
  tt.func public @gather_mask_vectorized_fallback(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<64xi32, #mask_slice>) -> tensor<64x128xbf16, #mask_blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %c126 = arith.constant 126 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c126], [%c128, %c1] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #mask_slice>, i32) -> tensor<64x128xbf16, #mask_blocked>
    tt.return %result : tensor<64x128xbf16, #mask_blocked>
  }
}

// -----

// The fast path selects an address width whose chunks are entirely in or out
// of bounds. The row and column predicates remain on the per-lane loads.
#fast_dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#fast_dot = #ttg.dot_op<{opIdx = 0, parent = #fast_dpas, kWidth = 1}>
#fast_x = #ttg.slice<{dim = 1, parent = #fast_dot}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func public @gather_aligned(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>, %cols: i32 {tt.divisibility = 16 : i32}, %y: i32 {tt.divisibility = 4 : i32}) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %cols], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_negative_aligned(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %y = arith.constant -16 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unknown_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>, %y: i32) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %y] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_y(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i32
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c6] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_shape(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c62 = arith.constant 62 : i32
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c62], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_base(%base: !tt.ptr<bf16> {tt.divisibility = 4 : i32}, %rows: tensor<32xi32, #fast_x>) -> tensor<32x64xbf16, #fast_dot> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%c64, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }

  tt.func public @gather_unaligned_pitch(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %rows: tensor<32xi32, #fast_x>, %pitch: i64 {tt.divisibility = 2 : i32}) -> tensor<32x64xbf16, #fast_dot> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i32
    %desc = tt.make_tensor_descriptor %base, [%c256, %c256], [%pitch, %c1] : <bf16>, <1x64xbf16>
    %r = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x64xbf16>, tensor<32xi32, #fast_x>, i32) -> tensor<32x64xbf16, #fast_dot>
    tt.return %r : tensor<32x64xbf16, #fast_dot>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @gather_aligned
// CHECK: llvm.icmp "ult"
// CHECK: llvm.icmp "ult"
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi64>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_negative_aligned
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi64>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unknown_y
// CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
// CHECK: llvm.cond_br
// CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
// CHECK: llvm.load {{.*}} -> i16
// CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_y
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_shape
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_base
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return
// CHECK-LABEL: llvm.func spir_kernelcc @gather_unaligned_pitch
// CHECK: llvm.cond_br
// CHECK: llvm.load {{.*}} -> vector<1xi32>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<4xi32> -> vector<8xi16>
// CHECK: llvm.return

// -----

// ttig.descriptor_gather lowers to one load per `vec` registers that are adjacent
// columns of one row, predicated on the chunk's row and first column (vec divides
// shape[1] and is aligned with y). With ttig.support_predicated_io the loads are
// triton_gen.predicated_load; otherwise a branch with a zero default.

// Test 1: per element (y alignment unprovable), no predicated IO, i16 offsets.
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func public @per_element(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: tensor<8xi16, #slice_x>, %arg2: i32) -> tensor<8x16xf16, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c256_i32 = arith.constant 256 : i32
    %c16_i64 = arith.constant 16 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c256_i32, %c256_i32], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%arg1, %arg2] : (!tt.tensordesc<1x16xf16>, tensor<8xi16, #slice_x>, i32) -> tensor<8x16xf16, #blocked>
    tt.return %result : tensor<8x16xf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @per_element
// CHECK:     %[[X64:.*]] = llvm.sext %{{.*}} : i16 to i64
// COM: The shape is zero-extended, as in the pointer expansion, so LLVM keeps the check in i64.
// CHECK-NEXT: %[[SHAPE32:.*]] = llvm.trunc %{{.*}} : i64 to i32
// CHECK-NEXT: %[[SHAPE:.*]] = llvm.zext %[[SHAPE32]] : i32 to i64
// CHECK-NEXT: %[[ROW_OK:.*]] = llvm.icmp "ult" %[[X64]], %[[SHAPE]] : i64
// CHECK:     %[[COL_OK:.*]] = llvm.icmp "ult" %{{.*}}, %{{.*}} : i64
// CHECK:     %[[PRED:.*]] = llvm.and %[[ROW_OK]], %[[COL_OK]] : i1
// CHECK:     %[[ZERO:.*]] = llvm.mlir.zero : i16
// CHECK:     llvm.cond_br %[[PRED]], ^{{.*}}, ^{{.*}}(%[[ZERO]] : i16)
// CHECK:     llvm.load %{{.*}} : !llvm.ptr<1> -> i16
// CHECK-COUNT-3: llvm.load %{{.*}} : !llvm.ptr<1> -> i16
// CHECK-NOT: triton_gen.predicated_load

// -----

// Test 2: vectorized + predicated IO (coalesced vLLM layout).
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @vectorized_predicated(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>) -> tensor<64x128xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c128_i32], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @vectorized_predicated
// CHECK:     %[[ZERO:.*]] = llvm.mlir.zero : vector<4xi32>
// CHECK-COUNT-8: triton_gen.predicated_load %{{.*}}, %{{.*}}, %[[ZERO]] {cache_control = Default} : (!llvm.ptr<1>, i1, vector<4xi32>) -> vector<4xi32>
// CHECK-NOT: triton_gen.predicated_load
// CHECK:     llvm.return
// NOBR-LABEL: llvm.func spir_kernelcc @vectorized_predicated
// NOBR-NOT: llvm.cond_br
// NOBR: llvm.return

// -----

// Test 3: vectorized, no predicated IO -> predicated block with a zero vector.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @vectorized_branch(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>) -> tensor<64x128xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c128_i32], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @vectorized_branch
// CHECK:     %[[ZERO:.*]] = llvm.mlir.zero : vector<4xi32>
// CHECK:     llvm.cond_br %{{.*}}, ^{{.*}}, ^{{.*}}(%[[ZERO]] : vector<4xi32>)
// CHECK:     llvm.load %{{.*}} : !llvm.ptr<1> -> vector<4xi32>
// CHECK-NOT: triton_gen.predicated_load

// -----

// A runtime column offset with known divisibility retains vectorized loads.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @aligned_runtime_y(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>, %y: i32 {tt.divisibility = 16 : i32}) -> tensor<64x128xbf16, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c256_i32 = arith.constant 256 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %y] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @aligned_runtime_y
// CHECK-COUNT-8: triton_gen.predicated_load {{.*}} -> vector<4xi32>
// CHECK-NOT: triton_gen.predicated_load

// -----

// A runtime column offset with known divisibility retains vectorized loads.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @aligned_runtime_y(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>, %y: i32 {tt.divisibility = 16 : i32}) -> tensor<64x128xbf16, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c256_i32 = arith.constant 256 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c256_i32, %c128_i32], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %y] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @aligned_runtime_y
// CHECK-COUNT-8: triton_gen.predicated_load {{.*}} -> vector<4xi32>
// CHECK-NOT: triton_gen.predicated_load

// -----

// Test 4: base divisibility 4 bytes caps vec at 2 bf16.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @base_alignment_caps_vec(%arg0: !tt.ptr<bf16> {tt.divisibility = 4 : i32}, %arg1: tensor<64xi32, #slice_x>) -> tensor<64x128xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c128_i32], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @base_alignment_caps_vec
// CHECK-COUNT-32: triton_gen.predicated_load {{.*}} -> i32
// CHECK-NOT: triton_gen.predicated_load

// -----

// Test 5: shape[1] = 12 (divisibility 4) caps vec at 4 bf16.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @shape_caps_vec(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>) -> tensor<64x128xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c12_i32 = arith.constant 12 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c12_i32], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @shape_caps_vec
// CHECK-COUNT-16: triton_gen.predicated_load {{.*}} -> vector<2xi32>
// CHECK-NOT: triton_gen.predicated_load

// -----

// Test 5a: a shape[1] hint of 12 proves 4 bf16 (its power-of-two divisor), not 8.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @shape_hint_caps_vec(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>, %arg2: i32 {tt.divisibility = 12 : i32}) -> tensor<64x128xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c4096_i32, %arg2], [%c128_i64, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @shape_hint_caps_vec
// CHECK-COUNT-16: triton_gen.predicated_load {{.*}} -> vector<2xi32>
// CHECK-NOT: triton_gen.predicated_load

// -----

// Test 5b: base and row-pitch hints of 24 bytes prove 4 bf16, not 8.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @pitch_hint_caps_vec(%arg0: !tt.ptr<bf16> {tt.divisibility = 24 : i32}, %arg1: tensor<64xi32, #slice_x>, %arg2: i64 {tt.divisibility = 12 : i32}) -> tensor<64x128xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c128_i32 = arith.constant 128 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c128_i32], [%arg2, %c1_i64] : <bf16>, <1x128xbf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xbf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xbf16, #blocked>
    tt.return %result : tensor<64x128xbf16, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @pitch_hint_caps_vec
// CHECK-COUNT-16: triton_gen.predicated_load {{.*}} -> vector<2xi32>
// CHECK-NOT: triton_gen.predicated_load

// -----

// Test 6: broadcast registers. A zero register basis gives 16 logical registers
// with 8 unique values: each canonical register is loaded once, and the result
// struct holds the unique values only.
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [0, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8]], warp = [], block = []}>
#slice_x = #ttg.slice<{dim = 1, parent = #linear}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  tt.func public @broadcast_registers(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: tensor<8xi32, #slice_x>) -> tensor<8x16xf16, #linear> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c256_i32 = arith.constant 256 : i32
    %c16_i64 = arith.constant 16 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c256_i32, %c256_i32], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x16xf16>, tensor<8xi32, #slice_x>, i32) -> tensor<8x16xf16, #linear>
    tt.return %result : tensor<8x16xf16, #linear>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @broadcast_registers
// CHECK-COUNT-8: triton_gen.predicated_load {{.*}} -> i16
// CHECK-NOT: triton_gen.predicated_load
// CHECK:     llvm.return %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16)>

// -----

// Contiguous columns plus a zero register basis use vectorized per-lane loads.
// The return struct contains only the 16 unique values, not 32 logical registers.
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
#slice_x = #ttg.slice<{dim = 1, parent = #linear}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @broadcast_registers_columns
  // CHECK-NOT: triton_gen.sub_group_bitcast_shuffle
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<4xi32>
  // CHECK: triton_gen.predicated_load {{.*}} -> vector<4xi32>
  // CHECK-NOT: triton_gen.predicated_load
  // CHECK: llvm.return %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
  tt.func public @broadcast_registers_columns(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %rows: tensor<16xi32, #slice_x>) -> tensor<16x16xf16, #linear> {
    %c0 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i32
    %c16 = arith.constant 16 : i32
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %base, [%c256, %c16], [%c16_i64, %c1_i64] : <f16>, <1x16xf16>
    %result = ttig.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<1x16xf16>, tensor<16xi32, #slice_x>, i32) -> tensor<16x16xf16, #linear>
    tt.return %result : tensor<16x16xf16, #linear>
  }
}

// -----

// Test 7: this DPAS dot-operand layout uses two addresses per lane.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#slice_x = #ttg.slice<{dim = 1, parent = #dot0}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  tt.func public @dot_operand(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>) -> tensor<64x32xf16, #dot0> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c256_i32 = arith.constant 256 : i32
    %c32_i64 = arith.constant 32 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c256_i32, %c256_i32], [%c32_i64, %c1_i64] : <f16>, <1x32xf16>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x32xf16>, tensor<64xi32, #slice_x>, i32) -> tensor<64x32xf16, #dot0>
    tt.return %result : tensor<64x32xf16, #dot0>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @dot_operand
// CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
// CHECK: triton_gen.predicated_load {{.*}} -> vector<1xi64>
// CHECK: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
// CHECK-COUNT-3: triton_gen.sub_group_bitcast_shuffle {{.*}} : vector<2xi64> -> vector<8xi16>
// CHECK-NOT: triton_gen.predicated_load
// CHECK: llvm.return
// NOBR-LABEL: llvm.func spir_kernelcc @dot_operand
// NOBR-NOT: llvm.cond_br
// NOBR: llvm.return

// -----

// Test 8: the native f8E4M3FN tile unpacks i32 words into i8 registers; a runtime y loads one i8 per element.
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice_x = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_predicated_io} {
  tt.func public @fp8_vectorized(%arg0: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>) -> tensor<64x128xf8E4M3FN, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c128_i32, %c128_i32], [%c128_i64, %c1_i64] : <f8E4M3FN>, <1x128xf8E4M3FN>
    %result = ttig.descriptor_gather %desc[%arg1, %c0_i32] : (!tt.tensordesc<1x128xf8E4M3FN>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xf8E4M3FN, #blocked>
    tt.return %result : tensor<64x128xf8E4M3FN, #blocked>
  }
  tt.func public @fp8_per_element(%arg0: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}, %arg1: tensor<64xi32, #slice_x>, %arg2: i32) -> tensor<64x128xf8E4M3FN, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%c128_i32, %c128_i32], [%c128_i64, %c1_i64] : <f8E4M3FN>, <1x128xf8E4M3FN>
    %result = ttig.descriptor_gather %desc[%arg1, %arg2] : (!tt.tensordesc<1x128xf8E4M3FN>, tensor<64xi32, #slice_x>, i32) -> tensor<64x128xf8E4M3FN, #blocked>
    tt.return %result : tensor<64x128xf8E4M3FN, #blocked>
  }
}

// CHECK-LABEL: llvm.func spir_kernelcc @fp8_vectorized
// CHECK:      %[[ZERO:.*]] = llvm.mlir.zero : vector<4xi32>
// CHECK:      %[[WORDS:.*]] = triton_gen.predicated_load %{{.*}}, %{{.*}}, %[[ZERO]] {{.*}} -> vector<4xi32>
// CHECK-NEXT: %[[BYTES:.*]] = llvm.bitcast %[[WORDS]] : vector<4xi32> to vector<16xi8>
// CHECK:      %[[I1:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[B1:.*]] = llvm.extractelement %[[BYTES]][%[[I1]] : i32] : vector<16xi8>
// CHECK-COUNT-3: triton_gen.predicated_load %{{.*}}, %{{.*}}, %[[ZERO]] {{.*}} -> vector<4xi32>
// CHECK-NOT: triton_gen.predicated_load
// CHECK:      llvm.insertvalue %[[B1]], %{{.*}}[1] : !llvm.struct<(i8,

// CHECK-LABEL: llvm.func spir_kernelcc @fp8_per_element
// CHECK:     %[[ZERO:.*]] = llvm.mlir.zero : i8
// CHECK-COUNT-64: triton_gen.predicated_load %{{.*}}, %{{.*}}, %[[ZERO]] {{.*}} -> i8
// CHECK-NOT: triton_gen.predicated_load
