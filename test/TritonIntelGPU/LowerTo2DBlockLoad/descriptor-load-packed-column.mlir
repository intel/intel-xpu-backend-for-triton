// RUN: env TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD=0 triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @i8_d64_column_4
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @i8_d64_column_4(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x32xi8, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %d = tt.make_tensor_descriptor %src, [%c32_i32, %c64_i32], [%c64_i64, %c1_i64] : <i8>, <32x32xsi8>
    %0 = tt.descriptor_load %d[%c0_i32, %c4_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x32xsi8> -> tensor<32x32xi8, #blocked>
    tt.return %0 : tensor<32x32xi8, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 4 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @cri_d64_batch4
  // CHECK: ttig.2d_block_load
  tt.func @cri_d64_batch4(%src: !tt.ptr<f32> {tt.divisibility = 4 : i32}) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2049 = arith.constant 2049 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%s2049, %s64, %s1] : <f32>, <1x32x8xf32>
    %v = tt.descriptor_load %d[%c1, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @cri_d64_odd_column
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @cri_d64_odd_column(%src: !tt.ptr<f32> {tt.divisibility = 4 : i32}) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %d = tt.make_tensor_descriptor %src, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
    %v = tt.descriptor_load %d[%c0, %c1] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }
}

// -----

#batch = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [1, 8, 4], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @f32_d64_retained_batch4
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @f32_d64_retained_batch4(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<2x32x8xf32, #batch> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2049 = arith.constant 2049 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%s2049, %s64, %s1] : <f32>, <2x32x8xf32>
    %v = tt.descriptor_load %d[%c0, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<2x32x8xf32> -> tensor<2x32x8xf32, #batch>
    tt.return %v : tensor<2x32x8xf32, #batch>
  }

  // CHECK-LABEL: tt.func @f32_d64_retained_batch8
  // CHECK: ttig.2d_block_load
  tt.func @f32_d64_retained_batch8(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<2x32x8xf32, #batch> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2050 = arith.constant 2050 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%s2050, %s64, %s1] : <f32>, <2x32x8xf32>
    %v = tt.descriptor_load %d[%c0, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<2x32x8xf32> -> tensor<2x32x8xf32, #batch>
    tt.return %v : tensor<2x32x8xf32, #batch>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @i8_d64_column_8
  // CHECK: ttig.2d_block_load
  // CHECK-NOT: tt.descriptor_load
  tt.func @i8_d64_column_8(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x32xi8, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %d = tt.make_tensor_descriptor %src, [%c32_i32, %c64_i32], [%c64_i64, %c1_i64] : <i8>, <32x32xsi8>
    %0 = tt.descriptor_load %d[%c0_i32, %c8_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x32xsi8> -> tensor<32x32xi8, #blocked>
    tt.return %0 : tensor<32x32xi8, #blocked>
  }

  // CHECK-LABEL: tt.func @i8_d64_runtime_column_div4
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @i8_d64_runtime_column_div4(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %col: i32 {tt.divisibility = 4 : i32}) -> tensor<32x32xi8, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %d = tt.make_tensor_descriptor %src, [%c32_i32, %c64_i32], [%c64_i64, %c1_i64] : <i8>, <32x32xsi8>
    %0 = tt.descriptor_load %d[%c0_i32, %col] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x32xsi8> -> tensor<32x32xi8, #blocked>
    tt.return %0 : tensor<32x32xi8, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @i8_d32_column_4
  // CHECK: ttig.2d_block_load
  // CHECK-NOT: tt.descriptor_load
  tt.func @i8_d32_column_4(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x16xi8, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %d = tt.make_tensor_descriptor %src, [%c32_i32, %c64_i32], [%c64_i64, %c1_i64] : <i8>, <32x16xsi8>
    %0 = tt.descriptor_load %d[%c0_i32, %c4_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x16xsi8> -> tensor<32x16xi8, #blocked>
    tt.return %0 : tensor<32x16xi8, #blocked>
  }

  // CHECK-LABEL: tt.func @i8_d32_column_2
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @i8_d32_column_2(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x16xi8, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%n32, %n64], [%s64, %s1] : <i8>, <32x16xsi8>
    %v = tt.descriptor_load %d[%c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x16xsi8> -> tensor<32x16xi8, #blocked>
    tt.return %v : tensor<32x16xi8, #blocked>
  }

  // CHECK-LABEL: tt.func @i8_d32_base4
  // CHECK: ttig.2d_block_load
  tt.func @i8_d32_base4(%src: !tt.ptr<i8> {tt.divisibility = 4 : i32}) -> tensor<32x16xi8, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %d = tt.make_tensor_descriptor %src, [%n32, %n64], [%s64, %s1] : <i8>, <32x16xsi8>
    %v = tt.descriptor_load %d[%c0, %c4] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x16xsi8> -> tensor<32x16xi8, #blocked>
    tt.return %v : tensor<32x16xi8, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @f32_d64_if_mixed_base_alignment
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @f32_d64_if_mixed_base_alignment(%bad: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %good: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<32x8xf32>) {
      %d = tt.make_tensor_descriptor %bad, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
      scf.yield %d : !tt.tensordesc<32x8xf32>
    } else {
      %d = tt.make_tensor_descriptor %good, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
      scf.yield %d : !tt.tensordesc<32x8xf32>
    }
    %v = tt.descriptor_load %desc[%c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_if_aligned_bases
  // CHECK: ttig.2d_block_load
  tt.func @f32_d64_if_aligned_bases(%a: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %desc = scf.if %cond -> (!tt.tensordesc<32x8xf32>) {
      %d = tt.make_tensor_descriptor %a, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
      scf.yield %d : !tt.tensordesc<32x8xf32>
    } else {
      %d = tt.make_tensor_descriptor %b, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
      scf.yield %d : !tt.tensordesc<32x8xf32>
    }
    %v = tt.descriptor_load %desc[%c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_shifted_column
  // CHECK: ttig.2d_block_load
  tt.func @f32_d64_shifted_column(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #blocked> {
    %pid = tt.get_program_id x : i32
    %shift = arith.constant 3 : i32
    %col = arith.shli %pid, %shift : i32
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %d = tt.make_tensor_descriptor %src, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
    %v = tt.descriptor_load %d[%c0, %col] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_column_1
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @f32_d64_column_1(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %d = tt.make_tensor_descriptor %src, [%c32_i32, %c64_i32], [%c64_i64, %c1_i64] : <f32>, <32x8xf32>
    %0 = tt.descriptor_load %d[%c0_i32, %c1_i32] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %0 : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_base4
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @f32_d64_base4(%src: !tt.ptr<f32> {tt.divisibility = 4 : i32}) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
    %v = tt.descriptor_load %d[%c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_base8
  // CHECK: ttig.2d_block_load
  tt.func @f32_d64_base8(%src: !tt.ptr<f32> {tt.divisibility = 8 : i32}) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%n32, %n64], [%s64, %s1] : <f32>, <32x8xf32>
    %v = tt.descriptor_load %d[%c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_batch
  // CHECK-NOT: ttig.2d_block_load
  // CHECK: tt.load
  tt.func @f32_d64_batch(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2049 = arith.constant 2049 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%s2049, %s64, %s1] : <f32>, <1x32x8xf32>
    %v = tt.descriptor_load %d[%c1, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_even_batch_index
  // CHECK: ttig.2d_block_load
  tt.func @f32_d64_even_batch_index(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %batch: i32 {tt.divisibility = 2 : i32}) -> tensor<32x8xf32, #blocked> {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %s2049 = arith.constant 2049 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%s2049, %s64, %s1] : <f32>, <1x32x8xf32>
    %v = tt.descriptor_load %d[%batch, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return %v : tensor<32x8xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @f32_d64_runtime_batch_stride
  tt.func @f32_d64_runtime_batch_stride(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %stride: i64, %aligned_stride: i64 {tt.divisibility = 2 : i32}) {
    %s1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i64
    %n64 = arith.constant 64 : i32
    %n32 = arith.constant 32 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %d = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%stride, %s64, %s1] : <f32>, <1x32x8xf32>
    // CHECK-NOT: ttig.2d_block_load
    // CHECK: tt.load
    %a = tt.descriptor_load %d[%c1, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #blocked>
    %aligned = tt.make_tensor_descriptor %src, [%c2, %n32, %n64], [%aligned_stride, %s64, %s1] : <f32>, <1x32x8xf32>
    // CHECK: ttig.2d_block_load
    %b = tt.descriptor_load %aligned[%c1, %c0, %c2] {ttig.desc_padding = 1 : i32, ttig.block_io = "row_major"} : !tt.tensordesc<1x32x8xf32> -> tensor<32x8xf32, #blocked>
    tt.return
  }
}
