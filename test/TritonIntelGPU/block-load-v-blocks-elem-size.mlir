// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// COM: A 2D block load reads at most 2 blocks of 32-bit and 1 block of 64-bit
// COM: elements. With 4 lanes along the contiguous dim, a block row is 16 bytes
// COM: of 32-bit or 32 bytes of 64-bit elements, so the 64-byte row limit alone
// COM: would allow 4 or 2 blocks. Packed elements count at their packed size.

// COM: f32, row major: 32-bit elements, 2 blocks.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_f32_row_major
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 4, tile_height = 8, v_blocks = 2, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_f32_row_major(%in: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x32xf32, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<32x1xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return %v : tensor<32x32xf32, #blocked>
  }
}

// -----

// COM: bf16 packed in pairs: 32-bit elements, 2 blocks.
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_bf16_packed_to_32_bits
  // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 4, tile_height = 8, v_blocks = 2, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_bf16_packed_to_32_bits(%in: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) -> tensor<32x32xbf16, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<32x1xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<bf16> -> tensor<32x32x!tt.ptr<bf16>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<bf16>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<bf16>, #blocked>
    tt.return %v : tensor<32x32xbf16, #blocked>
  }
}

// -----

// COM: 16 lanes per warp: 32-bit elements, 2 blocks.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_f32_16_lanes
  // CHECK-COUNT-8: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 4, tile_height = 4, v_blocks = 2, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_f32_16_lanes(%in: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x32xf32, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<32x1xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return %v : tensor<32x32xf32, #blocked>
  }
}

// -----

// COM: f32 packed in pairs: 64-bit elements, 1 block.
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_f32_packed_to_64_bits
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 64, tile_width = 4, tile_height = 8, v_blocks = 1, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_f32_packed_to_64_bits(%in: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x32xf32, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<32x1xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return %v : tensor<32x32xf32, #blocked>
  }
}

// -----

// COM: i64: 64-bit elements, 1 block.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_i64_row_major
  // CHECK-COUNT-8: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 64, tile_width = 4, tile_height = 8, v_blocks = 1, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_i64_row_major(%in: !tt.ptr<i64> {tt.divisibility = 16 : i32}) -> tensor<32x32xi64, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<32x1xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<i64> -> tensor<32x32x!tt.ptr<i64>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<i64>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i64>, #blocked>
    tt.return %v : tensor<32x32xi64, #blocked>
  }
}

// -----

// COM: Column major, f32 packed in pairs along the columns (the layout in
// COM: issue #9083): 64-bit elements, 1 block.
#blocked = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_f32_column_major_packed_to_64_bits
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 64, tile_width = 4, tile_height = 8, v_blocks = 1, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_f32_column_major_packed_to_64_bits(%in: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<32x32xf32, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<1x32xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %cols = arith.muli %j2, %pitch : tensor<1x32xi32, #blocked>
    %rb = tt.broadcast %i2 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %cols : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "column_major"} : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return %v : tensor<32x32xf32, #blocked>
  }
}

// -----

// COM: f16 keeps 4 blocks: only 32-bit and 64-bit elements are limited.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_f16_keeps_four_blocks
  // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 4, tile_height = 8, v_blocks = 4, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_f16_keeps_four_blocks(%in: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<32x32xf16, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<32x1xi32, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %j = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<32x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<32x32xf16, #blocked>
  }
}

// -----

// COM: Descriptor load, f32: 32-bit elements, 2 blocks.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @descriptor_load_f32
  // CHECK-COUNT-4: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, tile_width = 4, tile_height = 8, v_blocks = 2, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @descriptor_load_f32(%ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %rows: i32, %cols: i32, %pitch: i64, %x: i32, %y: i32) -> tensor<32x32xf32, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %ptr, [%rows, %cols], [%pitch, %c1_i64] : <f32>, <32x32xf32>
    %v = tt.descriptor_load %desc[%x, %y] {ttig.block_io = "row_major"} : !tt.tensordesc<32x32xf32> -> tensor<32x32xf32, #blocked>
    tt.return %v : tensor<32x32xf32, #blocked>
  }
}

// -----

// COM: Descriptor load, i64: 64-bit elements, 1 block.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @descriptor_load_i64
  // CHECK-COUNT-8: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 64, tile_width = 4, tile_height = 8, v_blocks = 1, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @descriptor_load_i64(%ptr: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %rows: i32, %cols: i32, %pitch: i64, %x: i32, %y: i32) -> tensor<32x32xi64, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %ptr, [%rows, %cols], [%pitch, %c1_i64] : <i64>, <32x32xi64>
    %v = tt.descriptor_load %desc[%x, %y] {ttig.block_io = "row_major"} : !tt.tensordesc<32x32xi64> -> tensor<32x32xi64, #blocked>
    tt.return %v : tensor<32x32xi64, #blocked>
  }
}

// -----

// COM: f16, 16 lanes along the contiguous dim: a block row is 32 bytes, and
// COM: getBlockIOTileSize finds 4 blocks along the row. Only the 64-byte row
// COM: limit caps them, at 2 blocks.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @load_f16_row_limit
  // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 16, tile_width = 16, tile_height = 8, v_blocks = 2, transpose = false
  // CHECK-NOT: triton_gen.2Dblockload
  tt.func public @load_f16_row_limit(%in: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<8x64xf16, #blocked> {
    %pitch = arith.constant dense<3000> : tensor<8x1xi32, #blocked>
    %i = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %i2 = tt.expand_dims %i {axis = 1 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<8x1xi32, #blocked>
    %j = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %j2 = tt.expand_dims %j {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %rows = arith.muli %i2, %pitch : tensor<8x1xi32, #blocked>
    %rb = tt.broadcast %rows : tensor<8x1xi32, #blocked> -> tensor<8x64xi32, #blocked>
    %cb = tt.broadcast %j2 : tensor<1x64xi32, #blocked> -> tensor<8x64xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<8x64xi32, #blocked>
    %base = tt.splat %in : !tt.ptr<f16> -> tensor<8x64x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %base, %off : tensor<8x64x!tt.ptr<f16>, #blocked>, tensor<8x64xi32, #blocked>
    %v = tt.load %ptrs {ttig.block_io = "row_major"} : tensor<8x64x!tt.ptr<f16>, #blocked>
    tt.return %v : tensor<8x64xf16, #blocked>
  }
}
