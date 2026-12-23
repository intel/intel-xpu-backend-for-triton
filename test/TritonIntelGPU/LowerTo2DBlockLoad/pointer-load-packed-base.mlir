// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s
// RUN: sed 's/ttig.2d_block_io_base_alignment = 64/ttig.2d_block_io_base_alignment = 4/g' %s | triton-opt -split-input-file --tritonintelgpu-lower-to-2d-block-load | FileCheck %s --check-prefix=CRI

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @i8_d64_ptr_base_plus_4
  // CHECK-NOT: ttig.2d_block_load_from_ptr
  // CHECK: tt.load
  // CRI-LABEL: tt.func @i8_d64_ptr_base_plus_4
  // CRI: ttig.2d_block_load_from_ptr
  tt.func @i8_d64_ptr_base_plus_4(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x32xi8, #blocked> {
    %cst = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %c4_i32 = arith.constant 4 : i32
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r_1 = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %c_2 = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %4 = tt.broadcast %c_2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %6 = tt.addptr %src, %c4_i32 : !tt.ptr<i8>, i32
    %7 = arith.muli %r_1, %cst : tensor<32x1xi32, #blocked>
    %8 = tt.splat %6 : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<32x1x!tt.ptr<i8>, #blocked>, tensor<32x1xi32, #blocked>
    %10 = tt.broadcast %9 : tensor<32x1x!tt.ptr<i8>, #blocked> -> tensor<32x32x!tt.ptr<i8>, #blocked>
    %11 = tt.addptr %10, %4 : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
    %12 = tt.load %11 {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i8>, #blocked>
    tt.return %12 : tensor<32x32xi8, #blocked>
  }

  // CHECK-LABEL: tt.func @i8_d64_ptr_base_plus_8
  // CHECK: ttig.2d_block_load_from_ptr
  // CHECK-NOT: tt.load
  tt.func @i8_d64_ptr_base_plus_8(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x32xi8, #blocked> {
    %cst = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %c8_i32 = arith.constant 8 : i32
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r_1 = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %c_2 = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %4 = tt.broadcast %c_2 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %6 = tt.addptr %src, %c8_i32 : !tt.ptr<i8>, i32
    %7 = arith.muli %r_1, %cst : tensor<32x1xi32, #blocked>
    %8 = tt.splat %6 : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<32x1x!tt.ptr<i8>, #blocked>, tensor<32x1xi32, #blocked>
    %10 = tt.broadcast %9 : tensor<32x1x!tt.ptr<i8>, #blocked> -> tensor<32x32x!tt.ptr<i8>, #blocked>
    %11 = tt.addptr %10, %4 : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
    %12 = tt.load %11 {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i8>, #blocked>
    tt.return %12 : tensor<32x32xi8, #blocked>
  }

  // CHECK-LABEL: tt.func @i8_d64_column_clamp_alignment
  // CRI-LABEL: tt.func @i8_d64_column_clamp_alignment
  tt.func @i8_d64_column_clamp_alignment(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %bound4: i32 {tt.divisibility = 4 : i32}, %bound8: i32 {tt.divisibility = 8 : i32}) {
    %stride = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %zero = arith.constant dense<0> : tensor<32x32xi8, #blocked>
    %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %rowoff = arith.muli %row, %stride : tensor<32x1xi32, #blocked>
    %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %col = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rb = tt.broadcast %rowoff : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %col : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %src : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #blocked>
    %ptr = tt.addptr %base, %off : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
    %b4 = tt.splat %bound4 : i32 -> tensor<1x32xi32, #blocked>
    %b8 = tt.splat %bound8 : i32 -> tensor<1x32xi32, #blocked>
    %cmp4 = arith.cmpi slt, %col, %b4 : tensor<1x32xi32, #blocked>
    %cmp8 = arith.cmpi slt, %col, %b8 : tensor<1x32xi32, #blocked>
    %mask4 = tt.broadcast %cmp4 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %mask8 = tt.broadcast %cmp8 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    // CHECK: tt.load
    // CRI: tt.load
    %a = tt.load %ptr, %mask4, %zero {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i8>, #blocked>
    // CHECK: ttig.2d_block_load_from_ptr
    // CHECK-SAME: ttig.block_io_runtime_col_limit
    // CRI: ttig.2d_block_load_from_ptr
    // CRI-SAME: ttig.block_io_runtime_col_limit
    %b = tt.load %ptr, %mask8, %zero {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i8>, #blocked>
    tt.return
  }

  // CHECK-LABEL: tt.func @i8_d64_column_clamp_base_alignment
  // CRI-LABEL: tt.func @i8_d64_column_clamp_base_alignment
  tt.func @i8_d64_column_clamp_base_alignment(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 8 : i32}, %off4: i32 {tt.divisibility = 4 : i32}, %off8: i32 {tt.divisibility = 8 : i32}) {
    %stride = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %zero = arith.constant dense<0> : tensor<32x32xi8, #blocked>
    %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %row = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %rowoff = arith.muli %row, %stride : tensor<32x1xi32, #blocked>
    %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %col = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %rb = tt.broadcast %rowoff : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %cb = tt.broadcast %col : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x32xi32, #blocked>
    %base = tt.splat %src : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #blocked>
    %ptr = tt.addptr %base, %off : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
    %b = tt.splat %bound : i32 -> tensor<1x32xi32, #blocked>
    %o4 = tt.splat %off4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %o8 = tt.splat %off8 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %c4 = arith.addi %c, %o4 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %c8 = arith.addi %c, %o8 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %col4 = tt.expand_dims %c4 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %col8 = tt.expand_dims %c8 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %cmp4 = arith.cmpi slt, %col4, %b : tensor<1x32xi32, #blocked>
    %cmp8 = arith.cmpi slt, %col8, %b : tensor<1x32xi32, #blocked>
    %mask4 = tt.broadcast %cmp4 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %mask8 = tt.broadcast %cmp8 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    // CHECK: tt.load
    // CRI: tt.load
    %a = tt.load %ptr, %mask4, %zero {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i8>, #blocked>
    // CHECK: ttig.2d_block_load_from_ptr
    // CHECK-SAME: ttig.block_io_runtime_col_limit
    // CRI: ttig.2d_block_load_from_ptr
    // CRI-SAME: ttig.block_io_runtime_col_limit
    %bval = tt.load %ptr, %mask8, %zero {ttig.block_io = "row_major"} : tensor<32x32x!tt.ptr<i8>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @i8_d32_ptr_base_plus_4
  // CHECK: ttig.2d_block_load_from_ptr
  // CHECK-NOT: tt.load
  tt.func @i8_d32_ptr_base_plus_4(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<32x16xi8, #blocked> {
    %cst = arith.constant dense<64> : tensor<32x1xi32, #blocked>
    %c4_i32 = arith.constant 4 : i32
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r_1 = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %c_2 = tt.expand_dims %c {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %4 = tt.broadcast %c_2 : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %6 = tt.addptr %src, %c4_i32 : !tt.ptr<i8>, i32
    %7 = arith.muli %r_1, %cst : tensor<32x1xi32, #blocked>
    %8 = tt.splat %6 : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<32x1x!tt.ptr<i8>, #blocked>, tensor<32x1xi32, #blocked>
    %10 = tt.broadcast %9 : tensor<32x1x!tt.ptr<i8>, #blocked> -> tensor<32x16x!tt.ptr<i8>, #blocked>
    %11 = tt.addptr %10, %4 : tensor<32x16x!tt.ptr<i8>, #blocked>, tensor<32x16xi32, #blocked>
    %12 = tt.load %11 {ttig.block_io = "row_major"} : tensor<32x16x!tt.ptr<i8>, #blocked>
    tt.return %12 : tensor<32x16xi8, #blocked>
  }
}
