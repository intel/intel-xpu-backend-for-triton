// RUN: triton-opt %s -split-input-file --tritonintelgpu-remove-layout-conversions | FileCheck %s

// COM: Issue #9092: the store wants the fp8 tile in a layout (sizePerThread=[1,16], threadsPerWarp=[4,8])
// COM: that 2D block IO cannot load. Cloning the descriptor load into it would lower to a gather and load
// COM: the tile twice. Instead the slice is moved to the store layout: one load, in the store layout, no
// COM: tile convert; only the 32 row maxima are converted back for the pointer store.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io, ttig.min_sg_size = 16 : i32} {
  tt.func public @k(%q: !tt.tensordesc<32x128xbf16>, %o: !tt.tensordesc<32x128xf8E4M3FN>, %w_ptrs: tensor<32x!tt.ptr<f32>, #blocked1>) {
    %c0 = arith.constant 0 : i32
    %x = tt.descriptor_load %q[%c0, %c0] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xbf16> -> tensor<32x128xbf16, #blocked>
    %xf = arith.extf %x : tensor<32x128xbf16, #blocked> to tensor<32x128xf32, #blocked>
    %abs = math.absf %xf : tensor<32x128xf32, #blocked>
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<32x128xf32, #blocked>) -> tensor<32xf32, #slice>
    %e = tt.expand_dims %max {axis = 1 : i32} : tensor<32xf32, #slice> -> tensor<32x1xf32, #blocked>
    %bc = tt.broadcast %e : tensor<32x1xf32, #blocked> -> tensor<32x128xf32, #blocked>
    %div = arith.divf %xf, %bc : tensor<32x128xf32, #blocked>
    %q8 = tt.fp_to_fp %div, rounding = rtne : tensor<32x128xf32, #blocked> -> tensor<32x128xf8E4M3FN, #blocked>
    %cvt = ttg.convert_layout %q8 : tensor<32x128xf8E4M3FN, #blocked> -> tensor<32x128xf8E4M3FN, #blocked2>
    tt.descriptor_store %o[%c0, %c0], %cvt {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked2>
    %wcvt = ttg.convert_layout %max : tensor<32xf32, #slice> -> tensor<32xf32, #blocked1>
    tt.store %w_ptrs, %wcvt : tensor<32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @k
// CHECK: tt.descriptor_load {{.*}} -> tensor<32x128xbf16, #[[L:blocked[0-9]*]]>
// CHECK-NOT: tt.descriptor_load
// CHECK-NOT: ttg.convert_layout {{.*}}32x128
// CHECK: [[CVT:%.*]] = ttg.convert_layout {{.*}} : tensor<32xf32, #ttg.slice<{{.*}}>> -> tensor<32xf32,
// CHECK: tt.descriptor_store {{.*}} tensor<32x128xf8E4M3FN, #[[L]]>
// CHECK: tt.store {{.*}}, [[CVT]]

// -----

// COM: The store layout (sizePerThread=[1,4], threadsPerWarp=[4,8]) passes the 2D block tile check, so the
// COM: clone is a real 2D block load and stays: two descriptor loads, no tile convert.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io, ttig.min_sg_size = 16 : i32} {
  tt.func public @k(%q: !tt.tensordesc<32x128xbf16>, %o: !tt.tensordesc<32x128xf8E4M3FN>, %w_ptrs: tensor<32x!tt.ptr<f32>, #blocked1>) {
    %c0 = arith.constant 0 : i32
    %x = tt.descriptor_load %q[%c0, %c0] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xbf16> -> tensor<32x128xbf16, #blocked>
    %xf = arith.extf %x : tensor<32x128xbf16, #blocked> to tensor<32x128xf32, #blocked>
    %abs = math.absf %xf : tensor<32x128xf32, #blocked>
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<32x128xf32, #blocked>) -> tensor<32xf32, #slice>
    %e = tt.expand_dims %max {axis = 1 : i32} : tensor<32xf32, #slice> -> tensor<32x1xf32, #blocked>
    %bc = tt.broadcast %e : tensor<32x1xf32, #blocked> -> tensor<32x128xf32, #blocked>
    %div = arith.divf %xf, %bc : tensor<32x128xf32, #blocked>
    %q8 = tt.fp_to_fp %div, rounding = rtne : tensor<32x128xf32, #blocked> -> tensor<32x128xf8E4M3FN, #blocked>
    %cvt = ttg.convert_layout %q8 : tensor<32x128xf8E4M3FN, #blocked> -> tensor<32x128xf8E4M3FN, #blocked2>
    tt.descriptor_store %o[%c0, %c0], %cvt {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked2>
    %wcvt = ttg.convert_layout %max : tensor<32xf32, #slice> -> tensor<32xf32, #blocked1>
    tt.store %w_ptrs, %wcvt : tensor<32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @k
// CHECK: tt.descriptor_load {{.*}} -> tensor<32x128xbf16,
// CHECK: tt.descriptor_load {{.*}} -> tensor<32x128xbf16,
// CHECK-NOT: tt.descriptor_load
// CHECK-NOT: ttg.convert_layout {{.*}}32x128
// CHECK: tt.descriptor_store

// -----

// COM: The f32 tile also feeds a store in the original layout, so it would have to be converted back
// COM: (>1 KiB): the slice is not moved. One load, and the fp8 tile convert stays.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io, ttig.min_sg_size = 16 : i32} {
  tt.func public @k(%q: !tt.tensordesc<32x128xbf16>, %o: !tt.tensordesc<32x128xf8E4M3FN>, %w_ptrs: tensor<32x!tt.ptr<f32>, #blocked1>, %big_ptrs: tensor<32x128x!tt.ptr<f32>, #blocked>) {
    %c0 = arith.constant 0 : i32
    %x = tt.descriptor_load %q[%c0, %c0] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xbf16> -> tensor<32x128xbf16, #blocked>
    %xf = arith.extf %x : tensor<32x128xbf16, #blocked> to tensor<32x128xf32, #blocked>
    %abs = math.absf %xf : tensor<32x128xf32, #blocked>
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<32x128xf32, #blocked>) -> tensor<32xf32, #slice>
    %e = tt.expand_dims %max {axis = 1 : i32} : tensor<32xf32, #slice> -> tensor<32x1xf32, #blocked>
    %bc = tt.broadcast %e : tensor<32x1xf32, #blocked> -> tensor<32x128xf32, #blocked>
    %div = arith.divf %xf, %bc : tensor<32x128xf32, #blocked>
    %q8 = tt.fp_to_fp %div, rounding = rtne : tensor<32x128xf32, #blocked> -> tensor<32x128xf8E4M3FN, #blocked>
    %cvt = ttg.convert_layout %q8 : tensor<32x128xf8E4M3FN, #blocked> -> tensor<32x128xf8E4M3FN, #blocked2>
    tt.descriptor_store %o[%c0, %c0], %cvt {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked2>
    %wcvt = ttg.convert_layout %max : tensor<32xf32, #slice> -> tensor<32xf32, #blocked1>
    tt.store %w_ptrs, %wcvt : tensor<32x!tt.ptr<f32>, #blocked1>
    tt.store %big_ptrs, %xf : tensor<32x128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @k
// CHECK-COUNT-1: tt.descriptor_load
// CHECK-NOT: tt.descriptor_load
// CHECK: ttg.convert_layout {{.*}} : tensor<32x128xf8E4M3FN, {{.*}}> -> tensor<32x128xf8E4M3FN,
// CHECK: tt.descriptor_store

// -----

// COM: A long elementwise chain makes recomputing the slice in the store layout costlier than the tile
// COM: convert, so the cost model rejects the rematerialization (before the move is considered): the load
// COM: is not cloned and the tile convert stays.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io, ttig.min_sg_size = 16 : i32} {
  tt.func public @k(%q: !tt.tensordesc<32x128xbf16>, %o: !tt.tensordesc<32x128xf8E4M3FN>, %w_ptrs: tensor<32x!tt.ptr<f32>, #blocked1>) {
    %c0 = arith.constant 0 : i32
    %x = tt.descriptor_load %q[%c0, %c0] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xbf16> -> tensor<32x128xbf16, #blocked>
    %xf = arith.extf %x : tensor<32x128xbf16, #blocked> to tensor<32x128xf32, #blocked>
    %e0 = math.exp %xf : tensor<32x128xf32, #blocked>
    %e1 = math.exp %e0 : tensor<32x128xf32, #blocked>
    %e2 = math.exp %e1 : tensor<32x128xf32, #blocked>
    %e3 = math.exp %e2 : tensor<32x128xf32, #blocked>
    %e4 = math.exp %e3 : tensor<32x128xf32, #blocked>
    %e5 = math.exp %e4 : tensor<32x128xf32, #blocked>
    %e6 = math.exp %e5 : tensor<32x128xf32, #blocked>
    %e7 = math.exp %e6 : tensor<32x128xf32, #blocked>
    %e8 = math.exp %e7 : tensor<32x128xf32, #blocked>
    %e9 = math.exp %e8 : tensor<32x128xf32, #blocked>
    %e10 = math.exp %e9 : tensor<32x128xf32, #blocked>
    %e11 = math.exp %e10 : tensor<32x128xf32, #blocked>
    %abs = math.absf %e11 : tensor<32x128xf32, #blocked>
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<32x128xf32, #blocked>) -> tensor<32xf32, #slice>
    %e = tt.expand_dims %max {axis = 1 : i32} : tensor<32xf32, #slice> -> tensor<32x1xf32, #blocked>
    %bc = tt.broadcast %e : tensor<32x1xf32, #blocked> -> tensor<32x128xf32, #blocked>
    %div = arith.divf %xf, %bc : tensor<32x128xf32, #blocked>
    %q8 = tt.fp_to_fp %div, rounding = rtne : tensor<32x128xf32, #blocked> -> tensor<32x128xf8E4M3FN, #blocked>
    %cvt = ttg.convert_layout %q8 : tensor<32x128xf8E4M3FN, #blocked> -> tensor<32x128xf8E4M3FN, #blocked2>
    tt.descriptor_store %o[%c0, %c0], %cvt {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked2>
    %wcvt = ttg.convert_layout %max : tensor<32xf32, #slice> -> tensor<32xf32, #blocked1>
    tt.store %w_ptrs, %wcvt : tensor<32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @k
// CHECK-COUNT-1: tt.descriptor_load
// CHECK-NOT: tt.descriptor_load
// CHECK: ttg.convert_layout {{.*}} : tensor<32x128xf8E4M3FN, {{.*}}> -> tensor<32x128xf8E4M3FN,
// CHECK: tt.descriptor_store

// -----

// COM: The fp8 tile also feeds a second descriptor_store in the original layout, so the convert's source
// COM: is on the boundary of the slice and the slice cannot be moved. Nothing is duplicated, though: the
// COM: second store follows the slice onto the rematerialized value. One load, and no tile convert.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io, ttig.min_sg_size = 16 : i32} {
  tt.func public @k(%q: !tt.tensordesc<32x128xbf16>, %o: !tt.tensordesc<32x128xf8E4M3FN>, %o2: !tt.tensordesc<32x128xf8E4M3FN>, %w_ptrs: tensor<32x!tt.ptr<f32>, #blocked1>) {
    %c0 = arith.constant 0 : i32
    %x = tt.descriptor_load %q[%c0, %c0] {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xbf16> -> tensor<32x128xbf16, #blocked>
    %xf = arith.extf %x : tensor<32x128xbf16, #blocked> to tensor<32x128xf32, #blocked>
    %abs = math.absf %xf : tensor<32x128xf32, #blocked>
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<32x128xf32, #blocked>) -> tensor<32xf32, #slice>
    %e = tt.expand_dims %max {axis = 1 : i32} : tensor<32xf32, #slice> -> tensor<32x1xf32, #blocked>
    %bc = tt.broadcast %e : tensor<32x1xf32, #blocked> -> tensor<32x128xf32, #blocked>
    %div = arith.divf %xf, %bc : tensor<32x128xf32, #blocked>
    %q8 = tt.fp_to_fp %div, rounding = rtne : tensor<32x128xf32, #blocked> -> tensor<32x128xf8E4M3FN, #blocked>
    %cvt = ttg.convert_layout %q8 : tensor<32x128xf8E4M3FN, #blocked> -> tensor<32x128xf8E4M3FN, #blocked2>
    tt.descriptor_store %o2[%c0, %c0], %q8 {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked>
    tt.descriptor_store %o[%c0, %c0], %cvt {ttig.block_io = "row_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked2>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @k
// CHECK-COUNT-1: tt.descriptor_load
// CHECK-NOT: tt.descriptor_load
// CHECK-NOT: ttg.convert_layout {{.*}}32x128
