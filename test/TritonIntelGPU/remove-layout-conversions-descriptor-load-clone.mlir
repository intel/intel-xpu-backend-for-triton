// RUN: triton-opt %s -split-input-file --tritonintelgpu-remove-layout-conversions | FileCheck %s

// Issue #9092: the load's row max also feeds a per-row pointer store, so part
// of the slice is used outside it. Cloning the slice into the store's layout
// would clone the descriptor load into a layout that fails the 2D block tile
// validation, reading the tile twice. Only the small row max leaves the slice,
// so the slice moves instead: one load, no conversion of the [32, 128] tile,
// and the row max converted back for its other user.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.support_2d_block_io, ttig.min_sg_size = 16 : i32} {
  // CHECK-LABEL: tt.func public @descriptor_load_not_cloned
  // CHECK:         tt.descriptor_load
  // CHECK-NOT:     tt.descriptor_load
  // CHECK-NOT:     ttg.convert_layout {{.*}}32x128
  // CHECK:         tt.descriptor_store
  tt.func public @descriptor_load_not_cloned(%q: !tt.tensordesc<32x128xbf16>, %o: !tt.tensordesc<32x128xf8E4M3FN>, %w_ptrs: tensor<32x!tt.ptr<f32>, #blocked1>) {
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
