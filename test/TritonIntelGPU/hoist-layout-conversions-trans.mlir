// RUN: triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=128" | FileCheck %s

// COM: The 32x16 descriptor load and its tt.trans are one tile. Counted twice at
// COM: the tt.trans, the projected function peak rejected this hoist.
// CHECK-LABEL: @hoist_past_transposed_descriptor_load
// CHECK: ttg.convert_layout {{.*}} -> tensor<8x16xf16, #ttg.dot_op
// CHECK: tt.trans
// CHECK: scf.for
// CHECK-NOT: ttg.convert_layout
// CHECK: scf.yield
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
#blk = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#blkT = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @hoist_past_transposed_descriptor_load(%dA: !tt.tensordesc<8x16xf16>, %dT: !tt.tensordesc<32x16xf16>, %b: tensor<16x16xf16, #dot_b>, %init: tensor<8x16xf32, #dpas>) -> (tensor<8x16xf32, #dpas>, tensor<16x32xf16, #blkT>, tensor<8x16xf16, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %a = tt.descriptor_load %dA[%c0_i32, %c0_i32] : !tt.tensordesc<8x16xf16> -> tensor<8x16xf16, #blocked>
    %t = tt.descriptor_load %dT[%c0_i32, %c0_i32] : !tt.tensordesc<32x16xf16> -> tensor<32x16xf16, #blk>
    %tt = tt.trans %t {order = array<i32: 1, 0>} : tensor<32x16xf16, #blk> -> tensor<16x32xf16, #blkT>
    %r = scf.for %iv = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%acc = %init) -> (tensor<8x16xf32, #dpas>) : i32 {
      %cvt = ttg.convert_layout %a : tensor<8x16xf16, #blocked> -> tensor<8x16xf16, #dot_a>
      %dot = tt.dot %cvt, %b, %acc, inputPrecision = tf32 : tensor<8x16xf16, #dot_a> * tensor<16x16xf16, #dot_b> -> tensor<8x16xf32, #dpas>
      scf.yield %dot : tensor<8x16xf32, #dpas>
    }
    tt.return %r, %tt, %a : tensor<8x16xf32, #dpas>, tensor<16x32xf16, #blkT>, tensor<8x16xf16, #blocked>
  }
}
