// RUN: triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions 2>&1 | FileCheck %s --enable-var-scope

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/9051
// COM: A store of a dot result pushes its MMA layout onto its mask. When a second store
// COM: shares that mask, the layout reaches the value that store writes. If that value is
// COM: produced by a load that is not a layout anchor (a masked `ttig.block_io` load
// COM: feeding a dot, or a small descriptor load), or by an anchored descriptor gather
// COM: that loses the conflict to MMA, the producer cannot take the layout in place and
// COM: the pass used to abort with "unexpected op in rewrite". The producer must keep
// COM: its layout and the store must read it directly.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 2, 8], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [1, 4, 1], repCluster = [1, 4, 1], A = [1, 32, 8], B = [1, 8, 16], C = [1, 32, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: tt.func public @block_io_load_stored_with_dpas_mask
  // CHECK: %[[LOAD:.+]] = tt.load {{.*}} : tensor<2x128x32x!tt.ptr<f32>, #blocked>
  // CHECK: tt.store {{.*}} : tensor<2x128x32x!tt.ptr<f32>, #mma>
  // CHECK: tt.store {{.*}}, %[[LOAD]], {{.*}} : tensor<2x128x32x!tt.ptr<f32>, #blocked>
  tt.func public @block_io_load_stored_with_dpas_mask(%a: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1, %lhs: tensor<2x128x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %rhs: tensor<2x16x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>) {
    %other = arith.constant dense<0.000000e+00> : tensor<2x128x32xf32, #blocked>
    %pa = tt.splat %a : !tt.ptr<f32> -> tensor<2x128x32x!tt.ptr<f32>, #blocked>
    %pb = tt.splat %b : !tt.ptr<f32> -> tensor<2x128x32x!tt.ptr<f32>, #blocked>
    %pc = tt.splat %c : !tt.ptr<f32> -> tensor<2x128x32x!tt.ptr<f32>, #blocked>
    %mask = tt.splat %cond : i1 -> tensor<2x128x32xi1, #blocked>
    %x = tt.load %pb, %mask, %other {ttig.block_io = "row_major"} : tensor<2x128x32x!tt.ptr<f32>, #blocked>
    %acc = ttg.convert_layout %x : tensor<2x128x32xf32, #blocked> -> tensor<2x128x32xf32, #mma>
    %d = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 : tensor<2x128x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<2x16x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<2x128x32xf32, #mma>
    %dv = ttg.convert_layout %d : tensor<2x128x32xf32, #mma> -> tensor<2x128x32xf32, #blocked>
    tt.store %pa, %dv, %mask {ttig.block_io = "row_major"} : tensor<2x128x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %x, %mask {ttig.block_io = "row_major"} : tensor<2x128x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 2, 8], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [1, 4, 1], repCluster = [1, 4, 1], A = [1, 32, 8], B = [1, 8, 16], C = [1, 32, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: tt.func public @descriptor_load_stored_with_dpas_mask
  // CHECK: %[[LOAD:.+]] = tt.descriptor_load {{.*}} -> tensor<2x128x32xf32, #blocked>
  // CHECK: tt.store {{.*}} : tensor<2x128x32x!tt.ptr<f32>, #mma>
  // CHECK: tt.store {{.*}}, %[[LOAD]], {{.*}} : tensor<2x128x32x!tt.ptr<f32>, #blocked>
  tt.func public @descriptor_load_stored_with_dpas_mask(%a: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %desc: !tt.tensordesc<2x128x32xf32>, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1, %lhs: tensor<2x128x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %rhs: tensor<2x16x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>, %acc: tensor<2x128x32xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %pa = tt.splat %a : !tt.ptr<f32> -> tensor<2x128x32x!tt.ptr<f32>, #blocked>
    %pc = tt.splat %c : !tt.ptr<f32> -> tensor<2x128x32x!tt.ptr<f32>, #blocked>
    %mask = tt.splat %cond : i1 -> tensor<2x128x32xi1, #blocked>
    %x = tt.descriptor_load %desc[%c0, %c0, %c0] {ttig.block_io = "row_major"} : !tt.tensordesc<2x128x32xf32> -> tensor<2x128x32xf32, #blocked>
    %d = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 : tensor<2x128x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<2x16x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<2x128x32xf32, #mma>
    %dv = ttg.convert_layout %d : tensor<2x128x32xf32, #mma> -> tensor<2x128x32xf32, #blocked>
    tt.store %pa, %dv, %mask : tensor<2x128x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %x, %mask : tensor<2x128x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 8], B = [8, 16], C = [32, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: tt.func public @descriptor_gather_stored_with_dpas_mask
  // CHECK: %[[GATHER:.+]] = tt.descriptor_gather {{.*}} -> tensor<128x32xf32, #blocked>
  // CHECK: tt.store {{.*}} : tensor<128x32x!tt.ptr<f32>, #mma>
  // CHECK: tt.store {{.*}}, %[[GATHER]], {{.*}} : tensor<128x32x!tt.ptr<f32>, #blocked>
  tt.func public @descriptor_gather_stored_with_dpas_mask(%a: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %desc: !tt.tensordesc<1x32xf32>, %xo: tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, %c: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1, %lhs: tensor<128x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %rhs: tensor<16x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>, %acc: tensor<128x32xf32, #mma>) {
    %c0 = arith.constant 0 : i32
    %pa = tt.splat %a : !tt.ptr<f32> -> tensor<128x32x!tt.ptr<f32>, #blocked>
    %pc = tt.splat %c : !tt.ptr<f32> -> tensor<128x32x!tt.ptr<f32>, #blocked>
    %mask = tt.splat %cond : i1 -> tensor<128x32xi1, #blocked>
    %x = tt.descriptor_gather %desc[%xo, %c0] : (!tt.tensordesc<1x32xf32>, tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, i32) -> tensor<128x32xf32, #blocked>
    %d = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 : tensor<128x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<16x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<128x32xf32, #mma>
    %dv = ttg.convert_layout %d : tensor<128x32xf32, #mma> -> tensor<128x32xf32, #blocked>
    tt.store %pa, %dv, %mask : tensor<128x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %x, %mask : tensor<128x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
