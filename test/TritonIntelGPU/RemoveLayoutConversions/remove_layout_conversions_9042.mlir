// RUN: env TRITON_INTEL_REMOVELAYOUTCONVERSION_SUPPORT_FOR_LOOP=1 triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions | FileCheck %s

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/9042
// COM: The new init is the converted init operand even when the yield's remap (%kz) dominates the loop.

#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func public @for_yield_dominates(
  // CHECK-SAME: -> tensor<32xf32, [[DST:#[a-z0-9]+]]>
  // CHECK-DAG: [[NEW_INIT:%.*]] = tt.splat %arg0 : f32 -> tensor<32xf32, [[DST]]>
  // CHECK-DAG: [[KZ:%.*]] = ttg.convert_layout %arg1 :
  // CHECK: [[R:%.*]] = scf.for {{.*}} iter_args(%{{[a-z0-9]+}} = [[NEW_INIT]]) -> (tensor<32xf32, [[DST]]>)
  // CHECK-NEXT: scf.yield [[KZ]] :
  // CHECK: tt.return [[R]] :
  tt.func public @for_yield_dominates(%s: f32, %z: tensor<32xf32, #src>, %p: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) -> tensor<32xf32, #dst> {
    %init = tt.splat %s : f32 -> tensor<32xf32, #src>
    %kz = ttg.convert_layout %z : tensor<32xf32, #src> -> tensor<32xf32, #dst>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #dst>
    tt.store %pp, %kz : tensor<32x!tt.ptr<f32>, #dst>
    %r = scf.for %i = %lb to %ub step %st iter_args(%a = %init) -> (tensor<32xf32, #src>) : i32 {
      scf.yield %z : tensor<32xf32, #src>
    }
    %c = ttg.convert_layout %r : tensor<32xf32, #src> -> tensor<32xf32, #dst>
    tt.return %c : tensor<32xf32, #dst>
  }
}

// -----

// COM: Result-only (1), arg-only (2), both (3) get a slot, %q (0) none; results, args, yield, remats agree.

#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func public @for_three_slots(
  // CHECK-SAME: -> tensor<32xf32, [[DST:#[a-z0-9]+]]>
  // CHECK-DAG: [[CST:%.*]] = arith.constant dense<2.000000e+00> : tensor<32xf32, [[DST]]>
  // CHECK-DAG: [[I0:%.*]] = tt.splat %arg0 : f32 -> tensor<32xf32, [[DST]]>
  // CHECK-DAG: [[I1:%.*]] = tt.splat %arg1 : f32 -> tensor<32xf32, [[DST]]>
  // CHECK-DAG: [[I2:%.*]] = tt.splat %arg2 : f32 -> tensor<32xf32, [[DST]]>
  // CHECK: [[R:%.*]]:4 = scf.for {{.*}} iter_args([[Q:%[a-z0-9]+]] = %arg3, %{{[a-z0-9]+}} = [[I0]], [[A1:%[a-z0-9]+]] = [[I1]], [[A2:%[a-z0-9]+]] = [[I2]]) -> (!tt.ptr<f32>, tensor<32xf32, [[DST]]>, tensor<32xf32, [[DST]]>, tensor<32xf32, [[DST]]>)
  // CHECK-NEXT: [[Q1:%.*]] = tt.addptr [[Q]], %arg6 :
  // CHECK-NEXT: [[Y0:%.*]] = arith.addf [[A1]], [[CST]] :
  // CHECK-NEXT: [[Y1:%.*]] = arith.mulf [[A1]], [[CST]] :
  // CHECK-NEXT: [[Y2:%.*]] = arith.addf [[A2]], [[A2]] :
  // CHECK-NEXT: scf.yield [[Q1]], [[Y0]], [[Y1]], [[Y2]] :
  // CHECK: arith.addf [[R]]#1, [[R]]#3 :
  // CHECK: tt.return [[R]]#3 :
  tt.func public @for_three_slots(%s0: f32, %s1: f32, %s2: f32, %p: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) -> tensor<32xf32, #dst> {
    %cst = arith.constant dense<2.000000e+00> : tensor<32xf32, #src>
    %i0 = tt.splat %s0 : f32 -> tensor<32xf32, #src>
    %i1 = tt.splat %s1 : f32 -> tensor<32xf32, #src>
    %i2 = tt.splat %s2 : f32 -> tensor<32xf32, #src>
    // COM: A static trip count (2) keeps the slice's cost under the convert's (7040 < 8282).
    %t0 = arith.constant 0 : i32
    %t1 = arith.constant 1 : i32
    %t2 = arith.constant 2 : i32
    %r:4 = scf.for %i = %t0 to %t2 step %t1 iter_args(%q = %p, %a0 = %i0, %a1 = %i1, %a2 = %i2) -> (!tt.ptr<f32>, tensor<32xf32, #src>, tensor<32xf32, #src>, tensor<32xf32, #src>) : i32 {
      %q1 = tt.addptr %q, %st : !tt.ptr<f32>, i32
      %y0 = arith.addf %a1, %cst : tensor<32xf32, #src>
      %y1 = arith.mulf %a1, %cst : tensor<32xf32, #src>
      %y2 = arith.addf %a2, %a2 : tensor<32xf32, #src>
      scf.yield %q1, %y0, %y1, %y2 : !tt.ptr<f32>, tensor<32xf32, #src>, tensor<32xf32, #src>, tensor<32xf32, #src>
    }
    %x = arith.addf %r#1, %r#3 : tensor<32xf32, #src>
    %c = ttg.convert_layout %x : tensor<32xf32, #src> -> tensor<32xf32, #dst>
    %pp = tt.splat %r#0 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #dst>
    tt.store %pp, %c : tensor<32x!tt.ptr<f32>, #dst>
    %c2 = ttg.convert_layout %r#3 : tensor<32xf32, #src> -> tensor<32xf32, #dst>
    tt.return %c2 : tensor<32xf32, #dst>
  }
}

// -----

// COM: A reused remat of %r#0 (%c1) keeps its mapping when the slice also rewrites %a0 in another layout.

#src = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 4], warpsPerCTA = [2, 2], order = [1, 0]}>
#srcT = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 4], warpsPerCTA = [2, 2], order = [0, 1]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 4], warpsPerCTA = [2, 2], order = [1, 0]}>
#dstT = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 4], warpsPerCTA = [2, 2], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func public @for_reused_result(
  // CHECK: [[R:%.*]]:3 = scf.for
  // CHECK: [[C1:%.*]] = ttg.convert_layout [[R]]#0 : {{.*}} -> tensor<4x4xf32, [[DSTT:#[a-z0-9]+]]>
  // CHECK: tt.trans [[C1]] {order = array<i32: 1, 0>} : tensor<4x4xf32, [[DSTT]]> ->
  tt.func public @for_reused_result(%s: f32, %p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %init = tt.splat %s : f32 -> tensor<4x4xf32, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>, #src>
    // COM: A static trip count (2) keeps the slice's cost under the convert's (1280 < 8282).
    %t0 = arith.constant 0 : i32
    %t1 = arith.constant 1 : i32
    %t2 = arith.constant 2 : i32
    %r:2 = scf.for %i = %t0 to %t2 step %t1 iter_args(%a0 = %init, %a1 = %init) -> (tensor<4x4xf32, #src>, tensor<4x4xf32, #src>) : i32 {
      %ld = tt.load %pp : tensor<4x4x!tt.ptr<f32>, #src>
      %y0 = arith.addf %a0, %ld : tensor<4x4xf32, #src>
      %y1 = arith.mulf %a0, %a0 : tensor<4x4xf32, #src>
      scf.yield %y0, %y1 : tensor<4x4xf32, #src>, tensor<4x4xf32, #src>
    }
    %c1 = ttg.convert_layout %r#0 : tensor<4x4xf32, #src> -> tensor<4x4xf32, #dstT>
    %qq = tt.splat %q : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>, #dstT>
    tt.store %qq, %c1 : tensor<4x4x!tt.ptr<f32>, #dstT>
    %t = tt.trans %r#0 {order = array<i32: 1, 0>} : tensor<4x4xf32, #src> -> tensor<4x4xf32, #srcT>
    %u = ttg.convert_layout %t : tensor<4x4xf32, #srcT> -> tensor<4x4xf32, #src>
    %x = arith.addf %u, %r#1 : tensor<4x4xf32, #src>
    %c2 = ttg.convert_layout %x : tensor<4x4xf32, #src> -> tensor<4x4xf32, #dst>
    %pd = tt.splat %p : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>, #dst>
    tt.store %pd, %c2 : tensor<4x4x!tt.ptr<f32>, #dst>
    tt.return
  }
}
