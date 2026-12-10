// RUN: triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions | FileCheck %s

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/8896
// COM: A store's push must not newly set an operand that rewriteOp cannot retype in place.

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // COM: The MMA store's mask also masks the store of a non-anchor load, which keeps its layout.
  // CHECK-LABEL: @load_under_shared_mask
  // CHECK-DAG: %[[M:.*]] = tt.splat %arg1 : i1 -> tensor<64x64xi1, #mma>
  // CHECK-DAG: %[[BM:.*]] = tt.splat %arg1 : i1 -> tensor<64x64xi1, #blocked>
  // CHECK-DAG: %[[P:.*]] = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #mma>
  // CHECK: tt.store %[[P]], %arg0, %[[M]] : tensor<64x64x!tt.ptr<f32>, #mma>
  // CHECK: %[[X:.*]] = tt.load %arg3 {ttig.block_io = "row_major"} : tensor<64x64x!tt.ptr<f32>, #blocked>
  // CHECK: tt.store %arg4, %[[X]], %[[BM]] : tensor<64x64x!tt.ptr<f32>, #blocked>
  tt.func public @load_under_shared_mask(%acc: tensor<64x64xf32, #mma>, %k: i1, %c: !tt.ptr<f32>, %a: tensor<64x64x!tt.ptr<f32>, #blocked>, %b: tensor<64x64x!tt.ptr<f32>, #blocked>) {
    %m = tt.splat %k : i1 -> tensor<64x64xi1, #blocked>
    %cp = tt.splat %c : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %v = ttg.convert_layout %acc : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
    tt.store %cp, %v, %m : tensor<64x64x!tt.ptr<f32>, #blocked>
    %x = tt.load %a {ttig.block_io = "row_major"} : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.store %b, %x, %m : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: An scf.for result is unsafe: retyping it leaves the in-loop load on a mismatched pointer.
  // CHECK-LABEL: @for_ptr_load
  // CHECK: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #blocked>
  tt.func public @for_ptr_load(%acc: tensor<64x64xf32, #mma>, %c: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %o = arith.constant dense<64> : tensor<64x64xi32, #blocked>
    %p = tt.splat %c : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    %r = scf.for %i = %lb to %ub step %st iter_args(%q = %p) -> (tensor<64x64x!tt.ptr<f32>, #blocked>) : i32 {
      %x = tt.load %q {isVolatile = true} : tensor<64x64x!tt.ptr<f32>, #blocked>
      %q2 = tt.addptr %q, %o : tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xi32, #blocked>
      scf.yield %q2 : tensor<64x64x!tt.ptr<f32>, #blocked>
    }
    %v = ttg.convert_layout %acc : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
    tt.store %r, %v : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: A value already in the candidate encoding is safe, though rewriteOp cannot retype a load.
  // CHECK-LABEL: @already_in_dpas
  // CHECK-COUNT-2: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #mma>
  tt.func public @already_in_dpas(%p: tensor<64x64x!tt.ptr<f32>, #mma>, %c: !tt.ptr<f32>) {
    %x = tt.load %p {ttig.block_io = "row_major"} : tensor<64x64x!tt.ptr<f32>, #mma>
    tt.store %p, %x : tensor<64x64x!tt.ptr<f32>, #mma>
    %y = ttg.convert_layout %x : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
    %cp = tt.splat %c : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.store %cp, %y : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: A block argument is safe.
  // CHECK-LABEL: @block_arg_ptr
  // CHECK: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #mma>
  tt.func public @block_arg_ptr(%acc: tensor<64x64xf32, #mma>, %p: tensor<64x64x!tt.ptr<f32>, #blocked>) {
    %v = ttg.convert_layout %acc : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
    tt.store %p, %v : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: A load anchor's result is safe, so the push reaches the second store through %cp.
  // CHECK-LABEL: @anchor_load_value
  // CHECK: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #mma>
  tt.func public @anchor_load_value(%mk: tensor<64x64xi1, #mma>, %a: tensor<64x64x!tt.ptr<f32>, #blocked>, %c: !tt.ptr<f32>) {
    %m = ttg.convert_layout %mk : tensor<64x64xi1, #mma> -> tensor<64x64xi1, #blocked>
    %x = tt.load %a : tensor<64x64x!tt.ptr<f32>, #blocked>
    %cp = tt.splat %c : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.store %cp, %x, %m : tensor<64x64x!tt.ptr<f32>, #blocked>
    %z = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    tt.store %cp, %z : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: An FMA dot anchor is unsafe: resolveConflicts would retype it to the pushed #mma.
  // CHECK-LABEL: @fma_dot_value
  // CHECK: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #blocked>
  tt.func public @fma_dot_value(%a: tensor<64x16xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %b: tensor<16x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %c: tensor<64x64xf32, #blocked>, %mk: tensor<64x64xi1, #mma>, %p: tensor<64x64x!tt.ptr<f32>, #blocked>) {
    %d = tt.dot %a, %b, %c : tensor<64x16xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %m = ttg.convert_layout %mk : tensor<64x64xi1, #mma> -> tensor<64x64xi1, #blocked>
    tt.store %p, %d, %m : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: An scf.if result is safe.
  // CHECK-LABEL: @if_ptr
  // CHECK: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #mma>
  tt.func public @if_ptr(%acc: tensor<64x64xf32, #mma>, %k: i1, %p: tensor<64x64x!tt.ptr<f32>, #blocked>, %q: tensor<64x64x!tt.ptr<f32>, #blocked>) {
    %r = scf.if %k -> (tensor<64x64x!tt.ptr<f32>, #blocked>) {
      scf.yield %p : tensor<64x64x!tt.ptr<f32>, #blocked>
    } else {
      scf.yield %q : tensor<64x64x!tt.ptr<f32>, #blocked>
    }
    %v = ttg.convert_layout %acc : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
    tt.store %r, %v : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // COM: The operand the push arrived on is not checked; here it is an unsafe scf.for result.
  // CHECK-LABEL: @value_from_for
  // CHECK: tt.store {{.*}} : tensor<64x64x!tt.ptr<f32>, #mma>
  tt.func public @value_from_for(%acc: tensor<64x64xf32, #mma>, %c: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %z = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %r = scf.for %i = %lb to %ub step %st iter_args(%a = %z) -> (tensor<64x64xf32, #blocked>) : i32 {
      %v = ttg.convert_layout %acc : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
      scf.yield %v : tensor<64x64xf32, #blocked>
    }
    %cp = tt.splat %c : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.store %cp, %r : tensor<64x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
