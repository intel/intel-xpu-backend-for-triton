// RUN: triton-opt %s -allow-unregistered-dialect -tritonintelgpu-remove-layout-conversions | FileCheck %s --enable-var-scope

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/9043
// COM: A convert hoisted into one branch of an scf.if must feed only that branch's yield.

#A = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#B = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // COM: Users of %x outside the then branch take the existing convert %r: an op or the
  // COM: yield in the else branch, or an op after the if.
  // CHECK-LABEL: tt.func public @reuse_in_else_op
  // CHECK: %[[V:.*]] = scf.if
  // CHECK-NEXT: %[[CX:.*]] = ttg.convert_layout %[[X:.*]] :
  // CHECK-NEXT: scf.yield %[[CX]] :
  // CHECK-NEXT: } else {
  // CHECK-NEXT: %[[R:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: "test.use"(%[[R]])
  // CHECK-NEXT: %[[Y:.*]] = arith.addf %[[R]], %[[R]] :
  // CHECK-NEXT: scf.yield %[[Y]] :
  // CHECK: "test.use"(%[[V]])
  tt.func public @reuse_in_else_op(%arg: tensor<128xf32, #A>, %cond: i1, %lb: i32, %ub: i32, %st: i32) {
    scf.for %i = %lb to %ub step %st : i32 {
      %x = math.exp %arg : tensor<128xf32, #A>
      %v = scf.if %cond -> tensor<128xf32, #A> {
        scf.yield %x : tensor<128xf32, #A>
      } else {
        %r = ttg.convert_layout %x : tensor<128xf32, #A> -> tensor<128xf32, #B>
        "test.use"(%r) : (tensor<128xf32, #B>) -> ()
        %y = arith.addf %x, %x : tensor<128xf32, #A>
        scf.yield %y : tensor<128xf32, #A>
      }
      %c = ttg.convert_layout %v : tensor<128xf32, #A> -> tensor<128xf32, #B>
      "test.use"(%c) : (tensor<128xf32, #B>) -> ()
    }
    tt.return
  }

  // CHECK-LABEL: tt.func public @reuse_in_else_yield
  // CHECK: %[[X:.*]] = math.exp %arg0
  // CHECK: scf.if
  // CHECK-NEXT: %[[CX:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: scf.yield %[[CX]] :
  // CHECK: %[[R:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: "test.use"(%[[R]])
  // CHECK-NEXT: scf.yield %[[R]] :
  tt.func public @reuse_in_else_yield(%arg: tensor<128xf32, #A>, %cond: i1, %lb: i32, %ub: i32, %st: i32) {
    scf.for %i = %lb to %ub step %st : i32 {
      %x = math.exp %arg : tensor<128xf32, #A>
      %v = scf.if %cond -> tensor<128xf32, #A> {
        scf.yield %x : tensor<128xf32, #A>
      } else {
        %r = ttg.convert_layout %x : tensor<128xf32, #A> -> tensor<128xf32, #B>
        "test.use"(%r) : (tensor<128xf32, #B>) -> ()
        scf.yield %x : tensor<128xf32, #A>
      }
      %c = ttg.convert_layout %v : tensor<128xf32, #A> -> tensor<128xf32, #B>
      "test.use"(%c) : (tensor<128xf32, #B>) -> ()
    }
    tt.return
  }

  // CHECK-LABEL: tt.func public @reuse_after_if
  // CHECK: %[[X:.*]] = math.exp %arg0
  // CHECK: %[[V:.*]] = scf.if
  // CHECK-NEXT: %[[CX:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: scf.yield %[[CX]] :
  // CHECK: %[[R:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: "test.use"(%[[R]])
  // CHECK-NEXT: arith.addf %[[V]], %[[R]] :
  tt.func public @reuse_after_if(%arg: tensor<128xf32, #A>, %cond: i1, %lb: i32, %ub: i32, %st: i32) {
    scf.for %i = %lb to %ub step %st : i32 {
      %x = math.exp %arg : tensor<128xf32, #A>
      %v = scf.if %cond -> tensor<128xf32, #A> {
        scf.yield %x : tensor<128xf32, #A>
      } else {
        %e = arith.constant dense<1.0> : tensor<128xf32, #A>
        scf.yield %e : tensor<128xf32, #A>
      }
      %r = ttg.convert_layout %x : tensor<128xf32, #A> -> tensor<128xf32, #B>
      "test.use"(%r) : (tensor<128xf32, #B>) -> ()
      %s = arith.addf %v, %x : tensor<128xf32, #A>
      %c = ttg.convert_layout %s : tensor<128xf32, #A> -> tensor<128xf32, #B>
      "test.use"(%c) : (tensor<128xf32, #B>) -> ()
    }
    tt.return
  }

  // COM: Each yield slot of %x gets its own convert; CSE merges the two later.
  // CHECK-LABEL: tt.func public @shared_hoisted_convert
  // CHECK: %[[X:.*]] = math.exp %arg0
  // CHECK-NEXT: %[[Y:.*]] = math.exp %arg1
  // CHECK: %[[CX0:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: %[[CY:.*]] = ttg.convert_layout %[[Y]] :
  // CHECK-NEXT: %[[CX1:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: scf.yield %[[CX0]], %[[CY]], %[[CX1]] :
  tt.func public @shared_hoisted_convert(%a: tensor<128xf32, #A>, %b: tensor<128xf32, #A>, %cond: i1, %lb: i32, %ub: i32, %st: i32) {
    scf.for %i = %lb to %ub step %st : i32 {
      %x = math.exp %a : tensor<128xf32, #A>
      %y = math.exp %b : tensor<128xf32, #A>
      %v:3 = scf.if %cond -> (tensor<128xf32, #A>, tensor<128xf32, #A>, tensor<128xf32, #A>) {
        scf.yield %x, %y, %x : tensor<128xf32, #A>, tensor<128xf32, #A>, tensor<128xf32, #A>
      } else {
        %c0 = arith.constant dense<0.0> : tensor<128xf32, #A>
        %c1 = arith.constant dense<1.0> : tensor<128xf32, #A>
        %c2 = arith.constant dense<2.0> : tensor<128xf32, #A>
        scf.yield %c0, %c1, %c2 : tensor<128xf32, #A>, tensor<128xf32, #A>, tensor<128xf32, #A>
      }
      %s0 = arith.addf %v#0, %v#1 : tensor<128xf32, #A>
      %s1 = arith.addf %s0, %v#2 : tensor<128xf32, #A>
      %c = ttg.convert_layout %s1 : tensor<128xf32, #A> -> tensor<128xf32, #B>
      "test.use"(%c) : (tensor<128xf32, #B>) -> ()
    }
    tt.return
  }

  // COM: Sharing is per yield op: %x, yielded by both branches, gets one convert in each.
  // CHECK-LABEL: tt.func public @shared_per_yield
  // CHECK: %[[X:.*]] = math.exp %arg0
  // CHECK: %[[T:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: scf.yield %[[T]], %{{.*}} :
  // CHECK: %[[E:.*]] = ttg.convert_layout %[[X]] :
  // CHECK-NEXT: scf.yield %{{.*}}, %[[E]] :
  tt.func public @shared_per_yield(%arg: tensor<128xf32, #A>, %cond: i1, %lb: i32, %ub: i32, %st: i32) {
    scf.for %i = %lb to %ub step %st : i32 {
      %x = math.exp %arg : tensor<128xf32, #A>
      %k = arith.constant dense<1.0> : tensor<128xf32, #A>
      %v:2 = scf.if %cond -> (tensor<128xf32, #A>, tensor<128xf32, #A>) {
        scf.yield %x, %k : tensor<128xf32, #A>, tensor<128xf32, #A>
      } else {
        scf.yield %k, %x : tensor<128xf32, #A>, tensor<128xf32, #A>
      }
      %s = arith.addf %v#0, %v#1 : tensor<128xf32, #A>
      %c = ttg.convert_layout %s : tensor<128xf32, #A> -> tensor<128xf32, #B>
      "test.use"(%c) : (tensor<128xf32, #B>) -> ()
    }
    tt.return
  }
}
