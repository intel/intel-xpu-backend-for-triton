// RUN: triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer --tritongpu-fuse-nested-loops -canonicalize --tritonintelgpu-lower-to-2d-block-load | FileCheck %s

// COM: The passes in pipeline order, on untagged IR, for a tt.flatten loop that computes the row stride (#8687).
// COM: MaterializeBlockPointer checks every pitch in a copy of the outer loop before the nest, versions the nest on
// COM: the result and drops tt.flatten, so fusion leaves the nest alone and the load keeps its pitch. The else
// COM: branch holds the nest with the original load, which keeps tt.flatten and is fused as on main.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @stride_in_outer_loop
  // CHECK: %[[POISON:.*]] = ub.poison
  // CHECK: %[[OK:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %true) -> (i1)
  // CHECK: arith.cmpi sge, %{{.*}}, %c64_i64 : i64
  // CHECK: scf.if %[[OK]] {
  // CHECK-NEXT: scf.for
  // CHECK: %[[LDA:.*]] = arith.addi %{{.*}}, %{{.*}} : i32
  // CHECK: scf.for
  // CHECK-NOT: scf.if
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[PITCH:.*]] = arith.muli %[[LDA]], %[[C2]] : i32
  // CHECK: ttig.2d_block_load_from_ptr %{{.*}}, %[[PITCH]], %{{.*}}, %{{.*}} {row_major}
  // CHECK-NOT: tt.flatten
  // CHECK: } else {
  // CHECK-NOT: ttig.2d_block_load_from_ptr
  // CHECK: scf.for {{.*}} iter_args({{.*}} = %[[POISON]]
  // CHECK: tt.load %{{[^ ]+}} : tensor<64x32x!tt.ptr<f16>
  // CHECK-NOT: ttig.2d_block_load_from_ptr
  // CHECK: tt.return
  tt.func @stride_in_outer_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %lda0: i32, %ntiles: i32, %ktiles: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst32 = arith.constant dense<32> : tensor<64x32xi32, #dot0>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %cols = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %colb = tt.broadcast %c2 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %obase = tt.splat %out : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    scf.for %t = %c0_i32 to %ntiles step %c1_i32 : i32 {
      %step = arith.muli %t, %c64_i32 : i32
      %lda = arith.addi %lda0, %step : i32
      %stride = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
      %m = arith.muli %t, %c64_i32 : i32
      %ms = tt.splat %m : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
      %r = arith.addi %ms, %rows : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
      %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
      %r2 = arith.muli %r1, %stride : tensor<64x1xi32, #dot0>
      %rowb = tt.broadcast %r2 : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
      %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
      %ptr0 = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      %res:2 = scf.for %k = %c0_i32 to %ktiles step %c1_i32 iter_args(%p = %ptr0, %acc = %zero) -> (tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>) : i32 {
        %ld = tt.load %p : tensor<64x32x!tt.ptr<f16>, #dot0>
        %acc2 = arith.addf %acc, %ld : tensor<64x32xf16, #dot0>
        %pn = tt.addptr %p, %cst32 : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
        scf.yield %pn, %acc2 : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>
      }
      %optr = tt.addptr %obase, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      tt.store %optr, %res#1 : tensor<64x32x!tt.ptr<f16>, #dot0>
    } {tt.flatten}
    tt.return
  }
}

// -----

// COM: Same, but the stride is loaded from memory in the outer loop, and the nest also stores: the stride can't be
// COM: read ahead of the nest, so the inner loop is versioned on a check in the outer loop's body. The `scf.if`
// COM: between the loops keeps the nest from being fused.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @loaded_stride_in_outer_loop
  // CHECK-NOT: ub.poison
  // CHECK: scf.for
  // CHECK: tt.load %{{.*}} : !tt.ptr<i32>
  // CHECK: scf.if
  // CHECK-NEXT: scf.for
  // CHECK: ttig.2d_block_load_from_ptr
  // CHECK: } else {
  // CHECK-NEXT: scf.for
  // CHECK-NOT: ttig.2d_block_load_from_ptr
  // CHECK: tt.store
  // CHECK: tt.return
  tt.func @loaded_stride_in_outer_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %ldap: !tt.ptr<i32>, %ntiles: i32, %ktiles: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst32 = arith.constant dense<32> : tensor<64x32xi32, #dot0>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dot0>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %cols = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x32xi32, #dot0>
    %colb = tt.broadcast %c2 : tensor<1x32xi32, #dot0> -> tensor<64x32xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    %obase = tt.splat %out : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #dot0>
    scf.for %t = %c0_i32 to %ntiles step %c1_i32 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %stride = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
      %m = arith.muli %t, %c64_i32 : i32
      %ms = tt.splat %m : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
      %r = arith.addi %ms, %rows : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
      %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
      %r2 = arith.muli %r1, %stride : tensor<64x1xi32, #dot0>
      %rowb = tt.broadcast %r2 : tensor<64x1xi32, #dot0> -> tensor<64x32xi32, #dot0>
      %off = arith.addi %rowb, %colb : tensor<64x32xi32, #dot0>
      %ptr0 = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      %res:2 = scf.for %k = %c0_i32 to %ktiles step %c1_i32 iter_args(%p = %ptr0, %acc = %zero) -> (tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>) : i32 {
        %ld = tt.load %p : tensor<64x32x!tt.ptr<f16>, #dot0>
        %acc2 = arith.addf %acc, %ld : tensor<64x32xf16, #dot0>
        %pn = tt.addptr %p, %cst32 : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
        scf.yield %pn, %acc2 : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xf16, #dot0>
      }
      %optr = tt.addptr %obase, %off : tensor<64x32x!tt.ptr<f16>, #dot0>, tensor<64x32xi32, #dot0>
      tt.store %optr, %res#1 : tensor<64x32x!tt.ptr<f16>, #dot0>
    } {tt.flatten}
    tt.return
  }
}

// -----

// COM: Same with a 64x16 tile: a 32-byte row can't take a runtime pitch, so the nest is still fused.
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func @narrow_row_stays_fused
  // CHECK: %[[POISON:.*]] = ub.poison
  // CHECK: scf.for {{.*}} iter_args({{.*}} = %[[POISON]]
  // CHECK-NOT: ttig.2d_block_load_from_ptr
  // CHECK: tt.return
  tt.func @narrow_row_stays_fused(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %ldap: !tt.ptr<i32>, %ntiles: i32, %ktiles: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst16 = arith.constant dense<16> : tensor<64x16xi32, #dot0>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf16, #dot0>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
    %cols = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #dot0}>>
    %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #dot0}>> -> tensor<1x16xi32, #dot0>
    %colb = tt.broadcast %c2 : tensor<1x16xi32, #dot0> -> tensor<64x16xi32, #dot0>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x16x!tt.ptr<f16>, #dot0>
    %obase = tt.splat %out : !tt.ptr<f16> -> tensor<64x16x!tt.ptr<f16>, #dot0>
    scf.for %t = %c0_i32 to %ntiles step %c1_i32 : i32 {
      %lda = tt.load %ldap : !tt.ptr<i32>
      %stride = tt.splat %lda : i32 -> tensor<64x1xi32, #dot0>
      %m = arith.muli %t, %c64_i32 : i32
      %ms = tt.splat %m : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
      %r = arith.addi %ms, %rows : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>>
      %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #dot0}>> -> tensor<64x1xi32, #dot0>
      %r2 = arith.muli %r1, %stride : tensor<64x1xi32, #dot0>
      %rowb = tt.broadcast %r2 : tensor<64x1xi32, #dot0> -> tensor<64x16xi32, #dot0>
      %off = arith.addi %rowb, %colb : tensor<64x16xi32, #dot0>
      %ptr0 = tt.addptr %base, %off {tt.divisibility = dense<16> : tensor<2xi32>} : tensor<64x16x!tt.ptr<f16>, #dot0>, tensor<64x16xi32, #dot0>
      %res:2 = scf.for %k = %c0_i32 to %ktiles step %c1_i32 iter_args(%p = %ptr0, %acc = %zero) -> (tensor<64x16x!tt.ptr<f16>, #dot0>, tensor<64x16xf16, #dot0>) : i32 {
        %ld = tt.load %p : tensor<64x16x!tt.ptr<f16>, #dot0>
        %acc2 = arith.addf %acc, %ld : tensor<64x16xf16, #dot0>
        %pn = tt.addptr %p, %cst16 : tensor<64x16x!tt.ptr<f16>, #dot0>, tensor<64x16xi32, #dot0>
        scf.yield %pn, %acc2 : tensor<64x16x!tt.ptr<f16>, #dot0>, tensor<64x16xf16, #dot0>
      }
      %optr = tt.addptr %obase, %off : tensor<64x16x!tt.ptr<f16>, #dot0>, tensor<64x16xi32, #dot0>
      tt.store %optr, %res#1 : tensor<64x16x!tt.ptr<f16>, #dot0>
    } {tt.flatten}
    tt.return
  }
}
