// RUN: triton-opt %s -split-input-file --tritonintelgpu-tail-unaligned-width-loads | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonintelgpu-tail-unaligned-width-loads --tritonintelgpu-materialize-block-pointer | FileCheck %s --check-prefix=MBP
// RUN: triton-opt %s -split-input-file --tritonintelgpu-tail-unaligned-width-loads --canonicalize | FileCheck %s --check-prefix=FOLD

// COM: The MBP prefix checks that every load in a function with prefix descriptors is marked for block IO.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#b1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @fp16_one_column(
  // CHECK-SAME: %[[BASE:.*]]: !tt.ptr<f16>
  // MBP-LABEL: tt.func public @fp16_one_column(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @fp16_one_column(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 32 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    // CHECK: %[[FULL:.*]] = tt.make_tensor_descriptor %[[BASE]], [%c64_i32, %c67_i32]
    // CHECK: %[[PREFIX:.*]] = tt.make_tensor_descriptor %[[BASE]], [%c64_i32, %c66_i32]
    // CHECK: %[[TILE:.*]] = tt.descriptor_load %[[PREFIX]][%c0_i32, %arg2]
    // CHECK: scf.if
    // CHECK:   tt.load {{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_last>}
    // CHECK-NOT: ttg.convert_layout
    // CHECK:   scf.yield
    // CHECK: } else {
    // CHECK: arith.select {{.*}}, %[[TILE]] : tensor<64x32xi1, #blocked>, tensor<64x32xf16, #blocked>
    // CHECK-NOT: arith.select
    // COM: Other users of the descriptor are untouched.
    // CHECK: tt.descriptor_store %[[FULL]]
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %1 = tt.descriptor_load %0[%c0_i32, %x] {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_last>} : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    tt.descriptor_store %0[%c0_i32, %x], %1 : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    tt.return
  }

  // COM: int8 drops two and three columns; an si8 descriptor over an i8 pointer needs no bitcast.
  // CHECK-LABEL: tt.func public @int8(
  // MBP-LABEL: tt.func public @int8(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @int8(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 64 : i32}, %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c64_i32 = arith.constant 64 : i32
    %c66_i32 = arith.constant 66 : i32
    %c67_i32 = arith.constant 67 : i32
    // CHECK: %[[PREFIX:.*]] = tt.make_tensor_descriptor {{.*}}, [%c64_i32, %c64_i32_0]
    // CHECK: tt.descriptor_load %[[PREFIX]]
    // CHECK: scf.if {{.*}} -> (tensor<64xi8{{.*}}, tensor<64xi8
    // CHECK-NOT: tt.bitcast
    // CHECK-COUNT-2: arith.select
    // CHECK-NOT: arith.select
    // CHECK: %[[PREFIX3:.*]] = tt.make_tensor_descriptor {{.*}}, [%c64_i32, %c64_i32_4]
    // CHECK: scf.for
    // CHECK:   tt.descriptor_load %[[PREFIX3]]
    // CHECK-NOT: arith.select {{.*}} : tensor
    // CHECK: scf.for
    // CHECK:   tt.descriptor_load %[[PREFIX3]]
    // CHECK-COUNT-3: arith.select
    // CHECK: scf.for
    // CHECK:   tt.descriptor_load %[[PREFIX3]]
    // CHECK-NOT: arith.select
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c66_i32], [%pitch, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<64x64xsi8, #blocked>
    %1 = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x64xsi8, #blocked> -> tensor<64x64xi8, #blocked>
    %2 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<64x64xi8, #blocked>
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      %o = arith.muli %i, %c64_i32 : i32
      %t = tt.descriptor_load %2[%c0_i32, %o] : !tt.tensordesc<64x64xi8, #blocked> -> tensor<64x64xi8, #blocked>
    }
    tt.return
  }

  // COM: Left alone: rounded width below 64 bytes, padding not zero, width not constant or already aligned, packed fp4,
  // COM: an index MaterializeBlockPointer cannot prove aligned (also in a loop),
  // COM: a loop-invariant index with more than one dropped column.
  // CHECK-LABEL: tt.func public @not_matched(
  tt.func public @not_matched(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %k: i32, %fp4: !tt.ptr<!tt.fp4e2m1x2> {tt.divisibility = 16 : i32}, %unaligned: i32, %n: i32, %i8: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c31_i32 = arith.constant 31 : i32
    %c64_i32 = arith.constant 64 : i32
    %c66_i32 = arith.constant 66 : i32
    %c67_i32 = arith.constant 67 : i32
    // CHECK-NOT: scf.if
    // CHECK-NOT: tt.load
    // CHECK-NOT: arith.select
    // CHECK: scf.for
    // CHECK-NOT: scf.if
    // CHECK-NOT: tt.load
    // CHECK-NOT: arith.select
    // CHECK-NOT: scf.for
    // CHECK: tt.return
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c31_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %1 = tt.descriptor_load %0[%c0_i32, %c0_i32] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    %2 = tt.make_tensor_descriptor %base, [%c64_i32, %k], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %3 = tt.descriptor_load %2[%c0_i32, %c0_i32] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    %4 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] {padding = 2 : i32} : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %5 = tt.descriptor_load %4[%c0_i32, %c0_i32] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    %6 = tt.make_tensor_descriptor %base, [%c64_i32, %c66_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %7 = tt.descriptor_load %6[%c0_i32, %c0_i32] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    %8 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %9 = tt.descriptor_load %8[%c0_i32, %unaligned] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    %10 = tt.make_tensor_descriptor %fp4, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<!tt.fp4e2m1x2>, !tt.tensordesc<64x64x!tt.fp4e2m1x2, #blocked>
    %11 = tt.descriptor_load %10[%c0_i32, %c0_i32] : !tt.tensordesc<64x64x!tt.fp4e2m1x2, #blocked> -> tensor<64x64x!tt.fp4e2m1x2, #blocked>
    %c1_i32 = arith.constant 1 : i32
    %c33_i32 = arith.constant 33 : i32
    %13 = tt.make_tensor_descriptor %i8, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<64x64xi8, #blocked>
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      %x = arith.muli %i, %c33_i32 : i32
      %t = tt.descriptor_load %8[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %u = tt.descriptor_load %13[%c0_i32, %c64_i32] : !tt.tensordesc<64x64xi8, #blocked> -> tensor<64x64xi8, #blocked>
    }
    tt.return
  }

  // COM: Offsets: runtime bounds with a chained accumulator, an iteration argument, decreasing with a step above one,
  // COM: two loads whose hull skips the one that never reaches, and a tensor iteration argument.
  // CHECK-LABEL: tt.func public @split_forms(
  // MBP-LABEL: tt.func public @split_forms(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @split_forms(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %start: i32, %end: i32, %n: i32) -> tensor<64x32xf32, #blocked> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c11_i32 = arith.constant 11 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    %c200_i32 = arith.constant 200 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #blocked>
    %t0 = arith.constant dense<0> : tensor<1xi32, #b1>
    %t32 = arith.constant dense<32> : tensor<1xi32, #b1>
    // CHECK: %[[FULL:.*]] = tt.make_tensor_descriptor {{.*}}, [%c64_i32, %c67_i32]
    // CHECK: %[[W:.*]] = arith.constant 66 : i32
    // CHECK: %[[PREFIX:.*]] = tt.make_tensor_descriptor {{.*}}, [%c64_i32, %[[W]]]
    // CHECK-NOT: tt.descriptor_load %[[FULL]]
    // CHECK: %[[A:.*]] = scf.for
    // CHECK:   tt.descriptor_load %[[PREFIX]]
    // CHECK-NOT: scf.if
    // CHECK-NOT: arith.select {{.*}}tensor<64x32xi1
    // CHECK: %[[B:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[A]])
    // CHECK:   %[[TILE:.*]] = tt.descriptor_load %[[PREFIX]]
    // CHECK-NOT: scf.if
    // CHECK:   tt.load
    // CHECK:   arith.select {{.*}}, %[[TILE]]
    // CHECK:   scf.yield
    // CHECK: %[[C:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[B]])
    // CHECK:   tt.descriptor_load %[[PREFIX]]
    // CHECK-NOT: arith.select {{.*}}tensor<64x32xi1
    // CHECK: scf.for {{.*}} -> (tensor<64x32xf32, #blocked>, i32)
    // CHECK: scf.for {{.*}} iter_args({{.*}} = %{{.*}}#0, %{{.*}} = %{{[^#]*}})
    // CHECK-COUNT-7: scf.for
    // CHECK-NOT: scf.for
    // CHECK: tt.return
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %r0 = scf.for %i = %start to %end step %c1_i32 iter_args(%acc = %zero) -> (tensor<64x32xf32, #blocked>) : i32 {
      %x = arith.muli %i, %c32_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %e = arith.extf %t : tensor<64x32xf16, #blocked> to tensor<64x32xf32, #blocked>
      %s = arith.addf %acc, %e : tensor<64x32xf32, #blocked>
      scf.yield %s : tensor<64x32xf32, #blocked>
    }
    %r1:2 = scf.for %i = %c0_i32 to %n step %c1_i32 iter_args(%acc = %r0, %off = %c0_i32) -> (tensor<64x32xf32, #blocked>, i32) : i32 {
      %t = tt.descriptor_load %0[%c0_i32, %off] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %e = arith.extf %t : tensor<64x32xf16, #blocked> to tensor<64x32xf32, #blocked>
      %s = arith.addf %acc, %e : tensor<64x32xf32, #blocked>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %s, %next : tensor<64x32xf32, #blocked>, i32
    }
    %1 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %i = %c3_i32 to %c11_i32 step %c2_i32 : i32 {
      %m = arith.muli %i, %c32_i32 : i32
      %x = arith.subi %c200_i32, %m : i32
      %t = tt.descriptor_load %1[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    }
    // COM: A tensor iteration argument is no seed and no offset.
    scf.for %i = %c0_i32 to %n step %c1_i32 iter_args(%v = %t0) -> (tensor<1xi32, #b1>) : i32 {
      %x = arith.muli %i, %c32_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %u0 = tt.unsplat %v : tensor<1xi32, #b1>
      %u = arith.muli %u0, %c32_i32 : i32
      %t2 = tt.descriptor_load %0[%c0_i32, %u] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %vn = arith.addi %v, %t32 : tensor<1xi32, #b1>
      scf.yield %vn : tensor<1xi32, #b1>
    }
    tt.return %r1#0 : tensor<64x32xf32, #blocked>
  }

  // COM: The second load never reaches a dropped column and does not widen the middle loop: iterations [2, 3) of 10.
  // FOLD-LABEL: tt.func public @hull(
  // MBP-LABEL: tt.func public @hull(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @hull(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c10_i32 = arith.constant 10 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    %c4096_i32 = arith.constant 4096 : i32
    // FOLD: scf.for %{{.*}} = %c0_i32 to %c2_i32
    // FOLD-NOT: scf.for
    // FOLD-COUNT-2: arith.select
    // FOLD: scf.for %{{.*}} = %c3_i32 to %c10_i32
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %1 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %i = %c0_i32 to %c10_i32 step %c1_i32 : i32 {
      %x = arith.muli %i, %c32_i32 : i32
      %y = arith.addi %x, %c4096_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %u = tt.descriptor_load %1[%c0_i32, %y] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
      tt.descriptor_store %1[%c0_i32, %y], %u : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    tt.return
  }

  // COM: The second loop continues the first loop's tile counter; each merges at x = 64.
  // FOLD-LABEL: tt.func public @chain_iter(
  // MBP-LABEL: tt.func public @chain_iter(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @chain_iter(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    // FOLD: scf.for
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c64_i32]
    // FOLD: tt.load
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c96_i32]
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c64_i32]
    // FOLD: tt.load
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c96_i32]
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %r0 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%k = %c0_i32) -> (i32) : i32 {
      %x = arith.muli %k, %c32_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
      %kn = arith.addi %k, %c1_i32 : i32
      scf.yield %kn : i32
    }
    %r1 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%k = %r0) -> (i32) : i32 {
      %x = arith.muli %k, %c32_i32 : i32
      %y = arith.subi %x, %c64_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %y] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %y], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
      %kn = arith.addi %k, %c1_i32 : i32
      scf.yield %kn : i32
    }
    tt.return
  }

  // COM: The second loop starts at the first loop's result.
  // FOLD-LABEL: tt.func public @chain_lb(
  // MBP-LABEL: tt.func public @chain_lb(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @chain_lb(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c6_i32 = arith.constant 6 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    // FOLD: scf.for
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c64_i32]
    // FOLD: tt.load
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c96_i32]
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c64_i32]
    // FOLD: tt.load
    // FOLD: tt.descriptor_load {{.*}}[%c0_i32, %c96_i32]
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %r0 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%k = %c0_i32) -> (i32) : i32 {
      %x = arith.muli %i, %c32_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
      %kn = arith.addi %k, %c1_i32 : i32
      scf.yield %kn : i32
    }
    scf.for %j = %r0 to %c6_i32 step %c1_i32 : i32 {
      %x = arith.muli %j, %c32_i32 : i32
      %y = arith.subi %x, %c64_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %y] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %y], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    tt.return
  }

  // COM: Only the innermost loop is split.
  // CHECK-LABEL: tt.func public @nested(
  // MBP-LABEL: tt.func public @nested(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @nested(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %n: i32) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    // CHECK: scf.for
    // CHECK-COUNT-3: scf.for
    // CHECK-NOT: scf.for
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %j = %c0_i32 to %n step %c1_i32 : i32 {
      %o = arith.muli %j, %c32_i32 : i32
      %t0 = tt.descriptor_load %0[%c0_i32, %o] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
        %x = arith.muli %i, %c32_i32 : i32
        %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      }
    }
    tt.return
  }

  // COM: Indexed by the induction variable of a nested loop itself, as a persistent GEMM's K loop is (issue #8993), and
  // COM: by that of a nested loop started at the outer induction variable: each inner loop is split.
  // CHECK-LABEL: tt.func public @nested_iv(
  // CHECK: scf.for %[[J:[^ ]+]] = %c0_i32
  // CHECK: scf.for %{{.*}} = %c0_i32 to %[[B0:[^ ]+]] step
  // CHECK-NOT: tt.load
  // CHECK: scf.for %{{.*}} = %[[B0]] to %[[B1:[^ ]+]] step
  // CHECK-NOT: scf.if
  // CHECK: tt.load
  // CHECK: arith.select {{.*}} : tensor<64x32xi1
  // CHECK: scf.for %{{.*}} = %[[B1]] to %c128_i32 step
  // CHECK-NOT: tt.load
  // CHECK: scf.for %{{.*}} = %[[J]] to %[[B2:[^ ]+]] step
  // CHECK-NOT: tt.load
  // CHECK: scf.for %{{.*}} = %[[B2]] to %[[B3:[^ ]+]] step
  // CHECK-NOT: scf.if
  // CHECK: tt.load
  // CHECK: arith.select {{.*}} : tensor<64x32xi1
  // CHECK: scf.for %{{.*}} = %[[B3]] to %c128_i32 step
  // CHECK-NOT: tt.load
  // CHECK-NOT: scf.for
  // CHECK: tt.return
  // MBP-LABEL: tt.func public @nested_iv(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @nested_iv(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %n: i32) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %j = %c0_i32 to %n step %c32_i32 : i32 {
      scf.for %k = %c0_i32 to %c128_i32 step %c32_i32 : i32 {
        %t = tt.descriptor_load %0[%c0_i32, %k] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      }
      scf.for %k = %j to %c128_i32 step %c32_i32 : i32 {
        %t = tt.descriptor_load %0[%c0_i32, %k] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      }
    }
    tt.return
  }

  // COM: Not affine, may trap or may wrap, an i64 loop, or the inner loop of a tt.flatten nest (FuseNestedLoops fuses
  // COM: only one inner loop): the loop stays whole and the load merges under a branch.
  // CHECK-LABEL: tt.func public @not_affine(
  // MBP-LABEL: tt.func public @not_affine(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @not_affine(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %n: i32, %a: i32, %d: i32, %n8: i8, %n64: i64) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i8 = arith.constant 0 : i8
    %c1_i8 = arith.constant 1 : i8
    %c32_i8 = arith.constant 32 : i8
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    // CHECK: scf.for
    // CHECK:   scf.if
    // CHECK:   arith.select
    // CHECK: scf.for
    // CHECK:   scf.if
    // CHECK:     arith.divsi
    // CHECK:     tt.descriptor_load
    // CHECK: scf.for
    // CHECK:   scf.if
    // CHECK:   arith.select
    // CHECK: scf.for
    // CHECK:   scf.if
    // CHECK:   arith.select
    // CHECK: scf.for
    // CHECK:   scf.for
    // CHECK:     scf.if
    // CHECK:     arith.select
    // CHECK: } {tt.flatten}
    // CHECK-NOT: scf.for
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      %sq = arith.muli %i, %i : i32
      %x = arith.muli %sq, %c32_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    }
    // COM: The division runs only when d is not zero.
    %nz = arith.cmpi ne, %d, %c0_i32 : i32
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      scf.if %nz {
        %q = arith.divsi %a, %d : i32
        %qm = arith.muli %q, %c32_i32 : i32
        %m = arith.muli %i, %c32_i32 : i32
        %x = arith.addi %m, %qm : i32
        %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      }
    }
    // COM: The offset wraps in 8 bits.
    scf.for %i = %c0_i8 to %n8 step %c1_i8 : i8 {
      %x8 = arith.muli %i, %c32_i8 : i8
      %x = arith.extsi %x8 : i8 to i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    }
    %c0_i64 = arith.constant 0 : i64
    scf.for %i = %c0_i64 to %n64 step %c1_i64 iter_args(%off = %c0_i32) -> (i32) : i64 {
      %t = tt.descriptor_load %0[%c0_i32, %off] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %next : i32
    }
    scf.for %j = %c0_i32 to %n step %c1_i32 : i32 {
      scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
        %x = arith.muli %i, %c32_i32 : i32
        %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
        tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
      }
    } {tt.flatten}
    tt.return
  }

  // COM: A loop-invariant offset versions the loop: the first loop never merges, the second merges in every iteration.
  // COM: With x = 64 only the second runs, with x = 32 only the first.
  // CHECK-LABEL: tt.func public @invariant(
  // CHECK: scf.for
  // CHECK-NOT: tt.load
  // CHECK: scf.for
  // CHECK-NOT: scf.if
  // CHECK: tt.load
  // CHECK: arith.select
  // FOLD-LABEL: tt.func public @invariant(
  // FOLD: scf.for %{{.*}} = %c0_i32 to %c8_i32
  // FOLD: tt.load
  // FOLD: scf.for %{{.*}} = %c0_i32 to %c8_i32
  // FOLD-NOT: tt.load
  // FOLD-NOT: scf.for
  // FOLD: tt.return
  // MBP-LABEL: tt.func public @invariant(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @invariant(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 32 : i32}, %n: i32) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    scf.for %i = %c0_i32 to %c8_i32 step %c1_i32 : i32 {
      %t = tt.descriptor_load %0[%c0_i32, %c64_i32] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %c64_i32], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    scf.for %i = %c0_i32 to %c8_i32 step %c1_i32 : i32 {
      %t = tt.descriptor_load %0[%c0_i32, %c32_i32] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %c32_i32], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    tt.return
  }

  // COM: i32 wraps. The offset i * 2^30 + 64 is 64 again at i = 4, so every iteration merges. The second loop is
  // COM: not split, as a boundary past its last iteration would be above INT32_MAX.
  // FOLD-LABEL: tt.func public @wrap(
  // FOLD: scf.for %{{.*}} = %c0_i32 to %c5_i32 step %c1_i32
  // FOLD-NOT: scf.if
  // FOLD: tt.load
  // FOLD-NOT: scf.for
  // FOLD: scf.for %{{.*}} = %c2147483640_i32 to %c2147483647_i32 step %c4_i32
  // FOLD: scf.if
  // FOLD-NOT: scf.for
  // FOLD: tt.return
  // MBP-LABEL: tt.func public @wrap(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @wrap(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}) {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %c64_i32 = arith.constant 64 : i32
    %c67_i32 = arith.constant 67 : i32
    %c2p30_i32 = arith.constant 1073741824 : i32
    %lb = arith.constant 2147483640 : i32
    %ub = arith.constant 2147483647 : i32
    %c2147483580_i32 = arith.constant 2147483580 : i32
    %0 = tt.make_tensor_descriptor %base, [%c64_i32, %c67_i32], [%pitch, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    scf.for %i = %c0_i32 to %c5_i32 step %c1_i32 : i32 {
      %m = arith.muli %i, %c2p30_i32 : i32
      %x = arith.addi %m, %c64_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    scf.for %i = %lb to %ub step %c4_i32 : i32 {
      %x = arith.subi %i, %c2147483580_i32 : i32
      %t = tt.descriptor_load %0[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      tt.descriptor_store %0[%c0_i32, %x], %t : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    tt.return
  }
}

// -----

// COM: A load feeding a DPAS operand: the columns go through a sub-group shuffle, no shared memory.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
#bt = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [4, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func public @dpas_gemm(
  // MBP-LABEL: tt.func public @dpas_gemm(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @dpas_gemm(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x32xf32, #dpas> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %K = arith.constant 7347 : i32
    %lda = arith.constant 7424 : i64
    %ldb = arith.constant 32 : i64
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #dpas>
    %da = tt.make_tensor_descriptor %a, [%c64_i32, %K], [%lda, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %db = tt.make_tensor_descriptor %b, [%K, %c32_i32], [%ldb, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<32x32xf16, #blocked>
    // CHECK: scf.for
    // CHECK-NOT: tt.load
    // CHECK: scf.for
    // CHECK: tt.load {{.*}} : tensor<64x!tt.ptr<f16>, #linear>
    // CHECK: ttg.convert_layout {{.*}} : tensor<64xf16, #linear> -> tensor<64xf16, #ttg.slice<{dim = 1, parent = #ttg.dot_op<
    // CHECK: scf.for
    // CHECK-NOT: tt.load
    %r = scf.for %k = %c0_i32 to %K step %c32_i32 iter_args(%acc = %zero) -> (tensor<64x32xf32, #dpas>) : i32 {
      %ta = tt.descriptor_load %da[%c0_i32, %k] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
      %tb = tt.descriptor_load %db[%k, %c0_i32] : !tt.tensordesc<32x32xf16, #blocked> -> tensor<32x32xf16, #blocked>
      %ca = ttg.convert_layout %ta : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot0>
      %cb = ttg.convert_layout %tb : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #dot1>
      %d = tt.dot %ca, %cb, %acc, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x32xf16, #dot1> -> tensor<64x32xf32, #dpas>
      scf.yield %d : tensor<64x32xf32, #dpas>
    }
    tt.return %r : tensor<64x32xf32, #dpas>
  }

  // COM: The columns are read at the load, before a store to the same tile.
  // CHECK-LABEL: tt.func public @store_between(
  // MBP-LABEL: tt.func public @store_between(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @store_between(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 32 : i32}, %tb: tensor<32x32xf16, #blocked>) -> tensor<64x32xf32, #dpas> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %K = arith.constant 67 : i32
    %lda = arith.constant 128 : i64
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #dpas>
    %zt = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked>
    // CHECK: tt.descriptor_load
    // CHECK: tt.load
    // CHECK: tt.descriptor_store
    // CHECK: ttg.convert_layout
    // CHECK: arith.select
    %da = tt.make_tensor_descriptor %a, [%c64_i32, %K], [%lda, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %ta = tt.descriptor_load %da[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    tt.descriptor_store %da[%c0_i32, %x], %zt : !tt.tensordesc<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    %ca = ttg.convert_layout %ta : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot0>
    %cb = ttg.convert_layout %tb : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #dot1>
    %d = tt.dot %ca, %cb, %zero, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x32xf16, #dot1> -> tensor<64x32xf32, #dpas>
    tt.return %d : tensor<64x32xf32, #dpas>
  }

  // COM: A dot_op convert inside a loop does not repeat the merge.
  // CHECK-LABEL: tt.func public @convert_in_loop(
  // MBP-LABEL: tt.func public @convert_in_loop(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @convert_in_loop(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %x: i32 {tt.divisibility = 32 : i32}, %tb: tensor<32x32xf16, #blocked>, %n: i32) -> tensor<64x32xf32, #dpas> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %K = arith.constant 67 : i32
    %lda = arith.constant 128 : i64
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #dpas>
    // CHECK: tt.load
    // CHECK: scf.for
    // CHECK-NOT: scf.if
    // CHECK-NOT: tt.load
    %da = tt.make_tensor_descriptor %a, [%c64_i32, %K], [%lda, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x32xf16, #blocked>
    %ta = tt.descriptor_load %da[%c0_i32, %x] : !tt.tensordesc<64x32xf16, #blocked> -> tensor<64x32xf16, #blocked>
    %r = scf.for %i = %c0_i32 to %n step %c1_i32 iter_args(%acc = %zero) -> (tensor<64x32xf32, #dpas>) : i32 {
      %ca = ttg.convert_layout %ta : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot0>
      %cb = ttg.convert_layout %tb : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #dot1>
      %d = tt.dot %ca, %cb, %acc, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x32xf16, #dot1> -> tensor<64x32xf32, #dpas>
      scf.yield %d : tensor<64x32xf32, #dpas>
    }
    tt.return %r : tensor<64x32xf32, #dpas>
  }

  // COM: A transposed operand is patched after the transpose, so tt.trans still reads the load and can fold into a
  // COM: column-major load.
  // CHECK-LABEL: tt.func public @trans_operand(
  // CHECK: %[[L:.*]] = tt.descriptor_load
  // CHECK: scf.if
  // CHECK: tt.load
  // CHECK: tt.trans %[[L]]
  // CHECK: %[[CB:.*]] = ttg.convert_layout {{.*}} -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1
  // CHECK: tt.expand_dims {{.*}} {axis = 1 : i32}
  // CHECK: arith.select {{.*}}, %[[CB]] :
  // CHECK: tt.dot
  // MBP-LABEL: tt.func public @trans_operand(
  // MBP-NOT: tt.descriptor_load {{[^{"]*(\{[^"]*\})?}} : !tt.tensordesc
  // MBP: tt.return
  tt.func public @trans_operand(%b: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %y: i32 {tt.divisibility = 32 : i32}, %ta: tensor<64x32xf16, #blocked>) -> tensor<64x32xf32, #dpas> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %K = arith.constant 67 : i32
    %ldb = arith.constant 128 : i64
    %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #dpas>
    %db = tt.make_tensor_descriptor %b, [%c32_i32, %K], [%ldb, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<32x32xf16, #blocked>
    %tb = tt.descriptor_load %db[%c0_i32, %y] : !tt.tensordesc<32x32xf16, #blocked> -> tensor<32x32xf16, #blocked>
    %tt = tt.trans %tb {order = array<i32: 1, 0>} : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #bt>
    %ca = ttg.convert_layout %ta : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot0>
    %cb = ttg.convert_layout %tt : tensor<32x32xf16, #bt> -> tensor<32x32xf16, #dot1>
    %d = tt.dot %ca, %cb, %zero, inputPrecision = tf32 : tensor<64x32xf16, #dot0> * tensor<32x32xf16, #dot1> -> tensor<64x32xf32, #dpas>
    tt.return %d : tensor<64x32xf32, #dpas>
  }
}
