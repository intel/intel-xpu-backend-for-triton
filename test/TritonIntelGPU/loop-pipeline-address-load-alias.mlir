// RUN: triton-opt %s -split-input-file -tritonintelgpu-pipeline="num-stages=2" | FileCheck %s
// RUN: triton-opt %s -split-input-file -tritonintelgpu-pipeline="num-stages=3" | FileCheck %s --check-prefix=S3

// The schedule moves a prefetch's address computation numStages - 1 iterations
// ahead and the loads ahead of the other ops of their iteration. A load whose
// address needs a load the loop may clobber, or an op with side effects, gets
// no prefetch. A load after an op that may clobber it keeps its place and its
// prefetch; a loop whose prefetch slice would move a load ahead of such an op
// is not pipelined.

// COM: The tt.store of iteration k writes the index iteration k + 1 loads. The
// COM: index feeds the address of one load and the mask of the other.
// CHECK-LABEL: @addr_load_store_in_loop
// CHECK-NOT: prefetch
// CHECK: scf.for {{.*}} -> (tensor<128x256xf32, #{{[a-z]+}}>) : i32
// CHECK: %[[KOFF:.*]] = tt.load
// CHECK: tt.descriptor_load %{{.*}}[%{{.*}}, %[[KOFF]]]
// CHECK: tt.load {{.*}}tensor<64x256x!tt.ptr<f16>
// CHECK: tt.store
// CHECK-NOT: prefetch
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @addr_load_store_in_loop(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %base = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x256x!tt.ptr<f16>, #dot1>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %p = tt.addptr %idx, %k : !tt.ptr<i32>, i32
      %koff = tt.load %p : !tt.ptr<i32>
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %off = arith.muli %k, %c64_i32 : i32
      %offs = tt.splat %off : i32 -> tensor<64x256xi32, #dot1>
      %ptrs = tt.addptr %base, %offs : tensor<64x256x!tt.ptr<f16>, #dot1>, tensor<64x256xi32, #dot1>
      %inb = arith.cmpi slt, %koff, %arg5 : i32
      %mask = tt.splat %inb : i1 -> tensor<64x256xi1, #dot1>
      %b = tt.load %ptrs, %mask {ttig.block_io = "row_major"} : tensor<64x256x!tt.ptr<f16>, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      %k1 = arith.addi %k, %c1_i32 : i32
      %q = tt.addptr %idx, %k1 : !tt.ptr<i32>, i32
      %next = arith.addi %koff, %c64_i32 : i32
      tt.store %q, %next : !tt.ptr<i32>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: The same loop without the tt.store: nothing clobbers the index load.
// CHECK-LABEL: @addr_load_no_store
// CHECK: ttig.descriptor_prefetch
// CHECK: ttig.descriptor_prefetch
// CHECK: scf.for
// CHECK: tt.load
// CHECK: ttig.descriptor_prefetch
// CHECK: ttig.descriptor_prefetch
// CHECK: tt.descriptor_load
// CHECK: tt.descriptor_load
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @addr_load_no_store(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %p = tt.addptr %idx, %k : !tt.ptr<i32>, i32
      %koff = tt.load %p : !tt.ptr<i32>
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: A store to another argument before the loads of its iteration (as in
// COM: FLA's chunk_fwd_kernel_h): the loads keep their place after it, and
// COM: keep their prefetches.
// CHECK-LABEL: @store_then_load_same_iteration
// CHECK: ttig.descriptor_prefetch
// CHECK: ttig.descriptor_prefetch
// CHECK: scf.for
// CHECK: ttig.descriptor_prefetch
// CHECK: ttig.descriptor_prefetch
// CHECK: tt.store
// CHECK: tt.descriptor_load
// CHECK: tt.descriptor_load
// CHECK: tt.dot
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @store_then_load_same_iteration(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %v = arith.constant 1.000000e+00 : f16
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %koff = arith.muli %k, %c64_i32 : i32
      %p = tt.addptr %out, %koff : !tt.ptr<f16>, i32
      tt.store %p, %v : !tt.ptr<f16>
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: The same body with the store after the loads: the schedule keeps it
// COM: after them.
// CHECK-LABEL: @load_then_store_same_iteration
// CHECK: ttig.descriptor_prefetch
// CHECK: ttig.descriptor_prefetch
// CHECK: scf.for
// CHECK: ttig.descriptor_prefetch
// CHECK: ttig.descriptor_prefetch
// CHECK: tt.descriptor_load
// CHECK: tt.descriptor_load
// CHECK: tt.store
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @load_then_store_same_iteration(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %v = arith.constant 1.000000e+00 : f16
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %koff = arith.muli %k, %c64_i32 : i32
      %p = tt.addptr %arg0, %koff : !tt.ptr<f16>, i32
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      tt.store %p, %v : !tt.ptr<f16>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: An atomic in the loads' address slice: in stage 0 it would also run in
// COM: the prologue, unmasked.
// CHECK-LABEL: @atomic_feeds_address
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK-NOT: tt.atomic_rmw
// CHECK: scf.for
// CHECK: tt.atomic_rmw
// CHECK-NOT: tt.atomic_rmw
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @atomic_feeds_address(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %counter: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %true = arith.constant true
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %t = tt.atomic_rmw add, relaxed, gpu, %counter, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
      %koff = arith.muli %t, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: An atomic of the previous iteration, carried in an iter_arg, in the
// COM: address of descA only: descA gets no prefetch, descB keeps its own.
// CHECK-LABEL: @atomic_through_iter_arg
// CHECK-NOT: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: ttig.descriptor_prefetch {{.*}}<64x256xf16>
// CHECK-NOT: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: scf.for
// CHECK-NOT: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: ttig.descriptor_prefetch {{.*}}<64x256xf16>
// CHECK-NOT: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @atomic_through_iter_arg(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %counter: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %true = arith.constant true
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result:2 = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst, %t = %c0_i32) -> (tensor<128x256xf32, #dpas>, i32) : i32 {
      %koff = arith.muli %t, %c64_i32 : i32
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%off, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      %t_next = tt.atomic_rmw add, relaxed, gpu, %counter, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
      scf.yield %d, %t_next : tensor<128x256xf32, #dpas>, i32
    }
    tt.return %result#0 : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: The index load of the next iteration, carried in an iter_arg, ahead of
// COM: a store to the index the iteration after it loads. At num-stages=3 the
// COM: prefetch moves that load to stage 1, ahead of the store of the
// COM: iteration before. At num-stages=2 stage 1 is the last stage, so the
// COM: load stays in its own iteration, ahead of its store: both get prefetches.
// CHECK-LABEL: @addr_load_through_iter_arg
// CHECK-DAG: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK-DAG: ttig.descriptor_prefetch {{.*}}<64x256xf16>
// CHECK: scf.for
// CHECK-DAG: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK-DAG: ttig.descriptor_prefetch {{.*}}<64x256xf16>
// CHECK: tt.return
// S3-LABEL: @addr_load_through_iter_arg
// S3-NOT: ttig.descriptor_prefetch
// S3: scf.for {{.*}} -> (tensor<128x256xf32, #{{[a-z]+}}>, i32) : i32
// S3-NOT: ttig.descriptor_prefetch
// S3: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @addr_load_through_iter_arg(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result:2 = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst, %koff = %c0_i32) -> (tensor<128x256xf32, #dpas>, i32) : i32 {
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      %k1 = arith.addi %k, %c1_i32 : i32
      %p = tt.addptr %idx, %k1 : !tt.ptr<i32>, i32
      %koff_next = tt.load %p : !tt.ptr<i32>
      %k2 = arith.addi %k1, %c1_i32 : i32
      %q = tt.addptr %idx, %k2 : !tt.ptr<i32>, i32
      %next = arith.addi %koff_next, %c64_i32 : i32
      tt.store %q, %next : !tt.ptr<i32>
      scf.yield %d, %koff_next : tensor<128x256xf32, #dpas>, i32
    }
    tt.return %result#0 : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: The same loop with the store before the index load. The prefetch slice
// COM: moves that load ahead of the store: not pipelined.
// CHECK-LABEL: @addr_load_iter_arg_after_store
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK: tt.return
// S3-LABEL: @addr_load_iter_arg_after_store
// S3-NOT: ttig.descriptor_prefetch
// S3: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @addr_load_iter_arg_after_store(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result:2 = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst, %koff = %c0_i32) -> (tensor<128x256xf32, #dpas>, i32) : i32 {
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      %k1 = arith.addi %k, %c1_i32 : i32
      %p = tt.addptr %idx, %k1 : !tt.ptr<i32>, i32
      %next = arith.addi %koff, %c64_i32 : i32
      tt.store %p, %next : !tt.ptr<i32>
      %koff_next = tt.load %p : !tt.ptr<i32>
      scf.yield %d, %koff_next : tensor<128x256xf32, #dpas>, i32
    }
    tt.return %result#0 : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: An atomic in the address of a load that is not a prefetch candidate
// COM: (no ttig.block_io): the atomic stays in place, once, and the load keeps
// COM: its place after it; the candidate keeps its prefetch.
// CHECK-LABEL: @atomic_feeds_non_candidate_load
// CHECK-NOT: tt.atomic_rmw
// CHECK: scf.for
// CHECK: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: tt.descriptor_load {{.*}}<128x64xf16>
// CHECK: tt.atomic_rmw
// CHECK-NOT: tt.atomic_rmw
// CHECK: tt.descriptor_load {{.*}}<64x256xf16>
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @atomic_feeds_non_candidate_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %counter: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %true = arith.constant true
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %off] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %t = tt.atomic_rmw add, relaxed, gpu, %counter, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
      %koff = arith.muli %t, %c64_i32 : i32
      %b = tt.descriptor_load %descB[%koff, %c0_i32] : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: A store between a prefetch candidate and a load that is not one (no
// COM: ttig.block_io): the second load keeps its place after the store; the
// COM: candidate keeps its prefetch.
// CHECK-LABEL: @store_then_non_candidate_load
// CHECK: scf.for
// CHECK: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: tt.descriptor_load {{.*}}<128x64xf16>
// CHECK: tt.store
// CHECK: tt.descriptor_load {{.*}}<64x256xf16>
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @store_then_non_candidate_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %v = arith.constant 1.000000e+00 : f16
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %off] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %p = tt.addptr %arg1, %off : !tt.ptr<f16>, i32
      tt.store %p, %v : !tt.ptr<f16>
      %b = tt.descriptor_load %descB[%off, %c0_i32] : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: The same loop with a tt.load of a tensor of pointers after the store:
// COM: that load keeps its place after the store too.
// CHECK-LABEL: @store_then_tensor_of_ptrs_load
// CHECK: scf.for
// CHECK: ttig.descriptor_prefetch {{.*}}<128x64xf16>
// CHECK: tt.descriptor_load {{.*}}<128x64xf16>
// CHECK: tt.store
// CHECK: tt.load {{.*}}tensor<64x256x!tt.ptr<f16>
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @store_then_tensor_of_ptrs_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %v = arith.constant 1.000000e+00 : f16
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %base = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x256x!tt.ptr<f16>, #dot1>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %off] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %p = tt.addptr %arg1, %off : !tt.ptr<f16>, i32
      tt.store %p, %v : !tt.ptr<f16>
      %offs = tt.splat %off : i32 -> tensor<64x256xi32, #dot1>
      %ptrs = tt.addptr %base, %offs : tensor<64x256x!tt.ptr<f16>, #dot1>, tensor<64x256xi32, #dot1>
      %b = tt.load %ptrs : tensor<64x256x!tt.ptr<f16>, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: A block-I/O tt.load whose `other` comes, after a store, from a
// COM: descriptor load that is not a prefetch candidate (no ttig.block_io). The
// COM: prefetch reads only the pointer and the mask, so the load keeps its
// COM: prefetch, and `other` keeps its place after the store.
// CHECK-LABEL: @descriptor_loaded_other
// CHECK: scf.for
// CHECK: ttig.prefetch {{.*}}tensor<64x256x!tt.ptr<f16>
// CHECK: tt.store
// CHECK: tt.descriptor_load {{.*}}<64x256xf16>
// CHECK: tt.load {{.*}}tensor<64x256x!tt.ptr<f16>
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @descriptor_loaded_other(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %mask = arith.constant dense<true> : tensor<64x256xi1, #dot1>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %v = arith.constant 1.000000e+00 : f16
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descO = tt.make_tensor_descriptor %arg2, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %base = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x256x!tt.ptr<f16>, #dot1>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %off] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %p = tt.addptr %arg2, %off : !tt.ptr<f16>, i32
      tt.store %p, %v : !tt.ptr<f16>
      %other = tt.descriptor_load %descO[%off, %c0_i32] : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %offs = tt.splat %off : i32 -> tensor<64x256xi32, #dot1>
      %ptrs = tt.addptr %base, %offs : tensor<64x256x!tt.ptr<f16>, #dot1>, tensor<64x256xi32, #dot1>
      %b = tt.load %ptrs, %mask, %other {ttig.block_io = "row_major"} : tensor<64x256x!tt.ptr<f16>, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: A prefetch already in the body (hand-written TTGIR or an IR override)
// COM: whose address needs an index load the loop's tt.store may clobber: the
// COM: schedule would move that load numStages - 1 iterations ahead.
// CHECK-LABEL: @body_prefetch_addr_load_store
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK: scf.for {{.*}} -> (tensor<128x256xf32, #{{[a-z]+}}>) : i32
// CHECK: tt.load
// CHECK: ttig.descriptor_prefetch
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK: tt.store
// CHECK: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @body_prefetch_addr_load_store(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %descC = tt.make_tensor_descriptor %arg2, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %p = tt.addptr %idx, %k : !tt.ptr<i32>, i32
      %koff = tt.load %p : !tt.ptr<i32>
      ttig.descriptor_prefetch %descC[%koff, %c0_i32] : !tt.tensordesc<64x256xf16>
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %off] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%off, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      %k1 = arith.addi %k, %c1_i32 : i32
      %q = tt.addptr %idx, %k1 : !tt.ptr<i32>, i32
      %next = arith.addi %koff, %c64_i32 : i32
      tt.store %q, %next : !tt.ptr<i32>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: The same loop without the tt.store: the loop is pipelined.
// CHECK-LABEL: @body_prefetch_addr_load_no_store
// CHECK: ttig.descriptor_prefetch
// CHECK: scf.for
// CHECK: tt.load
// CHECK: ttig.descriptor_prefetch
// CHECK: tt.descriptor_load
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @body_prefetch_addr_load_no_store(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %descC = tt.make_tensor_descriptor %arg2, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %p = tt.addptr %idx, %k : !tt.ptr<i32>, i32
      %koff = tt.load %p : !tt.ptr<i32>
      ttig.descriptor_prefetch %descC[%koff, %c0_i32] : !tt.tensordesc<64x256xf16>
      %off = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %descA[%c0_i32, %off] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%off, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}

// -----

// COM: An elementwise candidate whose result is its next row, through an
// COM: iter_arg, and a store to that row. At num-stages=3 the prefetch would
// COM: run the candidate's load of the previous iteration ahead of that
// COM: iteration's store: no prefetch. The expander rejects such a loop
// COM: anyway (the candidate lands in two stages); the check keeps a stray
// COM: prefetch out of it.
// S3-LABEL: @elementwise_self_index_store
// S3-NOT: ttig.descriptor_prefetch
// S3: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.support_prefetch_256b"} {
  tt.func public @elementwise_self_index_store(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %M: i32, %n: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c32_i64 = arith.constant 32 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%M, %c32_i32], [%c32_i64, %c1_i64] : <i32>, <32x32xi32>
    %res = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%row = %c0_i32) -> (i32) : i32 {
      %t = tt.descriptor_load %desc[%row, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x32xi32> -> tensor<32x32xi32, #blocked>
      %r1 = "tt.reduce"(%t) <{axis = 1 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %mx = arith.maxsi %a, %b : i32
        tt.reduce.return %mx : i32
      }) : (tensor<32x32xi32, #blocked>) -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %m = "tt.reduce"(%r1) <{axis = 0 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %mx = arith.maxsi %a, %b : i32
        tt.reduce.return %mx : i32
      }) : (tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>) -> i32
      %off = arith.muli %m, %c32_i32 : i32
      %p = tt.addptr %arg0, %off : !tt.ptr<i32>, i32
      tt.store %p, %k : !tt.ptr<i32>
      scf.yield %m : i32
    }
    tt.return %res : i32
  }
}

// -----

// COM: An elementwise candidate whose row comes from a load the loop's
// COM: tt.store may clobber: no prefetch.
// CHECK-LABEL: @elementwise_addr_load_store
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK: tt.return
// S3-LABEL: @elementwise_addr_load_store
// S3-NOT: ttig.descriptor_prefetch
// S3: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io", "ttig.support_prefetch_256b"} {
  tt.func public @elementwise_addr_load_store(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32>, %M: i32, %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %arg0, [%M, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16>
    %dout = tt.make_tensor_descriptor %out, [%M, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16>
    scf.for %k = %c0_i32 to %n step %c1_i32 : i32 {
      %p = tt.addptr %idx, %k : !tt.ptr<i32>, i32
      %row = tt.load %p : !tt.ptr<i32>
      %t = tt.descriptor_load %desc[%row, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #blocked>
      tt.descriptor_store %dout[%row, %c0_i32], %t : !tt.tensordesc<32x64xf16>, tensor<32x64xf16, #blocked>
      %k1 = arith.addi %k, %c1_i32 : i32
      %q = tt.addptr %idx, %k1 : !tt.ptr<i32>, i32
      %next = arith.addi %row, %c64_i32 : i32
      tt.store %q, %next : !tt.ptr<i32>
    }
    tt.return
  }
}

// -----

// COM: A tt.descriptor_load in the loads' address slice: predicateOp cannot
// COM: mask it, so in stage 0 it would run in the prologue even when the loop
// COM: runs zero times.
// CHECK-LABEL: @desc_load_feeds_address
// CHECK-NOT: tt.descriptor_load {{.*}}<1xi32>
// CHECK: scf.for
// CHECK-NOT: ttig.descriptor_prefetch
// CHECK: tt.return
// S3-LABEL: @desc_load_feeds_address
// S3-NOT: tt.descriptor_load {{.*}}<1xi32>
// S3: scf.for
// S3-NOT: ttig.descriptor_prefetch
// S3: tt.return
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth=1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth=2}>
#bl = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [32], order = [0]}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.support_2d_block_io"} {
  tt.func public @desc_load_feeds_address(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i64, %arg7: i64, %n: i32) -> tensor<128x256xf32, #dpas> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #dpas>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %descA = tt.make_tensor_descriptor %arg0, [%arg3, %arg5], [%arg6, %c1_i64] : <f16>, <128x64xf16>
    %descB = tt.make_tensor_descriptor %arg1, [%arg5, %arg4], [%arg7, %c1_i64] : <f16>, <64x256xf16>
    %descI = tt.make_tensor_descriptor %idx, [%n], [%c1_i64] : <i32>, <1xi32>
    %result = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x256xf32, #dpas>) : i32 {
      %kt = tt.descriptor_load %descI[%k] : !tt.tensordesc<1xi32> -> tensor<1xi32, #bl>
      %koff = tt.unsplat %kt : tensor<1xi32, #bl>
      %a = tt.descriptor_load %descA[%c0_i32, %koff] {ttig.block_io = "row_major"} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #dot0>
      %b = tt.descriptor_load %descB[%koff, %c0_i32] {ttig.block_io = "row_major"} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #dot1>
      %d = tt.dot %a, %b, %acc, inputPrecision = tf32 : tensor<128x64xf16, #dot0> * tensor<64x256xf16, #dot1> -> tensor<128x256xf32, #dpas>
      scf.yield %d : tensor<128x256xf32, #dpas>
    }
    tt.return %result : tensor<128x256xf32, #dpas>
  }
}
