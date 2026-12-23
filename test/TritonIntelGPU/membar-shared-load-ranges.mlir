// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// IGC doesn't move a shared memory load across a barrier, so a barrier between
// a local_load and the last use of what it loaded is expensive. These tests
// check that Membar prefers to avoid these ranges at equal cost, with an
// exception for adjacent DPAS operand loads that also protect buffer reuse.

// Like decode attention: Q times K, then exp, then times V. Upstream puts a
// barrier right before the load of %lv, where %p, computed from %lq and %lk,
// is still in use. We put both barriers before the local loads.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @decode_like
  tt.func public @decode_like(%pq: tensor<64x32x!tt.ptr<f32>, #blocked>, %pk: tensor<64x32x!tt.ptr<f32>, #blocked>, %pv: tensor<64x32x!tt.ptr<f32>, #blocked>, %n: i32) {
    // COM: A barrier before the store of %k.
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // COM: The other one before the local loads, and none after it.
    // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.return
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #blocked>
    %q = tt.load %pq : tensor<64x32x!tt.ptr<f32>, #blocked>
    %mq = ttg.local_alloc %q : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<64x32xf32, #blocked>) : i32 {
      %k = tt.load %pk : tensor<64x32x!tt.ptr<f32>, #blocked>
      %mk = ttg.local_alloc %k : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
      %v = tt.load %pv : tensor<64x32x!tt.ptr<f32>, #blocked>
      %mv = ttg.local_alloc %v : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
      %lq = ttg.local_load %mq : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
      %lk = ttg.local_load %mk : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
      %s = arith.mulf %lq, %lk : tensor<64x32xf32, #blocked>
      %p = math.exp %s : tensor<64x32xf32, #blocked>
      %lv = ttg.local_load %mv : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
      %o = arith.mulf %p, %lv : tensor<64x32xf32, #blocked>
      %acc1 = arith.addf %acc, %o : tensor<64x32xf32, #blocked>
      scf.yield %acc1 : tensor<64x32xf32, #blocked>
    }
    tt.store %pq, %r : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// The scratch of the convert_layout reuses the buffer of %0, so there must be
// a barrier between the load of %0 and the conversion. Every place there is
// before the last use of %2 or %3, except the one right before the load of %1.
// There only %n, computed from %2, is still in use. The barrier goes there.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @loaded_value_first
  tt.func public @loaded_value_first(%pa: tensor<64x32x!tt.ptr<f32>, #blocked>, %pb: tensor<64x32x!tt.ptr<f32>, #blocked>, %c: tensor<32x32xf32, #blocked>, %pc: tensor<32x32x!tt.ptr<f32>, #blocked1>) {
    // CHECK: llvm.fneg
    // COM: The barrier right before the load of %1.
    // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // COM: None between that load and the conversion.
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    %a = tt.load %pa : tensor<64x32x!tt.ptr<f32>, #blocked>
    %0 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %b = tt.load %pb : tensor<64x32x!tt.ptr<f32>, #blocked>
    %1 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %2 = ttg.local_load %0 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %n = arith.negf %2 : tensor<64x32xf32, #blocked>
    %3 = ttg.local_load %1 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %m = arith.mulf %n, %n : tensor<64x32xf32, #blocked>
    %5 = ttg.convert_layout %c : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    %4 = arith.addf %m, %3 : tensor<64x32xf32, #blocked>
    tt.store %pa, %4 : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %5 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// -----

// One barrier between the two local loads is enough for both the load of %1
// and the conversion scratch. Moving it away from %2 would take a second
// barrier, so it stays.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @range_costs_more
  tt.func public @range_costs_more(%pa: tensor<64x32x!tt.ptr<f32>, #blocked>, %pb: tensor<64x32x!tt.ptr<f32>, #blocked>, %c: tensor<32x32xf32, #blocked>, %pc: tensor<32x32x!tt.ptr<f32>, #blocked1>) {
    // COM: The barrier is still between the local loads.
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.fadd
    %a = tt.load %pa : tensor<64x32x!tt.ptr<f32>, #blocked>
    %0 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    ttg.barrier local
    %b = tt.load %pb : tensor<64x32x!tt.ptr<f32>, #blocked>
    %1 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %2 = ttg.local_load %0 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %3 = ttg.local_load %1 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %4 = arith.addf %2, %3 : tensor<64x32xf32, #blocked>
    tt.store %pa, %4 : tensor<64x32x!tt.ptr<f32>, #blocked>
    %5 = ttg.convert_layout %c : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %pc, %5 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// -----

// The barrier between the dot operand loads orders the write of %mb before
// its read and the read of %ma before the next iteration's write. This lets
// the next iteration store %ma before waiting for the read of %my.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#linear = #ttg.shared_linear<{offset = [[2, 0], [4, 0], [8, 0], [0, 1], [0, 2], [0, 4], [1, 0], [0, 8], [0, 16], [16, 0]]}, alignment = 16>
#fa = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#fb = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %my = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      ttg.barrier local
      %mb = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      %y = ttg.local_load %my : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #blocked>
      tt.store %p, %y : tensor<32x32x!tt.ptr<f16>, #blocked>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // With shared-linear staging, avoid keeping A live across the barrier.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_linear
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_linear(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #linear, #smem>
      %my = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      ttg.barrier local
      %mb = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #linear, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      %y = ttg.local_load %my : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #blocked>
      tt.store %p, %y : tensor<32x32x!tt.ptr<f16>, #blocked>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // The two operand buffers suffice. Stage A before fetching B.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_pair(
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_pair(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // A second use of A keeps the penalty for its whole live range.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_reuse_a(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_reuse_a(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %rhs: tensor<32x32xf16, #b>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      %extra = tt.dot %a, %rhs, %dot : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %extra : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // The dot must immediately follow the load of B.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_gap(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_gap(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %neg = arith.negf %acc : tensor<32x32xf32, #mma>
      %dot = tt.dot %a, %b, %neg : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // Loading B first must not exempt its live range.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_reversed(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_reversed(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %b = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %a = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // Even swizzled A can spill across the barrier in an FP64 FMA loop.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_fma(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_fma(%p: tensor<32x32x!tt.ptr<f64>, #blocked>, %q: tensor<32x32x!tt.ptr<f64>, #blocked>, %out: tensor<32x32x!tt.ptr<f64>, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf64, #blocked>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf64, #blocked>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f64>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf64, #blocked>) -> !ttg.memdesc<32x32xf64, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f64>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf64, #blocked>) -> !ttg.memdesc<32x32xf64, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf64, #shared, #smem> -> tensor<32x32xf64, #fa>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf64, #shared, #smem> -> tensor<32x32xf64, #fb>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf64, #fa> * tensor<32x32xf64, #fb> -> tensor<32x32xf64, #blocked>
      scf.yield %dot : tensor<32x32xf64, #blocked>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f64>, #blocked>
    tt.return
  }

  // B comes from a shared memory gather instead of a local_load.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_gather(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_gather(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %idx: tensor<32x32xi32, #b>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_gather %mb[%idx] {axis = 0 : i32} : !ttg.memdesc<32x32xf16, #shared, #smem>, tensor<32x32xi32, #b> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // The loop reuses A via local_store. Its allocation is outside the loop.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_store(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_store(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %ma = ttg.local_alloc : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      ttg.local_store %x, %ma : tensor<32x32xf16, #blocked> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %dot : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // Only B feeds the first dot. The next dot keeps the load of A live.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_other_a(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_other_a(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %lhs: tensor<32x32xf16, #a>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %lhs, %b, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      %second = tt.dot %a, %b, %dot : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %second : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }

  // Only A feeds the first dot. The next dot keeps the load of B live.
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_dot_other_b(
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
  // CHECK: llvm.return
  tt.func public @loop_dot_other_b(%p: tensor<32x32x!tt.ptr<f16>, #blocked>, %q: tensor<32x32x!tt.ptr<f16>, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #mma>, %rhs: tensor<32x32xf16, #b>, %lhs: tensor<32x32xf16, #a>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %x = tt.load %p : tensor<32x32x!tt.ptr<f16>, #blocked>
      %ma = ttg.local_alloc %x : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %z = tt.load %q : tensor<32x32x!tt.ptr<f16>, #blocked>
      %mb = ttg.local_alloc %z : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
      %a = ttg.local_load %ma : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #a>
      %b = ttg.local_load %mb : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #b>
      %dot = tt.dot %a, %rhs, %acc : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      %second = tt.dot %lhs, %b, %dot : tensor<32x32xf16, #a> * tensor<32x32xf16, #b> -> tensor<32x32xf32, #mma>
      scf.yield %second : tensor<32x32xf32, #mma>
    }
    tt.store %out, %r : tensor<32x32x!tt.ptr<f32>, #mma>
    tt.return
  }
}
