// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// IGC won't move a shared memory load across a barrier. So when it costs
// nothing extra, we keep barriers out of the range of a local_load: the ops
// between the load and the last use of its result.

// The convert_layout scratch reuses the buffer of %0, so it needs a barrier
// after the load of %0. Upstream puts it right before the load of %1, which is
// inside the range of %2. We put it right before the conversion instead.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @war_barrier_before_conversion
  tt.func public @war_barrier_before_conversion(%pa: tensor<64x32x!tt.ptr<f32>, #blocked>, %pb: tensor<64x32x!tt.ptr<f32>, #blocked>, %c: tensor<32x32xf32, #blocked>, %pc: tensor<32x32x!tt.ptr<f32>, #blocked1>) {
    // COM: Barrier before the local loads.
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // COM: No barrier between the local loads.
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.fadd
    // COM: Barrier before the conversion's scratch store, then the conversion's own barrier.
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    %a = tt.load %pa : tensor<64x32x!tt.ptr<f32>, #blocked>
    %0 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %b = tt.load %pb : tensor<64x32x!tt.ptr<f32>, #blocked>
    %1 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %2 = ttg.local_load %0 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %3 = ttg.local_load %1 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %4 = arith.addf %2, %3 : tensor<64x32xf32, #blocked>
    %5 = ttg.convert_layout %c : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %pa, %4 : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %5 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// -----

// The same in a loop. Upstream puts one barrier between the two stores and one
// between the two local loads, inside the range of %2. We put one before the
// first store (for the reads of the previous iteration) and one before both
// local loads. It is still two barriers.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @loop_loads
  tt.func public @loop_loads(%pa: tensor<64x32x!tt.ptr<f32>, #blocked>, %pb: tensor<64x32x!tt.ptr<f32>, #blocked>, %n: i32) {
    // CHECK: llvm.cond_br
    // COM: Barrier before the store of %0.
    // CHECK: llvm.load {{.*}} : !llvm.ptr<1>
    // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // COM: Barrier after the store of %1 and before both local loads.
    // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.fmul
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.return
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #blocked>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<64x32xf32, #blocked>) : i32 {
      %a = tt.load %pa : tensor<64x32x!tt.ptr<f32>, #blocked>
      %0 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
      %b = tt.load %pb : tensor<64x32x!tt.ptr<f32>, #blocked>
      %1 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
      %2 = ttg.local_load %0 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
      %3 = ttg.local_load %1 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
      %4 = arith.mulf %2, %3 : tensor<64x32xf32, #blocked>
      %5 = arith.addf %acc, %4 : tensor<64x32xf32, #blocked>
      scf.yield %5 : tensor<64x32xf32, #blocked>
    }
    tt.store %pa, %r : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// The store of %0 already has a barrier after it. One barrier between the
// local loads covers both the load of %1 and the conversion scratch. Moving it
// out of the range of %2 would need a second barrier, so we keep the upstream
// choice.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @range_costs_more
  tt.func public @range_costs_more(%pa: tensor<64x32x!tt.ptr<f32>, #blocked>, %pb: tensor<64x32x!tt.ptr<f32>, #blocked>, %c: tensor<32x32xf32, #blocked>, %pc: tensor<32x32x!tt.ptr<f32>, #blocked1>) {
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.fadd
    // COM: The conversion's own barrier.
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    %a = tt.load %pa : tensor<64x32x!tt.ptr<f32>, #blocked>
    %0 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    ttg.barrier local
    %b = tt.load %pb : tensor<64x32x!tt.ptr<f32>, #blocked>
    %1 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %2 = ttg.local_load %0 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %3 = ttg.local_load %1 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %4 = arith.addf %2, %3 : tensor<64x32xf32, #blocked>
    %5 = ttg.convert_layout %c : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %pa, %4 : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %5 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

// -----

// In the second half, the barriers around the store of %7 can only go inside
// the range of %6, so they stay there. The first half still gets its barrier
// moved out of the range of %2.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @unavoidable_range
  tt.func public @unavoidable_range(%pa: tensor<64x32x!tt.ptr<f32>, #blocked>, %pb: tensor<64x32x!tt.ptr<f32>, #blocked>, %c: tensor<32x32xf32, #blocked>, %pc: tensor<32x32x!tt.ptr<f32>, #blocked1>) {
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.fadd
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.store {{.*}} !llvm.ptr<1>
    // COM: Second half.
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.store {{.*}} !llvm.ptr<3>
    // CHECK: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK-NOT: llvm.call spir_funccc @_Z7barrierj
    // CHECK: llvm.fadd
    %a = tt.load %pa : tensor<64x32x!tt.ptr<f32>, #blocked>
    %0 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %b = tt.load %pb : tensor<64x32x!tt.ptr<f32>, #blocked>
    %1 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %2 = ttg.local_load %0 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %3 = ttg.local_load %1 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %4 = arith.addf %2, %3 : tensor<64x32xf32, #blocked>
    %5 = ttg.convert_layout %c : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %pa, %4 : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.store %pc, %5 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    %10 = ttg.local_alloc %a : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %6 = ttg.local_load %10 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %7 = ttg.local_alloc %b : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem>
    %8 = ttg.local_load %7 : !ttg.memdesc<64x32xf32, #shared, #smem> -> tensor<64x32xf32, #blocked>
    %9 = arith.addf %6, %8 : tensor<64x32xf32, #blocked>
    tt.store %pb, %9 : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
