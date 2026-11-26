// RUN: triton-opt %s -split-input-file -tritonintelgpu-hoist-layout-conversions="grf-mode=128" | FileCheck %s --check-prefix=TWIN
// RUN: triton-opt %s -split-input-file -tritonintelgpu-hoist-layout-conversions="grf-mode=256" | FileCheck %s --check-prefix=SINK

// COM: The budget rule counts registers as the backend shares them
// COM: (RegisterPressureOptions::modelAllocation). Budgets: 256 B/lane at
// COM: grf-mode=128, 512 at grf-mode=256. Sizes per lane: %src 64 (sizePerThread
// COM: [1, 1]), dot A operand 64, dot B operand 32, accumulator 128.

// COM: Twins: %src feeds the same conversion in two sibling loops. Each alone
// COM: keeps %src live for its twin: 416 > 256 at %t1, refused. Hoisted
// COM: together, the second conversion is measured as its twin, which CSE merges
// COM: into it: %src (64) is replaced by one 64 B value and no point rises.
// COM: Measured as two values, %t1 rises from 352 to 416, over budget: refused.

#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas1 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
#dot_a1 = #ttg.dot_op<{opIdx = 0, parent = #dpas1, kWidth = 1}>
#dot_b1 = #ttg.dot_op<{opIdx = 1, parent = #dpas1, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // TWIN-LABEL: tt.func @twins_measured_as_one
  tt.func @twins_measured_as_one(%arg0: tensor<128x16xf16, #blocked1>, %argB: tensor<16x16xf16, #dot_b1>, %arg2: tensor<128x16xf32, #dpas1>) -> tensor<128x16xf32, #dpas1> {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %src = arith.addf %arg0, %arg0 : tensor<128x16xf16, #blocked1>
    // TWIN: arith.addf
    // TWIN-NEXT: ttg.convert_layout %{{[0-9a-z_]+}} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
    // TWIN-NEXT: ttg.convert_layout %{{[0-9a-z_]+}} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
    // TWIN-NEXT: scf.for
    // TWIN-NOT: ttg.convert_layout
    // TWIN: tt.return
    %r1 = scf.for %iv = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%acc = %arg2) -> (tensor<128x16xf32, #dpas1>) : i32 {
      %t1 = arith.addf %acc, %acc : tensor<128x16xf32, #dpas1>
      %t2 = arith.addf %t1, %acc : tensor<128x16xf32, #dpas1>
      %cvt1 = ttg.convert_layout %src : tensor<128x16xf16, #blocked1> -> tensor<128x16xf16, #dot_a1>
      %d1 = tt.dot %cvt1, %argB, %t2, inputPrecision = tf32 : tensor<128x16xf16, #dot_a1> * tensor<16x16xf16, #dot_b1> -> tensor<128x16xf32, #dpas1>
      scf.yield %d1 : tensor<128x16xf32, #dpas1>
    }
    %r2 = scf.for %iv = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%acc = %r1) -> (tensor<128x16xf32, #dpas1>) : i32 {
      %cvt2 = ttg.convert_layout %src : tensor<128x16xf16, #blocked1> -> tensor<128x16xf16, #dot_a1>
      %d2 = tt.dot %cvt2, %argB, %acc, inputPrecision = tf32 : tensor<128x16xf16, #dot_a1> * tensor<16x16xf16, #dot_b1> -> tensor<128x16xf32, #dpas1>
      scf.yield %d2 : tensor<128x16xf32, #dpas1>
    }
    tt.return %r2 : tensor<128x16xf32, #dpas1>
  }
}

// -----

// COM: A load ReduceVariableLiveness sinks: %ld is a dot operand loaded at the
// COM: top of the body and first used by %d, and the plain count over its live
// COM: range (608 at %t1) is at or above the budget, so that pass moves it down
// COM: to %d. The hoisted conversion newly spans %ld and %t1, where %ld is not
// COM: loaded yet once sunk: the corridor peaks at 484 (at %ld) <= 512 and the
// COM: hoist is taken. Charging %ld there gives 544 > 512: refused. %src, %bal
// COM: and %bal2 are read after the loop, so %src earns no credit.

#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas2 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
#dot_a2 = #ttg.dot_op<{opIdx = 0, parent = #dpas2, kWidth = 1}>
#dot_b2 = #ttg.dot_op<{opIdx = 1, parent = #dpas2, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // SINK-LABEL: tt.func @load_sunk_by_rvl_not_charged
  tt.func @load_sunk_by_rvl_not_charged(%desc: !tt.tensordesc<128x16xf16>, %arg0: tensor<128x16xf16, #blocked2>, %argB: tensor<16x16xf16, #dot_b2>, %acc0: tensor<128x16xf32, #dpas2>, %bal: tensor<128x16xf32, #dpas2>, %bal2: tensor<128x16xf16, #dot_a2>) -> (tensor<128x16xf32, #dpas2>, tensor<128x16xf16, #blocked2>, tensor<128x16xf32, #dpas2>, tensor<128x16xf16, #dot_a2>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %src = arith.addf %arg0, %arg0 : tensor<128x16xf16, #blocked2>
    // SINK: arith.addf
    // SINK-NEXT: ttg.convert_layout %{{[0-9a-z_]+}} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
    // SINK-NEXT: scf.for
    // SINK-NOT: ttg.convert_layout
    // SINK: tt.return
    %r = scf.for %iv = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%acc = %acc0) -> (tensor<128x16xf32, #dpas2>) : i32 {
      %ld = tt.descriptor_load %desc[%iv, %c0_i32] : !tt.tensordesc<128x16xf16> -> tensor<128x16xf16, #dot_a2>
      %t1 = arith.addf %acc, %acc : tensor<128x16xf32, #dpas2>
      %cvt = ttg.convert_layout %src : tensor<128x16xf16, #blocked2> -> tensor<128x16xf16, #dot_a2>
      %d = tt.dot %ld, %argB, %t1, inputPrecision = tf32 : tensor<128x16xf16, #dot_a2> * tensor<16x16xf16, #dot_b2> -> tensor<128x16xf32, #dpas2>
      %d2 = tt.dot %cvt, %argB, %d, inputPrecision = tf32 : tensor<128x16xf16, #dot_a2> * tensor<16x16xf16, #dot_b2> -> tensor<128x16xf32, #dpas2>
      scf.yield %d2 : tensor<128x16xf32, #dpas2>
    }
    tt.return %r, %src, %bal, %bal2 : tensor<128x16xf32, #dpas2>, tensor<128x16xf16, #blocked2>, tensor<128x16xf32, #dpas2>, tensor<128x16xf16, #dot_a2>
  }
}

// -----

// COM: A view source: %src broadcasts %x, so the allocation count charges it as
// COM: %x (2 B/lane) where the plain count charges 64. The plain delta is 0, yet
// COM: the hoist adds 62 B/lane, so it is decided on the budget: the points it
// COM: newly spans peak at 354, over 256 (refused) and within 512 (hoisted).

#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas3 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
#dot_a3 = #ttg.dot_op<{opIdx = 0, parent = #dpas3, kWidth = 1}>
#dot_b3 = #ttg.dot_op<{opIdx = 1, parent = #dpas3, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // TWIN-LABEL: tt.func @view_source_hoist_needs_the_budget
  // SINK-LABEL: tt.func @view_source_hoist_needs_the_budget
  tt.func @view_source_hoist_needs_the_budget(%x: tensor<1x16xf16, #blocked3>, %argB: tensor<16x16xf16, #dot_b3>, %acc0: tensor<128x16xf32, #dpas3>, %f1: tensor<128x16xf32, #dpas3>) -> (tensor<128x16xf32, #dpas3>, tensor<128x16xf32, #dpas3>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %src = tt.broadcast %x : tensor<1x16xf16, #blocked3> -> tensor<128x16xf16, #blocked3>
    // TWIN: tt.broadcast
    // TWIN-NEXT: scf.for
    // TWIN: ttg.convert_layout %{{.*}} {tt.no_licm} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
    // SINK: tt.broadcast
    // SINK-NEXT: ttg.convert_layout %{{.*}} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
    // SINK-NEXT: scf.for
    // SINK-NOT: ttg.convert_layout
    // SINK: tt.return
    %r = scf.for %iv = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%a = %acc0) -> (tensor<128x16xf32, #dpas3>) : i32 {
      %t1 = arith.addf %a, %a : tensor<128x16xf32, #dpas3>
      %cvt = ttg.convert_layout %src : tensor<128x16xf16, #blocked3> -> tensor<128x16xf16, #dot_a3>
      %d = tt.dot %cvt, %argB, %t1, inputPrecision = tf32 : tensor<128x16xf16, #dot_a3> * tensor<16x16xf16, #dot_b3> -> tensor<128x16xf32, #dpas3>
      scf.yield %d : tensor<128x16xf32, #dpas3>
    }
    tt.return %r, %f1 : tensor<128x16xf32, #dpas3>, tensor<128x16xf32, #dpas3>
  }
}

// -----

// COM: @load_sunk_by_rvl_not_charged plus an FMA tt.dot in the loop.
// COM: ReduceVariableLiveness sinks no dot operand in a loop that holds a
// COM: non-DPAS dot, so %ld is charged from its load: 544 > 512 at %t1, refused.

#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas4 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
#dot_a4 = #ttg.dot_op<{opIdx = 0, parent = #dpas4, kWidth = 1}>
#dot_b4 = #ttg.dot_op<{opIdx = 1, parent = #dpas4, kWidth = 2}>
#fma4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#fma_a4 = #ttg.dot_op<{opIdx = 0, parent = #fma4}>
#fma_b4 = #ttg.dot_op<{opIdx = 1, parent = #fma4}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // SINK-LABEL: tt.func @load_not_sunk_past_an_fma_dot
  tt.func @load_not_sunk_past_an_fma_dot(%desc: !tt.tensordesc<128x16xf16>, %arg0: tensor<128x16xf16, #blocked4>, %argB: tensor<16x16xf16, #dot_b4>, %acc0: tensor<128x16xf32, #dpas4>, %bal: tensor<128x16xf32, #dpas4>, %bal2: tensor<128x16xf16, #dot_a4>) -> (tensor<128x16xf32, #dpas4>, tensor<128x16xf16, #blocked4>, tensor<128x16xf32, #dpas4>, tensor<128x16xf16, #dot_a4>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %src = arith.addf %arg0, %arg0 : tensor<128x16xf16, #blocked4>
    // SINK: arith.addf
    // SINK-NEXT: scf.for
    // SINK: ttg.convert_layout %{{.*}} {tt.no_licm} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
    %r = scf.for %iv = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%acc = %acc0) -> (tensor<128x16xf32, #dpas4>) : i32 {
      %ld = tt.descriptor_load %desc[%iv, %c0_i32] : !tt.tensordesc<128x16xf16> -> tensor<128x16xf16, #dot_a4>
      %t1 = arith.addf %acc, %acc : tensor<128x16xf32, #dpas4>
      %cvt = ttg.convert_layout %src : tensor<128x16xf16, #blocked4> -> tensor<128x16xf16, #dot_a4>
      %d = tt.dot %ld, %argB, %t1, inputPrecision = tf32 : tensor<128x16xf16, #dot_a4> * tensor<16x16xf16, #dot_b4> -> tensor<128x16xf32, #dpas4>
      %d2 = tt.dot %cvt, %argB, %d, inputPrecision = tf32 : tensor<128x16xf16, #dot_a4> * tensor<16x16xf16, #dot_b4> -> tensor<128x16xf32, #dpas4>
      %fa = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #fma_a4>
      %fb = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #fma_b4>
      %fc = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #fma4>
      %f = tt.dot %fa, %fb, %fc : tensor<16x16xf32, #fma_a4> * tensor<16x16xf32, #fma_b4> -> tensor<16x16xf32, #fma4>
      scf.yield %d2 : tensor<128x16xf32, #dpas4>
    }
    tt.return %r, %src, %bal, %bal2 : tensor<128x16xf32, #dpas4>, tensor<128x16xf16, #blocked4>, tensor<128x16xf32, #dpas4>, tensor<128x16xf16, #dot_a4>
  }
}
