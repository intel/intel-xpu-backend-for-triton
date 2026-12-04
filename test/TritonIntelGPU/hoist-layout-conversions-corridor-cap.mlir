// RUN: triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256 corridor-op-cap=1" | FileCheck %s --check-prefixes=CHECK,CAP1
// RUN: triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256 corridor-op-cap=1" -triton-intel-licm | FileCheck %s --check-prefixes=CHECK,CAP1
// RUN: triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256" | FileCheck %s --check-prefixes=CHECK,NOCAP
// RUN: env TRITON_INTEL_HLC_STATS=1 triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256 corridor-op-cap=1" 2>&1 | FileCheck %s --check-prefix=STATS-CAP1
// RUN: env TRITON_INTEL_HLC_STATS=1 triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256" 2>&1 | FileCheck %s --check-prefix=STATS-NOCAP

// COM: Each conversion retires its 16 B/lane source for a 64 B/lane result, so
// COM: it adds 48 B/lane and needs the budget (512 B/lane at 256 GRF). Its
// COM: corridor is 6 operations: a cap of 1 stops the walk, and the hoist is
// COM: charged the arriving result on top of the function's peak instead.
// COM: @corridor_cap_charge_over_budget peaks at 2112 B/lane in the epilogue: the
// COM: walked corridor (276 B/lane) fits, the capped charge does not, so the cap
// COM: refuses it (a fallback). @corridor_cap_charge_within_budget has no
// COM: epilogue, so the capped charge fits too and the hoist is taken either way.
// COM: The refusal must survive triton-intel-licm, which the pipeline runs after
// COM: this pass.

#blk = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @corridor_cap_charge_over_budget
  // NOCAP: ttg.convert_layout %{{.*}} : tensor<16x32xf16, #{{.*}}> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #{{.*}}, kWidth = 2}>>
  // NOCAP-NEXT: scf.for
  // CAP1: scf.for
  // CAP1-NEXT: ttg.convert_layout %{{.*}} {tt.no_licm}
  tt.func @corridor_cap_charge_over_budget(%a: tensor<32x16xf16, #dot_a>, %b: tensor<16x32xf16, #blk>, %acc0: tensor<32x32xf32, #dpas>, %x: f32) -> (tensor<32x32xf32, #dpas>, tensor<128x128xf32, #blk>) {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %acc0) -> (tensor<32x32xf32, #dpas>) : i32 {
      %cvt = ttg.convert_layout %b : tensor<16x32xf16, #blk> -> tensor<16x32xf16, #dot_b>
      %d = tt.dot %a, %cvt, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      %t1 = arith.addf %d, %d : tensor<32x32xf32, #dpas>
      %t2 = arith.mulf %t1, %d : tensor<32x32xf32, #dpas>
      %t3 = arith.addf %t2, %t1 : tensor<32x32xf32, #dpas>
      %t4 = arith.mulf %t3, %t2 : tensor<32x32xf32, #dpas>
      scf.yield %t4 : tensor<32x32xf32, #dpas>
    }
    %q = tt.splat %x : f32 -> tensor<128x128xf32, #blk>
    %q2 = arith.addf %q, %q : tensor<128x128xf32, #blk>
    tt.return %r, %q2 : tensor<32x32xf32, #dpas>, tensor<128x128xf32, #blk>
  }

  // CHECK-LABEL: tt.func @corridor_cap_charge_within_budget
  // CHECK: ttg.convert_layout %{{.*}} : tensor<16x32xf16, #{{.*}}> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #{{.*}}, kWidth = 2}>>
  // CHECK-NEXT: scf.for
  // CHECK-NOT: tt.no_licm
  tt.func @corridor_cap_charge_within_budget(%a: tensor<32x16xf16, #dot_a>, %b: tensor<16x32xf16, #blk>, %acc0: tensor<32x32xf32, #dpas>) -> tensor<32x32xf32, #dpas> {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %acc0) -> (tensor<32x32xf32, #dpas>) : i32 {
      %cvt = ttg.convert_layout %b : tensor<16x32xf16, #blk> -> tensor<16x32xf16, #dot_b>
      %d = tt.dot %a, %cvt, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      %t1 = arith.addf %d, %d : tensor<32x32xf32, #dpas>
      %t2 = arith.mulf %t1, %d : tensor<32x32xf32, #dpas>
      %t3 = arith.addf %t2, %t1 : tensor<32x32xf32, #dpas>
      %t4 = arith.mulf %t3, %t2 : tensor<32x32xf32, #dpas>
      scf.yield %t4 : tensor<32x32xf32, #dpas>
    }
    tt.return %r : tensor<32x32xf32, #dpas>
  }
}

// STATS-CAP1: [HoistLayoutConversions] considered=2 hoisted=1 rejected_function_peak_exact=0 rejected_function_peak_fallback=1 skipped_other=0
// STATS-NOCAP: [HoistLayoutConversions] considered=2 hoisted=2 rejected_function_peak_exact=0 rejected_function_peak_fallback=0 skipped_other=0
