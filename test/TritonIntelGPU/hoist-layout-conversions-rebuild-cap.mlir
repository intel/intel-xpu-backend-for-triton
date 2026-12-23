// RUN: triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256" | FileCheck %s --check-prefixes=CHECK,NOCAP
// RUN: triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256 peak-rebuild-cap=1" | FileCheck %s --check-prefixes=CHECK,CAP1
// RUN: env TRITON_INTEL_HLC_STATS=1 triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256" 2>&1 | FileCheck %s --check-prefix=STATS-NOCAP
// RUN: env TRITON_INTEL_HLC_STATS=1 triton-opt %s -tritonintelgpu-hoist-layout-conversions="grf-mode=256 peak-rebuild-cap=1" 2>&1 | FileCheck %s --check-prefix=STATS-CAP1

// COM: The rebuild cap bounds how often one function rebuilds the pressure
// COM: analysis. Three sibling loops, each converting its own 16 B/lane source
// COM: to a 64 B/lane result: every hoist adds 48 B/lane, so each needs a current
// COM: analysis, and each fits the 512 B/lane budget at 256 GRF. Loops are
// COM: decided last to first: the third loop's hoist uses the first build (free),
// COM: the second loop's the one rebuild cap=1 allows, and the first loop's is
// COM: refused outright (a fallback). The uncapped run hoists all three.
// COM: Reaching the cap refuses without pricing anything, so it has no case
// COM: where the hoist still fits.

#blk = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @rebuild_cap_three_hoists_that_need_the_budget
  // NOCAP: ttg.convert_layout %{{.*}} : tensor<16x32xf16, #{{.*}}> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #{{.*}}, kWidth = 2}>>
  // NOCAP-NEXT: scf.for
  // CAP1: scf.for
  // CAP1-NEXT: ttg.convert_layout %{{.*}} {tt.no_licm}
  // CHECK: scf.yield
  // CHECK-NEXT: }
  // CHECK-NEXT: ttg.convert_layout %{{.*}} : tensor<16x32xf16, #{{.*}}> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #{{.*}}, kWidth = 2}>>
  // CHECK-NEXT: scf.for
  // CHECK: scf.yield
  // CHECK-NEXT: }
  // CHECK-NEXT: ttg.convert_layout %{{.*}} : tensor<16x32xf16, #{{.*}}> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #{{.*}}, kWidth = 2}>>
  // CHECK-NEXT: scf.for
  // CHECK-NOT: tt.no_licm
  tt.func @rebuild_cap_three_hoists_that_need_the_budget(%a: tensor<32x16xf16, #dot_a>, %b1: tensor<16x32xf16, #blk>, %b2: tensor<16x32xf16, #blk>, %b3: tensor<16x32xf16, #blk>, %acc0: tensor<32x32xf32, #dpas>) -> tensor<32x32xf32, #dpas> {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %r1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %acc0) -> (tensor<32x32xf32, #dpas>) : i32 {
      %cvt1 = ttg.convert_layout %b1 : tensor<16x32xf16, #blk> -> tensor<16x32xf16, #dot_b>
      %d1 = tt.dot %a, %cvt1, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d1 : tensor<32x32xf32, #dpas>
    }
    %r2 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %r1) -> (tensor<32x32xf32, #dpas>) : i32 {
      %cvt2 = ttg.convert_layout %b2 : tensor<16x32xf16, #blk> -> tensor<16x32xf16, #dot_b>
      %d2 = tt.dot %a, %cvt2, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d2 : tensor<32x32xf32, #dpas>
    }
    %r3 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %r2) -> (tensor<32x32xf32, #dpas>) : i32 {
      %cvt3 = ttg.convert_layout %b3 : tensor<16x32xf16, #blk> -> tensor<16x32xf16, #dot_b>
      %d3 = tt.dot %a, %cvt3, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d3 : tensor<32x32xf32, #dpas>
    }
    tt.return %r3 : tensor<32x32xf32, #dpas>
  }
}

// STATS-NOCAP: [HoistLayoutConversions] considered=3 hoisted=3 rejected_function_peak_exact=0 rejected_function_peak_fallback=0 skipped_other=0
// STATS-CAP1: [HoistLayoutConversions] considered=3 hoisted=2 rejected_function_peak_exact=0 rejected_function_peak_fallback=1 skipped_other=0
