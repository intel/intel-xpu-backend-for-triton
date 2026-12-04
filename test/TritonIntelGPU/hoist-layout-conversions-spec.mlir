// RUN: triton-opt %s -split-input-file -tritonintelgpu-hoist-layout-conversions="grf-mode=default" | FileCheck %s --check-prefixes=CHECK,B256
// RUN: triton-opt %s -split-input-file -tritonintelgpu-hoist-layout-conversions="grf-mode=256" | FileCheck %s --check-prefixes=CHECK,B512
// RUN: triton-opt %s -split-input-file -tritonintelgpu-hoist-layout-conversions="grf-mode=512" | FileCheck %s --check-prefixes=CHECK,B1024

// COM: The hoist gate's two rules. A hoist that raises pressure at no point its
// COM: result newly spans is taken with no budget test; any other hoist needs a
// COM: projected corridor and landing point (exact or an upper bound) within the
// COM: per-lane budget B, whatever the function's peak elsewhere. No register-size
// COM: attribute, so B is 256, 512 and 1024 B/lane at "default", 256 and 512 GRF.

// COM: Source retired and the result as wide as it: hoisted at every budget,
// COM: although the loop is over all of them.
#blk1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
#dpas1 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a1 = #ttg.dot_op<{opIdx = 0, parent = #dpas1, kWidth = 1}>
#dot_b1 = #ttg.dot_op<{opIdx = 1, parent = #dpas1, kWidth = 2}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @zero_delta_over_budget
  // CHECK: ttg.convert_layout %{{.*}} : tensor<16x64xf16, #{{.*}}> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #{{.*}}, kWidth = 2}>>
  // CHECK-NEXT: scf.for
  // CHECK-NOT: ttg.convert_layout
  tt.func @zero_delta_over_budget(%a: tensor<32x16xf16, #dot_a1>, %b: tensor<16x64xf16, #blk1>, %acc0: tensor<32x64xf32, #dpas1>) -> tensor<32x64xf32, #dpas1> {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %acc0) -> (tensor<32x64xf32, #dpas1>) : i32 {
      %cvt = ttg.convert_layout %b : tensor<16x64xf16, #blk1> -> tensor<16x64xf16, #dot_b1>
      %d = tt.dot %a, %cvt, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a1> * tensor<16x64xf16, #dot_b1> -> tensor<32x64xf32, #dpas1>
      %e = arith.addf %d, %acc : tensor<32x64xf32, #dpas1>
      scf.yield %e : tensor<32x64xf32, #dpas1>
    }
    tt.return %r : tensor<32x64xf32, #dpas1>
  }
}

// -----

// COM: The hoist adds 48 B/lane and the corridor reaches 212 B/lane, while the
// COM: function peaks in the epilogue at 2112 on the plain count (1088 on the
// COM: gate's, where %q costs its scalar). The corridor decides: hoisted at
// COM: every budget. The epilogue's peak is not compared.
#blk = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @corridor_vs_budget
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: scf.for
  tt.func @corridor_vs_budget(%a: tensor<32x16xf16, #dot_a>, %b: tensor<16x32xf16, #blk>, %acc0: tensor<32x32xf32, #dpas>, %x: f32) -> (tensor<32x32xf32, #dpas>, tensor<128x128xf32, #blk>) {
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
}

// -----

// COM: The hoist adds 96 B/lane in a loop that is the function's peak, so it
// COM: raises the peak itself, to 432 B/lane: refused at B 256, hoisted at 512
// COM: and 1024, where the raised peak still fits.
#blk = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @raised_peak_refused_at_smallest_budget
  // B256: scf.for
  // B256-NEXT: ttg.convert_layout %{{.*}} {tt.no_licm}
  // B512: ttg.convert_layout
  // B512-NEXT: scf.for
  // B1024: ttg.convert_layout
  // B1024-NEXT: scf.for
  tt.func @raised_peak_refused_at_smallest_budget(%a: tensor<32x16xf16, #dot_a>, %b: tensor<16x64xf16, #blk>, %p1: tensor<32x64xf32, #dpas>, %acc0: tensor<32x64xf32, #dpas>) -> tensor<32x64xf32, #dpas> {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %acc0) -> (tensor<32x64xf32, #dpas>) : i32 {
      %cvt = ttg.convert_layout %b : tensor<16x64xf16, #blk> -> tensor<16x64xf16, #dot_b>
      %d = tt.dot %a, %cvt, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x64xf16, #dot_b> -> tensor<32x64xf32, #dpas>
      %s = arith.addf %d, %p1 : tensor<32x64xf32, #dpas>
      scf.yield %s : tensor<32x64xf32, #dpas>
    }
    tt.return %r : tensor<32x64xf32, #dpas>
  }
}

// -----

// COM: The outer body reads %src, so the outer back edge keeps it live across
// COM: the inner loop: the hoist out of the inner loop retires nothing and adds
// COM: 64 B/lane. That liveness is not modelled, so the projection is not exact,
// COM: but it withholds the credit and so stays an upper bound: the corridor
// COM: peaks at 864 B/lane, refused at B 256 and 512, hoisted at 1024.
#blk = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @outer_back_edge_keeps_source
  // CHECK: scf.for
  // B256: scf.for
  // B256-NEXT: ttg.convert_layout %{{.*}} {tt.no_licm}
  // B512: scf.for
  // B512-NEXT: ttg.convert_layout %{{.*}} {tt.no_licm}
  // B1024: arith.addf
  // B1024-NEXT: ttg.convert_layout %{{.*}} : tensor<128x16xf16, #{{.*}}> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #{{.*}}, kWidth = 1}>>
  // B1024-NEXT: scf.for
  // B1024-NOT: tt.no_licm
  tt.func @outer_back_edge_keeps_source(%src: tensor<128x16xf16, #blk>, %b: tensor<16x16xf16, #dot_b>, %acc0: tensor<128x16xf32, #dpas>, %w0: tensor<128x16xf16, #blk>) -> (tensor<128x16xf32, #dpas>, tensor<128x16xf16, #blk>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %o:2 = scf.for %oi = %c0 to %c4 step %c1 iter_args(%oacc = %acc0, %w = %w0) -> (tensor<128x16xf32, #dpas>, tensor<128x16xf16, #blk>) : i32 {
      %w2 = arith.addf %w, %src : tensor<128x16xf16, #blk>
      %in = scf.for %ii = %c0 to %c4 step %c1 iter_args(%iacc = %oacc) -> (tensor<128x16xf32, #dpas>) : i32 {
        %cvt = ttg.convert_layout %src : tensor<128x16xf16, #blk> -> tensor<128x16xf16, #dot_a>
        %d = tt.dot %cvt, %b, %iacc, inputPrecision = tf32 : tensor<128x16xf16, #dot_a> * tensor<16x16xf16, #dot_b> -> tensor<128x16xf32, #dpas>
        scf.yield %d : tensor<128x16xf32, #dpas>
      }
      scf.yield %in, %w2 : tensor<128x16xf32, #dpas>, tensor<128x16xf16, #blk>
    }
    tt.return %o#0, %o#1 : tensor<128x16xf32, #dpas>, tensor<128x16xf16, #blk>
  }
}

// -----

// COM: The hoist adds 96 B/lane on a corridor that the large prologue values
// COM: put at 2320 B/lane, over every budget: refused at every budget.
#blk = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: tt.func @corridor_over_every_budget
  // CHECK: scf.for
  // CHECK-NEXT: ttg.convert_layout %{{.*}} {tt.no_licm}
  tt.func @corridor_over_every_budget(%a: tensor<32x16xf16, #dot_a>, %b0: tensor<16x64xf16, #blk>, %acc0: tensor<32x64xf32, #dpas>, %x: f32) -> (tensor<32x64xf32, #dpas>, tensor<128x128xf32, #blk>) {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %b = arith.addf %b0, %b0 : tensor<16x64xf16, #blk>
    %q = tt.splat %x : f32 -> tensor<128x128xf32, #blk>
    %q2 = arith.addf %q, %q : tensor<128x128xf32, #blk>
    %q3 = arith.mulf %q2, %q2 : tensor<128x128xf32, #blk>
    %r = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %acc0) -> (tensor<32x64xf32, #dpas>) : i32 {
      %cvt = ttg.convert_layout %b : tensor<16x64xf16, #blk> -> tensor<16x64xf16, #dot_b>
      %d = tt.dot %a, %cvt, %acc, inputPrecision = tf32 : tensor<32x16xf16, #dot_a> * tensor<16x64xf16, #dot_b> -> tensor<32x64xf32, #dpas>
      scf.yield %d : tensor<32x64xf32, #dpas>
    }
    tt.return %r, %q3 : tensor<32x64xf32, #dpas>, tensor<128x128xf32, #blk>
  }
}
