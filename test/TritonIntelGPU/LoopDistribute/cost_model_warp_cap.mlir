// The cost model's "default"/"auto" budget is 128 GRFs above 32 warps. This
// file's accumulators are 4x cost_model.mlir's, so 64 warps can exceed it.

// COM: 64 warps: 8192 bytes/thread fits 256 GRF but not the 128-GRF cap.
// RUN: triton-opt %s -split-input-file -tritonintelgpu-loop-distribute="use-cost-model=true num-warps=64 grf-mode=default" | FileCheck %s --check-prefixes=CHECK,DIST

// COM: 32 warps is not capped: 16384 bytes/thread fits max-grf-mode=512.
// RUN: triton-opt %s -split-input-file -tritonintelgpu-loop-distribute="use-cost-model=true num-warps=32 grf-mode=default max-grf-mode=512" | FileCheck %s --check-prefixes=CHECK,NODIST

// COM: Two 256x256xf32 accumulators: 2 * 256 * 256 * 4 = 524288 bytes, i.e.
// COM: 16384 bytes/thread at 32 warps and 8192 at 64.
// CHECK-LABEL: @gate_warp_cap
// DIST: scf.for
// DIST: scf.for
// DIST-NOT: scf.for
// NODIST: scf.for
// NODIST-NOT: scf.for
module {
  tt.func @gate_warp_cap(%arg0: !tt.tensordesc<256x64xf16>, %arg1: !tt.tensordesc<64x256xf16>, %arg2: !tt.tensordesc<64x256xf16>) -> (tensor<256x256xf32>, tensor<256x256xf32>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32>
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %0:2 = scf.for %k = %c0_i32 to %c512_i32 step %c64_i32 iter_args(%acc0 = %cst, %acc1 = %cst) -> (tensor<256x256xf32>, tensor<256x256xf32>) : i32 {
      %a = tt.descriptor_load %arg0[%c0_i32, %k] : !tt.tensordesc<256x64xf16> -> tensor<256x64xf16>
      %b0 = tt.descriptor_load %arg1[%k, %c0_i32] : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16>
      %b1 = tt.descriptor_load %arg2[%k, %c0_i32] : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16>
      %d0 = tt.dot %a, %b0, %acc0, inputPrecision = tf32 : tensor<256x64xf16> * tensor<64x256xf16> -> tensor<256x256xf32>
      %d1 = tt.dot %a, %b1, %acc1, inputPrecision = tf32 : tensor<256x64xf16> * tensor<64x256xf16> -> tensor<256x256xf32>
      scf.yield %d0, %d1 : tensor<256x256xf32>, tensor<256x256xf32>
    }
    tt.return %0#0, %0#1 : tensor<256x256xf32>, tensor<256x256xf32>
  }
}
