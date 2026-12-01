// RUN: triton-opt %s -split-input-file --tritonintelgpu-mark-fast-math-reassoc-barriers | FileCheck %s

// COM: Under fast math, an fp8e4m3 -> fp16 upcast is marked unless its result only reaches DPAS dots,
// COM: directly or through layout conversions and shared memory.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#fma = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#fdot0 = #ttg.dot_op<{opIdx = 0, parent = #fma}>
#fdot1 = #ttg.dot_op<{opIdx = 1, parent = #fma}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.fast_math} {
  // CHECK-LABEL: @dpas_operand
  tt.func public @dpas_operand(%a: tensor<8x16xf16, #dot0>, %src: tensor<16x16xf8E4M3FN, #dot1>, %c: tensor<8x16xf32, #mma>) -> tensor<8x16xf32, #mma> {
    // CHECK: tt.fp_to_fp %{{.*}} : tensor<16x16xf8E4M3FN, {{.*}}> -> tensor<16x16xf16, {{.*}}>
    // CHECK-NOT: ttig.fast_math_reassoc_barrier
    // CHECK: tt.dot
    %b = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #dot1> -> tensor<16x16xf16, #dot1>
    %d = tt.dot %a, %b, %c : tensor<8x16xf16, #dot0> * tensor<16x16xf16, #dot1> -> tensor<8x16xf32, #mma>
    tt.return %d : tensor<8x16xf32, #mma>
  }

  // COM: Through a layout conversion and shared memory, with a dealloc of the buffer.
  // CHECK-LABEL: @forwarded_to_dpas
  tt.func public @forwarded_to_dpas(%a: tensor<8x16xf16, #dot0>, %src: tensor<16x16xf8E4M3FN, #blocked>, %c: tensor<8x16xf32, #mma>) -> tensor<8x16xf32, #mma> {
    // CHECK: tt.fp_to_fp %{{.*}} : tensor<16x16xf8E4M3FN, {{.*}}> -> tensor<16x16xf16, {{.*}}>
    // CHECK-NOT: ttig.fast_math_reassoc_barrier
    // CHECK: tt.return
    %b = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #blocked> -> tensor<16x16xf16, #blocked>
    %cvt = ttg.convert_layout %b : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #blocked>
    %buf = ttg.local_alloc %cvt : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %bd = ttg.local_load %buf : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #dot1>
    %d = tt.dot %a, %bd, %c : tensor<8x16xf16, #dot0> * tensor<16x16xf16, #dot1> -> tensor<8x16xf32, #mma>
    ttg.local_dealloc %buf : !ttg.memdesc<16x16xf16, #shared, #smem>
    tt.return %d : tensor<8x16xf32, #mma>
  }

  // COM: A dot with a blocked layout lowers to multiply-adds.
  // CHECK-LABEL: @fma_operand
  tt.func public @fma_operand(%src: tensor<16x16xf8E4M3FN, #fdot0>, %b: tensor<16x16xf16, #fdot1>, %c: tensor<16x16xf16, #fma>) -> tensor<16x16xf16, #fma> {
    // CHECK: tt.fp_to_fp %{{.*}} {ttig.fast_math_reassoc_barrier} : tensor<16x16xf8E4M3FN
    %a = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #fdot0> -> tensor<16x16xf16, #fdot0>
    %d = tt.dot %a, %b, %c : tensor<16x16xf16, #fdot0> * tensor<16x16xf16, #fdot1> -> tensor<16x16xf16, #fma>
    tt.return %d : tensor<16x16xf16, #fma>
  }

  // CHECK-LABEL: @forwarded_to_multiply
  tt.func public @forwarded_to_multiply(%src: tensor<16x16xf8E4M3FN, #blocked>, %s: f16) -> tensor<16x16xf16, #blocked> {
    // CHECK: tt.fp_to_fp %{{.*}} {ttig.fast_math_reassoc_barrier} : tensor<16x16xf8E4M3FN
    %b = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #blocked> -> tensor<16x16xf16, #blocked>
    %cvt = ttg.convert_layout %b : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #blocked>
    %ss = tt.splat %s : f16 -> tensor<16x16xf16, #blocked>
    %z = arith.mulf %cvt, %ss : tensor<16x16xf16, #blocked>
    tt.return %z : tensor<16x16xf16, #blocked>
  }

  // COM: Both a DPAS dot and a multiply.
  // CHECK-LABEL: @to_dpas_and_multiply
  tt.func public @to_dpas_and_multiply(%a: tensor<8x16xf16, #dot0>, %src: tensor<16x16xf8E4M3FN, #blocked>, %c: tensor<8x16xf32, #mma>, %s: f16) -> (tensor<8x16xf32, #mma>, tensor<16x16xf16, #blocked>) {
    // CHECK: tt.fp_to_fp %{{.*}} {ttig.fast_math_reassoc_barrier} : tensor<16x16xf8E4M3FN
    %b = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #blocked> -> tensor<16x16xf16, #blocked>
    %buf = ttg.local_alloc %b : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %bd = ttg.local_load %buf : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #dot1>
    %d = tt.dot %a, %bd, %c : tensor<8x16xf16, #dot0> * tensor<16x16xf16, #dot1> -> tensor<8x16xf32, #mma>
    %ss = tt.splat %s : f16 -> tensor<16x16xf16, #blocked>
    %z = arith.mulf %b, %ss : tensor<16x16xf16, #blocked>
    tt.return %d, %z : tensor<8x16xf32, #mma>, tensor<16x16xf16, #blocked>
  }

  // COM: A result returned from the function may be multiplied by the caller.
  // CHECK-LABEL: @returned
  tt.func public @returned(%src: tensor<16x16xf8E4M3FN, #blocked>) -> tensor<16x16xf16, #blocked> {
    // CHECK: tt.fp_to_fp %{{.*}} {ttig.fast_math_reassoc_barrier} : tensor<16x16xf8E4M3FN
    %b = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #blocked> -> tensor<16x16xf16, #blocked>
    tt.return %b : tensor<16x16xf16, #blocked>
  }

  // COM: An upcast to f32 feeds f32 multiplies, where 256 * s does not overflow, and an e5m2 upcast
  // COM: has no rebias multiply.
  // CHECK-LABEL: @not_e4m3_to_f16
  tt.func public @not_e4m3_to_f16(%src: tensor<16x16xf8E4M3FN, #blocked>, %src2: tensor<16x16xf8E5M2, #blocked>) -> (tensor<16x16xf32, #blocked>, tensor<16x16xf16, #blocked>) {
    // CHECK-NOT: ttig.fast_math_reassoc_barrier
    // CHECK: tt.return
    %b = tt.fp_to_fp %src : tensor<16x16xf8E4M3FN, #blocked> -> tensor<16x16xf32, #blocked>
    %b2 = tt.fp_to_fp %src2 : tensor<16x16xf8E5M2, #blocked> -> tensor<16x16xf16, #blocked>
    tt.return %b, %b2 : tensor<16x16xf32, #blocked>, tensor<16x16xf16, #blocked>
  }
}

// -----

// COM: Without fast math nothing is marked, and a stale mark is removed.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @no_fast_math
  tt.func public @no_fast_math(%src: tensor<16x16xf8E4M3FN, #blocked>, %s: f16) -> tensor<16x16xf16, #blocked> {
    // CHECK-NOT: ttig.fast_math_reassoc_barrier
    // CHECK: tt.return
    %b = tt.fp_to_fp %src {ttig.fast_math_reassoc_barrier} : tensor<16x16xf8E4M3FN, #blocked> -> tensor<16x16xf16, #blocked>
    %ss = tt.splat %s : f16 -> tensor<16x16xf16, #blocked>
    %z = arith.mulf %b, %ss : tensor<16x16xf16, #blocked>
    tt.return %z : tensor<16x16xf16, #blocked>
  }
}
