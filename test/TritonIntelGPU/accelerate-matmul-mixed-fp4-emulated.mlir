// RUN: triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s
// RUN: env TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS=1 triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s --check-prefix=NOEMU

// COM: bf16 x mxfp4 tt.dot_scaled on a target without block-scaled DPAS: A takes the bf16 DPAS operand layout, the
// COM: packed B the layout of the bf16 B operand with each pair of K values merged into a byte, and its scales that
// COM: layout with K divided by the 16 bytes of a scale block.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 32], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [32, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 8], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-DAG: [[$B:#.+]] = #ttg.linear<{register = {{\[}}[1, 0], [2, 0], [4, 0], [0, 16], [8, 0], [16, 0]], lane = {{\[}}[0, 1], [0, 2], [0, 4], [0, 8]], warp = {{\[}}[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
  // CHECK-DAG: [[$SCALE:#.+]] = #ttg.linear<{register = {{\[}}[16, 0], [0, 1]], lane = {{\[}}[1, 0], [2, 0], [4, 0], [8, 0]], warp = {{\[}}[32, 0], [64, 0], [0, 0], [0, 0], [0, 0]], block = []}>
  // CHECK-DAG: [[$DPAS:#.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4(
  // CHECK-NOT: ttg.fp4_to_fp
  // CHECK: [[A:%.*]] = ttg.convert_layout {{%.*}} : tensor<128x64xbf16, {{.*}}> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[$DPAS]], kWidth = 1}>>
  // CHECK: [[BB:%.*]] = ttg.convert_layout {{%.*}} : tensor<32x128xi8, {{.*}}> -> tensor<32x128xi8, [[$B]]>
  // CHECK: [[SB:%.*]] = ttg.convert_layout {{%.*}} : tensor<128x2xi8, {{.*}}> -> tensor<128x2xi8, [[$SCALE]]>
  // CHECK: tt.dot_scaled [[A]], [[BB]] scale [[SB]], {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, [[$DPAS]]>
  // CHECK-NOT: ttg.fp4_to_fp
  // CHECK: tt.return
  // NOEMU-LABEL: tt.func @dot_scaled_bf16_fp4(
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: ttg.fp4_to_fp
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: tt.dot %
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: tt.return
  tt.func @dot_scaled_bf16_fp4(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: mxfp4 x bf16 is transposed, so that the packed operand is B.
  // CHECK-LABEL: tt.func @dot_scaled_fp4_bf16(
  // CHECK-NOT: ttg.fp4_to_fp
  // CHECK-DAG: tt.trans {{%.*}} {order = array<i32: 1, 0>} : tensor<128x32xi8, {{.*}}> -> tensor<32x128xi8, {{.*}}>
  // CHECK-DAG: tt.trans {{%.*}} {order = array<i32: 1, 0>} : tensor<64x128xbf16, {{.*}}> -> tensor<128x64xbf16, {{.*}}>
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, [[$DPAS]]>
  // CHECK: tt.trans {{%.*}} {order = array<i32: 1, 0>} : tensor<128x128xf32
  // CHECK-NOT: ttg.fp4_to_fp
  // CHECK: tt.return
  tt.func @dot_scaled_fp4_bf16(%a: tensor<128x32xi8, #blocked2>, %scale_a: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xbf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b, %cst lhs = e2m1 rhs = bf16 {fastMath = false} : tensor<128x32xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xbf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: With 4 warps, the bf16 A operand and the accumulator of a warp would take most of the registers: the dot keeps
// COM: the decomposition, transposed as it is without the emulation.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_registers(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.trans
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.dot %
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_bf16_fp4_registers(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}
