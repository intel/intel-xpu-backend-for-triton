// RUN: triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s
// RUN: env TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS=1 triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s --check-prefix=NOEMU
// RUN: triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s --check-prefix=FN
// RUN: triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul="fold-trans=true" | FileCheck %s --check-prefix=FOLD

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
  // CHECK: [[A:%.*]] = ttg.convert_layout {{%.*}} : tensor<128x64xbf16, {{.*}}> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[$DPAS]], kWidth = 1}>>
  // CHECK: [[BB:%.*]] = ttg.convert_layout {{%.*}} : tensor<32x128xi8, {{.*}}> -> tensor<32x128xi8, [[$B]]>
  // CHECK: [[SB:%.*]] = ttg.convert_layout {{%.*}} : tensor<128x2xi8, {{.*}}> -> tensor<128x2xi8, [[$SCALE]]>
  // CHECK: tt.dot_scaled [[A]], [[BB]] scale [[SB]], {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, [[$DPAS]]>
  // CHECK: tt.return
  // NOEMU-LABEL: tt.func @dot_scaled_bf16_fp4(
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: ttg.fp4_to_fp
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: tt.dot %
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: tt.return
  // FN-LABEL: tt.func @dot_scaled_bf16_fp4(
  // FN-NOT: ttg.fp4_to_fp
  // FN-NOT: tt.trans
  // FN: tt.return
  tt.func @dot_scaled_bf16_fp4(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: Without a scale on B the dot is emulated too.
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_no_scale(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, #mma{{[0-9]*}}>
  // NOEMU-LABEL: tt.func @dot_scaled_bf16_fp4_no_scale(
  // NOEMU-NOT: tt.dot_scaled
  // NOEMU: tt.return
  // FN-LABEL: tt.func @dot_scaled_bf16_fp4_no_scale(
  // FN-NOT: ttig.emulated_mixed_fp4
  // FN-NOT: ttg.fp4_to_fp
  // FN-NOT: tt.trans
  // FN: tt.return
  tt.func @dot_scaled_bf16_fp4_no_scale(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: Only a K-packed mxfp4 operand is emulated: packed along N, the same dot keeps the decomposition.
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_n_packed(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_bf16_fp4_n_packed(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<64x64xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false, rhs_k_pack = false} : tensor<128x64xbf16, #blocked2> * tensor<64x64xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: With a scale on the 16-bit operand too, the dot keeps the decomposition.
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_a_scale(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_bf16_fp4_a_scale(%a: tensor<128x64xbf16, #blocked2>, %scale_a: tensor<128x2xi8, #blocked1>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: mxfp4 x bf16 is not emulated: it keeps the decomposition, and is not transposed (its scale is on A).
  // CHECK-LABEL: tt.func @dot_scaled_fp4_bf16(
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_fp4_bf16(
  // FN-NOT: tt.trans
  // FN-NOT: tt.dot_scaled
  // FN: tt.return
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
  // CHECK: tt.trans
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_bf16_fp4_registers(
  // FN-NOT: tt.dot_scaled
  // FN: tt.return
  tt.func @dot_scaled_bf16_fp4_registers(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: The register budget: the accumulator of a warp may take a quarter of the registers, the 16-bit A operand and
// COM: the accumulator together three quarters, of the 256 registers. With 16 warps a 128x128 tile is 32x32 per
// COM: warp: the accumulator takes 64 registers, exactly a quarter, and with K = 128 A takes 128 more, exactly three
// COM: quarters, so both are emulated; with K = 256 A takes 256 and the dot keeps the decomposition (transposed as
// COM: without the emulation).

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 16], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [16, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 4], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // COM: fp16 x mxfp4, the accumulator at a quarter of the registers.
  // CHECK-LABEL: tt.func @dot_scaled_fp16_fp4_c_quarter(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = fp16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_fp16_fp4_c_quarter(
  // FN-NOT: ttg.fp4_to_fp
  // FN-NOT: tt.trans
  // FN: tt.return
  tt.func @dot_scaled_fp16_fp4_c_quarter(%a: tensor<128x64xf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = fp16 rhs = e2m1 {fastMath = false} : tensor<128x64xf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: A and the accumulator at three quarters of the registers.
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_a_c_three_quarters(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_bf16_fp4_a_c_three_quarters(
  // FN-NOT: ttg.fp4_to_fp
  // FN-NOT: tt.trans
  // FN: tt.return
  tt.func @dot_scaled_bf16_fp4_a_c_three_quarters(%a: tensor<128x128xbf16, #blocked2>, %b: tensor<64x128xi8, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // COM: A and the accumulator over three quarters of the registers.
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_a_c_over(
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_bf16_fp4_a_c_over(
  // FN-NOT: tt.dot_scaled
  // FN: tt.return
  tt.func @dot_scaled_bf16_fp4_a_c_over(%a: tensor<128x256xbf16, #blocked2>, %b: tensor<128x128xi8, #blocked>, %scale_b: tensor<128x8xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x256xbf16, #blocked2> * tensor<128x128xi8, #blocked>, tensor<128x8xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: With 8 warps the same 128x128 tile is 64x32 or 32x64 per warp: the accumulator takes 128 registers, half of them,
// COM: and the dot keeps the decomposition (transposed as without the emulation).

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 8], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // COM: fp16 x mxfp4, the accumulator at half of the registers. The decomposition multiplies B by its scales in
  // COM: f32 and rounds the products once to fp16; an fp16 scale would flush 2^-25 to zero and make 2^16 infinite
  // COM: (#9275).
  // CHECK-LABEL: tt.func @dot_scaled_fp16_fp4_c_half(
  // COM: The dot is transposed, so B is the first operand of the tt.dot.
  // CHECK: [[B16:%.*]] = ttg.fp4_to_fp {{%.*}} {axis = 1 : i32} : tensor<128x32xi8, {{.*}}> -> tensor<128x64xf16, [[$BL:#.*]]>
  // CHECK: [[B32:%.*]] = arith.extf [[B16]] : tensor<128x64xf16, [[$BL]]> to tensor<128x64xf32, [[$BL]]>
  // CHECK: arith.extui %arg2 : tensor<128x2xi8, {{.*}}> to tensor<128x2xi32, {{.*}}>
  // CHECK: arith.shli
  // CHECK: [[S32:%.*]] = tt.bitcast {{%.*}} : tensor<128x2xi32, {{.*}}> -> tensor<128x2xf32, {{.*}}>
  // CHECK: math.fma [[S32]], {{%.*}}, [[S32]] : tensor<128x2xf32, {{.*}}>
  // CHECK-NOT: arith.truncf
  // CHECK: [[SB:%.*]] = tt.reshape {{%.*}} : tensor<128x2x32xf32, {{.*}}> -> tensor<128x64xf32, [[$BL]]>
  // CHECK: [[P:%.*]] = arith.mulf [[B32]], [[SB]] : tensor<128x64xf32, [[$BL]]>
  // CHECK: [[P16:%.*]] = arith.truncf [[P]] : tensor<128x64xf32, [[$BL]]> to tensor<128x64xf16, [[$BL]]>
  // CHECK: ttg.convert_layout [[P16]]
  // CHECK: tt.dot %
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_fp16_fp4_c_half(
  // FN-NOT: tt.dot_scaled
  // FN: tt.return
  tt.func @dot_scaled_fp16_fp4_c_half(%a: tensor<128x64xf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = fp16 rhs = e2m1 {fastMath = false} : tensor<128x64xf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: Chained dots, 8 warps. A 64x128x128 bf16 x mxfp4 dot chained along A gets 8x1 warps and fits (per warp, A and
// COM: the accumulator take 96 registers, the accumulator 64); chained along B it gets 1x8 warps and does not (320).

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 8], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // COM: The result feeds A of a bf16 x mxfp8 dot, which is transposed to have its scale on A, after which it feeds B
  // COM: of that dot. The fit is decided after that transpose, so the dot is transposed and decomposed too.
  // CHECK-LABEL: tt.func @chained_bf16_fp4_into_bf16_fp8(
  // CHECK-SAME: [[A:%[^:]+]]: tensor<64x128xbf16, #blocked>, [[B:%[^:]+]]: tensor<64x128xi8, #blocked>
  // CHECK: tt.trans [[A]] {order = array<i32: 1, 0>}
  // CHECK: [[BT:%.+]] = tt.trans [[B]] {order = array<i32: 1, 0>}
  // CHECK: ttg.fp4_to_fp [[BT]] {axis = 1 : i32}
  // CHECK: tt.return
  // FN-LABEL: tt.func @chained_bf16_fp4_into_bf16_fp8(
  // FN-NOT: ttig.emulated_mixed_fp4
  // FN-NOT: tt.dot_scaled
  // FN: tt.return
  tt.func @chained_bf16_fp4_into_bf16_fp8(%a: tensor<64x128xbf16, #blocked>, %b: tensor<64x128xi8, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>, %w: tensor<128x128xf8E4M3FN, #blocked>, %scale_w: tensor<128x4xi8, #blocked1>) -> tensor<64x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %s = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x128xbf16, #blocked> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    %p = arith.truncf %s : tensor<64x128xf32, #blocked> to tensor<64x128xbf16, #blocked>
    %o = tt.dot_scaled %p, %w scale %scale_w, %cst lhs = bf16 rhs = e4m3 {fastMath = false} : tensor<64x128xbf16, #blocked> * tensor<128x128xf8E4M3FN, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    tt.return %o : tensor<64x128xf32, #blocked>
  }

  // COM: The result feeds A of another bf16 x mxfp4 dot: both stay chained along A, fit and are emulated.
  // CHECK-LABEL: tt.func @chained_bf16_fp4_into_bf16_fp4(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<64x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<64x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  // FN-LABEL: tt.func @chained_bf16_fp4_into_bf16_fp4(
  // FN-NOT: ttig.emulated_mixed_fp4
  // FN-NOT: ttg.fp4_to_fp
  // FN-NOT: tt.trans
  // FN: tt.return
  tt.func @chained_bf16_fp4_into_bf16_fp4(%a: tensor<64x128xbf16, #blocked>, %b: tensor<64x128xi8, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>, %w: tensor<64x128xi8, #blocked>, %scale_w: tensor<128x4xi8, #blocked1>) -> tensor<64x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %s = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x128xbf16, #blocked> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    %p = arith.truncf %s : tensor<64x128xf32, #blocked> to tensor<64x128xbf16, #blocked>
    %o = tt.dot_scaled %p, %w scale %scale_w, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x128xbf16, #blocked> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    tt.return %o : tensor<64x128xf32, #blocked>
  }

  // COM: The result feeds A of a bf16 x mxfp4 dot that does not fit (64x256: its accumulator takes 128 registers per
  // COM: warp). That dot is transposed, after which the first one feeds B, gets other warps and does not fit either:
  // COM: a second round transposes it too.
  // CHECK-LABEL: tt.func @chained_bf16_fp4_second_round(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @chained_bf16_fp4_second_round(%a: tensor<64x128xbf16, #blocked>, %b: tensor<64x128xi8, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>, %w: tensor<64x256xi8, #blocked>, %scale_w: tensor<256x4xi8, #blocked1>) -> tensor<64x256xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %cst2 = arith.constant dense<0.000000e+00> : tensor<64x256xf32, #blocked>
    %s = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x128xbf16, #blocked> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    %p = arith.truncf %s : tensor<64x128xf32, #blocked> to tensor<64x128xbf16, #blocked>
    %o = tt.dot_scaled %p, %w scale %scale_w, %cst2 lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x128xbf16, #blocked> * tensor<64x256xi8, #blocked>, tensor<256x4xi8, #blocked1> -> tensor<64x256xf32, #blocked>
    tt.return %o : tensor<64x256xf32, #blocked>
  }
}

// -----

// COM: s = bf16 x mxfp4 (64x128, K = 512, 8 warps), p = dot(s^T, w), q = dot(p^T, v). Folding p^T computes p
// COM: transposed, p^T = dot(w^T, s): s then feeds B of a dot instead of A, which changes its warps. Without
// COM: the fold s fits and is emulated; with it, s no longer fits and is transposed and decomposed.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 8], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
#bt = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [0, 1]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @fold_changes_chain(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<64x128xf32, #mma{{[0-9]*}}>
  // CHECK-NOT: ttg.fp4_to_fp
  // CHECK: tt.return
  // FOLD-LABEL: tt.func @fold_changes_chain(
  // FOLD-SAME: [[A:%[^:]+]]: tensor<64x512xbf16, #{{[^>]+}}>, [[B:%[^:]+]]: tensor<256x128xi8, #{{[^>]+}}>
  // FOLD-NOT: tt.dot_scaled
  // FOLD: tt.trans [[A]] {order = array<i32: 1, 0>}
  // FOLD-NOT: tt.dot_scaled
  // FOLD: [[BT:%.+]] = tt.trans [[B]] {order = array<i32: 1, 0>}
  // FOLD-NOT: tt.dot_scaled
  // FOLD: ttg.fp4_to_fp [[BT]] {axis = 1 : i32}
  // FOLD-NOT: tt.dot_scaled
  // FOLD: tt.return
  tt.func @fold_changes_chain(%a: tensor<64x512xbf16, #blocked2>, %b: tensor<256x128xi8, #blocked>, %scale_b: tensor<128x16xi8, #blocked1>, %wT: tensor<64x64xbf16, #blocked>, %v: tensor<128x64xbf16, #blocked>) -> tensor<64x64xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %s = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x512xbf16, #blocked2> * tensor<256x128xi8, #blocked>, tensor<128x16xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    %sT = tt.trans %s {order = array<i32: 1, 0>} : tensor<64x128xf32, #blocked> -> tensor<128x64xf32, #bt>
    %sT16 = arith.truncf %sT : tensor<128x64xf32, #bt> to tensor<128x64xbf16, #bt>
    %sT_a = ttg.convert_layout %sT16 : tensor<128x64xbf16, #bt> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %w = tt.trans %wT {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #bt>
    %w_b = ttg.convert_layout %w : tensor<64x64xbf16, #bt> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %cst2 = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked>
    %p = tt.dot %sT_a, %w_b, %cst2, inputPrecision = tf32 : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x64xf32, #blocked>
    %pT = tt.trans %p {order = array<i32: 1, 0>} : tensor<128x64xf32, #blocked> -> tensor<64x128xf32, #bt>
    %pT16 = arith.truncf %pT : tensor<64x128xf32, #bt> to tensor<64x128xbf16, #bt>
    %pT_a = ttg.convert_layout %pT16 : tensor<64x128xbf16, #bt> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %v_b = ttg.convert_layout %v : tensor<128x64xbf16, #blocked> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %cst3 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %q = tt.dot %pT_a, %v_b, %cst3, inputPrecision = tf32 : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    tt.return %q : tensor<64x64xf32, #blocked>
  }
}

// -----

// COM: B loaded from a tensor of pointers: each warp loads and decodes its B columns, so a decoded B operand must feed
// COM: at least 4 DPAS along M (32 rows per warp). A 128x32 tile with 16 warps has warps [8, 2], 16 rows per warp: it
// COM: keeps the decomposition with B loaded from pointers, and is emulated with B loaded from a tensor descriptor.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 16], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [16, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 4], order = [1, 0]}>
#blocked1t = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [16, 1], order = [0, 1]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @tall_b_from_pointers(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @tall_b_from_pointers(%a: tensor<128x128xbf16, #blocked2>, %b_ptrs: tensor<64x32x!tt.ptr<i8>, #blocked>, %scale_b: tensor<32x4xi8, #blocked1>) -> tensor<128x32xf32, #blocked> {
    %b = tt.load %b_ptrs : tensor<64x32x!tt.ptr<i8>, #blocked>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x32xi8, #blocked>, tensor<32x4xi8, #blocked1> -> tensor<128x32xf32, #blocked>
    tt.return %result : tensor<128x32xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @tall_b_from_descriptor(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x32xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  tt.func @tall_b_from_descriptor(%a: tensor<128x128xbf16, #blocked2>, %b_desc: !tt.tensordesc<64x32xi8>, %scale_b: tensor<32x4xi8, #blocked1>) -> tensor<128x32xf32, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %b = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x32xi8> -> tensor<64x32xi8, #blocked>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x32xi8, #blocked>, tensor<32x4xi8, #blocked1> -> tensor<128x32xf32, #blocked>
    tt.return %result : tensor<128x32xf32, #blocked>
  }

  // COM: B loaded from pointers and converted to another layout: decomposed too.
  // CHECK-LABEL: tt.func @tall_b_from_converted_pointers(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @tall_b_from_converted_pointers(%a: tensor<128x128xbf16, #blocked2>, %b_ptrs: tensor<64x32x!tt.ptr<i8>, #blocked2>, %scale_b: tensor<32x4xi8, #blocked1>) -> tensor<128x32xf32, #blocked> {
    %b0 = tt.load %b_ptrs : tensor<64x32x!tt.ptr<i8>, #blocked2>
    %b = ttg.convert_layout %b0 : tensor<64x32xi8, #blocked2> -> tensor<64x32xi8, #blocked>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x32xi8, #blocked>, tensor<32x4xi8, #blocked1> -> tensor<128x32xf32, #blocked>
    tt.return %result : tensor<128x32xf32, #blocked>
  }

  // COM: B loaded from pointers and transposed, with 16 rows per warp too: decomposed.
  // CHECK-LABEL: tt.func @tall_b_from_transposed_pointers(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @tall_b_from_transposed_pointers(%a: tensor<128x128xbf16, #blocked2>, %b_ptrs: tensor<32x64x!tt.ptr<i8>, #blocked>, %scale_b: tensor<32x4xi8, #blocked1>) -> tensor<128x32xf32, #blocked> {
    %bT = tt.load %b_ptrs : tensor<32x64x!tt.ptr<i8>, #blocked>
    %b = tt.trans %bT {order = array<i32: 1, 0>} : tensor<32x64xi8, #blocked> -> tensor<64x32xi8, #blocked1t>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x32xi8, #blocked1t>, tensor<32x4xi8, #blocked1> -> tensor<128x32xf32, #blocked>
    tt.return %result : tensor<128x32xf32, #blocked>
  }

  // COM: A 128x128 tile has warps [4, 4], 32 rows per warp: emulated with B loaded from pointers.
  // CHECK-LABEL: tt.func @b_from_pointers_32_rows(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  tt.func @b_from_pointers_32_rows(%a: tensor<128x128xbf16, #blocked2>, %b_ptrs: tensor<64x128x!tt.ptr<i8>, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %b = tt.load %b_ptrs : tensor<64x128x!tt.ptr<i8>, #blocked>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: The budget follows the registers of the kernel: with 128 registers and 32 warps a 128x128 tile is 16x32 per
// COM: warp, and its accumulator takes 32 registers, a quarter. With K = 128 A takes 64 more, three quarters together,
// COM: and the dot is emulated; with K = 256 A takes 128 and the dot keeps the decomposition, while it fits 256
// COM: registers (160 of 192).
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 32], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [32, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 8], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.max_grf_mode" = "128", "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @grf128_a_c_three_quarters(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  tt.func @grf128_a_c_three_quarters(%a: tensor<128x128xbf16, #blocked2>, %b: tensor<64x128xi8, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x128xbf16, #blocked2> * tensor<64x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @grf128_a_c_over(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @grf128_a_c_over(%a: tensor<128x256xbf16, #blocked2>, %b: tensor<128x128xi8, #blocked>, %scale_b: tensor<128x8xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x256xbf16, #blocked2> * tensor<128x128xi8, #blocked>, tensor<128x8xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: The same K = 256 dot with 256 registers: emulated.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 32], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [32, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 8], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @grf256_a_c_fits(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<128x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  tt.func @grf256_a_c_fits(%a: tensor<128x256xbf16, #blocked2>, %b: tensor<128x128xi8, #blocked>, %scale_b: tensor<128x8xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x256xbf16, #blocked2> * tensor<128x128xi8, #blocked>, tensor<128x8xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: The shape limits: one DPAS is M = 8 x N = 16, and a scale covers 32 values along K. Below them the dot keeps the
// COM: decomposition.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 32], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [32, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 8], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @m_below_8(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @m_below_8(%a: tensor<4x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>) -> tensor<4x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<4x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<4x64xbf16, #blocked2> * tensor<32x128xi8, #blocked> -> tensor<4x128xf32, #blocked>
    tt.return %result : tensor<4x128xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @n_below_16(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @n_below_16(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x8xi8, #blocked>) -> tensor<128x8xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x8xf32, #blocked>
    %result = tt.dot_scaled %a, %b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x8xi8, #blocked> -> tensor<128x8xf32, #blocked>
    tt.return %result : tensor<128x8xf32, #blocked>
  }

  // COM: A scale that covers 16 values along K is not an mx scale.
  // CHECK-LABEL: tt.func @scale_of_16_values(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @scale_of_16_values(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x4xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x4xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @k_not_multiple_of_32(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @k_not_multiple_of_32(%a: tensor<128x16xbf16, #blocked2>, %b: tensor<8x128xi8, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x16xbf16, #blocked2> * tensor<8x128xi8, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: s2 = bf16 x mxfp4 inside a region that the fold rewrites: p = s1 + s2, q = dot(p^T, v). A candidate for
// COM: emulation is not transposed, which would stop the fold of p^T, so it is transposed and decomposed as
// COM: without the emulation, and p is computed transposed. Without the fold it is emulated.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 8], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 4], order = [1, 0]}>
#bt = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [0, 1]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @candidate_in_fold_region(
  // CHECK: tt.dot_scaled {{%.*}}, {{%.*}} scale {{%.*}}, {{%.*}} lhs = bf16 rhs = e2m1 {fastMath = false} : {{.*}} -> tensor<64x128xf32, #mma{{[0-9]*}}>
  // CHECK: tt.return
  // FOLD-LABEL: tt.func @candidate_in_fold_region(
  // FOLD-NOT: tt.dot_scaled
  // FOLD-NOT: tt.trans {{.*}}xf32
  // FOLD: ttg.fp4_to_fp
  // FOLD-NOT: tt.dot_scaled
  // FOLD-NOT: tt.trans {{.*}}xf32
  // FOLD: tt.return
  tt.func @candidate_in_fold_region(%x_desc: !tt.tensordesc<64x64xbf16>, %y_desc: !tt.tensordesc<64x128xbf16>, %a: tensor<64x512xbf16, #blocked2>, %b: tensor<256x128xi8, #blocked>, %scale_b: tensor<128x16xi8, #blocked1>, %v: tensor<64x64xbf16, #blocked>) -> tensor<128x64xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %x = tt.descriptor_load %x_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xbf16> -> tensor<64x64xbf16, #blocked2>
    %y = tt.descriptor_load %y_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked>
    %x_a = ttg.convert_layout %x : tensor<64x64xbf16, #blocked2> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %y_b = ttg.convert_layout %y : tensor<64x128xbf16, #blocked> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %s1 = tt.dot %x_a, %y_b, %cst, inputPrecision = tf32 : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x128xf32, #blocked>
    %s2 = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<64x512xbf16, #blocked2> * tensor<256x128xi8, #blocked>, tensor<128x16xi8, #blocked1> -> tensor<64x128xf32, #blocked>
    %p = arith.addf %s1, %s2 : tensor<64x128xf32, #blocked>
    %pT = tt.trans %p {order = array<i32: 1, 0>} : tensor<64x128xf32, #blocked> -> tensor<128x64xf32, #bt>
    %pT16 = arith.truncf %pT : tensor<128x64xf32, #bt> to tensor<128x64xbf16, #bt>
    %pT_a = ttg.convert_layout %pT16 : tensor<128x64xbf16, #bt> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %v_b = ttg.convert_layout %v : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %cst2 = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked>
    %q = tt.dot %pT_a, %v_b, %cst2, inputPrecision = tf32 : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x64xf32, #blocked>
    tt.return %q : tensor<128x64xf32, #blocked>
  }
}

// -----

// COM: The tile of @dot_scaled_bf16_fp4 with 32 lanes, which DPAS takes on Xe2: the lowering of the emulation takes 16
// COM: lanes only, so the dot keeps the decomposition.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 32], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [32, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 8], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 32 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @dot_scaled_bf16_fp4_32_lanes(
  // CHECK: ttg.fp4_to_fp
  // CHECK: tt.dot %
  // CHECK: tt.return
  // FN-LABEL: tt.func @dot_scaled_bf16_fp4_32_lanes(
  // FN-NOT: tt.dot_scaled
  // FN: tt.return
  tt.func @dot_scaled_bf16_fp4_32_lanes(%a: tensor<128x64xbf16, #blocked2>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #blocked2> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}
