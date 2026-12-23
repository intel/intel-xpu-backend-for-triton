// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=NEG
// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=DPAS
// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=NOSCALE
// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefix=ORDER

// COM: bf16 x mxfp4 tt.dot_scaled on a target without block-scaled DPAS, with the operand and scale layouts that
// COM: AccelerateMatmul gives it: A has the bf16 DPAS operand layout, B the layout of the bf16 B operand with each pair
// COM: of K values merged into a byte. Each B operand is decoded, scaled in f32 and rounded to bf16 before its DPAS.
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [0, 16], [8, 0], [16, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8]], warp = [[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[16, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [64, 0], [0, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled(
  // NEG-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled(
  // NEG-NOT: triton_gen.bdpas
  // COM: A nibble moved to bits [31:28], shifted right by 6 and masked, is 2^-126 times its e2m1 value.
  // CHECK: [[C126:%.*]] = llvm.mlir.constant(8.50705917E+37 : f32) : f32
  // CHECK: [[MASK:%.*]] = llvm.mlir.constant(-2118123520 : i32) : i32
  // CHECK-NEXT: [[SIX:%.*]] = llvm.mlir.constant(6 : i32) : i32
  // CHECK-NEXT: [[SHR:%.*]] = llvm.ashr {{%.*}}, [[SIX]] : i32
  // CHECK-NEXT: [[BITS:%.*]] = llvm.and [[SHR]], [[MASK]] : i32
  // CHECK-NEXT: [[TINY:%.*]] = llvm.bitcast [[BITS]] : i32 to f32
  // CHECK-NEXT: [[VAL:%.*]] = llvm.fmul [[TINY]], [[C126]] {triton_gen.keep_fp_math} : f32
  // COM: The f32 factor of an e8m0 scale byte: byte 0 is 2^-127, byte 255 is NaN.
  // CHECK: [[S:%.*]] = llvm.zext {{%.*}} : i8 to i32
  // CHECK: [[SBITS:%.*]] = llvm.shl [[S]], {{%.*}} : i32
  // CHECK: [[SNORM:%.*]] = llvm.intr.umax([[SBITS]], {{%.*}}) : (i32, i32) -> i32
  // CHECK: [[F:%.*]] = llvm.bitcast [[SNORM]] : i32 to f32
  // CHECK: [[IS255:%.*]] = llvm.icmp "eq" [[S]], {{%.*}} : i32
  // CHECK-NEXT: [[NAN:%.*]] = llvm.mlir.constant(0x7FC00000 : f32) : f32
  // CHECK-NEXT: [[FACTOR:%.*]] = llvm.select [[IS255]], [[NAN]], [[F]] : i1, f32
  // CHECK: [[SCALED:%.*]] = llvm.fmul [[VAL]], [[FACTOR]] {triton_gen.keep_fp_math} : f32
  // COM: Rounded to bf16 by taking the upper half (exact).
  // CHECK: [[SI:%.*]] = llvm.bitcast [[SCALED]] : f32 to i32
  // CHECK: [[HI:%.*]] = llvm.lshr [[SI]], {{%.*}} : i32
  // CHECK: llvm.trunc [[HI]] : i32 to i16
  // COM: 2 M x 2 N x 4 K plain bf16 DPAS per warp, and no other.
  // DPAS-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled(
  // DPAS-COUNT-16: triton_gen.dpas {{.*}} {pa = bf16, pb = bf16, rc = 8} : (vector<8xf32>, vector<8xi16>, vector<8xi32>) -> vector<8xf32>
  // DPAS-NOT: triton_gen.dpas
  // DPAS: llvm.return
  // COM: A B operand is decoded one DPAS ahead of its use, not all of them before the first DPAS: decode multiplies
  // COM: follow a DPAS.
  // ORDER-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled(
  // ORDER: triton_gen.dpas
  // ORDER: llvm.fmul {{%.*}}, {{%.*}} {triton_gen.keep_fp_math} : f32
  // ORDER: triton_gen.dpas
  // ORDER: llvm.return
  tt.func public @emulated_bf16_fp4_dot_scaled(%a: tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %b: tensor<32x128xi8, #linear>, %sb: tensor<128x2xi8, #linear1>, %c: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %d = tt.dot_scaled %a, %b scale %sb, %c lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x128xi8, #linear>, tensor<128x2xi8, #linear1> -> tensor<128x128xf32, #mma>
    tt.return %d : tensor<128x128xf32, #mma>
  }
}

// -----

// COM: fp16 x mxfp4: the decoded value is rounded to fp16 (exact) and the DPAS are fp16.
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [0, 16], [8, 0], [16, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8]], warp = [[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[16, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[32, 0], [64, 0], [0, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @emulated_fp16_fp4_dot_scaled(
  // NEG-LABEL: llvm.func spir_kernelcc @emulated_fp16_fp4_dot_scaled(
  // NEG-NOT: triton_gen.bdpas
  // NEG-NOT: llvm.lshr {{.*}} : i32
  // CHECK: llvm.fptrunc {{%.*}} : f32 to f16
  // DPAS-LABEL: llvm.func spir_kernelcc @emulated_fp16_fp4_dot_scaled(
  // DPAS-COUNT-16: triton_gen.dpas {{.*}} {pa = f16, pb = f16, rc = 8}
  // DPAS-NOT: triton_gen.dpas
  // DPAS: llvm.return
  tt.func public @emulated_fp16_fp4_dot_scaled(%a: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %b: tensor<32x128xi8, #linear>, %sb: tensor<128x2xi8, #linear1>, %c: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %d = tt.dot_scaled %a, %b scale %sb, %c lhs = fp16 rhs = e2m1 {fastMath = false} : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x128xi8, #linear>, tensor<128x2xi8, #linear1> -> tensor<128x128xf32, #mma>
    tt.return %d : tensor<128x128xf32, #mma>
  }
}

// -----

// COM: bf16 x fp4 without scales: each decoded value goes to its DPAS without a scale multiply, so the only
// COM: multiply of a value is the one by 2^126 of the decode, and no scale factor is built.
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [0, 16], [8, 0], [16, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8]], warp = [[0, 32], [0, 64], [0, 0], [0, 0], [0, 0]], block = []}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled_no_scale(
  // CHECK: [[C126:%.*]] = llvm.mlir.constant(8.50705917E+37 : f32) : f32
  // CHECK: [[SHR:%.*]] = llvm.ashr {{%.*}}, {{%.*}} : i32
  // CHECK-NEXT: [[BITS:%.*]] = llvm.and [[SHR]], {{%.*}} : i32
  // CHECK-NEXT: [[TINY:%.*]] = llvm.bitcast [[BITS]] : i32 to f32
  // CHECK-NEXT: [[VAL:%.*]] = llvm.fmul [[TINY]], [[C126]] {triton_gen.keep_fp_math} : f32
  // CHECK-NEXT: [[VI:%.*]] = llvm.bitcast [[VAL]] : f32 to i32
  // CHECK: [[HI:%.*]] = llvm.lshr [[VI]], {{%.*}} : i32
  // CHECK: llvm.trunc [[HI]] : i32 to i16
  // COM: One multiply per decoded value (2 x 4 B operands of 16 values per lane), half as many as with scales.
  // NEG-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled_no_scale(
  // NEG-COUNT-128: llvm.fmul {{%.*}}, {{%.*}} {triton_gen.keep_fp_math} : f32
  // NEG-NOT: llvm.fmul
  // NEG: llvm.return
  // COM: No scale factor anywhere in the function, including between the multiplies counted above.
  // NOSCALE-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled_no_scale(
  // NOSCALE-NOT: llvm.intr.umax
  // NOSCALE-NOT: llvm.select
  // NOSCALE: llvm.return
  // DPAS-LABEL: llvm.func spir_kernelcc @emulated_bf16_fp4_dot_scaled_no_scale(
  // DPAS-COUNT-16: triton_gen.dpas {{.*}} {pa = bf16, pb = bf16, rc = 8} : (vector<8xf32>, vector<8xi16>, vector<8xi32>) -> vector<8xf32>
  // DPAS-NOT: triton_gen.dpas
  // DPAS: llvm.return
  tt.func public @emulated_bf16_fp4_dot_scaled_no_scale(%a: tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %b: tensor<32x128xi8, #linear>, %c: tensor<128x128xf32, #mma>) -> tensor<128x128xf32, #mma> {
    %d = tt.dot_scaled %a, %b, %c lhs = bf16 rhs = e2m1 {fastMath = false} : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x128xi8, #linear> -> tensor<128x128xf32, #mma>
    tt.return %d : tensor<128x128xf32, #mma>
  }
}
