// RUN: triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions | FileCheck %s

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/9395
// COM: A dot that does not use DPAS has dot operand layouts with a blocked parent. AccelerateMatmul widens its
// COM: operands to f32 after the convert to that layout, so the convert (staged through shared memory) moves f16.
// COM: The propagation must not carry the load's layout across the convert of an f16 B operand of 32 or more K values
// COM: onto its cast: that would widen in the load layout and convert f32, twice the bytes. A, a bf16 B and a shorter
// COM: B are still widened first.

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: @fma_dot_f16_operands
  tt.func public @fma_dot_f16_operands(%a_ptrs: tensor<64x32x!tt.ptr<f16>, #blocked1>, %b_ptrs: tensor<32x8x!tt.ptr<f16>, #blocked>, %acc: tensor<64x8xf32, #blocked2>) -> tensor<64x8xf32, #blocked2> {
    // CHECK: [[A:%.*]] = tt.load {{.*}} : tensor<64x32x!tt.ptr<f16>, #[[$BLA:.+]]>
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<32x8x!tt.ptr<f16>, #[[$BLB:.+]]>
    // CHECK: [[A1:%.*]] = tt.fp_to_fp [[A]] : tensor<64x32xf16, #[[$BLA]]> -> tensor<64x32xf32, #[[$BLA]]>
    // CHECK: [[A2:%.*]] = ttg.convert_layout [[A1]] : tensor<64x32xf32, #[[$BLA]]> -> tensor<64x32xf32, #ttg.dot_op<{opIdx = 0
    // CHECK: [[B1:%.*]] = ttg.convert_layout [[B]] : tensor<32x8xf16, #[[$BLB]]> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1
    // CHECK: [[B2:%.*]] = arith.extf [[B1]] : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, {{.*}}}>> to tensor<32x8xf32, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot [[A2]], [[B2]]
    %a = tt.load %a_ptrs : tensor<64x32x!tt.ptr<f16>, #blocked1>
    %b = tt.load %b_ptrs : tensor<32x8x!tt.ptr<f16>, #blocked>
    %a1 = ttg.convert_layout %a : tensor<64x32xf16, #blocked1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>
    %a2 = tt.fp_to_fp %a1 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> -> tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>
    %b1 = ttg.convert_layout %b : tensor<32x8xf16, #blocked> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %b2 = arith.extf %b1 : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> to tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %d = tt.dot %a2, %b2, %acc, inputPrecision = tf32 : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    tt.return %d : tensor<64x8xf32, #blocked2>
  }

  // CHECK-LABEL: @fma_dot_bf16_operand_b
  tt.func public @fma_dot_bf16_operand_b(%b_ptrs: tensor<32x8x!tt.ptr<bf16>, #blocked>, %a: tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>, %acc: tensor<64x8xf32, #blocked2>) -> tensor<64x8xf32, #blocked2> {
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<32x8x!tt.ptr<bf16>, #[[$BLB:.+]]>
    // CHECK: [[B1:%.*]] = arith.extf [[B]] : tensor<32x8xbf16, #[[$BLB]]> to tensor<32x8xf32, #[[$BLB]]>
    // CHECK: [[B2:%.*]] = ttg.convert_layout [[B1]] : tensor<32x8xf32, #[[$BLB]]> -> tensor<32x8xf32, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot {{.*}}, [[B2]]
    %b = tt.load %b_ptrs : tensor<32x8x!tt.ptr<bf16>, #blocked>
    %b1 = ttg.convert_layout %b : tensor<32x8xbf16, #blocked> -> tensor<32x8xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %b2 = arith.extf %b1 : tensor<32x8xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> to tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %d = tt.dot %a, %b2, %acc, inputPrecision = tf32 : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    tt.return %d : tensor<64x8xf32, #blocked2>
  }

  // COM: A B tile of fewer than 32 K values is still widened first.
  // CHECK-LABEL: @fma_dot_f16_operand_b_short_k
  tt.func public @fma_dot_f16_operand_b_short_k(%b_ptrs: tensor<16x8x!tt.ptr<f16>, #blocked>, %a: tensor<64x16xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>, %acc: tensor<64x8xf32, #blocked2>) -> tensor<64x8xf32, #blocked2> {
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<16x8x!tt.ptr<f16>, #[[$BLB:.+]]>
    // CHECK: [[B1:%.*]] = arith.extf [[B]] : tensor<16x8xf16, #[[$BLB]]> to tensor<16x8xf32, #[[$BLB]]>
    // CHECK: [[B2:%.*]] = ttg.convert_layout [[B1]] : tensor<16x8xf32, #[[$BLB]]> -> tensor<16x8xf32, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot {{.*}}, [[B2]]
    %b = tt.load %b_ptrs : tensor<16x8x!tt.ptr<f16>, #blocked>
    %b1 = ttg.convert_layout %b : tensor<16x8xf16, #blocked> -> tensor<16x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %b2 = arith.extf %b1 : tensor<16x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> to tensor<16x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %d = tt.dot %a, %b2, %acc, inputPrecision = tf32 : tensor<64x16xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<16x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    tt.return %d : tensor<64x8xf32, #blocked2>
  }
}

// -----

// COM: In a kernel that can run with 512 GRFs the rule is off: B is widened before the convert, like A.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.max_grf_mode = "512", ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: @fma_dot_f16_operands_512_grfs
  tt.func public @fma_dot_f16_operands_512_grfs(%a_ptrs: tensor<64x32x!tt.ptr<f16>, #blocked1>, %b_ptrs: tensor<32x8x!tt.ptr<f16>, #blocked>, %acc: tensor<64x8xf32, #blocked2>) -> tensor<64x8xf32, #blocked2> {
    // CHECK: [[A:%.*]] = tt.load {{.*}} : tensor<64x32x!tt.ptr<f16>, #[[$BLA:.+]]>
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<32x8x!tt.ptr<f16>, #[[$BLB:.+]]>
    // CHECK: [[A1:%.*]] = tt.fp_to_fp [[A]] : tensor<64x32xf16, #[[$BLA]]> -> tensor<64x32xf32, #[[$BLA]]>
    // CHECK: [[A2:%.*]] = ttg.convert_layout [[A1]] : tensor<64x32xf32, #[[$BLA]]> -> tensor<64x32xf32, #ttg.dot_op<{opIdx = 0
    // CHECK: [[B1:%.*]] = arith.extf [[B]] : tensor<32x8xf16, #[[$BLB]]> to tensor<32x8xf32, #[[$BLB]]>
    // CHECK: [[B2:%.*]] = ttg.convert_layout [[B1]] : tensor<32x8xf32, #[[$BLB]]> -> tensor<32x8xf32, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot [[A2]], [[B2]]
    %a = tt.load %a_ptrs : tensor<64x32x!tt.ptr<f16>, #blocked1>
    %b = tt.load %b_ptrs : tensor<32x8x!tt.ptr<f16>, #blocked>
    %a1 = ttg.convert_layout %a : tensor<64x32xf16, #blocked1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>
    %a2 = tt.fp_to_fp %a1 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> -> tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>
    %b1 = ttg.convert_layout %b : tensor<32x8xf16, #blocked> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %b2 = arith.extf %b1 : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> to tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %d = tt.dot %a2, %b2, %acc, inputPrecision = tf32 : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    tt.return %d : tensor<64x8xf32, #blocked2>
  }
}

// -----

// COM: The rule needs every user of the convert to be a widening cast, and a dot operand layout with a blocked
// COM: parent. Otherwise B is widened (or cast) before the convert, as on main.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: @fma_dot_f16_operand_b_other_user
  tt.func public @fma_dot_f16_operand_b_other_user(%b_ptrs: tensor<32x8x!tt.ptr<f16>, #blocked>, %a: tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>, %a16: tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>, %acc: tensor<64x8xf32, #blocked2>) -> (tensor<64x8xf32, #blocked2>, tensor<64x8xf32, #blocked2>) {
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<32x8x!tt.ptr<f16>, #[[$BLB:.+]]>
    // CHECK: [[B2:%.*]] = arith.extf [[B]] : tensor<32x8xf16, #[[$BLB]]> to tensor<32x8xf32, #[[$BLB]]>
    // CHECK: [[B3:%.*]] = ttg.convert_layout [[B2]] : tensor<32x8xf32, #[[$BLB]]> -> tensor<32x8xf32, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot {{.*}}, [[B3]]
    %b = tt.load %b_ptrs : tensor<32x8x!tt.ptr<f16>, #blocked>
    %b1 = ttg.convert_layout %b : tensor<32x8xf16, #blocked> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %b2 = arith.extf %b1 : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> to tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %d = tt.dot %a, %b2, %acc, inputPrecision = tf32 : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    %e = tt.dot %a16, %b1, %acc, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    tt.return %d, %e : tensor<64x8xf32, #blocked2>, tensor<64x8xf32, #blocked2>
  }

  // CHECK-LABEL: @fma_dot_f16_operand_b_same_width_cast
  tt.func public @fma_dot_f16_operand_b_same_width_cast(%b_ptrs: tensor<32x8x!tt.ptr<f16>, #blocked>, %a: tensor<64x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>, %acc: tensor<64x8xf32, #blocked2>) -> tensor<64x8xf32, #blocked2> {
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<32x8x!tt.ptr<f16>, #[[$BLB:.+]]>
    // CHECK: [[B1:%.*]] = tt.fp_to_fp [[B]], rounding = rtne : tensor<32x8xf16, #[[$BLB]]> -> tensor<32x8xbf16, #[[$BLB]]>
    // CHECK: [[B2:%.*]] = ttg.convert_layout [[B1]] : tensor<32x8xbf16, #[[$BLB]]> -> tensor<32x8xbf16, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot {{.*}}, [[B2]]
    %b = tt.load %b_ptrs : tensor<32x8x!tt.ptr<f16>, #blocked>
    %b1 = ttg.convert_layout %b : tensor<32x8xf16, #blocked> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %b2 = tt.fp_to_fp %b1, rounding = rtne : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<32x8xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>
    %d = tt.dot %a, %b2, %acc, inputPrecision = tf32 : tensor<64x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<32x8xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x8xf32, #blocked2>
    tt.return %d : tensor<64x8xf32, #blocked2>
  }

  // CHECK-LABEL: @dpas_dot_f16_operand_b
  tt.func public @dpas_dot_f16_operand_b(%b_ptrs: tensor<32x8x!tt.ptr<f16>, #blocked>, %a: tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>>, %acc: tensor<64x8xf32, #dpas>) -> tensor<64x8xf32, #dpas> {
    // CHECK: [[B:%.*]] = tt.load {{.*}} : tensor<32x8x!tt.ptr<f16>, #[[$BLB:.+]]>
    // CHECK: [[B1:%.*]] = arith.extf [[B]] : tensor<32x8xf16, #[[$BLB]]> to tensor<32x8xf32, #[[$BLB]]>
    // CHECK: [[B2:%.*]] = ttg.convert_layout [[B1]] : tensor<32x8xf32, #[[$BLB]]> -> tensor<32x8xf32, #ttg.dot_op<{opIdx = 1
    // CHECK: tt.dot {{.*}}, [[B2]]
    %b = tt.load %b_ptrs : tensor<32x8x!tt.ptr<f16>, #blocked>
    %b1 = ttg.convert_layout %b : tensor<32x8xf16, #blocked> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 1}>>
    %b2 = arith.extf %b1 : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 1}>> to tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 1}>>
    %d = tt.dot %a, %b2, %acc, inputPrecision = tf32 : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>> * tensor<32x8xf32, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 1}>> -> tensor<64x8xf32, #dpas>
    tt.return %d : tensor<64x8xf32, #dpas>
  }
}
