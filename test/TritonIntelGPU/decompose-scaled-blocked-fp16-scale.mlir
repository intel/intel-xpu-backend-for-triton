// RUN: triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s

// COM: The fp16 decomposition of tt.dot_scaled with E8M0 scales on a target without block-scaled DPAS (#9275): the
// COM: value is upcast to fp16, extended to f32 and multiplied by the scale decoded to f32, and the product is rounded
// COM: once to fp16. Float (e4m3) scales keep upstream's fp16 path.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // COM: Scales on both operands: B's are transposed to its shape and decoded the same way. The scaled fp16 A is
  // COM: extended to f32 without an upcast.
  // CHECK-LABEL: tt.func @fp16_scaled_x_e4m3_scaled(
  // CHECK-DAG: [[SHIFT_B:%.*]] = arith.constant dense<23> : tensor<2x128xi32, {{.*}}>
  // CHECK-DAG: [[MIN_B:%.*]] = arith.constant dense<8388608> : tensor<2x128xi32, {{.*}}>
  // CHECK-DAG: [[SHIFT_A:%.*]] = arith.constant dense<23> : tensor<128x2xi32, {{.*}}>
  // CHECK-DAG: [[MIN_A:%.*]] = arith.constant dense<8388608> : tensor<128x2xi32, {{.*}}>
  // CHECK-NOT: tt.fp_to_fp %arg0
  // CHECK: [[A32:%.*]] = arith.extf %arg0 : tensor<128x64xf16, {{.*}}> to tensor<128x64xf32, [[$AL:#.*]]>
  // CHECK: [[EA:%.*]] = arith.extui %arg1 : tensor<128x2xi8, {{.*}}> to tensor<128x2xi32, {{.*}}>
  // CHECK: [[SA:%.*]] = arith.shli [[EA]], [[SHIFT_A]]
  // CHECK: arith.maxui [[SA]], [[MIN_A]]
  // CHECK: [[RA:%.*]] = tt.reshape {{.*}} -> tensor<128x64xf32, [[$AL]]>
  // CHECK: [[PA:%.*]] = arith.mulf [[A32]], [[RA]] : tensor<128x64xf32, [[$AL]]>
  // CHECK: arith.truncf [[PA]] : tensor<128x64xf32, [[$AL]]> to tensor<128x64xf16, [[$AL]]>
  // CHECK: [[B16:%.*]] = tt.fp_to_fp %arg2 : tensor<64x128xf8E4M3FN, {{.*}}> -> tensor<64x128xf16, [[$BL:#.*]]>
  // CHECK: [[B32:%.*]] = arith.extf [[B16]] : tensor<64x128xf16, [[$BL]]> to tensor<64x128xf32, [[$BL]]>
  // CHECK: [[TB:%.*]] = tt.trans %arg3 {order = array<i32: 1, 0>} : tensor<128x2xi8, {{.*}}> -> tensor<2x128xi8, {{.*}}>
  // CHECK: [[EB:%.*]] = arith.extui [[TB]] : tensor<2x128xi8, {{.*}}> to tensor<2x128xi32, {{.*}}>
  // CHECK: [[SB:%.*]] = arith.shli [[EB]], [[SHIFT_B]]
  // CHECK: arith.maxui [[SB]], [[MIN_B]]
  // CHECK: math.fma {{.*}} : tensor<2x128xf32, {{.*}}>
  // CHECK: [[RB:%.*]] = tt.reshape {{.*}} -> tensor<64x128xf32, [[$BL]]>
  // CHECK: [[PB:%.*]] = arith.mulf [[B32]], [[RB]] : tensor<64x128xf32, [[$BL]]>
  // CHECK: arith.truncf [[PB]] : tensor<64x128xf32, [[$BL]]> to tensor<64x128xf16, [[$BL]]>
  // CHECK: tt.dot
  tt.func @fp16_scaled_x_e4m3_scaled(%a: tensor<128x64xf16, #blocked2>, %sa: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xf8E4M3FN, #blocked>, %sb: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %sa, %b scale %sb, %cst lhs = fp16 rhs = e4m3 {fastMath = false} : tensor<128x64xf16, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xf8E4M3FN, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }

  // COM: A native f8E8M0FNU scale is bitcast to i8 and takes the same path.
  // CHECK-LABEL: tt.func @e4m3_native_e8m0_scale_x_fp16(
  // CHECK: tt.bitcast %arg1 : tensor<128x2xf8E8M0FNU, {{.*}}> -> tensor<128x2xi8, {{.*}}>
  // CHECK: arith.maxui
  // CHECK: arith.mulf {{.*}} : tensor<128x64xf32, {{.*}}>
  // CHECK: arith.truncf {{.*}} : tensor<128x64xf32, {{.*}}> to tensor<128x64xf16, {{.*}}>
  tt.func @e4m3_native_e8m0_scale_x_fp16(%a: tensor<128x64xf8E4M3FN, #blocked2>, %sa: tensor<128x2xf8E8M0FNU, #blocked1>, %b: tensor<64x128xf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %sa, %b, %cst lhs = e4m3 rhs = fp16 {fastMath = false} : tensor<128x64xf8E4M3FN, #blocked2>, tensor<128x2xf8E8M0FNU, #blocked1> * tensor<64x128xf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }

  // COM: fastMath = true: no NaN handling fma.
  // CHECK-LABEL: tt.func @e4m3_x_fp16_fast_math(
  // CHECK-NOT: math.fma
  // CHECK: arith.mulf {{.*}} : tensor<128x64xf32, {{.*}}>
  // CHECK-NOT: math.fma
  // CHECK: tt.return
  tt.func @e4m3_x_fp16_fast_math(%a: tensor<128x64xf8E4M3FN, #blocked2>, %sa: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %sa, %b, %cst lhs = e4m3 rhs = fp16 {fastMath = true} : tensor<128x64xf8E4M3FN, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }

  // COM: An e4m3 scale (one per 16 values) fits in fp16: upstream's path, the scale converted to fp16 and an fp16
  // COM: multiply.
  // CHECK-LABEL: tt.func @e4m3_float_scale_x_fp16(
  // CHECK-NOT: arith.extf
  // CHECK: tt.fp_to_fp %arg1 : tensor<128x4xf8E4M3FN, {{.*}}> -> tensor<128x4xf16, {{.*}}>
  // CHECK-NOT: arith.extf
  // CHECK: arith.mulf {{.*}} : tensor<128x64xf16, {{.*}}>
  // CHECK-NOT: arith.extf
  // CHECK: tt.return
  tt.func @e4m3_float_scale_x_fp16(%a: tensor<128x64xf8E4M3FN, #blocked2>, %sa: tensor<128x4xf8E4M3FN, #blocked1>, %b: tensor<64x128xf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %sa, %b, %cst lhs = e4m3 rhs = fp16 {fastMath = false} : tensor<128x64xf8E4M3FN, #blocked2>, tensor<128x4xf8E4M3FN, #blocked1> * tensor<64x128xf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }

  // COM: e2m1 packed along M (lhs_k_pack = false) is unpacked along axis 0.
  // CHECK-LABEL: tt.func @e2m1_m_packed_x_fp16(
  // CHECK: [[A16:%.*]] = ttg.fp4_to_fp %arg0 {axis = 0 : i32} : tensor<64x64xi8, {{.*}}> -> tensor<128x64xf16, [[$L:#.*]]>
  // CHECK: arith.extf [[A16]] : tensor<128x64xf16, [[$L]]> to tensor<128x64xf32, [[$L]]>
  // CHECK: arith.mulf {{.*}} : tensor<128x64xf32, [[$L]]>
  // CHECK: arith.truncf {{.*}} : tensor<128x64xf32, [[$L]]> to tensor<128x64xf16, [[$L]]>
  tt.func @e2m1_m_packed_x_fp16(%a: tensor<64x64xi8, #blocked2>, %sa: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %sa, %b, %cst lhs = e2m1 rhs = fp16 {fastMath = false, lhs_k_pack = false} : tensor<64x64xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: A batched dot with a scale only on B is not transposed (hasScaleOnBOnly handles rank 2 only), so B's scale
// COM: is decoded on the B side: transposed to [batch, K/32, N], and broadcast along K (dim 1).
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 1, 4], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 16, 1], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 2, 2], order = [2, 1, 0]}>
module attributes {ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @batched_fp16_x_e4m3_scaled(
  // CHECK: [[B16:%.*]] = tt.fp_to_fp %arg1 : tensor<2x64x128xf8E4M3FN, {{.*}}> -> tensor<2x64x128xf16, [[$BL:#.*]]>
  // CHECK: [[B32:%.*]] = arith.extf [[B16]] : tensor<2x64x128xf16, [[$BL]]> to tensor<2x64x128xf32, [[$BL]]>
  // CHECK: tt.trans %arg2 {order = array<i32: 0, 2, 1>} : tensor<2x128x2xi8, {{.*}}> -> tensor<2x2x128xi8, {{.*}}>
  // CHECK: arith.maxui {{.*}} : tensor<2x2x128xi32, {{.*}}>
  // CHECK: math.fma {{.*}} : tensor<2x2x128xf32, {{.*}}>
  // CHECK: tt.broadcast {{.*}} : tensor<2x2x1x128xf32, {{.*}}> -> tensor<2x2x32x128xf32, {{.*}}>
  // CHECK: [[S:%.*]] = tt.reshape {{.*}} : tensor<2x2x32x128xf32, {{.*}}> -> tensor<2x64x128xf32, [[$BL]]>
  // CHECK: [[P:%.*]] = arith.mulf [[B32]], [[S]] : tensor<2x64x128xf32, [[$BL]]>
  // CHECK: arith.truncf [[P]] : tensor<2x64x128xf32, [[$BL]]> to tensor<2x64x128xf16, [[$BL]]>
  // CHECK: tt.dot
  tt.func @batched_fp16_x_e4m3_scaled(%a: tensor<2x128x64xf16, #blocked2>, %b: tensor<2x64x128xf8E4M3FN, #blocked>, %sb: tensor<2x128x2xi8, #blocked1>) -> tensor<2x128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<2x128x128xf32, #blocked>
    %res = tt.dot_scaled %a, %b scale %sb, %cst lhs = fp16 rhs = e4m3 {fastMath = false} : tensor<2x128x64xf16, #blocked2> * tensor<2x64x128xf8E4M3FN, #blocked>, tensor<2x128x2xi8, #blocked1> -> tensor<2x128x128xf32, #blocked>
    tt.return %res : tensor<2x128x128xf32, #blocked>
  }
}
