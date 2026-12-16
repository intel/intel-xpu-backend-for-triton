// RUN: triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s
// RUN: env TRITON_INTEL_DISABLE_EMULATED_FP4_DPAS=1 triton-opt %s -split-input-file --tritonintelgpu-accelerate-matmul | FileCheck %s --check-prefix=NOEMU

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
// CHECK: #[[$DPAS_1:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [4, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 8], threadsPerWarp = [2, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 8], threadsPerWarp = [4, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK: dpas_chain_loop
  tt.func public @dpas_chain_loop(
   %170: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
   %171: tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
   %179: tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
   %164: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>,
   %165: tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>,
   %173: tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
   %153: tensor<128x64x!tt.ptr<f16>, #blocked1>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x64xf16, #blocked1>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #blocked2>
    // CHECK: scf.for
    // CHECK:   tt.dot {{.*}} -> tensor<128x16xf16, #[[$DPAS]]>
    // CHECK:   tt.dot {{.*}} -> tensor<128x64xf16, #[[$DPAS_1]]>
    %115 = scf.for %arg15 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg16 = %cst_0) -> (tensor<128x64xf16, #blocked1>) : i32 {
      %172 = tt.dot %170, %171, %cst {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x16xf16, #blocked>
      %178 = ttg.convert_layout %172 : tensor<128x16xf16, #blocked> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      %180 = tt.dot %178, %179, %arg16 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x64xf16, #blocked1>
      scf.yield %180 : tensor<128x64xf16, #blocked1>
    }
    // CHECK: scf.for
    // CHECK:   tt.dot {{.*}} -> tensor<128x32xf16, #[[$DPAS_1]]>
    // CHECK:   tt.dot {{.*}} -> tensor<128x64xf16, #[[$DPAS_1]]>
    %149 = scf.for %arg15 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg16 = %115) -> (tensor<128x64xf16, #blocked1>) : i32 {
      %166 = tt.dot %164, %165, %cst_2 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<128x32xf16, #blocked2>
      %172 = ttg.convert_layout %166 : tensor<128x32xf16, #blocked2> -> tensor<128x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      %174 = tt.dot %172, %173, %arg16 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x64xf16, #blocked1>
      scf.yield %174 : tensor<128x64xf16, #blocked1>
    }
    tt.store %153, %149 {cache = 1 : i32, evict = 1 : i32} : tensor<128x64x!tt.ptr<f16>, #blocked1>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 8], threadsPerWarp = [2, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [2, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK: chained_dot
  tt.func public @chained_dot(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<64x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %t = arith.truncf %d : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<64x128xf32, #blocked1>
    tt.return %r : tensor<64x128xf32, #blocked1>
  }
}

// -----

// CHECK-NOT: ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [8, 8], threadsPerWarp = [4, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 8], threadsPerWarp = [1, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 8], threadsPerWarp = [2, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 8 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK: dpas_chain_loop_ats
  tt.func public @dpas_chain_loop_ats(
   %170: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
   %171: tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
   %179: tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
   %164: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>,
   %165: tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>,
   %173: tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
   %153: tensor<128x64x!tt.ptr<f16>, #blocked1>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x64xf16, #blocked1>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #blocked2>
    %115 = scf.for %arg15 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg16 = %cst_0) -> (tensor<128x64xf16, #blocked1>) : i32 {
      // CHECK: scf.for
      // CHECK:   tt.dot {{.*}} -> tensor<128x16xf16, #blocked>
      %172 = tt.dot %170, %171, %cst {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x16xf16, #blocked>
      %178 = ttg.convert_layout %172 : tensor<128x16xf16, #blocked> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      // CHECK:   tt.dot {{.*}} -> tensor<128x64xf16, #blocked1>
      %180 = tt.dot %178, %179, %arg16 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x64xf16, #blocked1>
      scf.yield %180 : tensor<128x64xf16, #blocked1>
    }
    %149 = scf.for %arg15 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg16 = %115) -> (tensor<128x64xf16, #blocked1>) : i32 {
      // CHECK: scf.for
      // CHECK:   tt.dot {{.*}} -> tensor<128x32xf16, #blocked2>
      %166 = tt.dot %164, %165, %cst_2 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<128x32xf16, #blocked2>
      %172 = ttg.convert_layout %166 : tensor<128x32xf16, #blocked2> -> tensor<128x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>

      // CHECK:   tt.dot {{.*}} -> tensor<128x64xf16, #blocked1>
      %174 = tt.dot %172, %173, %arg16 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<128x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x64xf16, #blocked1>
      scf.yield %174 : tensor<128x64xf16, #blocked1>
    }
    tt.store %153, %149 {cache = 1 : i32, evict = 1 : i32} : tensor<128x64x!tt.ptr<f16>, #blocked1>
    tt.return
  }
}

// -----

// CHECK-NOT: ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [4, 16], threadsPerWarp = [2, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 16], threadsPerWarp = [1, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [2, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 8 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK: chained_dot
  tt.func public @chained_dot(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<64x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #blocked>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %t = arith.truncf %d : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #blocked1>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<64x128xf32, #blocked1>
    tt.return %r : tensor<64x128xf32, #blocked1>
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: check_rep_cluster_size
  tt.func @check_rep_cluster_size(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %mask = arith.constant dense<true> : tensor<128x128xi1, #blocked>
    %zero_f32 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %a = arith.constant dense<0.000000e+00> : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %b = arith.constant dense<0.000000e+00> : tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>

    // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS]]>
    %result = tt.dot %a, %b, %zero_f32 : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
    %result_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr, %result, %mask : tensor<128x128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  tt.func @check_rep_cluster_size(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: check_rep_cluster_size
    %mask = arith.constant dense<true> : tensor<16x128xi1, #blocked>
    %zero_f32 = arith.constant dense<0.000000e+00> : tensor<16x128xf32, #blocked>
    %a = arith.constant dense<0.000000e+00> : tensor<16x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %b = arith.constant dense<0.000000e+00> : tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>

    // CHECK: tt.dot {{.*}} -> tensor<16x128xf32, #[[$DPAS]]>
    %result = tt.dot %a, %b, %zero_f32 : tensor<16x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x128xf32, #blocked>
    %result_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x128x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr, %result, %mask : tensor<16x128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [4, 1], A = [32, 16], B = [16, 16], C = [32, 16]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  tt.func @check_rep_cluster_size(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: check_rep_cluster_size
    %mask = arith.constant dense<true> : tensor<128x16xi1, #blocked>
    %zero_f32 = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #blocked>
    %a = arith.constant dense<0.000000e+00> : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %b = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>

    // CHECK: tt.dot {{.*}} -> tensor<128x16xf32, #[[$DPAS]]>
    %result = tt.dot %a, %b, %zero_f32 : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x16xf32, #blocked>
    %result_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x16x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr, %result, %mask : tensor<128x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>

module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-DAG: [[BLOCKED:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED1:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED2:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED4:#.+]] = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
  // CHECK-DAG: [[DPAS:#.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
  // COM: The scales of an emulated mxfp4 dot have the operand layouts with K / 16 bytes.
  // CHECK-DAG: [[SCALE_A:#.+]] = #ttg.linear<{register = {{\[}}[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [64, 0]], lane = {{\[}}[0, 0], [0, 0], [0, 0], [0, 1]], warp = {{\[}}[0, 0], [32, 0]], block = []}>
  // CHECK-DAG: [[SCALE_B:#.+]] = #ttg.linear<{register = {{\[}}[0, 1], [16, 0], [32, 0]], lane = {{\[}}[1, 0], [2, 0], [4, 0], [8, 0]], warp = {{\[}}[64, 0], [0, 0]], block = []}>
  // CHECK-DAG: [[DPAS_FP4:#.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 4, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [4, 4], A = [32, 32], B = [32, 64], C = [32, 64]}>

  // CHECK: tt.func @dot_scaled_fp8_bf16([[ARG0:%.*]]: tensor<128x64xf8E4M3FN, [[BLOCKED]]>, [[ARG1:%.*]]: tensor<128x2xi8, [[BLOCKED1]]>, [[ARG2:%.*]]: tensor<64x128xbf16, [[BLOCKED2]]>) -> tensor<128x128xf32, [[BLOCKED2]]> {
  tt.func @dot_scaled_fp8_bf16(%a: tensor<128x64xf8E4M3FN, #blocked2>, %scale: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xbf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    // CHECK-DAG: [[ZERO:%.*]] = arith.constant dense<0.000000e+00> : tensor<128x2xbf16, {{.*}}>
    // CHECK-DAG: [[CST:%.*]] = arith.constant dense<0.000000e+00> : tensor<128x128xf32, [[BLOCKED2]]>
    // CHECK: [[FPTOFP:%.*]] = tt.fp_to_fp [[ARG0]] : tensor<128x64xf8E4M3FN, #blocked> -> tensor<128x64xbf16, #blocked>
    // COM: fastMath = false: fma(s, 0, s) keeps finite scales and turns the +inf that byte 0xFF decodes to into NaN.
    // CHECK: [[SCALE16:%.*]] = tt.bitcast {{.*}} : tensor<128x2xi16, {{.*}}> -> tensor<128x2xbf16, {{.*}}>
    // CHECK: math.fma [[SCALE16]], [[ZERO]], [[SCALE16]] : tensor<128x2xbf16, {{.*}}>
    // CHECK: [[SCALE:%.*]] = tt.reshape {{.*}} -> tensor<128x64xbf16, [[BLOCKED]]>
    // CHECK: [[UPCAST:%.*]] = arith.mulf [[FPTOFP]], [[SCALE]] : tensor<128x64xbf16, [[BLOCKED]]>
    // CHECK: [[BLOCKED_A:%.*]] = ttg.convert_layout [[UPCAST]] : tensor<128x64xbf16, [[BLOCKED]]> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[BLOCKED2]]}>>
    // CHECK: [[BLOCKED_B:%.*]] = ttg.convert_layout [[ARG2]] : tensor<64x128xbf16, [[BLOCKED2]]> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[BLOCKED2]]}>>
    // CHECK: [[C:%.*]] = ttg.convert_layout [[CST]] : tensor<128x128xf32, [[BLOCKED2]]> -> tensor<128x128xf32, [[DPAS]]>
    // CHECK: [[A:%.*]] = ttg.convert_layout [[BLOCKED_A]] : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[BLOCKED2]]}>> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[DPAS]], kWidth = 1}>>
    // CHECK: [[B:%.*]] = ttg.convert_layout [[BLOCKED_B]] : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[BLOCKED2]]}>> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[DPAS]], kWidth = 2}>>
    // CHECK: [[D:%.*]] = tt.dot [[A]], [[B]], [[C]], inputPrecision = tf32 : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[DPAS]], kWidth = 1}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[DPAS]], kWidth = 2}>> -> tensor<128x128xf32, [[DPAS]]>
    // CHECK: [[RES:%.*]] = ttg.convert_layout [[D]] : tensor<128x128xf32, [[DPAS]]> -> tensor<128x128xf32, [[BLOCKED2]]>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %dot_res1 = tt.dot_scaled %a scale %scale, %b, %cst lhs = e4m3 rhs = bf16 {fastMath = false} : tensor<128x64xf8E4M3FN, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xbf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %dot_res1 : tensor<128x128xf32, #blocked>
  }

  // CHECK: tt.func @dot_scaled_fp4_fp8([[ARG0:%.*]]: tensor<128x32xi8, [[BLOCKED]]>, [[ARG1:%.*]]: tensor<128x2xi8, [[BLOCKED1]]>, [[ARG2:%.*]]: tensor<64x128xf8E4M3FN, [[BLOCKED2]]>) -> tensor<128x128xf32, [[BLOCKED2]]> {
  tt.func @dot_scaled_fp4_fp8(%a: tensor<128x32xi8, #blocked2>, %scale: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xf8E4M3FN, #blocked>) -> tensor<128x128xf32, #blocked> {
    // CHECK: [[CST:%.*]] = arith.constant dense<0.000000e+00> : tensor<128x128xf32, [[BLOCKED2]]>
    // CHECK: [[FP4TOFP:%.*]] = ttg.fp4_to_fp [[ARG0]] {axis = 1 : i32} : tensor<128x32xi8, [[BLOCKED]]> -> tensor<128x64xbf16, [[BLOCKED4]]>
    // CHECK: [[SCALE:%.*]] = tt.reshape {{.*}} -> tensor<128x64xbf16, [[BLOCKED4]]>
    // CHECK: [[UPCAST:%.*]] = arith.mulf [[FP4TOFP]], [[SCALE]] : tensor<128x64xbf16, [[BLOCKED4]]>
    // CHECK: [[CVT_ARG0:%.*]] = ttg.convert_layout [[UPCAST]] : tensor<128x64xbf16, [[BLOCKED4]]> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[BLOCKED2]]}>>
    // CHECK: [[FPTOFP:%.*]] = tt.fp_to_fp [[ARG2]] : tensor<64x128xf8E4M3FN, [[BLOCKED2]]> -> tensor<64x128xbf16, [[BLOCKED2]]>
    // CHECK: [[CVT_ARG2:%.*]] = ttg.convert_layout [[FPTOFP]] : tensor<64x128xbf16, [[BLOCKED2]]> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[BLOCKED2]]}>>
    // CHECK: [[C:%.*]] = ttg.convert_layout [[CST]] : tensor<128x128xf32, [[BLOCKED2]]> -> tensor<128x128xf32, [[DPAS]]>
    // CHECK: [[A:%.*]] = ttg.convert_layout [[CVT_ARG0]] : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[BLOCKED2]]}>> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[DPAS]], kWidth = 1}>>
    // CHECK: [[B:%.*]] = ttg.convert_layout [[CVT_ARG2]] : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[BLOCKED2]]}>> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[DPAS]], kWidth = 2}>>
    // CHECK: [[D:%.*]] = tt.dot [[A]], [[B]], [[C]], inputPrecision = tf32 : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[DPAS]], kWidth = 1}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[DPAS]], kWidth = 2}>> -> tensor<128x128xf32, [[DPAS]]>
    // CHECK: [[RES:%.*]] = ttg.convert_layout [[D]] : tensor<128x128xf32, [[DPAS]]> -> tensor<128x128xf32, [[BLOCKED2]]>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale, %b, %cst lhs = e2m1 rhs = e4m3 {fastMath = true} : tensor<128x32xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xf8E4M3FN, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }

  // CHECK: tt.func @dot_scaled_fp4_fp4([[ARG0:%.*]]: tensor<128x32xi8, [[BLOCKED]]>, [[ARG1:%.*]]: tensor<128x2xi8, [[BLOCKED1]]>, [[ARG2:%.*]]: tensor<32x128xi8, [[BLOCKED2]]>, [[ARG3:%.*]]: tensor<128x2xi8, [[BLOCKED1]]>) -> tensor<128x128xf32, [[BLOCKED2]]> {
  tt.func @dot_scaled_fp4_fp4(%a: tensor<128x32xi8, #blocked2>, %scale_a: tensor<128x2xi8, #blocked1>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    // COM: Without block-scaled DPAS, mxfp4 x mxfp4 keeps its packed operands, in the int8 DPAS operand layouts.
    // CHECK: [[CST:%.*]] = arith.constant dense<0.000000e+00> : tensor<128x128xf32, [[BLOCKED2]]>
    // CHECK: [[C:%.*]] = ttg.convert_layout [[CST]] : tensor<128x128xf32, [[BLOCKED2]]> -> tensor<128x128xf32, [[DPAS_FP4]]>
    // CHECK: [[A:%.*]] = ttg.convert_layout [[ARG0]] : tensor<128x32xi8, [[BLOCKED]]> -> tensor<128x32xi8, #ttg.dot_op<{opIdx = 0, parent = [[DPAS_FP4]], kWidth = 2}>>
    // CHECK: [[B:%.*]] = ttg.convert_layout [[ARG2]] : tensor<32x128xi8, [[BLOCKED2]]> -> tensor<32x128xi8, #ttg.dot_op<{opIdx = 1, parent = [[DPAS_FP4]], kWidth = 4}>>
    // CHECK: [[SA:%.*]] = ttg.convert_layout [[ARG1]] : tensor<128x2xi8, [[BLOCKED1]]> -> tensor<128x2xi8, [[SCALE_A]]>
    // CHECK: [[SB:%.*]] = ttg.convert_layout [[ARG3]] : tensor<128x2xi8, [[BLOCKED1]]> -> tensor<128x2xi8, [[SCALE_B]]>
    // CHECK: [[D:%.*]] = tt.dot_scaled [[A]] scale [[SA]], [[B]] scale [[SB]], [[C]] lhs = e2m1 rhs = e2m1 {fastMath = true} : {{.*}} -> tensor<128x128xf32, [[DPAS_FP4]]>
    // CHECK: ttg.convert_layout [[D]] : tensor<128x128xf32, [[DPAS_FP4]]> -> tensor<128x128xf32, [[BLOCKED2]]>
    // NOEMU-LABEL: tt.func @dot_scaled_fp4_fp4
    // NOEMU-NOT: tt.dot_scaled
    // NOEMU: ttg.fp4_to_fp {{.*}} {axis = 1 : i32}
    // NOEMU-NOT: tt.dot_scaled
    // NOEMU: ttg.fp4_to_fp {{.*}} {axis = 0 : i32}
    // NOEMU-NOT: tt.dot_scaled
    // NOEMU: tt.dot %
    // NOEMU-NOT: tt.dot_scaled
    // NOEMU: tt.return
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = true} : tensor<128x32xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {

  // CHECK-DAG: [[BLOCKED:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED1:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED2:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED3:#.+]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
  // CHECK-DAG: [[BLOCKED4:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
  // CHECK-DAG: [[BLOCKED5:#.+]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
  // CHECK-DAG: [[BLOCKED7:#.+]] = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [2, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
  // CHECK: [[LINEAR:#.*]] = #ttg.linear<{{.*}}>
  // CHECK-NEXT: [[LINEAR1:#.+]] = #ttg.linear<{{.*}}>
  // CHECK-DAG: [[DPAS:#.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>

  // CHECK: tt.func @dot_scale_transpose([[ARG0:%.*]]: tensor<128x64xf8E4M3FN, [[BLOCKED]]>, [[ARG1:%.*]]: tensor<32x32xi8, [[BLOCKED1]]>, [[ARG2:%.*]]: tensor<32x2xi8, [[BLOCKED2]]>, %arg3: tensor<128x32x!tt.ptr<bf16>, [[BLOCKED3]]>) {
  tt.func @dot_scale_transpose(%a: tensor<128x64xf8E4M3FN, #blocked>, %b: tensor<32x32xi8, #blocked1>, %scale: tensor<32x2xi8, #blocked2>, %d: tensor<128x32x!tt.ptr<bf16>, #blocked3>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #blocked1>
    %c1_i32 = arith.constant 1 : i32
    %c100_i32 = arith.constant 100 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32, #blocked3>
    %cst_1 = arith.constant dense<2> : tensor<32x1xi32, #blocked2>
    // CHECK-DAG: [[ZERO:%.*]] = arith.constant dense<0.000000e+00> : tensor<32x2xbf16, {{.*}}>
    // CHECK-DAG: [[CST:%.*]] = arith.constant dense<0.000000e+00> : tensor<32x128xf32, [[BLOCKED4]]>
    // CHECK: [[DOT_RES:%.*]] = scf.for {{.*}} iter_args([[ARG5:%.*]] = [[CST]]) -> (tensor<32x128xf32, [[BLOCKED4]]>)  : i32 {
    %0 = scf.for %arg4 = %c0_i32 to %c100_i32 step %c1_i32 iter_args(%arg5 = %cst) -> (tensor<128x32xf32, #blocked1>)  : i32 {
      // CHECK: [[TRANS_A:%.*]] = tt.trans [[ARG0]] {{.*}} : tensor<128x64xf8E4M3FN, [[BLOCKED]]> -> tensor<64x128xf8E4M3FN, [[BLOCKED5]]>
      // CHECK: [[TRANS_B:%.*]] = tt.trans [[ARG1]] {{.*}} : tensor<32x32xi8, [[BLOCKED1]]> -> tensor<32x32xi8, [[BLOCKED4]]>
      // CHECK: [[FP4TOFP:%.*]] = ttg.fp4_to_fp [[TRANS_B]] {axis = 1 : i32} : tensor<32x32xi8, [[BLOCKED4]]> -> tensor<32x64xbf16, [[LINEAR]]>
      // CHECK: [[SCALE16:%.*]] = tt.bitcast {{.*}} : tensor<32x2xi16, {{.*}}> -> tensor<32x2xbf16, {{.*}}>
      // CHECK: math.fma [[SCALE16]], [[ZERO]], [[SCALE16]] : tensor<32x2xbf16, {{.*}}>
      // CHECK: [[SCALE:%.*]] = tt.reshape {{.*}} -> tensor<32x64xbf16, [[LINEAR]]>
      // CHECK: [[UPCAST:%.*]] = arith.mulf [[FP4TOFP]], [[SCALE]] : tensor<32x64xbf16, [[LINEAR]]>
      // CHECK: [[CVT_ARG1:%.*]] = ttg.convert_layout [[UPCAST]] : tensor<32x64xbf16, [[LINEAR]]> -> tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[BLOCKED4]]}>>
      // CHECK: [[FPTOFP:%.*]] = tt.fp_to_fp [[TRANS_A]] : tensor<64x128xf8E4M3FN, [[BLOCKED5]]> -> tensor<64x128xbf16, [[BLOCKED5]]>
      // CHECK: [[CVT_ARG0:%.*]] = ttg.convert_layout [[FPTOFP]] : tensor<64x128xbf16, [[BLOCKED5]]> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[BLOCKED4]]}>>
      // CHECK: [[C:%.*]] = ttg.convert_layout [[ARG5]] : tensor<32x128xf32, [[BLOCKED4]]> -> tensor<32x128xf32, [[DPAS]]>
      // CHECK: [[A:%.*]] = ttg.convert_layout [[CVT_ARG1]] : tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[BLOCKED4]]}>> -> tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[DPAS]], kWidth = 1}>>
      // CHECK: [[B:%.*]] = ttg.convert_layout [[CVT_ARG0]] : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[BLOCKED4]]}>> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[DPAS]], kWidth = 2}>>
      // CHECK: [[D:%.*]] = tt.dot [[A]], [[B]], [[C]], inputPrecision = tf32 : tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = [[DPAS]], kWidth = 1}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = [[DPAS]], kWidth = 2}>> -> tensor<32x128xf32, [[DPAS]]>
      // CHECK: [[RES:%.*]] = ttg.convert_layout [[D]] : tensor<32x128xf32, [[DPAS]]> -> tensor<32x128xf32, [[BLOCKED4]]>
      %3 = tt.dot_scaled %a, %b scale %scale, %arg5 lhs = e4m3 rhs = e2m1 {fastMath = false} : tensor<128x64xf8E4M3FN, #blocked> * tensor<32x32xi8, #blocked1>, tensor<32x2xi8, #blocked2> -> tensor<128x32xf32, #blocked1>
      scf.yield %3 : tensor<128x32xf32, #blocked1>
    }
    // CHECK: [[TRUNC:%.*]] = arith.truncf [[DOT_RES]] : tensor<32x128xf32, [[BLOCKED4]]> to tensor<32x128xbf16, [[BLOCKED4]]>
    // CHECK: [[CVT:%.*]] = ttg.convert_layout [[TRUNC]] : tensor<32x128xbf16, [[BLOCKED4]]> -> tensor<32x128xbf16, [[BLOCKED7]]>
    // CHECK: [[TRANS:%.*]] = tt.trans [[CVT]] {{.*}} : tensor<32x128xbf16, [[BLOCKED7]]> -> tensor<128x32xbf16, [[BLOCKED3]]>
    %1 = arith.truncf %0 : tensor<128x32xf32, #blocked1> to tensor<128x32xbf16, #blocked1>
    %2 = ttg.convert_layout %1 : tensor<128x32xbf16, #blocked1> -> tensor<128x32xbf16, #blocked3>
    tt.store %d, %2 : tensor<128x32x!tt.ptr<bf16>, #blocked3>
    tt.return
  }
}

// -----

// CHECK-NOT: ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: check_dpas_cap
  tt.func @check_dpas_cap(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %zero_f32 = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #blocked>
    %a = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %b = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>

    %result = tt.dot %a, %b, %zero_f32, inputPrecision = tf32 : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x16xf32, #blocked>
    %result_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x16x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr, %result : tensor<128x16x!tt.ptr<f32>, #blocked>

    %result2 = tt.dot %a, %b, %zero_f32 : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x16xf32, #blocked>
    tt.store %result_ptr, %result2 : tensor<128x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS0:.+]] = #ttig.dpas<{repeatCount = 1, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [1, 16], B = [16, 16], C = [1, 16]}>
// CHECK: #[[$DPAS1:.+]] = #ttig.dpas<{repeatCount = 2, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [2, 16], B = [16, 16], C = [2, 16]}>
// CHECK: #[[$DPAS2:.+]] = #ttig.dpas<{repeatCount = 4, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [4, 16], B = [16, 16], C = [4, 16]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  tt.func @M_smaller_than_8(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: M_smaller_than_8
    %b = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>

    // CHECK: tt.dot {{.*}} -> tensor<1x16xf32, #[[$DPAS0]]>
    %a0 = arith.constant dense<0.000000e+00> : tensor<1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %zero0 = arith.constant dense<0.000000e+00> : tensor<1x16xf32, #blocked>
    %result0 = tt.dot %a0, %b, %zero0 : tensor<1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x16xf32, #blocked>
    %result_ptr0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr0, %result0 : tensor<1x16x!tt.ptr<f32>, #blocked>

    // CHECK: tt.dot {{.*}} -> tensor<2x16xf32, #[[$DPAS1]]>
    %a1 = arith.constant dense<0.000000e+00> : tensor<2x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %zero1 = arith.constant dense<0.000000e+00> : tensor<2x16xf32, #blocked>
    %result1 = tt.dot %a1, %b, %zero1 : tensor<2x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<2x16xf32, #blocked>
    %result_ptr1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x16x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr1, %result1 : tensor<2x16x!tt.ptr<f32>, #blocked>

    // CHECK: tt.dot {{.*}} -> tensor<4x16xf32, #[[$DPAS2]]>
    %a2 = arith.constant dense<0.000000e+00> : tensor<4x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %zero2 = arith.constant dense<0.000000e+00> : tensor<4x16xf32, #blocked>
    %result2 = tt.dot %a2, %b, %zero2 : tensor<4x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<4x16xf32, #blocked>
    %result_ptr2 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x16x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr2, %result2 : tensor<4x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 1, threadsPerWarp = 32, warpsPerCTA = [1, 1], repCluster = [4, 1], A = [32, 8], B = [8, 16], C = [32, 16]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: dpas_sub_group_size_32
  tt.func @dpas_sub_group_size_32(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %zero_f32 = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #blocked>
    %a = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %b = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>

    // CHECK: tt.dot {{.*}}, {{.*}}, {{.*}}, inputPrecision = tf32 : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>> * tensor<128x16xf32, #ttg.dot_op<{opIdx = 1, parent = #[[$DPAS]], kWidth = 1}>> -> tensor<128x16xf32, #[[$DPAS]]>
    %result = tt.dot %a, %b, %zero_f32, inputPrecision = tf32 : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x16xf32, #blocked>
    %result_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x16x!tt.ptr<f32>, #blocked>
    tt.store %result_ptr, %result : tensor<128x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 1], repCluster = [1, 2, 2], A = [1, 16, 16], B = [1, 16, 32], C = [1, 16, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4, 4], threadsPerWarp = [1, 1, 16], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  tt.func public @_helion_repro_baddbmm_kernel(%A: tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %B: tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %C: tensor<1x64x64x!tt.ptr<bf16>, #blocked>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<1x64x64xf32, #blocked>
    // CHECK: tt.dot {{.*}}, {{.*}}, {{.*}}, inputPrecision = tf32 : tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>> * tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #[[$DPAS]], kWidth = 2}>> -> tensor<1x64x64xf32, #[[$DPAS]]>
    %31 = tt.dot %A, %B, %cst, inputPrecision = tf32 : tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x64x64xf32, #blocked>
    %39 = arith.truncf %31 : tensor<1x64x64xf32, #blocked> to tensor<1x64x64xbf16, #blocked>
    %40 = ttg.convert_layout %39 : tensor<1x64x64xbf16, #blocked> -> tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    // CHECK: tt.dot {{.*}}, {{.*}}, {{.*}}, inputPrecision = tf32 : tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #[[$DPAS]], kWidth = 1}>> * tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #[[$DPAS]], kWidth = 2}>> -> tensor<1x64x64xf32, #[[$DPAS]]>
    %42 = tt.dot %40, %B, %cst, inputPrecision = tf32 : tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<1x64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x64x64xf32, #blocked>
    %43 = arith.truncf %42 : tensor<1x64x64xf32, #blocked> to tensor<1x64x64xbf16, #blocked>
    tt.store %C, %43 : tensor<1x64x64x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

// -----

// COM: For chained dot(X, dot(Y, Z)), assign num-warps to N to reduce the D->B convert_layout cost.
// CHECK: #[[$DPAS_B:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 8]{{.*}}>
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [16, 1], warpsPerCTA = [1, 8], order = [0, 1]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_operand_b
  tt.func public @chained_dot_operand_b(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>) -> tensor<128x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS_B]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x128xf32, #blocked>
    %t = arith.truncf %d : tensor<64x128xf32, #blocked> to tensor<64x128xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x128xf16, #blocked> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_B]]>
    %r = tt.dot %arg2, %c, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x128xf32, #blocked1>
    tt.return %r : tensor<128x128xf32, #blocked1>
  }
}

// -----

// COM: For chained dot(dot(dot(X, Y), Z), W), aggressively assign warps only when chaining stays on the same operand.
// CHECK: #[[$DPAS_A:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [8, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [16, 1], warpsPerCTA = [1, 8], order = [0, 1]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_three_level
  tt.func public @chained_dot_three_level(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %arg3: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>) -> tensor<64x64xf32, #blocked> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_A]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %t = arith.truncf %d : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS_A]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<64x128xf32, #blocked1>
    %u = arith.truncf %r : tensor<64x128xf32, #blocked1> to tensor<64x128xf16, #blocked1>
    %e = ttg.convert_layout %u : tensor<64x128xf16, #blocked1> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_A]]>
    %s = tt.dot %e, %arg3, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    tt.return %s : tensor<64x64xf32, #blocked>
  }
}

// -----

// COM: For mixed chains such as dot(W, dot(dot(X, Y), Z)), apply directional chaining per DotOp instead of a global fallback.
// CHECK: #[[$DPAS_0:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 2]{{.*}}>
// CHECK: #[[$DPAS_1:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [2, 4]{{.*}}>
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [16, 1], warpsPerCTA = [1, 8], order = [0, 1]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_mixed_operands
  tt.func public @chained_dot_mixed_operands(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %arg3: tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>) -> tensor<64x128xf32, #blocked> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked1>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_0]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %t = arith.truncf %d : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %a = ttg.convert_layout %t : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS_1]]>
    %r = tt.dot %a, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<64x128xf32, #blocked1>
    %u = arith.truncf %r : tensor<64x128xf32, #blocked1> to tensor<64x128xf16, #blocked1>
    %b = ttg.convert_layout %u : tensor<64x128xf16, #blocked1> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS_1]]>
    %s = tt.dot %arg3, %b, %cst_2 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x128xf32, #blocked>
    tt.return %s : tensor<64x128xf32, #blocked>
  }
}

// -----

// COM: Chained dot(dot(dot(X, Y), Z), W) with 32 warps. The expected layouts are validated below.
// CHECK: #[[$DPAS_A_0:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [1, 1]
// CHECK: #[[$DPAS_A_1:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 4], repCluster = [1, 2]
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 8], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [16, 1], warpsPerCTA = [4, 8], order = [0, 1]}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_three_level_32warps
  tt.func public @chained_dot_three_level_32warps(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %arg3: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>) -> tensor<64x64xf32, #blocked> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_A_0]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    %t = arith.truncf %d : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS_A_1]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<64x128xf32, #blocked1>
    %u = arith.truncf %r : tensor<64x128xf32, #blocked1> to tensor<64x128xf16, #blocked1>
    %e = ttg.convert_layout %u : tensor<64x128xf16, #blocked1> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_A_0]]>
    %s = tt.dot %e, %arg3, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
    tt.return %s : tensor<64x64xf32, #blocked>
  }
}

// -----

// COM: Cover the rank-3 extra-warps path where remaining warps are assigned to dim-0.
// CHECK: #[[$DPAS_EXTRA_0:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [2, 8, 2]{{.*}}>
// CHECK: #[[$DPAS_EXTRA_1:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 8, 4]{{.*}}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8, 4], threadsPerWarp = [1, 8, 2], warpsPerCTA = [4, 8, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8, 4], threadsPerWarp = [1, 16, 1], warpsPerCTA = [4, 8, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_rank3_extra_warps
  tt.func public @chained_dot_rank3_extra_warps(
    %arg0: tensor<2x64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<2x128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<2x32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<2x64x64xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<2x64x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<2x64x64xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<2x64x32xf32, #[[$DPAS_EXTRA_0]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<2x64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<2x128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<2x64x32xf32, #blocked>
    %t = arith.truncf %d : tensor<2x64x32xf32, #blocked> to tensor<2x64x32xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<2x64x32xf16, #blocked> -> tensor<2x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<2x64x64xf32, #[[$DPAS_EXTRA_1]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<2x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<2x32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<2x64x64xf32, #blocked1>
    tt.return %r : tensor<2x64x64xf32, #blocked1>
  }
}

// -----

// COM: Chained dot(X, dot(Y, Z)) with 32 warps. The expected layouts are validated below.
// CHECK: #[[$DPAS_B_0:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [2, 1]
// CHECK: #[[$DPAS_B_1:.+]] = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 8], repCluster = [4, 1]
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 8], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [16, 1], warpsPerCTA = [4, 8], order = [0, 1]}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_operand_b_32warps
  tt.func public @chained_dot_operand_b_32warps(
    %arg0: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>) -> tensor<128x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$DPAS_B_0]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x128xf32, #blocked>
    %t = arith.truncf %d : tensor<64x128xf32, #blocked> to tensor<64x128xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x128xf16, #blocked> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_B_1]]>
    %r = tt.dot %arg2, %c, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x128xf32, #blocked1>
    tt.return %r : tensor<128x128xf32, #blocked1>
  }
}

// -----

// COM: A dot fed by the previous iteration's dot through the scf.for iter_args is chained too. Here Q.K^T is
// COM: issued one tile ahead and carried to the next iteration, as in a software-pipelined attention loop. Both
// COM: dots must get the same warps, or P changes layout through shared memory in every iteration (#9304).
// CHECK: #[[$DPAS_LC:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [8, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_loop_carried
  tt.func public @chained_dot_loop_carried(
    %q: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %k: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %v: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %n: i32) -> tensor<128x128xf32, #blocked1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%qk = %cst_0, %acc = %cst_1) -> (tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked1>) : i32 {
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_LC]]>
      %qk_next = tt.dot %q, %k, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      %p = arith.truncf %qk : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      %pa = ttg.convert_layout %p : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_LC]]>
      %acc_next = tt.dot %pa, %v, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x128xf32, #blocked1>
      scf.yield %qk_next, %acc_next : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked1>
    }
    tt.return %res#1 : tensor<128x128xf32, #blocked1>
  }
}

// -----

// COM: Q.K^T issued two tiles ahead: it is carried through two iter_args, the first yielded as the second.
// CHECK: #[[$DPAS_LC2:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [8, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_loop_carried_two_ahead
  tt.func public @chained_dot_loop_carried_two_ahead(
    %q: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %k: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %v: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %n: i32) -> tensor<128x128xf32, #blocked1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%qk0 = %cst_0, %qk1 = %cst_0, %acc = %cst_1) -> (tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked1>) : i32 {
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_LC2]]>
      %qk_next = tt.dot %q, %k, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      %p = arith.truncf %qk0 : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      %pa = ttg.convert_layout %p : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_LC2]]>
      %acc_next = tt.dot %pa, %v, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x128xf32, #blocked1>
      scf.yield %qk1, %qk_next, %acc_next : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked1>
    }
    tt.return %res#2 : tensor<128x128xf32, #blocked1>
  }
}

// -----

// COM: The carried Q.K^T goes through an op between two iter_args, and the iter_arg P.V reads comes first. Both the
// COM: backward and the forward search need a second round to find the other dot.
// CHECK: #[[$DPAS_LC3:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [8, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_loop_carried_through_op
  tt.func public @chained_dot_loop_carried_through_op(
    %q: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %k: tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %v: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %scale: tensor<128x128xf32, #blocked>,
    %n: i32) -> tensor<128x128xf32, #blocked1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%b = %cst_0, %a = %cst_0, %acc = %cst_1) -> (tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked1>) : i32 {
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_LC3]]>
      %qk_next = tt.dot %q, %k, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      %p = arith.truncf %b : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      %pa = ttg.convert_layout %p : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_LC3]]>
      %acc_next = tt.dot %pa, %v, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x128xf32, #blocked1>
      %a_scaled = arith.mulf %a, %scale : tensor<128x128xf32, #blocked>
      scf.yield %a_scaled, %qk_next, %acc_next : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked1>
    }
    tt.return %res#2 : tensor<128x128xf32, #blocked1>
  }
}

// -----

// COM: A dot whose A operand is its own result from the previous iteration. The chain is a cycle, which the
// COM: chained-dot classification must end, and the dot is chained along A.
// CHECK: #[[$DPAS_SELF:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [8, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_self_loop_carried
  tt.func public @chained_dot_self_loop_carried(
    %x0: tensor<128x128xf16, #blocked>,
    %w: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %n: i32) -> tensor<128x128xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%x = %x0) -> (tensor<128x128xf16, #blocked>) : i32 {
      %xa = ttg.convert_layout %x : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_SELF]]>
      %d = tt.dot %xa, %w, %cst {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      %t = arith.truncf %d : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      scf.yield %t : tensor<128x128xf16, #blocked>
    }
    tt.return %res : tensor<128x128xf16, #blocked>
  }
}

// -----

// COM: A chain along B that exists only through the scf.for iter_args, as in a linear-attention loop: the state S is
// COM: the B operand of O = Q.S and the accumulator of S += K^T.V. Chains along B are not followed across
// COM: iterations, so neither dot is chained and both keep the default warps.
// CHECK: #[[$DPAS_LCB:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [2, 2]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_loop_carried_b
  tt.func public @chained_dot_loop_carried_b(
    %q: tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %kt: tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %v: tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %n: i32) -> (tensor<64x64xf32, #blocked>, tensor<64x64xf32, #blocked>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %cst, %o = %cst) -> (tensor<64x64xf32, #blocked>, tensor<64x64xf32, #blocked>) : i32 {
      %sh = arith.truncf %s : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
      %sb = ttg.convert_layout %sh : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_LCB]]>
      %o_next = tt.dot %q, %sb, %o {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
      // CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$DPAS_LCB]]>
      %s_next = tt.dot %kt, %v, %s {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
      scf.yield %s_next, %o_next : tensor<64x64xf32, #blocked>, tensor<64x64xf32, #blocked>
    }
    tt.return %res#0, %res#1 : tensor<64x64xf32, #blocked>, tensor<64x64xf32, #blocked>
  }
}

// -----

// COM: D and E read each other's result from the previous iteration as their A operand, a cycle that the
// COM: classification enters at D, and F reads D's result as its B operand. D is chained along A and feeds a B
// COM: operand, so it is mixed. E merges D's kind although D's kind is not complete yet when E is reached, so all
// COM: three dots keep the default warps, as they do when E comes first.
// CHECK: #[[$DPAS_CYC:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 2]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_loop_carried_cycle
  tt.func public @chained_dot_loop_carried_cycle(
    %w: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %u: tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %v: tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %n: i32) -> (tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%d_prev = %cst, %e_prev = %cst, %f = %cst) -> (tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>) : i32 {
      %eh = arith.truncf %e_prev : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      %ea = ttg.convert_layout %eh : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_CYC]]>
      %d = tt.dot %ea, %w, %cst {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      %dh = arith.truncf %d_prev : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      %da = ttg.convert_layout %dh : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_CYC]]>
      %e = tt.dot %da, %u, %cst {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      %dth = arith.truncf %d : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
      %db = ttg.convert_layout %dth : tensor<128x128xf16, #blocked> -> tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #[[$DPAS_CYC]]>
      %f_next = tt.dot %v, %db, %f {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x128xf32, #blocked>
      scf.yield %d, %e, %f_next : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>
    }
    tt.return %res#0, %res#1, %res#2 : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: Attention decode shapes: chained dot(dot(Q, K), V) with M == 1. Since M cannot hold
// COM: more than one warp, all warps must stay on M so that both dots share a single DPAS
// COM: layout. Spreading them over N instead splits the K dimension of the second dot and
// COM: forces the intermediate result through shared memory inside the loop (issue #7904).
// CHECK: #[[$DPAS_M1:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_m1
  tt.func public @chained_dot_decode_m1(
    %arg0: tensor<1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<1x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<1x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<1x32xf32, #[[$DPAS_M1]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x32xf32, #blocked>
    %t = arith.truncf %d : tensor<1x32xf32, #blocked> to tensor<1x32xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<1x32xf16, #blocked> -> tensor<1x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<1x128xf32, #[[$DPAS_M1]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<1x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<1x128xf32, #blocked1>
    tt.return %r : tensor<1x128xf32, #blocked1>
  }
}

// -----

// COM: MLA decode (#8125): both dots exceed the register file when duplicated, so both go along N.
// CHECK-DAG: #[[$QK:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-DAG: #[[$PV:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_mla
  tt.func public @chained_dot_decode_mla(
    %arg0: tensor<4x512xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<512x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<32x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<4x512xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<4x512xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<4x32xf32, #[[$QK]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<4x512xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<512x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<4x32xf32, #blocked>
    %t = arith.truncf %d : tensor<4x32xf32, #blocked> to tensor<4x32xbf16, #blocked>
    %c = ttg.convert_layout %t : tensor<4x32xbf16, #blocked> -> tensor<4x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<4x512xf32, #[[$PV]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<4x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<4x512xf32, #blocked1>
    tt.return %r : tensor<4x512xf32, #blocked1>
  }
}

// -----

// COM: The MLA decode chain (#8125) with Q.K^T issued one tile ahead and carried to the next iteration: the
// COM: producer still finds its too-wide consumer and goes along N with it.
// CHECK-DAG: #[[$QK_LC:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-DAG: #[[$PV_LC:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_mla_loop_carried
  tt.func public @chained_dot_decode_mla_loop_carried(
    %q: tensor<4x512xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %k: tensor<512x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %v: tensor<32x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>,
    %n: i32) -> tensor<4x512xf32, #blocked1> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<4x512xf32, #blocked1>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%qk = %cst_0, %acc = %cst_1) -> (tensor<4x32xf32, #blocked>, tensor<4x512xf32, #blocked1>) : i32 {
      // CHECK: tt.dot {{.*}} -> tensor<4x32xf32, #[[$QK_LC]]>
      %qk_next = tt.dot %q, %k, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<4x512xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<512x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<4x32xf32, #blocked>
      %t = arith.truncf %qk : tensor<4x32xf32, #blocked> to tensor<4x32xbf16, #blocked>
      %c = ttg.convert_layout %t : tensor<4x32xbf16, #blocked> -> tensor<4x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
      // CHECK: tt.dot {{.*}} -> tensor<4x512xf32, #[[$PV_LC]]>
      %acc_next = tt.dot %c, %v, %acc {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
        tensor<4x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<4x512xf32, #blocked1>
      scf.yield %qk_next, %acc_next : tensor<4x32xf32, #blocked>, tensor<4x512xf32, #blocked1>
    }
    tt.return %res#1 : tensor<4x512xf32, #blocked1>
  }
}

// -----

// COM: Only the consumer is too wide: the producer stays on M, the consumer goes along N.
// CHECK-DAG: #[[$QK:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 1]{{.*}}>
// CHECK-DAG: #[[$PV:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_wide_consumer
  tt.func public @chained_dot_decode_wide_consumer(
    %arg0: tensor<4x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<128x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<32x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<4x512xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<4x512xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<4x32xf32, #[[$QK]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<4x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<4x32xf32, #blocked>
    %t = arith.truncf %d : tensor<4x32xf32, #blocked> to tensor<4x32xbf16, #blocked>
    %c = ttg.convert_layout %t : tensor<4x32xbf16, #blocked> -> tensor<4x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<4x512xf32, #[[$PV]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<4x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x512xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<4x512xf32, #blocked1>
    tt.return %r : tensor<4x512xf32, #blocked1>
  }
}

// -----

// COM: Only the producer is too wide: both stay on M.
// CHECK: #[[$DPAS:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_wide_producer
  tt.func public @chained_dot_decode_wide_producer(
    %arg0: tensor<1x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<256x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<1x64xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<1x64xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<1x32xf32, #[[$DPAS]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<1x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<256x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x32xf32, #blocked>
    %t = arith.truncf %d : tensor<1x32xf32, #blocked> to tensor<1x32xbf16, #blocked>
    %c = ttg.convert_layout %t : tensor<1x32xbf16, #blocked> -> tensor<1x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<1x64xf32, #[[$DPAS]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<1x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<1x64xf32, #blocked1>
    tt.return %r : tensor<1x64xf32, #blocked1>
  }
}

// -----

// COM: Rank-3 attention decode with M == 1: the batch dimension has room for every warp, so
// COM: it takes them all instead of duplicating the computation along M.
// CHECK: #[[$DPAS_M1_B4:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 1, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 1, 16], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 1, 16], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_m1_rank3
  tt.func public @chained_dot_decode_m1_rank3(
    %arg0: tensor<4x1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<4x128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<4x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<4x1x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4x1x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<4x1x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<4x1x32xf32, #[[$DPAS_M1_B4]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<4x1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<4x128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<4x1x32xf32, #blocked>
    %t = arith.truncf %d : tensor<4x1x32xf32, #blocked> to tensor<4x1x32xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<4x1x32xf16, #blocked> -> tensor<4x1x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<4x1x128xf32, #[[$DPAS_M1_B4]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<4x1x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<4x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<4x1x128xf32, #blocked1>
    tt.return %r : tensor<4x1x128xf32, #blocked1>
  }
}

// -----

// COM: Rank-3 decode with fewer batches than warps: the batch dimension takes what it can and
// COM: the leftover warps go to M (never to N, which is the K dimension of the second dot).
// CHECK: #[[$DPAS_M1_B2:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [2, 4, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 1, 16], warpsPerCTA = [2, 4, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 1, 16], warpsPerCTA = [2, 4, 1], order = [2, 1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_decode_m1_rank3_small_batch
  tt.func public @chained_dot_decode_m1_rank3_small_batch(
    %arg0: tensor<2x1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<2x128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<2x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<2x1x128xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<2x1x32xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<2x1x128xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<2x1x32xf32, #[[$DPAS_M1_B2]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<2x1x128xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<2x128x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<2x1x32xf32, #blocked>
    %t = arith.truncf %d : tensor<2x1x32xf32, #blocked> to tensor<2x1x32xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<2x1x32xf16, #blocked> -> tensor<2x1x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<2x1x128xf32, #[[$DPAS_M1_B2]]>
    %r = tt.dot %c, %arg2, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<2x1x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<2x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<2x1x128xf32, #blocked1>
    tt.return %r : tensor<2x1x128xf32, #blocked1>
  }
}

// -----

// COM: Control for the mirror case on the B side: chained dot(X, dot(Y, Z)) whose N is only
// COM: one DPAS tile wide. This is deliberately *not* covered by the M == 1 guard above -- the
// COM: warps keep splitting M, which gives the two dots different DPAS layouts. Measurements on
// COM: this shape are much slower when the warps are moved onto N instead, so the guard is
// COM: restricted to the operand A chain.
// CHECK: #[[$DPAS_B0:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 1], repCluster = [2, 1]{{.*}}>
// CHECK: #[[$DPAS_B1:.+]] = #ttig.dpas<{{.*}}warpsPerCTA = [4, 1], repCluster = [4, 1]{{.*}}>
// CHECK-NOT: #ttig.dpas
#blocked = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [16, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, "ttig.support_subgroup_matrix_multiply_accumulate"} {
  // CHECK-LABEL: chained_dot_operand_b_narrow_n
  tt.func public @chained_dot_operand_b_narrow_n(
    %arg0: tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
    %arg1: tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
    %arg2: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>) -> tensor<128x16xf32, #blocked1> {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #blocked>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x16xf32, #blocked1>
    // CHECK: tt.dot {{.*}} -> tensor<64x16xf32, #[[$DPAS_B0]]>
    %d = tt.dot %arg0, %arg1, %cst_0 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x16xf32, #blocked>
    %t = arith.truncf %d : tensor<64x16xf32, #blocked> to tensor<64x16xf16, #blocked>
    %c = ttg.convert_layout %t : tensor<64x16xf16, #blocked> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    // CHECK: tt.dot {{.*}} -> tensor<128x16xf32, #[[$DPAS_B1]]>
    %r = tt.dot %arg2, %c, %cst_1 {inputPrecision = 0 : i32, maxNumImpreciseAcc = 0 : i32} :
      tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<128x16xf32, #blocked1>
    tt.return %r : tensor<128x16xf32, #blocked1>
  }
}

// -----

// COM: Reverse direction of the case below. Without encodings only the transpose fires, so the swapped flags stay visible.
module attributes {ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func public @unscaled_mn_packed_lhs_keeps_packing
  tt.func public @unscaled_mn_packed_lhs_keeps_packing(
      %a: tensor<64x64xi8>,
      %b: tensor<32x128xi8>,
      %scale_b: tensor<128x2xi8>) -> tensor<128x128xf32> {
    // CHECK: tt.dot_scaled {{.*}} lhs = e2m1 rhs = e2m1 {fastMath = false, rhs_k_pack = false} : tensor<128x32xi8>, tensor<128x2xi8> * tensor<64x64xi8> -> tensor<128x128xf32>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32>
    %d = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = false, lhs_k_pack = false} : tensor<64x64xi8> * tensor<32x128xi8>, tensor<128x2xi8> -> tensor<128x128xf32>
    tt.return %d : tensor<128x128xf32>
  }
}

// -----

// COM: Transposing a dot_scaled with only a rhs scale must keep each operand's packing: the N-packed fp4 rhs becomes an M-packed lhs, unpacked along axis 0.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_k = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func public @unscaled_lhs_keeps_mn_packed_rhs
  tt.func public @unscaled_lhs_keeps_mn_packed_rhs(
      %a: tensor<128x64xbf16, #blocked_k>,
      %b: tensor<64x64xi8, #blocked>,
      %scale_b: tensor<128x2xi8, #blocked>) -> tensor<128x128xf32, #blocked> {
    // CHECK-NOT: tt.dot_scaled
    // CHECK: ttg.fp4_to_fp %{{.*}} {axis = 0 : i32} : tensor<64x64xi8, {{.*}}> -> tensor<128x64xbf16, {{.*}}>
    // CHECK-NOT: tt.dot_scaled
    // CHECK: tt.dot {{.*}} -> tensor<128x128xf32, #mma
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %d = tt.dot_scaled %a, %b scale %scale_b, %cst lhs = bf16 rhs = e2m1 {fastMath = false, rhs_k_pack = false} : tensor<128x64xbf16, #blocked_k> * tensor<64x64xi8, #blocked>, tensor<128x2xi8, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %d : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: E8M0 scale byte 0 encodes 2^-127. In software decomposition, bf16 compute must clamp the shifted scale bits
// COM: to the bf16 subnormal 0x0040 instead of producing +0.0. fp16 compute rounds 2^-127 to zero, so it must not clamp.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // CHECK-LABEL: tt.func @dot_scaled_e8m0_min_scale_bf16
  tt.func @dot_scaled_e8m0_min_scale_bf16(%a: tensor<128x64xf8E4M3FN, #blocked2>, %scale: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xbf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    // CHECK-DAG: [[SHIFT:%.*]] = arith.constant dense<7> : tensor<128x2xi16, {{.*}}>
    // CHECK-DAG: [[MIN_SCALE:%.*]] = arith.constant dense<64> : tensor<128x2xi16, {{.*}}>
    // CHECK: [[EXT:%.*]] = arith.extui %arg1 : tensor<128x2xi8, {{.*}}> to tensor<128x2xi16, {{.*}}>
    // CHECK: [[SHL:%.*]] = arith.shli [[EXT]], [[SHIFT]] : tensor<128x2xi16, {{.*}}>
    // CHECK: [[MAX:%.*]] = arith.maxui [[SHL]], [[MIN_SCALE]] : tensor<128x2xi16, {{.*}}>
    // CHECK: tt.bitcast [[MAX]] : tensor<128x2xi16, {{.*}}> -> tensor<128x2xbf16, {{.*}}>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %scale, %b, %cst lhs = e4m3 rhs = bf16 {fastMath = false} : tensor<128x64xf8E4M3FN, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xbf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }

  // CHECK-LABEL: tt.func @dot_scaled_e8m0_min_scale_fp16
  tt.func @dot_scaled_e8m0_min_scale_fp16(%a: tensor<128x64xf8E4M3FN, #blocked2>, %scale: tensor<128x2xi8, #blocked1>, %b: tensor<64x128xf16, #blocked>) -> tensor<128x128xf32, #blocked> {
    // CHECK: [[SHL:%.*]] = arith.shli {{.*}} : tensor<128x2xi32, {{.*}}>
    // CHECK-NOT: arith.maxui
    // CHECK: [[BITCAST:%.*]] = tt.bitcast [[SHL]] : tensor<128x2xi32, {{.*}}> -> tensor<128x2xf32, {{.*}}>
    // COM: fastMath = false: the NaN handling fma runs in f32 here, before the truncation to f16.
    // CHECK: [[FMA:%.*]] = math.fma [[BITCAST]], {{.*}}, [[BITCAST]] : tensor<128x2xf32, {{.*}}>
    // CHECK: arith.truncf [[FMA]] : tensor<128x2xf32, {{.*}}> to tensor<128x2xf16, {{.*}}>
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %res = tt.dot_scaled %a scale %scale, %b, %cst lhs = e4m3 rhs = fp16 {fastMath = false} : tensor<128x64xf8E4M3FN, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<64x128xf16, #blocked> -> tensor<128x128xf32, #blocked>
    tt.return %res : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: A target with bf8 DPAS but without block-scaled DPAS lowers its DPAS as Xe3P, which does not emulate
// COM: tt.dot_scaled: an mxfp4 x mxfp4 dot is decomposed there.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_subgroup_matrix_multiply_accumulate_bf8} {
  // CHECK-LABEL: tt.func @dot_scaled_fp4_fp4_bf8
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp {{.*}} {axis = 1 : i32}
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp {{.*}} {axis = 0 : i32}
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.dot %
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_fp4_fp4_bf8(%a: tensor<128x32xi8, #blocked2>, %scale_a: tensor<128x2xi8, #blocked1>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = true} : tensor<128x32xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}

// -----

// COM: mxfp4 x mxfp4 dots that the emulation does not take are decomposed.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, "ttig.min_sg_size" = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate} {
  // COM: A packed along M: the lowering only decodes K-packed operands.
  // CHECK-LABEL: tt.func @dot_scaled_fp4_fp4_m_packed(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_fp4_fp4_m_packed(%a: tensor<64x64xi8, #blocked2>, %scale_a: tensor<128x2xi8, #blocked1>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = false, lhs_k_pack = false} : tensor<64x64xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
  // COM: N = 8 is below the 16 columns of one tile.
  // CHECK-LABEL: tt.func @dot_scaled_fp4_fp4_n8(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_fp4_fp4_n8(%a: tensor<128x32xi8, #blocked2>, %scale_a: tensor<128x2xi8, #blocked1>, %b: tensor<32x8xi8, #blocked>, %scale_b: tensor<8x2xi8, #blocked1>) -> tensor<128x8xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x8xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<128x32xi8, #blocked2>, tensor<128x2xi8, #blocked1> * tensor<32x8xi8, #blocked>, tensor<8x2xi8, #blocked1> -> tensor<128x8xf32, #blocked>
    tt.return %result : tensor<128x8xf32, #blocked>
  }
  // COM: M = 4 is below the 8 rows of one tile.
  // CHECK-LABEL: tt.func @dot_scaled_fp4_fp4_m4(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_fp4_fp4_m4(%a: tensor<4x32xi8, #blocked2>, %scale_a: tensor<4x2xi8, #blocked1>, %b: tensor<32x128xi8, #blocked>, %scale_b: tensor<128x2xi8, #blocked1>) -> tensor<4x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<4x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<4x32xi8, #blocked2>, tensor<4x2xi8, #blocked1> * tensor<32x128xi8, #blocked>, tensor<128x2xi8, #blocked1> -> tensor<4x128xf32, #blocked>
    tt.return %result : tensor<4x128xf32, #blocked>
  }
  // COM: K = 32 fp4 values is below the 64 of one tile.
  // CHECK-LABEL: tt.func @dot_scaled_fp4_fp4_k32(
  // CHECK-NOT: tt.dot_scaled
  // CHECK: ttg.fp4_to_fp
  // CHECK-NOT: tt.dot_scaled
  // CHECK: tt.return
  tt.func @dot_scaled_fp4_fp4_k32(%a: tensor<128x16xi8, #blocked2>, %scale_a: tensor<128x1xi8, #blocked1>, %b: tensor<16x128xi8, #blocked>, %scale_b: tensor<128x1xi8, #blocked1>) -> tensor<128x128xf32, #blocked> {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %result = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %cst lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<128x16xi8, #blocked2>, tensor<128x1xi8, #blocked1> * tensor<16x128xi8, #blocked>, tensor<128x1xi8, #blocked1> -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
}
