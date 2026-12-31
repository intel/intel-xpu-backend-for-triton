// RUN: triton-opt %s -split-input-file --tritonintelgpu-reduce-data-duplication | FileCheck %s

#dpas1 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [32, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#dpas2 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 32], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: no_duplication
  tt.func public @no_duplication() {
    %cst1 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dpas1>
    %cst2 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dpas2>
    // CHECK-NOT: ttg.local_alloc
    // CHECK-NOT: ttg.local_load
    %108 = ttg.convert_layout %cst1 : tensor<64x32xf16, #dpas1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas1, kWidth = 1}>>
    %109 = ttg.convert_layout %cst2 : tensor<64x32xf16, #dpas2> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas2, kWidth = 2}>>
    tt.return
  }
}

// -----

#dpas1 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [32, 1], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
#dpas2 = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 32], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: reduce_duplication
  tt.func public @reduce_duplication() {
    %cst1 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dpas1>
    %cst2 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #dpas2>
    // CHECK: ttg.local_alloc
    // CHECK: ttg.local_load
    %108 = ttg.convert_layout %cst1 : tensor<64x32xf16, #dpas1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas1, kWidth = 2}>>
    // CHECK: ttg.convert_layout
    %109 = ttg.convert_layout %cst2 : tensor<64x32xf16, #dpas2> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas2, kWidth = 1}>>
    tt.return
  }
}

// -----

// COM: #8890: a K-contiguous A tile read along M by the DPAS operand. A buffer
// COM: in the tile's order would be read one element at a time, so it is staged
// COM: through the layout the generic conversion lowering picks.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
// CHECK:       #[[$LINEAR:.+]] = #ttg.shared_linear<{offset = {{.*}}}, alignment = 16>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: loop_variant_blocked_source
  // CHECK:       scf.for
  // CHECK:       %[[A:.*]] = tt.load
  // CHECK-NEXT:  %[[ALLOC:.*]] = ttg.local_alloc %[[A]] : {{.*}} -> !ttg.memdesc<8x256xbf16, #[[$LINEAR]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @loop_variant_blocked_source(%a_ptr: tensor<8x256x!tt.ptr<bf16>, #blocked>, %b: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>, %n: i32) -> tensor<8x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<8x64xf32, #mma>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<8x64xf32, #mma>) : i32 {
      %a = tt.load %a_ptr : tensor<8x256x!tt.ptr<bf16>, #blocked>
      %a_cvt = ttg.convert_layout %a : tensor<8x256xbf16, #blocked> -> tensor<8x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %d = tt.dot %a_cvt, %b, %acc, inputPrecision = tf32 : tensor<8x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<256x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<8x64xf32, #mma>
      scf.yield %d : tensor<8x64xf32, #mma>
    }
    tt.return %res : tensor<8x64xf32, #mma>
  }
}

// -----

// COM: The same tile loaded before the loop and converted in it: it gets the
// COM: same layout, and its buffer is still allocated before the loop.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
// CHECK:       #[[$LINEAR:.+]] = #ttg.shared_linear<{offset = {{.*}}}, alignment = 16>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: loop_invariant_blocked_source
  // CHECK:       %[[A:.*]] = tt.load
  // CHECK-NEXT:  %[[ALLOC:.*]] = ttg.local_alloc %[[A]] : {{.*}} -> !ttg.memdesc<8x256xbf16, #[[$LINEAR]], #smem>
  // CHECK-NEXT:  scf.for
  // CHECK-NOT:   ttg.local_alloc
  // CHECK:       ttg.local_load %[[ALLOC]] :
  tt.func public @loop_invariant_blocked_source(%a_ptr: tensor<8x256x!tt.ptr<bf16>, #blocked>, %b: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>, %n: i32) -> tensor<8x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<8x64xf32, #mma>
    %a = tt.load %a_ptr : tensor<8x256x!tt.ptr<bf16>, #blocked>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<8x64xf32, #mma>) : i32 {
      %a_cvt = ttg.convert_layout %a : tensor<8x256xbf16, #blocked> -> tensor<8x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %d = tt.dot %a_cvt, %b, %acc, inputPrecision = tf32 : tensor<8x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<256x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<8x64xf32, #mma>
      scf.yield %d : tensor<8x64xf32, #mma>
    }
    tt.return %res : tensor<8x64xf32, #mma>
  }
}

// -----

// COM: Control: a K-contiguous A tile whose operand reads along K too, as dO in
// COM: _attn_bwd. The generic layout would take 64 shared memory instructions
// COM: per thread against 68, so the tile keeps the swizzled layout.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [16, 1], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [8, 2], repCluster = [1, 2], A = [8, 16], B = [16, 32], C = [8, 32]}>
// CHECK:       #[[$SWIZZLED:.+]] = #ttg.swizzled_shared
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: small_gain_blocked_source
  // CHECK:       %[[DO:.*]] = tt.load
  // CHECK-NEXT:  %[[ALLOC:.*]] = ttg.local_alloc %[[DO]] : {{.*}} -> !ttg.memdesc<64x128xf16, #[[$SWIZZLED]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @small_gain_blocked_source(%do_ptr: tensor<64x128x!tt.ptr<f16>, #blocked>, %vT: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>, %n: i32) -> tensor<64x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<64x64xf32, #mma>) : i32 {
      %do = tt.load %do_ptr : tensor<64x128x!tt.ptr<f16>, #blocked>
      %do_cvt = ttg.convert_layout %do : tensor<64x128xf16, #blocked> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %d = tt.dot %do_cvt, %vT, %acc, inputPrecision = tf32 : tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<64x64xf32, #mma>
      scf.yield %d : tensor<64x64xf32, #mma>
    }
    tt.return %res : tensor<64x64xf32, #mma>
  }
}

// -----

// COM: Control: a DPAS result duplicated across the warps along N of its
// COM: consumer keeps the swizzled layout.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
// CHECK:       #[[$SWIZZLED:.+]] = #ttg.swizzled_shared
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: dpas_source
  // CHECK:       %[[P:.*]] = arith.truncf
  // CHECK-NEXT:  %[[ALLOC:.*]] = ttg.local_alloc %[[P]] : {{.*}} -> !ttg.memdesc<8x64xbf16, #[[$SWIZZLED]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @dpas_source(%q: tensor<8x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %k: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>, %v: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>) -> tensor<8x64xf32, #mma> {
    %cst = arith.constant dense<0.000000e+00> : tensor<8x64xf32, #mma>
    %qk = tt.dot %q, %k, %cst, inputPrecision = tf32 : tensor<8x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<8x64xf32, #mma>
    %p = arith.truncf %qk : tensor<8x64xf32, #mma> to tensor<8x64xbf16, #mma>
    %p_cvt = ttg.convert_layout %p : tensor<8x64xbf16, #mma> -> tensor<8x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %d = tt.dot %p_cvt, %v, %cst, inputPrecision = tf32 : tensor<8x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<8x64xf32, #mma>
    tt.return %d : tensor<8x64xf32, #mma>
  }
}

// -----

// COM: Control: an FMA operand keeps the swizzled layout.
// COM: StageLargeFMADotsViaSLM reads large FMA operands from this buffer.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 4], warpsPerCTA = [2, 2], order = [1, 0]}>
// CHECK:       #[[$SWIZZLED:.+]] = #ttg.swizzled_shared
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: fma_operand
  // CHECK:       %[[A:.*]] = tt.load
  // CHECK-NEXT:  %[[ALLOC:.*]] = ttg.local_alloc %[[A]] : {{.*}} -> !ttg.memdesc<64x128xf64, #[[$SWIZZLED]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @fma_operand(%a_ptr: tensor<64x128x!tt.ptr<f64>, #blocked>, %b: tensor<128x64xf64, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>) -> tensor<64x64xf64, #blocked1> {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf64, #blocked1>
    %a = tt.load %a_ptr : tensor<64x128x!tt.ptr<f64>, #blocked>
    %a_cvt = ttg.convert_layout %a : tensor<64x128xf64, #blocked> -> tensor<64x128xf64, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %d = tt.dot %a_cvt, %b, %cst : tensor<64x128xf64, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<128x64xf64, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<64x64xf64, #blocked1>
    tt.return %d : tensor<64x64xf64, #blocked1>
  }
}

// -----

// COM: The B tile of an FMA dot is stored K-contiguous when that takes at least
// COM: 3x fewer shared memory accesses (#9395): the B tile of a BN = 2 dot, read
// COM: down K one element at a time in the source's order. The B tile of a
// COM: BN = 8 dot, already read as vectors, keeps the source's order, and so
// COM: does an A tile.
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
// CHECK-DAG:   #[[$ORDER01:.+]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
// CHECK-DAG:   #[[$ORDER10:.+]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: fma_operand_b_scalar_reads
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<64x2xf16, #[[$ORDER01]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @fma_operand_b_scalar_reads(%b: tensor<64x2xf16, #blocked>) -> tensor<64x2xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> {
    %b_cvt = ttg.convert_layout %b : tensor<64x2xf16, #blocked> -> tensor<64x2xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    tt.return %b_cvt : tensor<64x2xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
  }

  // CHECK-LABEL: fma_operand_b_vector_reads
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<32x8xf16, #[[$ORDER10]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @fma_operand_b_vector_reads(%b: tensor<32x8xf16, #blocked2>) -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked3}>> {
    %b_cvt = ttg.convert_layout %b : tensor<32x8xf16, #blocked2> -> tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked3}>>
    tt.return %b_cvt : tensor<32x8xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked3}>>
  }

  // CHECK-LABEL: fma_operand_a_scalar_reads
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<32x64xf32, #[[$ORDER01]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @fma_operand_a_scalar_reads(%a: tensor<32x64xf32, #blocked4>) -> tensor<32x64xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> {
    %a_cvt = ttg.convert_layout %a : tensor<32x64xf32, #blocked4> -> tensor<32x64xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    tt.return %a_cvt : tensor<32x64xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
  }
}

// -----

// COM: A B tile read one element at a time keeps the source's order when
// COM: storing it K-contiguous puts the lanes of a warp, 64 elements apart, on
// COM: one bank: that would take fewer instructions, but more accesses.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
// CHECK: #[[$ORDER10:.+]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: fma_operand_b_bank_conflicts
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<64x64xf32, #[[$ORDER10]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @fma_operand_b_bank_conflicts(%b: tensor<64x64xf32, #blocked>) -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> {
    %b_cvt = ttg.convert_layout %b : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    tt.return %b_cvt : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
  }
}

// -----

// COM: A tile of pointers is staged like a tile of values: the layout choice
// COM: takes the pointer bitwidth.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
// CHECK:       #[[$LINEAR:.+]] = #ttg.shared_linear<{offset = {{.*}}}, alignment = 16>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: pointer_source
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<8x256x!tt.ptr<bf16>, #[[$LINEAR]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @pointer_source(%p: tensor<8x256x!tt.ptr<bf16>, #blocked>) -> tensor<8x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> {
    %c = ttg.convert_layout %p : tensor<8x256x!tt.ptr<bf16>, #blocked> -> tensor<8x256x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %v = tt.load %c : tensor<8x256x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    tt.return %v : tensor<8x256xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
  }
}

// -----

// COM: A B tile from gemm-tensor-of-ptr, N-contiguous and read along K by the
// COM: operand: 24 shared memory instructions per thread against 68.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [4, 8], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 16], repCluster = [4, 2], A = [32, 16], B = [16, 32], C = [32, 32]}>
// CHECK:       #[[$LINEAR:.+]] = #ttg.shared_linear<{offset = {{.*}}}, alignment = 16>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: operand_b_source
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<16x1024xbf16, #[[$LINEAR]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @operand_b_source(%b: tensor<16x1024xbf16, #blocked>) -> tensor<16x1024xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> {
    %c = ttg.convert_layout %b : tensor<16x1024xbf16, #blocked> -> tensor<16x1024xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    tt.return %c : tensor<16x1024xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
  }
}

// -----

// COM: The two A tiles closest to the 1.5x cutoff in gemm-grouped and
// COM: gemm-tensor-of-ptr: 48 shared memory instructions per thread against 68
// COM: (1.42x) keeps the swizzled layout, and 40 against 66 (1.65x) switches.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [2, 2], A = [16, 16], B = [16, 32], C = [16, 32]}>
// CHECK:       #[[$SWIZZLED:.+]] = #ttg.swizzled_shared
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: below_cutoff_source
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<32x64xbf16, #[[$SWIZZLED]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @below_cutoff_source(%a: tensor<32x64xbf16, #blocked>) -> tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> {
    %c = ttg.convert_layout %a : tensor<32x64xbf16, #blocked> -> tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    tt.return %c : tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
// CHECK:       #[[$LINEAR:.+]] = #ttg.shared_linear<{offset = {{.*}}}, alignment = 16>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: above_cutoff_source
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<8x128xbf16, #[[$LINEAR]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @above_cutoff_source(%a: tensor<8x128xbf16, #blocked>) -> tensor<8x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> {
    %c = ttg.convert_layout %a : tensor<8x128xbf16, #blocked> -> tensor<8x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    tt.return %c : tensor<8x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
  }
}

// -----

// COM: In a kernel that can run with 512 GRFs the rule is off: the B tile of a
// COM: BN = 2 FMA dot keeps the source's order.
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [16, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG:   #[[$ORDER10:.+]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.max_grf_mode = "512", ttig.min_sg_size = 16 : i32, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_2d_block_io} {
  // CHECK-LABEL: fma_operand_b_scalar_reads_512_grfs
  // CHECK:       %[[ALLOC:.*]] = ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<64x2xf16, #[[$ORDER10]], #smem>
  // CHECK-NEXT:  ttg.local_load %[[ALLOC]] :
  tt.func public @fma_operand_b_scalar_reads_512_grfs(%b: tensor<64x2xf16, #blocked>) -> tensor<64x2xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> {
    %b_cvt = ttg.convert_layout %b : tensor<64x2xf16, #blocked> -> tensor<64x2xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    tt.return %b_cvt : tensor<64x2xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
  }
}
