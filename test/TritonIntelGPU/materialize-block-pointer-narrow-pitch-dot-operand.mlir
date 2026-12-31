// RUN: triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer | FileCheck %s

// COM: A dot operand load whose constant pitch is a multiple of 16 bytes below
// COM: the 64-byte minimum of a 2D block load stays a gather (#9184). An
// COM: operand A load, and an operand B load of a dot without DPAS in a kernel
// COM: that can run with 512 GRFs, is marked `ttig.narrow_pitch_dot_operand`:
// COM: it is no layout anchor, so the gather is issued in the dot's layout, and
// COM: the pipeliner stages it.

// COM: Operand B with a 32-byte pitch, a dot without DPAS, a target with a 512 GRF mode.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.max_grf_mode = "512"} {
  // CHECK-LABEL: @narrow_pitch_fma_512
  tt.func @narrow_pitch_fma_512(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %a = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load %{{.*}} {ttig.narrow_pitch_dot_operand} : tensor
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %b = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----

// COM: Operand B of a DPAS dot is faster staged through shared memory: not marked.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.max_grf_mode = "512"} {
  // CHECK-LABEL: @narrow_pitch_dpas_512
  tt.func @narrow_pitch_dpas_512(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #dpas> {
    %a = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #dpas>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %b = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>>
    %d = tt.dot %a, %b, %acc : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>> -> tensor<32x16xf32, #dpas>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #dpas>
  }
}

// -----

// COM: Operand B on a target without a 512 GRF mode: the direct gather is slower there.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.max_grf_mode = "256"} {
  // CHECK-LABEL: @narrow_pitch_fma_256
  tt.func @narrow_pitch_fma_256(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %a = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %b = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----

// COM: Operand B, no maximum GRF mode recorded.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @narrow_pitch_fma_no_mode
  tt.func @narrow_pitch_fma_no_mode(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %a = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %b = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----

// COM: Operand B: more than 32 warps cannot launch with 512 GRFs.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [64, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 64 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.max_grf_mode = "512"} {
  // CHECK-LABEL: @narrow_pitch_fma_64_warps
  tt.func @narrow_pitch_fma_64_warps(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %a = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %b = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----

// COM: Operand A is marked on every target: a dot without DPAS, no 512 GRF mode.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @narrow_pitch_operand_a_fma
  tt.func @narrow_pitch_operand_a_fma(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %b = arith.constant dense<0.000000e+00> : tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load %{{.*}} {ttig.narrow_pitch_dot_operand} : tensor
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %a = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----

// COM: Operand A of a DPAS dot is marked too.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.max_grf_mode = "256"} {
  // CHECK-LABEL: @narrow_pitch_operand_a_dpas
  tt.func @narrow_pitch_operand_a_dpas(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #dpas> {
    %b = arith.constant dense<0.000000e+00> : tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #dpas>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load %{{.*}} {ttig.narrow_pitch_dot_operand} : tensor
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %a = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>>
    %d = tt.dot %a, %b, %acc : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>> -> tensor<32x16xf32, #dpas>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #dpas>
  }
}

// -----

// COM: A 40-byte pitch is not a multiple of 16 bytes: the rows are not what a block tile holds, not marked.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @narrow_pitch_operand_a_unaligned
  tt.func @narrow_pitch_operand_a_unaligned(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %b = arith.constant dense<0.000000e+00> : tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 20 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %a = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----

// COM: A mask that differs per element does not permit a block tile: not marked.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @narrow_pitch_operand_a_element_mask
  tt.func @narrow_pitch_operand_a_element_mask(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %b = arith.constant dense<0.000000e+00> : tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %lim = arith.constant dense<100> : tensor<32x16xi32, #blocked>
    %mask = arith.cmpi slt, %off, %lim : tensor<32x16xi32, #blocked>
    %other = arith.constant dense<0.000000e+00> : tensor<32x16xf16, #blocked>
    %v = tt.load %ptr, %mask, %other : tensor<32x16x!tt.ptr<f16>, #blocked>
    %a = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}

// -----
// COM: The same load in a 512-GRF kernel that does not feed a dot: not marked.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.max_grf_mode = "512"} {
  // CHECK-LABEL: @narrow_pitch_no_dot_512
  tt.func @narrow_pitch_no_dot_512(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf16, #blocked> {
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return %v : tensor<32x16xf16, #blocked>
  }
}

// -----
// COM: A 16-byte aligned pitch above the 24-bit maximum is not narrow: not marked.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @pitch_above_max_operand_a
  tt.func @pitch_above_max_operand_a(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) -> tensor<32x16xf32, #blocked> {
    %b = arith.constant dense<0.000000e+00> : tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #blocked>
    %s = arith.constant 8388616 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK-NOT: ttig.narrow_pitch_dot_operand
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    %a = ttg.convert_layout %v : tensor<32x16xf16, #blocked> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %d = tt.dot %a, %b, %acc : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x16xf32, #blocked>
    // CHECK: tt.return
    tt.return %d : tensor<32x16xf32, #blocked>
  }
}
