// RUN: triton-opt %s -split-input-file --tritonintelgpu-lower-to-2d-block-load --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm --canonicalize | FileCheck %s --implicit-check-not=llvm.inline_asm

// COM: Bytes of 32-bit loads (column-major B) are read from the loaded dwords;
// COM: 8-bit loads return bytes, which the generic lowering converts in pairs
// COM: for dot operands with K < 64 and one at a time otherwise.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
#linear_t1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: @fp8_upcast_from_block_load
  tt.func public @fp8_upcast_from_block_load(%arg0: !tt.ptr<f8E4M3FN>, %arg1: i32 {tt.divisibility = 64 : i32}, %arg2: i32 {tt.divisibility = 64 : i32}) -> (tensor<64x16xf16, #dot1>, tensor<32x16xf16, #dot1>, tensor<32x16xf16, #dot1>) {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %k64_desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <16x64xf8E4M3FN>
    %k32_desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <16x32xf8E4M3FN>
    %row_desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <32x16xf8E4M3FN>
    // CHECK-DAG: [[MASK:%.*]] = llvm.mlir.constant(-16512 : i16) : i16
    // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i16) : i16
    // CHECK-DAG: [[C8:%.*]] = llvm.mlir.constant(8 : i16) : i16
    // CHECK-DAG: [[C16:%.*]] = llvm.mlir.constant(16 : i32) : i32
    // CHECK-DAG: [[C256:%.*]] = llvm.mlir.constant(2.560000e+02 : f16) : f16
    // CHECK-DAG: [[C448:%.*]] = llvm.mlir.constant(4.480000e+02 : f16) : f16
    // CHECK-DAG: [[QNAN:%.*]] = llvm.mlir.constant(32256 : i16) : i16
    // CHECK-COUNT-3: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, {{.*}} transpose = true, {{.*}} -> vector<8xi32>
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 8, {{.*}} transpose = false, {{.*}} -> vector<32xi8>
    %bt1 = tt.descriptor_load %k64_desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<16x64xf8E4M3FN> -> tensor<16x64xf8E4M3FN, #linear_t0>
    %k64 = tt.trans %bt1 {order = array<i32: 1, 0>} : tensor<16x64xf8E4M3FN, #linear_t0> -> tensor<64x16xf8E4M3FN, #dot1>
    %bt2 = tt.descriptor_load %k32_desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<16x32xf8E4M3FN> -> tensor<16x32xf8E4M3FN, #linear_t1>
    %k32 = tt.trans %bt2 {order = array<i32: 1, 0>} : tensor<16x32xf8E4M3FN, #linear_t1> -> tensor<32x16xf8E4M3FN, #dot1>
    %row = tt.descriptor_load %row_desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<32x16xf8E4M3FN> -> tensor<32x16xf8E4M3FN, #dot1>
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    // COM: Bytes 0-3 of a dword: even bytes are shifted into the high byte,
    // COM: bytes 2-3 come from the upper half.
    // CHECK:      [[D0:%.*]] = llvm.extractelement [[V:%.*]][{{.*}}] : vector<8xi32>
    // CHECK-NEXT: [[T0:%.*]] = llvm.trunc [[D0]] : i32 to i16
    // CHECK-NEXT: [[W0:%.*]] = llvm.shl [[T0]], [[C8]] : i16
    // CHECK-NEXT: [[S0:%.*]] = llvm.ashr [[W0]], [[C1]] : i16
    // CHECK-NEXT: [[A0:%.*]] = llvm.and [[S0]], [[MASK]] : i16
    // CHECK-NEXT: [[H0:%.*]] = llvm.bitcast [[A0]] : i16 to f16
    // CHECK-NEXT: [[M0:%.*]] = llvm.fmul [[H0]], [[C256]] : f16
    // CHECK-NEXT: [[AB:%.*]] = llvm.intr.fabs([[M0]]) : (f16) -> f16
    // CHECK-NEXT: [[RS:%.*]] = llvm.fcmp "ogt" [[AB]], [[C448]] : f16
    // CHECK-NEXT: [[NN:%.*]] = llvm.bitcast [[QNAN]] : i16 to f16
    // CHECK-NEXT: llvm.select [[RS]], [[NN]], [[M0]] : i1, f16
    // CHECK-NEXT: [[D1:%.*]] = llvm.extractelement [[V]]
    // CHECK-NEXT: [[T1:%.*]] = llvm.trunc [[D1]] : i32 to i16
    // CHECK-NEXT: llvm.ashr [[T1]], [[C1]] : i16
    // CHECK:      [[D2:%.*]] = llvm.extractelement [[V]]
    // CHECK-NEXT: [[U2:%.*]] = llvm.lshr [[D2]], [[C16]] : i32
    // CHECK-NEXT: [[T2:%.*]] = llvm.trunc [[U2]] : i32 to i16
    // CHECK-NEXT: llvm.shl [[T2]], [[C8]] : i16
    // CHECK:      [[D3:%.*]] = llvm.extractelement [[V]]
    // CHECK-NEXT: [[U3:%.*]] = llvm.lshr [[D3]], [[C16]] : i32
    // CHECK-NEXT: [[T3:%.*]] = llvm.trunc [[U3]] : i32 to i16
    // CHECK-NEXT: llvm.ashr [[T3]], [[C1]] : i16
    // CHECK-COUNT-92: llvm.trunc {{.*}} : i32 to i16
    // CHECK-NOT: llvm.trunc {{.*}} : i32 to i16
    // CHECK-COUNT-16: llvm.bitcast {{.*}} : vector<4xi8> to vector<2xi16>
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    %k64_f16 = tt.fp_to_fp %k64 : tensor<64x16xf8E4M3FN, #dot1> -> tensor<64x16xf16, #dot1>
    %k32_f16 = tt.fp_to_fp %k32 : tensor<32x16xf8E4M3FN, #dot1> -> tensor<32x16xf16, #dot1>
    %row_f16 = tt.fp_to_fp %row : tensor<32x16xf8E4M3FN, #dot1> -> tensor<32x16xf16, #dot1>
    tt.return %k64_f16, %k32_f16, %row_f16 : tensor<64x16xf16, #dot1>, tensor<32x16xf16, #dot1>, tensor<32x16xf16, #dot1>
  }
}

// -----

// COM: Any layout whose bytes come in dwords, here column-major A.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [32, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: @fp8_upcast_dot_a_from_block_load
  tt.func public @fp8_upcast_dot_a_from_block_load(%arg0: !tt.ptr<f8E4M3FN>, %arg1: i32 {tt.divisibility = 64 : i32}, %arg2: i32 {tt.divisibility = 64 : i32}) -> tensor<8x64xf16, #dot0> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <64x8xf8E4M3FN>
    // CHECK: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, {{.*}} transpose = true
    %bt3 = tt.descriptor_load %desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<64x8xf8E4M3FN> -> tensor<64x8xf8E4M3FN, #linear_t0>
    %x = tt.trans %bt3 {order = array<i32: 1, 0>} : tensor<64x8xf8E4M3FN, #linear_t0> -> tensor<8x64xf8E4M3FN, #dot0>
    // CHECK-COUNT-32: llvm.trunc {{.*}} : i32 to i16
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    %y = tt.fp_to_fp %x : tensor<8x64xf8E4M3FN, #dot0> -> tensor<8x64xf16, #dot0>
    tt.return %y : tensor<8x64xf16, #dot0>
  }
}

// -----

// COM: 8-bit loads return bytes even with K = 64.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: @fp8_upcast_from_8bit_block_load
  tt.func public @fp8_upcast_from_8bit_block_load(%arg0: !tt.ptr<f8E4M3FN>, %arg1: i32 {tt.divisibility = 64 : i32}, %arg2: i32 {tt.divisibility = 64 : i32}) -> tensor<64x16xf16, #dot1> {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <64x16xf8E4M3FN>
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 8, {{.*}} -> vector<32xi8>
    %x = tt.descriptor_load %desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<64x16xf8E4M3FN> -> tensor<64x16xf8E4M3FN, #dot1>
    // CHECK-NOT: llvm.trunc {{.*}} : i32 to i16
    // CHECK-COUNT-64: llvm.sext {{.*}} : i8 to i16
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    %y = tt.fp_to_fp %x : tensor<64x16xf8E4M3FN, #dot1> -> tensor<64x16xf16, #dot1>
    tt.return %y : tensor<64x16xf16, #dot1>
  }
}

// -----

// COM: The same K split for dot operand A from 8-bit loads.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: @fp8_upcast_dot_a_from_8bit_block_load
  tt.func public @fp8_upcast_dot_a_from_8bit_block_load(%arg0: !tt.ptr<f8E4M3FN>, %arg1: i32 {tt.divisibility = 64 : i32}, %arg2: i32 {tt.divisibility = 64 : i32}) -> (tensor<8x32xf16, #dot0>, tensor<8x64xf16, #dot0>) {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %k32_desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <8x32xf8E4M3FN>
    %k64_desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <8x64xf8E4M3FN>
    %k32 = tt.descriptor_load %k32_desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<8x32xf8E4M3FN> -> tensor<8x32xf8E4M3FN, #dot0>
    %k64 = tt.descriptor_load %k64_desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<8x64xf8E4M3FN> -> tensor<8x64xf8E4M3FN, #dot0>
    // CHECK-NOT: llvm.sext {{.*}} : i8 to i16
    // CHECK-COUNT-8: llvm.bitcast {{.*}} : vector<4xi8> to vector<2xi16>
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    // CHECK-COUNT-32: llvm.sext {{.*}} : i8 to i16
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    %k32_f16 = tt.fp_to_fp %k32 : tensor<8x32xf8E4M3FN, #dot0> -> tensor<8x32xf16, #dot0>
    %k64_f16 = tt.fp_to_fp %k64 : tensor<8x64xf8E4M3FN, #dot0> -> tensor<8x64xf16, #dot0>
    tt.return %k32_f16, %k64_f16 : tensor<8x32xf16, #dot0>, tensor<8x64xf16, #dot0>
  }
}

// -----

// COM: LTS drivers keep the integer-domain converter.
#mma = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#linear_t0 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.is_lts, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.target_arch = "spir64"} {
  // CHECK-LABEL: @fp8_upcast_from_block_load_lts
  tt.func public @fp8_upcast_from_block_load_lts(%arg0: !tt.ptr<f8E4M3FN>, %arg1: i32 {tt.divisibility = 64 : i32}, %arg2: i32 {tt.divisibility = 64 : i32}) -> (tensor<64x16xf16, #dot1>, tensor<32x16xf16, #dot1>) {
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <16x64xf8E4M3FN>
    %row_desc = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32], [%c64_i64, %c1_i64] : <f8E4M3FN>, <32x16xf8E4M3FN>
    // CHECK-DAG: llvm.mlir.constant(8323199 : i32) : i32
    // CHECK-COUNT-2: triton_gen.2Dblockload {{.*}} {elem_size_in_bits = 32, {{.*}} transpose = true, {{.*}} -> vector<8xi32>
    %bt4 = tt.descriptor_load %desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<16x64xf8E4M3FN> -> tensor<16x64xf8E4M3FN, #linear_t0>
    %x = tt.trans %bt4 {order = array<i32: 1, 0>} : tensor<16x64xf8E4M3FN, #linear_t0> -> tensor<64x16xf8E4M3FN, #dot1>
    %row = tt.descriptor_load %row_desc[%arg1, %arg2] {ttig.block_io = "row_major"} : !tt.tensordesc<32x16xf8E4M3FN> -> tensor<32x16xf8E4M3FN, #dot1>
    // CHECK-NOT: llvm.trunc {{.*}} : i32 to i16
    // CHECK-NOT: vector<4xi8> to vector<2xi16>
    // CHECK-NOT: llvm.fadd
    %y = tt.fp_to_fp %x : tensor<64x16xf8E4M3FN, #dot1> -> tensor<64x16xf16, #dot1>
    %row_f16 = tt.fp_to_fp %row : tensor<32x16xf8E4M3FN, #dot1> -> tensor<32x16xf16, #dot1>
    tt.return %y, %row_f16 : tensor<64x16xf16, #dot1>, tensor<32x16xf16, #dot1>
  }
}
