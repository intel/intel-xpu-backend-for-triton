// RUN: triton-opt %s -split-input-file --tritonintelgpu-mark-fast-math-reassoc-barriers --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm --canonicalize | FileCheck %s --implicit-check-not=llvm.inline_asm --implicit-check-not=llvm.fmul

// COM: The fp8 -> fp16 upcasts of fp8e4m3_to_fp16_fast_math.mlir that need the fast-math barrier, at
// COM: SIMD32 on a 32-byte GRF target. IGC compiles such a kernel as two SIMD16 halves and emits
// COM: inline asm once, for the first half, where a 32-wide mov overwrites the registers after its
// COM: operands (issue #9404). The rebias is done there without a multiply: 8 is added to the
// COM: exponent of a normal value, and a subnormal m * 2^-9 is uitofp(m) with 9 subtracted from its
// COM: exponent (umax(uitofp(m), 9 << 10) - (9 << 10), which is 0 for m == 0).
#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64", ttig.fast_math, ttig.grf_register_size = 32 : i32} {
  // CHECK-LABEL: @convert_fp8e4m3_to_fp16_fast_math_simd32_grf32
  tt.func public @convert_fp8e4m3_to_fp16_fast_math_simd32_grf32(%src: tensor<16xf8E4M3FN, #blocked>) -> tensor<16xf16, #blocked> {
    // CHECK-DAG: [[NAN:%.*]] = llvm.mlir.constant(32256 : i16) : i16
    // CHECK-DAG: [[C448:%.*]] = llvm.mlir.constant(4.480000e+02 : f16) : f16
    // CHECK-DAG: [[EXPMASK:%.*]] = llvm.mlir.constant(15360 : i16) : i16
    // CHECK-DAG: [[SIGNMASK:%.*]] = llvm.mlir.constant(-32768 : i16) : i16
    // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i16) : i16
    // CHECK-DAG: [[C9216:%.*]] = llvm.mlir.constant(9216 : i16) : i16
    // CHECK-DAG: [[C8192:%.*]] = llvm.mlir.constant(8192 : i16) : i16
    // CHECK-DAG: [[C7:%.*]] = llvm.mlir.constant(7 : i16) : i16
    // CHECK-DAG: [[CLEAR14:%.*]] = llvm.mlir.constant(-16385 : i16) : i16
    // CHECK: [[X:%.*]] = llvm.sext {{%.*}} : i8 to i16
    // CHECK-NEXT: [[S:%.*]] = llvm.shl [[X]], [[C7]] : i16
    // CHECK-NEXT: [[A:%.*]] = llvm.and [[S]], [[CLEAR14]] : i16
    // CHECK-NEXT: [[N:%.*]] = llvm.add [[A]], [[C8192]] : i16
    // CHECK-NEXT: [[MS:%.*]] = llvm.lshr [[A]], [[C7]] : i16
    // CHECK-NEXT: [[M:%.*]] = llvm.and [[MS]], [[C7]] : i16
    // CHECK-NEXT: [[MF:%.*]] = llvm.uitofp [[M]] : i16 to f16
    // CHECK-NEXT: [[MB:%.*]] = llvm.bitcast [[MF]] : f16 to i16
    // CHECK-NEXT: [[MX:%.*]] = llvm.intr.umax([[MB]], [[C9216]]) : (i16, i16) -> i16
    // CHECK-NEXT: [[SM:%.*]] = llvm.sub [[MX]], [[C9216]] : i16
    // CHECK-NEXT: [[SG:%.*]] = llvm.and [[A]], [[SIGNMASK]] : i16
    // CHECK-NEXT: [[SV:%.*]] = llvm.or [[SM]], [[SG]] : i16
    // CHECK-NEXT: [[E:%.*]] = llvm.and [[A]], [[EXPMASK]] : i16
    // CHECK-NEXT: [[ISSUB:%.*]] = llvm.icmp "eq" [[E]], [[C0]] : i16
    // CHECK-NEXT: [[R:%.*]] = llvm.select [[ISSUB]], [[SV]], [[N]] : i1, i16
    // CHECK-NEXT: [[H:%.*]] = llvm.bitcast [[R]] : i16 to f16
    // CHECK-NEXT: [[MAG:%.*]] = llvm.intr.fabs([[H]])
    // CHECK-NEXT: [[RES:%.*]] = llvm.fcmp "ogt" [[MAG]], [[C448]]
    // CHECK-NEXT: [[NANF:%.*]] = llvm.bitcast [[NAN]] : i16 to f16
    // CHECK-NEXT: llvm.select [[RES]], [[NANF]], [[H]] : i1, f16
    // CHECK-COUNT-15: llvm.uitofp
    %dst = tt.fp_to_fp %src : tensor<16xf8E4M3FN, #blocked> -> tensor<16xf16, #blocked>
    tt.return %dst : tensor<16xf16, #blocked>
  }
}

// -----

// COM: An operand of a dot with K < 64 takes the same sequence, not the pairs one.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#dota = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dotb = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64", ttig.fast_math, ttig.grf_register_size = 32 : i32} {
  // CHECK-LABEL: @fp8e4m3_to_fp16_fma_operand_fast_math_simd32_grf32
  tt.func public @fp8e4m3_to_fp16_fma_operand_fast_math_simd32_grf32(%src: tensor<32x16xf8E4M3FN, #dota>, %b: tensor<16x32xf16, #dotb>, %c: tensor<32x32xf16, #blocked>) -> tensor<32x32xf16, #blocked> {
    // CHECK: llvm.uitofp {{%.*}} : i16 to f16
    // CHECK-NOT: vector<2xf16>
    // CHECK: llvm.intr.fmuladd
    %a = tt.fp_to_fp %src : tensor<32x16xf8E4M3FN, #dota> -> tensor<32x16xf16, #dota>
    %d = tt.dot %a, %b, %c : tensor<32x16xf16, #dota> * tensor<16x32xf16, #dotb> -> tensor<32x32xf16, #blocked>
    tt.return %d : tensor<32x32xf16, #blocked>
  }
}

// -----

// COM: On an LTS driver (ttig.is_lts) too: the integer-domain LTS sequence also goes through the
// COM: inline asm.
#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.is_lts, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64", ttig.fast_math, ttig.grf_register_size = 32 : i32} {
  // CHECK-LABEL: @convert_fp8e4m3_to_fp16_fast_math_lts_simd32_grf32
  tt.func public @convert_fp8e4m3_to_fp16_fast_math_lts_simd32_grf32(%src: tensor<16xf8E4M3FN, #blocked>) -> tensor<16xf16, #blocked> {
    // CHECK-COUNT-16: llvm.uitofp {{%.*}} : i16 to f16
    %dst = tt.fp_to_fp %src : tensor<16xf8E4M3FN, #blocked> -> tensor<16xf16, #blocked>
    tt.return %dst : tensor<16xf16, #blocked>
  }
}
