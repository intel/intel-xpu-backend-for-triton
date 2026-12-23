// RUN: triton-opt %s -split-input-file --triton-annotate-module='support-f8-conversion' --convert-triton-intel-gpu-to-llvm --canonicalize | FileCheck %s --check-prefixes=CHECK-FP8-CONV
// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm --canonicalize | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert(%src: tensor<16xf16, #blocked>) -> tensor<16xf8E4M3FN, #blocked> {
    %dst = tt.fp_to_fp %src, rounding = rtne : tensor<16xf16, #blocked> -> tensor<16xf8E4M3FN, #blocked>
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z43__builtin_spirv_ClampConvertFP16ToE4M3INTELDv16_Dh
    // CHECK-NOT: llvm.call spir_funccc @_Z43__builtin_spirv_ClampConvertFP16ToE4M3INTEL
    tt.return %dst : tensor<16xf8E4M3FN, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert(%src: tensor<8xf16, #blocked>) -> tensor<8xf8E5M2, #blocked> {
    %dst = tt.fp_to_fp %src, rounding = rtne : tensor<8xf16, #blocked> -> tensor<8xf8E5M2, #blocked>
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z43__builtin_spirv_ClampConvertFP16ToE5M2INTELDv8_Dh
    // CHECK-NOT: llvm.call spir_funccc @_Z43__builtin_spirv_ClampConvertFP16ToE5M2INTEL
    tt.return %dst : tensor<8xf8E5M2, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert(%src: tensor<4xf8E5M2, #blocked>) -> tensor<4xf16, #blocked> {
    %dst = tt.fp_to_fp %src : tensor<4xf8E5M2, #blocked> -> tensor<4xf16, #blocked>
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE5M2ToFP16EXTDv4_c
    // CHECK-NOT: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE5M2ToFP16EXT
    tt.return %dst : tensor<4xf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert(%src: tensor<2xf8E4M3FN, #blocked>) -> tensor<2xf16, #blocked> {
    %dst = tt.fp_to_fp %src : tensor<2xf8E4M3FN, #blocked> -> tensor<2xf16, #blocked>
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXTDv2_c
    // CHECK-NOT: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXT
    tt.return %dst : tensor<2xf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert(%src: tensor<1xf8E4M3FN, #blocked>) -> tensor<1xf16, #blocked> {
    %dst = tt.fp_to_fp %src : tensor<1xf8E4M3FN, #blocked> -> tensor<1xf16, #blocked>
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXTc
    // CHECK-NOT: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXT
    tt.return %dst : tensor<1xf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [32], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert(%src: tensor<32xf8E4M3FN, #blocked>) -> tensor<32xf16, #blocked> {
    %dst = tt.fp_to_fp %src : tensor<32xf8E4M3FN, #blocked> -> tensor<32xf16, #blocked>
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXTDv16_c
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXTDv16_c
    // CHECK-NOT: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE4M3ToFP16EXT
    tt.return %dst : tensor<32xf16, #blocked>
  }
}

// -----

// f32 -> f8E4M3FN goes through Fp_to_Fp8_RTNE<Float32Type, ...> which uses
// `1ULL << (SrcBits - 1)` as the sign-bit mask; with `SrcBits == 32` this
// must materialize as the i32 constant `0x80000000` (-2147483648 signed).
// A regression to `1L << 31` would crash on Windows MSVC (LLP64).
#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert_f32_to_f8E4M3FN(%src: tensor<16xf32, #blocked>) -> tensor<16xf8E4M3FN, #blocked> {
    %dst = tt.fp_to_fp %src, rounding = rtne : tensor<16xf32, #blocked> -> tensor<16xf8E4M3FN, #blocked>
    // CHECK-LABEL: llvm.func spir_kernelcc @convert_f32_to_f8E4M3FN
    // CHECK: llvm.mlir.constant(-2147483648 : i32) : i32
    // CHECK: llvm.intr.nearbyint
    tt.return %dst : tensor<16xf8E4M3FN, #blocked>
  }
}

// -----

// f32 -> f8E5M2 takes the same Fp_to_Fp8_RTNE<Float32Type, ...> path.
#blocked = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @convert_f32_to_f8E5M2(%src: tensor<16xf32, #blocked>) -> tensor<16xf8E5M2, #blocked> {
    %dst = tt.fp_to_fp %src, rounding = rtne : tensor<16xf32, #blocked> -> tensor<16xf8E5M2, #blocked>
    // CHECK-LABEL: llvm.func spir_kernelcc @convert_f32_to_f8E5M2
    // CHECK: llvm.mlir.constant(-2147483648 : i32) : i32
    // CHECK: llvm.intr.nearbyint
    tt.return %dst : tensor<16xf8E5M2, #blocked>
  }
}

// -----

// The cross-warp step reads partial results with a predicated load, whose
// result is a block arg (#9250).
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @reduce_block_arg(%src: tensor<128xf8E5M2, #blocked>) -> f8E5M2 {
    // CHECK-FP8-CONV-LABEL: llvm.func spir_kernelcc @reduce_block_arg
    // CHECK-FP8-CONV: ^bb{{[0-9]+}}([[V:%[0-9]+]]: i8):
    // CHECK-FP8-CONV: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE5M2ToFP16EXTc([[V]])
    // CHECK-LABEL: llvm.func spir_kernelcc @reduce_block_arg
    %min = "tt.reduce"(%src) <{axis = 0 : i32}> ({
    ^bb0(%a: f8E5M2, %b: f8E5M2):
      %a16 = tt.fp_to_fp %a : f8E5M2 -> f16
      %b16 = tt.fp_to_fp %b : f8E5M2 -> f16
      %lt = arith.cmpf olt, %a16, %b16 : f16
      %r = arith.select %lt, %a, %b : f8E5M2
      tt.reduce.return %r : f8E5M2
    }) {allocation.offset = 0 : i32} : (tensor<128xf8E5M2, #blocked>) -> f8E5M2
    tt.return %min : f8E5M2
  }
}

// -----

// The assert keeps the combiner in its own block, so fp_to_fp gets block args.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.target_arch = "spir64" } {
  tt.func public @scan_block_arg(%src: tensor<32xf8E5M2, #blocked>) -> tensor<32xf8E5M2, #blocked> {
    // CHECK-FP8-CONV-LABEL: llvm.func spir_kernelcc @scan_block_arg
    // CHECK-FP8-CONV: ^bb{{[0-9]+}}([[A:%[0-9]+]]: i8, [[B:%[0-9]+]]: i8):
    // CHECK-FP8-CONV-DAG: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE5M2ToFP16EXTc([[A]])
    // CHECK-FP8-CONV-DAG: llvm.call spir_funccc @_Z36__builtin_spirv_ConvertE5M2ToFP16EXTc([[B]])
    // CHECK-LABEL: llvm.func spir_kernelcc @scan_block_arg
    %cummin = "tt.scan"(%src) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f8E5M2, %b: f8E5M2):
      %a16 = tt.fp_to_fp %a : f8E5M2 -> f16
      %b16 = tt.fp_to_fp %b : f8E5M2 -> f16
      %ordered = arith.cmpf ord, %a16, %b16 : f16
      tt.assert %ordered, "unordered" : i1
      %lt = arith.cmpf olt, %a16, %b16 : f16
      %r = arith.select %lt, %a, %b : f8E5M2
      tt.scan.return %r : f8E5M2
    }) : (tensor<32xf8E5M2, #blocked>) -> tensor<32xf8E5M2, #blocked>
    tt.return %cummin : tensor<32xf8E5M2, #blocked>
  }
}
