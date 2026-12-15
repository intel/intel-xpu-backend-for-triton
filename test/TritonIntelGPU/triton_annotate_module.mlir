// RUN: triton-opt %s --split-input-file -triton-annotate-module='min-sg-size=16 support-2d-block-io=true support-dpas=true support-block-scale-dpas=false threads-per-warp=32' | FileCheck %s --check-prefix=CHECK-NO-BDPAS
// RUN: triton-opt %s --split-input-file -triton-annotate-module='min-sg-size=16 support-2d-block-io=true support-dpas=true support-block-scale-dpas=true support-block-scale-dpas-fp4=true threads-per-warp=32' | FileCheck %s --check-prefix=CHECK-BDPAS
// RUN: triton-opt %s --split-input-file -triton-annotate-module='2d-block-io-pitch-alignment=4' | FileCheck %s --check-prefix=PITCH4
module {
  // COM: Ensure that the 'threads-per-warp' attribute is set according to the option.
  // CHECK-NO-BDPAS: module attributes {"ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.2d_block_io_pitch_alignment = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"}
  // CHECK-BDPAS: module attributes {"ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.2d_block_io_pitch_alignment = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_subgroup_scaled_matrix_multiply_accumulate, ttig.support_subgroup_scaled_matrix_multiply_accumulate_fp4, ttig.target_arch = "spir64"}
  // PITCH4: ttig.2d_block_io_pitch_alignment = 4 : i32

  tt.func @kernel() {
    tt.return
  }
}

// -----

module {
  // COM: Ensure that the 'threads-per-warp' attribute is overwritten when the kernel contains a 'tt.dot'
  //      operation that can be lowered to DPAS instructions.
  // CHECK-NO-BDPAS: module attributes {"ttg.threads-per-warp" = 16 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.2d_block_io_pitch_alignment = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"}
  // CHECK-BDPAS: module attributes {"ttg.threads-per-warp" = 16 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.2d_block_io_pitch_alignment = 16 : i32, ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_subgroup_matrix_multiply_accumulate, ttig.support_subgroup_scaled_matrix_multiply_accumulate, ttig.support_subgroup_scaled_matrix_multiply_accumulate_fp4, ttig.target_arch = "spir64"}
  // PITCH4: ttig.2d_block_io_pitch_alignment = 4 : i32

  tt.func @kernel() {
    %a = arith.constant dense<1.00e+00> : tensor<128x32xf16>
    %b = arith.constant dense<2.00e+00> : tensor<32x128xf16>
    %c = arith.constant dense<3.00e+00> : tensor<128x128xf32>
    %d = tt.dot %a, %b, %c : tensor<128x32xf16> * tensor<32x128xf16> -> tensor<128x128xf32>
    tt.return
  }
}
