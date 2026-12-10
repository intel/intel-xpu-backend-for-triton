// RUN: env TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD=0 triton-opt %s -verify-diagnostics --tritonintelgpu-lower-to-2d-block-load
// RUN: env TRITON_INTEL_DISABLE_DESCRIPTOR_LOAD_TO_LOAD=1 triton-opt %s -verify-diagnostics --tritonintelgpu-lower-to-2d-block-load

// COM: Rejected whether the load would be lowered to a tt.load or left to DescriptorLoadOpConversion.

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func @column_major(%d: !tt.tensordesc<1x32xf16>, %i: i32) {
    // expected-error @+1 {{'tt.descriptor_load' op does not support block_io = "column_major"}}
    %x = tt.descriptor_load %d[%i, %i] {ttig.block_io = "column_major", ttig.desc_padding = 1 : i32} : !tt.tensordesc<1x32xf16> -> tensor<32xf16, #blocked>
    tt.return
  }
}
