// RUN: triton-opt %s --convert-triton-intel-gpu-to-llvm | FileCheck %s --implicit-check-not=ttig.launch_

// COM: Only MaterializeBlockPointer reads the launch facts of a valid pitch
// COM: variant (issue #9324): the lowering removes them from the arguments, as
// COM: it does `tt.divisibility`.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @launch_facts
  // CHECK: llvm.return
  tt.func public @launch_facts(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}) {
    tt.return
  }
}
