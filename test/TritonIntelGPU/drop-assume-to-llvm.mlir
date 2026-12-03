// RUN: triton-opt %s --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// `tl.assume` facts are used by the Triton passes but must not reach LLVM: O3
// would use them to rewrite `srem` into `urem` and collapse the kernel into a
// single basic block, which IGC on Xe2 schedules incorrectly (issue #9084).

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @drop_assume
  // CHECK-NOT: llvm.intr.assume
  // CHECK: llvm.return
  tt.func public @drop_assume(%arg0: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %cmp = arith.cmpi sge, %arg0, %c0 : i32
    llvm.intr.assume %cmp : i1
    tt.return %arg0 : i32
  }
}
