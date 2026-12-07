// RUN: triton-opt %s --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// COM: `tl.assume` facts are used by the Triton passes but must not reach LLVM:
// COM: there they let O3 fold the epilogue mask of the Inductor bmm template into
// COM: `icmp eq i32 %pid_n, 0` and collapse the kernel into a single basic block,
// COM: which IGC on Xe2 schedules incorrectly (issue #9084).

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @drop_sign_assume
  // CHECK-NOT: llvm.intr.assume
  // CHECK: llvm.return
  tt.func public @drop_sign_assume(%arg0: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %cmp = arith.cmpi sge, %arg0, %c0 : i32
    llvm.intr.assume %cmp : i1
    tt.return %arg0 : i32
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @drop_upper_bound_assume
  // CHECK-NOT: llvm.intr.assume
  // CHECK: llvm.return
  tt.func public @drop_upper_bound_assume(%arg0: i32) -> i32 {
    %c100 = arith.constant 100 : i32
    %cmp = arith.cmpi slt, %arg0, %c100 : i32
    llvm.intr.assume %cmp : i1
    tt.return %arg0 : i32
  }
}
