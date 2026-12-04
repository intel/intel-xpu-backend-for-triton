// RUN: triton-opt %s --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s

// A non-negativity `tl.assume` on an index that feeds a remainder must not
// reach LLVM: O3 would turn the `srem` into `urem`, fold `urem(pid * N + i, N)`
// to `i` and collapse the kernel into a single basic block, which IGC on Xe2
// schedules incorrectly (issue #9084). Every other assumption is kept.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @sign_assume_feeding_rem
  // CHECK-NOT: llvm.intr.assume
  // CHECK: llvm.srem
  // CHECK-NOT: llvm.intr.assume
  tt.func public @sign_assume_feeding_rem(%x: i32, %n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %ge = arith.cmpi sge, %x, %c0 : i32
    llvm.intr.assume %ge : i1
    %idx = arith.muli %x, %c64 : i32
    %r = arith.remsi %idx, %n : i32
    tt.return %r : i32
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @sign_assume_not_feeding_rem
  // CHECK: llvm.intr.assume
  tt.func public @sign_assume_not_feeding_rem(%stride: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %ge = arith.cmpi sge, %stride, %c0 : i32
    llvm.intr.assume %ge : i1
    tt.return %stride : i32
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @upper_bound_assume_feeding_rem
  // CHECK: llvm.intr.assume
  // CHECK: llvm.srem
  tt.func public @upper_bound_assume_feeding_rem(%x: i32, %n: i32) -> i32 {
    %c100 = arith.constant 100 : i32
    %lt = arith.cmpi slt, %x, %c100 : i32
    llvm.intr.assume %lt : i1
    %r = arith.remsi %x, %n : i32
    tt.return %r : i32
  }

  // The remainder is on the second of two values forwarded by one branch.
  // CHECK-LABEL: llvm.func spir_kernelcc @sign_assume_feeding_rem_via_branch
  // CHECK-NOT: llvm.intr.assume
  // CHECK: llvm.srem
  // CHECK-NOT: llvm.intr.assume
  tt.func public @sign_assume_feeding_rem_via_branch(%x: i32, %n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %ge = arith.cmpi sge, %x, %c0 : i32
    llvm.intr.assume %ge : i1
    %idx = arith.muli %x, %c64 : i32
    cf.br ^bb1(%x, %idx : i32, i32)
  ^bb1(%a: i32, %b: i32):
    %r = arith.remsi %b, %n : i32
    tt.return %r : i32
  }
}
