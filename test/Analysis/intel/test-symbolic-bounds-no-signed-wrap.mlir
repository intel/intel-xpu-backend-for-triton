// RUN: triton-opt %s -allow-unregistered-dialect -split-input-file -test-intel-symbolic-bounds 2>&1 | FileCheck %s --check-prefix=WRAP
// RUN: triton-opt %s -allow-unregistered-dialect -split-input-file -test-intel-symbolic-bounds=assume-no-signed-wrap 2>&1 | FileCheck %s --check-prefix=NSW

// COM: A checking prover guards every add it looks through against wrapping;
// COM: one that takes signed overflow as undefined needs no such condition.

// COM: The K loop `0 to cdiv(K, 64)` under `assume(K > 0)`, with the signed
// COM: division: `K + 63` must not wrap.
module {
  tt.func @cdiv_trip_count(%K: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c63 = arith.constant 63 : i32
    %c64 = arith.constant 64 : i32
    %p = arith.cmpi sgt, %K, %c0 : i32
    llvm.intr.assume %p : i1
    %s = arith.addi %K, %c63 : i32
    %n = arith.divsi %s, %c64 : i32
    // WRAP: remark: trip>=1: Conditional{arg0 <= 2147483584}
    // WRAP: remark: trip>=2: Conditional{arg0 >= 65; arg0 <= 2147483584}
    // NSW: remark: trip>=1: Satisfied
    // NSW: remark: trip>=2: Conditional{arg0 >= 65}
    scf.for %i = %c0 to %n step %c1 : i32 {
    }
    tt.return
  }
}

// -----

// COM: The same loop with the unsigned division SimplifySignedArithmetic makes
// COM: of it once K is known positive: equal to the signed one when `K + 63`
// COM: is non-negative, which holds when it does not wrap.
module {
  tt.func @cdiv_unsigned_trip_count(%K: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c63 = arith.constant 63 : i32
    %c64 = arith.constant 64 : i32
    %p = arith.cmpi sgt, %K, %c0 : i32
    llvm.intr.assume %p : i1
    %s = arith.addi %K, %c63 : i32
    %n = arith.divui %s, %c64 : i32
    // WRAP: remark: trip>=1: Conditional{arg0 <= 2147483584}
    // NSW: remark: trip>=1: Satisfied
    scf.for %i = %c0 to %n step %c1 : i32 {
    }
    tt.return
  }
}

// -----

// COM: `start to start + n` under `assume(n > 0)`: `start + n` must not wrap.
module {
  tt.func @offset_trip_count(%start: i32, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %p = arith.cmpi sgt, %n, %c0 : i32
    llvm.intr.assume %p : i1
    %ub = arith.addi %start, %n : i32
    // WRAP: remark: trip>=1: Conditional{arg0 + arg1 <= 2147483647}
    // NSW: remark: trip>=1: Satisfied
    scf.for %i = %start to %ub step %c1 : i32 {
    }
    tt.return
  }
}
