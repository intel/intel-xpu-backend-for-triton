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
    // WRAP: :[[@LINE+4]]:{{[0-9]+}}: remark: trip>=1: Conditional{arg0 <= 2147483584}
    // WRAP: :[[@LINE+3]]:{{[0-9]+}}: remark: trip>=2: Conditional{arg0 >= 65; arg0 <= 2147483584}
    // NSW: :[[@LINE+2]]:{{[0-9]+}}: remark: trip>=1: Satisfied
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: trip>=2: Conditional{arg0 >= 65}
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
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: trip>=1: Conditional{arg0 <= 2147483584}
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: trip>=1: Satisfied
    scf.for %i = %c0 to %n step %c1 : i32 {
    }
    tt.return
  }
}

// -----

// COM: divui and remui equal their signed forms only for a non-negative
// COM: dividend, which neither prover may assume: for x = -64 the quotients
// COM: are 67108863 and -1, and for x = -1 the remainders 63 and -1.
module {
  tt.func @unsigned_div_rem_unknown_sign(%x: i32) {
    %c64 = arith.constant 64 : i32
    %qu = arith.divui %x, %c64 : i32
    %qs = arith.divsi %x, %c64 : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    %q_le = arith.cmpi sle, %qu, %qs : i32
    %ru = arith.remui %x, %c64 : i32
    %rs = arith.remsi %x, %c64 : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    %r_le = arith.cmpi sle, %ru, %rs : i32
    tt.return
  }
}

// -----

// COM: A divui/remui pair on one non-negative dividend shares the quotient
// COM: symbol, so `64 * (x / 64) + x % 64 == x` holds by construction.
module {
  tt.func @unsigned_div_rem_pair(%x: i32) {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    %p = arith.cmpi sge, %x, %c0 : i32
    llvm.intr.assume %p : i1
    %q = arith.divui %x, %c64 : i32
    %r = arith.remui %x, %c64 : i32
    %m = arith.muli %q, %c64 : i32
    %s = arith.addi %m, %r : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Satisfied
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Satisfied
    %le = arith.cmpi sle, %s, %x : i32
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
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: trip>=1: Conditional{arg0 + arg1 <= 2147483647}
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: trip>=1: Satisfied
    scf.for %i = %start to %ub step %c1 : i32 {
    }
    tt.return
  }
}

// -----

// COM: An iter_arg stepping with an unsigned loop's IV is normalized to
// COM: `IV - 126`, and only checking that form's wrap obligation emits the
// COM: preconditions for reading the IV as signed: at IV = 128 (-128 signed)
// COM: the counter is 2 and `%cnt < %i` is false, with no addi wrapping.
module {
  tt.func @unsigned_loop_iter_arg() {
    %c0 = arith.constant 0 : i8
    %c1 = arith.constant 1 : i8
    %lb = arith.constant 126 : i8
    %ub = arith.constant -124 : i8 // 132 unsigned
    %r = scf.for unsigned %i = %lb to %ub step %c1
        iter_args(%cnt = %c0) -> (i8) : i8 {
      // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Unknown
      // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Unknown
      %lt = arith.cmpi slt, %cnt, %i : i8
      %next = arith.addi %cnt, %c1 : i8
      scf.yield %next : i8
    }
    tt.return
  }
}
