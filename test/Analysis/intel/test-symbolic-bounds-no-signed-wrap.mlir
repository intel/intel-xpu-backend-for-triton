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
// COM: of it once K is known positive. A checking prover keeps the divui an
// COM: opaque leaf: `K + 63` cannot wrap as unsigned, so its range is >= 1 for
// COM: any positive K. Read as the signed division, which only a prover
// COM: assuming no signed wrap does, it is equal when `K + 63` is non-negative.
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
    // WRAP: :[[@LINE+4]]:{{[0-9]+}}: remark: trip>=1: Satisfied
    // WRAP: :[[@LINE+3]]:{{[0-9]+}}: remark: trip>=2: Conditional{opaque(arith.divui) >= 2}
    // NSW: :[[@LINE+2]]:{{[0-9]+}}: remark: trip>=1: Satisfied
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: trip>=2: Conditional{arg0 >= 65}
    scf.for %i = %c0 to %n step %c1 : i32 {
    }
    tt.return
  }
}

// -----

// COM: divui and remui equal their signed forms only for a non-negative
// COM: dividend, which the prover assuming no signed wrap must still prove:
// COM: for x = -64 the quotients are 67108863 and -1, and for x = -1 the
// COM: remainders 63 and -1. The checking prover keeps them opaque.
module {
  tt.func @unsigned_div_rem_unknown_sign(%x: i32) {
    %c64 = arith.constant 64 : i32
    %qu = arith.divui %x, %c64 : i32
    %qs = arith.divsi %x, %c64 : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Unknown
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    %q_le = arith.cmpi sle, %qu, %qs : i32
    %ru = arith.remui %x, %c64 : i32
    %rs = arith.remsi %x, %c64 : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Unknown
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    %r_le = arith.cmpi sle, %ru, %rs : i32
    tt.return
  }
}

// -----

// COM: Read as signed forms, a divui/remui pair on one non-negative dividend
// COM: shares the quotient symbol, so `64 * (x / 64) + x % 64 == x` holds by
// COM: construction. Opaque, the pair is unrelated to x.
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
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 - 64*opaque(arith.divui) - opaque(arith.remui) >= 0}
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Satisfied
    %le = arith.cmpi sle, %s, %x : i32
    tt.return
  }
}

// -----

// COM: The divui is read as the divsi only if its dividend `x + 63` is
// COM: non-negative, which takes the addition not wrapping: for x = 2147483600
// COM: the quotients are 33554432 and -33554431.
module {
  tt.func @divui_cdiv_vs_divsi(%x: i32) {
    %c0 = arith.constant 0 : i32
    %c63 = arith.constant 63 : i32
    %c64 = arith.constant 64 : i32
    %p = arith.cmpi sgt, %x, %c0 : i32
    llvm.intr.assume %p : i1
    %s = arith.addi %x, %c63 : i32
    %qu = arith.divui %s, %c64 : i32
    %qs = arith.divsi %s, %c64 : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Unknown
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Satisfied
    %le = arith.cmpi sle, %qu, %qs : i32
    tt.return
  }
}

// -----

// COM: The dividend's form `-y` is non-negative under `assume(y < 0)`, but it
// COM: is the dividend only if the extui's own NonNegative obligation holds:
// COM: for y = -1 the dividend is -65535 and the quotients 67107840 and -1023.
module {
  tt.func @divui_dividend_obligations(%y: i16) {
    %c0 = arith.constant 0 : i32
    %c0_i16 = arith.constant 0 : i16
    %c64 = arith.constant 64 : i32
    %p = arith.cmpi slt, %y, %c0_i16 : i16
    llvm.intr.assume %p : i1
    %e = arith.extui %y : i16 to i32
    %d = arith.subi %c0, %e : i32
    %qu = arith.divui %d, %c64 : i32
    %qs = arith.divsi %d, %c64 : i32
    // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Unknown
    // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Conditional{arg0 >= 0}
    %le = arith.cmpi sle, %qu, %qs : i32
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

// -----

// COM: In a signed loop an iter_arg's `IV + c` leaves its range only if the
// COM: yield's addi wraps: started at lb + 5, the counter wraps to -128 at
// COM: IV = 123, so `%i < %cnt` holds only for a prover assuming no wrap.
module {
  tt.func @signed_loop_iter_arg() {
    %c1 = arith.constant 1 : i8
    %lb = arith.constant 120 : i8
    %ub = arith.constant 124 : i8
    %c125 = arith.constant 125 : i8
    %r = scf.for %i = %lb to %ub step %c1
        iter_args(%cnt = %c125) -> (i8) : i8 {
      // WRAP: :[[@LINE+2]]:{{[0-9]+}}: remark: verdict: Unknown
      // NSW: :[[@LINE+1]]:{{[0-9]+}}: remark: verdict: Satisfied
      %lt = arith.cmpi slt, %i, %cnt : i8
      %next = arith.addi %cnt, %c1 : i8
      scf.yield %next : i8
    }
    tt.return
  }
}
