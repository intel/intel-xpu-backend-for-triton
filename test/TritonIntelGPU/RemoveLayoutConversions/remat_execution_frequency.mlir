// RUN: triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions | FileCheck %s

// COM: C and S price one run of the convert and of its slice; the convert is removed or
// COM: hoisted above exts iff C * its run count >= S * the slice's unless both saturate.

#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#red = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#bcast = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [0, 1]}>
#lanes = #ttg.slice<{dim = 1, parent = #red}>
#regs = #ttg.slice<{dim = 1, parent = #bcast}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // COM: C = 9713, S = 28672 at 32 bits per element (7168 at 8 bits); both run twice.
  // CHECK-LABEL: @subword_arith_in_loop_keeps_convert
  // CHECK: scf.for
  // CHECK-NEXT: %[[X:.*]] = tt.splat %arg0 : i8 -> tensor<64xi8, [[SRC:#[a-z0-9]+]]>
  // CHECK-NEXT: %[[A:.*]] = math.ctpop %[[X]] : tensor<64xi8, [[SRC]]>
  // CHECK-NEXT: %[[B:.*]] = math.ctpop %[[A]] : tensor<64xi8, [[SRC]]>
  // CHECK-NEXT: %[[C:.*]] = ttg.convert_layout %[[B]] : tensor<64xi8, [[SRC]]> -> tensor<64xi8, [[DST:#[a-z0-9]+]]>
  // CHECK-NEXT: tt.store %{{.*}}, %[[C]] : tensor<64x!tt.ptr<i8>, [[DST]]>
  tt.func public @subword_arith_in_loop_keeps_convert(%s: i8, %p: !tt.ptr<i8>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %pp = tt.splat %p : !tt.ptr<i8> -> tensor<64x!tt.ptr<i8>, #dst>
    scf.for %i = %c0 to %c2 step %c1 : i32 {
      %x = tt.splat %s : i8 -> tensor<64xi8, #src>
      %a = math.ctpop %x : tensor<64xi8, #src>
      %b = math.ctpop %a : tensor<64xi8, #src>
      %c = ttg.convert_layout %b : tensor<64xi8, #src> -> tensor<64xi8, #dst>
      tt.store %pp, %c : tensor<64x!tt.ptr<i8>, #dst>
    }
    tt.return
  }

  // COM: C = 9713, S = 43008; a loop with unknown bounds runs the convert 16 times.
  // CHECK-LABEL: @loop_invariant_slice_is_rematerialized
  // CHECK-NOT: ttg.convert_layout
  tt.func public @loop_invariant_slice_is_rematerialized(%s: f32, %p: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %x = tt.splat %s : f32 -> tensor<64xf32, #src>
    %a = math.exp %x : tensor<64xf32, #src>
    %b = math.exp %a : tensor<64xf32, #src>
    %e = math.exp %b : tensor<64xf32, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #dst>
    scf.for %i = %lb to %ub step %st : i32 {
      %c = ttg.convert_layout %e : tensor<64xf32, #src> -> tensor<64xf32, #dst>
      tt.store %pp, %c : tensor<64x!tt.ptr<f32>, #dst>
    }
    tt.return
  }

  // COM: C = 9713, S = 43008; a trip count of 2 runs the convert twice.
  // CHECK-LABEL: @static_trip_count_is_used
  // CHECK: scf.for
  // CHECK-NEXT: ttg.convert_layout
  tt.func public @static_trip_count_is_used(%s: f32, %p: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %x = tt.splat %s : f32 -> tensor<64xf32, #src>
    %a = math.exp %x : tensor<64xf32, #src>
    %b = math.exp %a : tensor<64xf32, #src>
    %e = math.exp %b : tensor<64xf32, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #dst>
    scf.for %i = %c0 to %c2 step %c1 : i32 {
      %c = ttg.convert_layout %e : tensor<64xf32, #src> -> tensor<64xf32, #dst>
      tt.store %pp, %c : tensor<64x!tt.ptr<f32>, #dst>
    }
    tt.return
  }

  // COM: C = 9713, S = 71680 for five exps; nested loops of 3 run the convert 9 times.
  // CHECK-LABEL: @nested_loops_multiply
  // CHECK-NOT: ttg.convert_layout
  tt.func public @nested_loops_multiply(%s: f32, %p: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %x = tt.splat %s : f32 -> tensor<64xf32, #src>
    %a = math.exp %x : tensor<64xf32, #src>
    %b = math.exp %a : tensor<64xf32, #src>
    %d = math.exp %b : tensor<64xf32, #src>
    %f = math.exp %d : tensor<64xf32, #src>
    %e = math.exp %f : tensor<64xf32, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #dst>
    scf.for %j = %c0 to %c3 step %c1 : i32 {
      scf.for %i = %c0 to %c3 step %c1 : i32 {
        %c = ttg.convert_layout %e : tensor<64xf32, #src> -> tensor<64xf32, #dst>
        tt.store %pp, %c : tensor<64x!tt.ptr<f32>, #dst>
      }
    }
    tt.return
  }

  // COM: C = 9713, S = 43008; an scf.while runs the convert 16 times.
  // CHECK-LABEL: @while_loop_counts_as_unknown
  // CHECK-NOT: ttg.convert_layout
  tt.func public @while_loop_counts_as_unknown(%s: f32, %p: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %x = tt.splat %s : f32 -> tensor<64xf32, #src>
    %a = math.exp %x : tensor<64xf32, #src>
    %b = math.exp %a : tensor<64xf32, #src>
    %e = math.exp %b : tensor<64xf32, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #dst>
    %r = scf.while (%i = %lb) : (i32) -> i32 {
      %lt = arith.cmpi slt, %i, %ub : i32
      scf.condition(%lt) %i : i32
    } do {
    ^bb0(%i: i32):
      %c = ttg.convert_layout %e : tensor<64xf32, #src> -> tensor<64xf32, #dst>
      tt.store %pp, %c : tensor<64x!tt.ptr<f32>, #dst>
      %n = arith.addi %i, %st : i32
      scf.yield %n : i32
    }
    tt.return
  }

  // COM: C = 9713, S = 43008, both run 2^62 times; a saturated remat side rejects.
  // CHECK-LABEL: @saturated_remat_side_rejects
  // CHECK: scf.for
  // CHECK: ttg.convert_layout
  tt.func public @saturated_remat_side_rejects(%s: f32, %p: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cN = arith.constant 4611686018427387904 : i64
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #dst>
    scf.for %i = %c0 to %cN step %c1 : i64 {
      %x = tt.splat %s : f32 -> tensor<64xf32, #src>
      %a = math.exp %x : tensor<64xf32, #src>
      %b = math.exp %a : tensor<64xf32, #src>
      %e = math.exp %b : tensor<64xf32, #src>
      %c = ttg.convert_layout %e : tensor<64xf32, #src> -> tensor<64xf32, #dst>
      tt.store %pp, %c : tensor<64x!tt.ptr<f32>, #dst>
    }
    tt.return
  }

  // COM: C = 8282, S = 8064 + 1024 for the duplicated load; both run 16 times.
  // CHECK-LABEL: @duplicated_load_in_loop_is_weighted
  // CHECK: scf.for
  // CHECK: ttg.convert_layout
  tt.func public @duplicated_load_in_loop_is_weighted(%in: !tt.ptr<f32>, %q: !tt.ptr<f32>, %p: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %sp = tt.splat %in : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #src>
    %qq = tt.splat %q : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #dst>
    scf.for %i = %c0 to %c16 step %c1 : i32 {
      %x = tt.load %sp : tensor<32x!tt.ptr<f32>, #src>
      tt.store %qq, %x : tensor<32x!tt.ptr<f32>, #src>
      %a = math.exp %x : tensor<32xf32, #src>
      %b = arith.negf %a : tensor<32xf32, #src>
      %c = ttg.convert_layout %b : tensor<32xf32, #src> -> tensor<32xf32, #dst>
      tt.store %pp, %c : tensor<32x!tt.ptr<f32>, #dst>
    }
    tt.return
  }

  // COM: C = 8282, S = 8064 run 16 times; the duplicated load adds 1024 once, not 16384.
  // CHECK-LABEL: @duplicated_load_outside_loop_runs_once
  // CHECK-NOT: ttg.convert_layout
  tt.func public @duplicated_load_outside_loop_runs_once(%in: !tt.ptr<f32>, %q: !tt.ptr<f32>, %p: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %sp = tt.splat %in : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #src>
    %qq = tt.splat %q : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #src>
    %pp = tt.splat %p : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #dst>
    %x = tt.load %sp : tensor<32x!tt.ptr<f32>, #src>
    tt.store %qq, %x : tensor<32x!tt.ptr<f32>, #src>
    scf.for %i = %lb to %ub step %st : i32 {
      %a = math.exp %x : tensor<32xf32, #src>
      %b = arith.negf %a : tensor<32xf32, #src>
      %c = ttg.convert_layout %b : tensor<32xf32, #src> -> tensor<32xf32, #dst>
      tt.store %pp, %c : tensor<32x!tt.ptr<f32>, #dst>
    }
    tt.return
  }

  // COM: C = 98432, S = 2 * 52641 for the converts the ext hoist adds; both run twice.
  // CHECK-LABEL: @ext_hoist_new_converts_are_weighted
  // CHECK: arith.addi
  // CHECK-NEXT: ttg.convert_layout
  tt.func public @ext_hoist_new_converts_are_weighted(%x: tensor<1024xi16, #src>, %y: tensor<1024xi16, #src>, %p: !tt.ptr<i64>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %pp = tt.splat %p : !tt.ptr<i64> -> tensor<1024x!tt.ptr<i64>, #dst>
    scf.for %i = %c0 to %c2 step %c1 : i32 {
      %a = arith.extsi %x : tensor<1024xi16, #src> to tensor<1024xi64, #src>
      %b = arith.extui %y : tensor<1024xi16, #src> to tensor<1024xi64, #src>
      %s = arith.addi %a, %b : tensor<1024xi64, #src>
      %c = ttg.convert_layout %s : tensor<1024xi64, #src> -> tensor<1024xi64, #dst>
      tt.store %pp, %c : tensor<1024x!tt.ptr<i64>, #dst>
    }
    tt.return
  }

  // COM: C = 98432 runs 16 times, S = 2 * 52641 once: the new converts sit at the exts.
  // CHECK-LABEL: @ext_hoist_converts_outside_loop_run_once
  // CHECK-COUNT-2: ttg.convert_layout {{.*}} : tensor<1024xi16
  tt.func public @ext_hoist_converts_outside_loop_run_once(%x: tensor<1024xi16, #src>, %y: tensor<1024xi16, #src>, %p: !tt.ptr<i64>, %lb: i32, %ub: i32, %st: i32) {
    %pp = tt.splat %p : !tt.ptr<i64> -> tensor<1024x!tt.ptr<i64>, #dst>
    %a = arith.extsi %x : tensor<1024xi16, #src> to tensor<1024xi64, #src>
    %b = arith.extui %y : tensor<1024xi16, #src> to tensor<1024xi64, #src>
    scf.for %i = %lb to %ub step %st : i32 {
      %s = arith.addi %a, %b : tensor<1024xi64, #src>
      %c = ttg.convert_layout %s : tensor<1024xi64, #src> -> tensor<1024xi64, #dst>
      tt.store %pp, %c : tensor<1024x!tt.ptr<i64>, #dst>
    }
    tt.return
  }

  // COM: C = 16 for a shuffle, S = 8 + 8 * 4 for the stored reduce; both run 16 times.
  // CHECK-LABEL: @reduce_in_loop_is_weighted
  // CHECK: ttg.convert_layout
  tt.func public @reduce_in_loop_is_weighted(%s: f32, %p: !tt.ptr<f32>, %lb: i32, %ub: i32, %st: i32) {
    %x = tt.splat %s : f32 -> tensor<2x32xf32, #red>
    %pl = tt.splat %p : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>, #lanes>
    %pr = tt.splat %p : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>, #regs>
    scf.for %i = %lb to %ub step %st : i32 {
      %m = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%u: f32, %v: f32):
        %w = arith.maxnumf %u, %v : f32
        tt.reduce.return %w : f32
      }) : (tensor<2x32xf32, #red>) -> tensor<2xf32, #lanes>
      tt.store %pl, %m : tensor<2x!tt.ptr<f32>, #lanes>
      %c = ttg.convert_layout %m : tensor<2xf32, #lanes> -> tensor<2xf32, #regs>
      tt.store %pr, %c : tensor<2x!tt.ptr<f32>, #regs>
    }
    tt.return
  }
}

// -----

// COM: The convert's fixed part is 1712.8 per warp: C = 25150 at 8 warps and 66257 at 32,
// COM: against S = 28672 for the same mxfp4 scale decode.
#src = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @scale_decode_keeps_convert_at_8_warps
  // CHECK: ttg.convert_layout
  tt.func public @scale_decode_keeps_convert_at_8_warps(%s: i8, %p: !tt.ptr<bf16>) {
    %pp = tt.splat %p : !tt.ptr<bf16> -> tensor<64x4x!tt.ptr<bf16>, #dst>
    %x = tt.splat %s : i8 -> tensor<64x4xi8, #src>
    %e = arith.extui %x : tensor<64x4xi8, #src> to tensor<64x4xi16, #src>
    %sh = arith.shli %e, %e : tensor<64x4xi16, #src>
    %m = arith.maxui %sh, %e : tensor<64x4xi16, #src>
    %b = tt.bitcast %m : tensor<64x4xi16, #src> -> tensor<64x4xbf16, #src>
    %f = math.fma %b, %b, %b : tensor<64x4xbf16, #src>
    %c = ttg.convert_layout %f : tensor<64x4xbf16, #src> -> tensor<64x4xbf16, #dst>
    tt.store %pp, %c : tensor<64x4x!tt.ptr<bf16>, #dst>
    tt.return
  }
}

// -----

#src = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 4], warpsPerCTA = [32, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [8, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @scale_decode_is_rematerialized_at_32_warps
  // CHECK: tt.splat %arg1 : !tt.ptr<bf16> -> tensor<64x4x!tt.ptr<bf16>, [[DST:#[a-z0-9]+]]>
  // CHECK-NEXT: tt.splat %arg0 : i8 -> tensor<64x4xi8, [[DST]]>
  // CHECK: %[[F:.*]] = math.fma {{.*}} : tensor<64x4xbf16, [[DST]]>
  // CHECK-NEXT: tt.store %{{.*}}, %[[F]] : tensor<64x4x!tt.ptr<bf16>, [[DST]]>
  tt.func public @scale_decode_is_rematerialized_at_32_warps(%s: i8, %p: !tt.ptr<bf16>) {
    %pp = tt.splat %p : !tt.ptr<bf16> -> tensor<64x4x!tt.ptr<bf16>, #dst>
    %x = tt.splat %s : i8 -> tensor<64x4xi8, #src>
    %e = arith.extui %x : tensor<64x4xi8, #src> to tensor<64x4xi16, #src>
    %sh = arith.shli %e, %e : tensor<64x4xi16, #src>
    %m = arith.maxui %sh, %e : tensor<64x4xi16, #src>
    %b = tt.bitcast %m : tensor<64x4xi16, #src> -> tensor<64x4xbf16, #src>
    %f = math.fma %b, %b, %b : tensor<64x4xbf16, #src>
    %c = ttg.convert_layout %f : tensor<64x4xbf16, #src> -> tensor<64x4xbf16, #dst>
    tt.store %pp, %c : tensor<64x4x!tt.ptr<bf16>, #dst>
    tt.return
  }
}
