// RUN: triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer | FileCheck %s
// RUN: env TRITON_INTEL_DISABLE_RUNTIME_PITCH_VERSIONING=1 triton-opt %s -split-input-file --tritonintelgpu-materialize-block-pointer | FileCheck %s --check-prefix=NOVER

// COM: Launch-time specialization on a valid runtime pitch (issue #9324).
// COM: MaterializeBlockPointer records, on the module, the kernel arguments
// COM: used as the runtime pitch of a block IO load and what each must satisfy
// COM: (`ttig.runtime_pitch_args`). The launcher checks a launch's arguments
// COM: against the record and, when they satisfy it, runs a variant of the
// COM: kernel whose arguments state it (`ttig.launch_min`, `ttig.launch_max`,
// COM: `ttig.launch_multiple_of`): its pitch is proven valid, so it has no
// COM: run-time check and no fallback copy of the loop nest.

// COM: A dot load in a loop whose row stride is a kernel argument: the loop is
// COM: versioned on the run-time pitch check, and the module records what the
// COM: argument (number 1) must satisfy for the pitch to be valid, in elements:
// COM: at least the 128-byte tile row (64 f16), at most the 24-bit pitch field
// COM: (2^23 f16) and a multiple of 16 bytes (8 f16). The launcher reads it.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // NOVER-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_recorded
  // NOVER-LABEL: tt.func public @launch_pitch_recorded
  // NOVER-NOT: {{scf.if|ttig.block_io}}
  // NOVER: tt.return
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_recorded(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same kernel as the launcher compiles it for a launch whose stride
// COM: satisfies the record: the argument states the facts, so the pitch is
// COM: proven valid, with no check, no fallback copy and nothing recorded.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_stated
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @launch_pitch_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: Facts tighter than needed (a narrower range, a multiple of the divisor)
// COM: prove the pitch as well.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_stated_tighter
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @launch_pitch_stated_tighter(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 128 : i32, ttig.launch_max = 4096 : i32, ttig.launch_multiple_of = 16 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A stated minimum one element under the tile row does not prove the
// COM: pitch: the loop stays versioned.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_min_too_low
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_min_too_low(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 63 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A stated maximum one element past the 24-bit pitch field does not prove
// COM: the pitch.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_max_too_high
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_max_too_high(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388609 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A stated divisor of 4 elements (8 bytes) does not prove the 16-byte
// COM: pitch alignment.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_multiple_too_small
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_multiple_too_small(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 4 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The three facts are needed together: without the divisor the pitch is
// COM: not proven.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_partial_facts
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_partial_facts(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: On a target with a 4-byte pitch alignment the record asks for a multiple
// COM: of 2 f16.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 2>
  // CHECK-LABEL: tt.func public @launch_pitch_align4
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_align4(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: And a stated multiple of 2 f16 proves the pitch there (it would not on a
// COM: 16-byte target, see launch_pitch_multiple_too_small).
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK-LABEL: tt.func public @launch_pitch_align4_stated
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @launch_pitch_align4_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 2 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The limits are in elements of the load: for f32, the 256-byte tile row
// COM: (64 f32) to 2^22 elements, and a multiple of 4.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 4194304, 4>
  // CHECK-LABEL: tt.func public @launch_pitch_f32
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_f32(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf32, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f32>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf32, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>
    }
    tt.return %res#1 : tensor<64x64xf32, #rt>
  }
}

// -----

// COM: An argument reaches the offsets through an extension (i32 strides with
// COM: i64 offsets): it is still the argument that is recorded, and its facts
// COM: still prove the pitch.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_extended_argument
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_extended_argument(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cw = arith.extsi %cb : tensor<64x64xi32, #rt> to tensor<64x64xi64, #rt>
    %rw = arith.extsi %re : tensor<64x1xi32, #rt> to tensor<64x1xi64, #rt>
    %s64 = arith.extsi %stride : i32 to i64
    %ss = tt.splat %s64 : i64 -> tensor<64x1xi64, #rt>
    %ro = arith.muli %rw, %ss : tensor<64x1xi64, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi64, #rt> -> tensor<64x64xi64, #rt>
    %off = arith.addi %rb, %cw {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi64, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi64, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The extended argument with its facts stated.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_extended_argument_stated
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @launch_pitch_extended_argument_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cw = arith.extsi %cb : tensor<64x64xi32, #rt> to tensor<64x64xi64, #rt>
    %rw = arith.extsi %re : tensor<64x1xi32, #rt> to tensor<64x1xi64, #rt>
    %s64 = arith.extsi %stride : i32 to i64
    %ss = tt.splat %s64 : i64 -> tensor<64x1xi64, #rt>
    %ro = arith.muli %rw, %ss : tensor<64x1xi64, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi64, #rt> -> tensor<64x64xi64, #rt>
    %off = arith.addi %rb, %cw {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi64, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi64, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A stride computed from an argument is not the argument: nothing is
// COM: recorded, and facts on the argument prove nothing about it.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_computed_stride
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_computed_stride(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s2 = arith.addi %stride, %c1 : i32
    %ss = tt.splat %s2 : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: Nor is an argument narrowed on the way (i64 to i32): the facts are
// COM: about the value before the truncation.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_narrowed_argument
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_narrowed_argument(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i64 {ttig.launch_min = 64 : i64, ttig.launch_max = 8388608 : i64, ttig.launch_multiple_of = 8 : i64}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s32 = arith.trunci %stride : i64 to i32
    %ss = tt.splat %s32 : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: An argument narrower than 32 bits is not recorded: the launcher checks
// COM: the Python value, which such an argument may not hold (a u16 32768 sign
// COM: extended is -32768, an i16 65536 is 0).
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_narrow_argument
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_narrow_argument(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i16, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s32 = arith.extsi %stride : i16 to i32
    %ss = tt.splat %s32 : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: And facts stated on it prove nothing.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_narrow_argument_stated
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_narrow_argument_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i16 {ttig.launch_min = 64 : i16, ttig.launch_max = 16384 : i16, ttig.launch_multiple_of = 8 : i16}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s32 = arith.extsi %stride : i16 to i32
    %ss = tt.splat %s32 : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: An argument of a function that is not the kernel (a noinline helper) is
// COM: not a launch argument: its number means nothing to the launcher, so it
// COM: is not recorded, and facts on it prove nothing.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func private @launch_pitch_private_function
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func private @launch_pitch_private_function(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: Two loads in one nest with the same stride argument: a 64x64 f32 tile
// COM: (64 to 2^22 elements, a multiple of 4) and a 64x128 f16 tile (128 to
// COM: 2^23, a multiple of 8). The record takes the tighter of each limit.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 128, 4194304, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_two_loads_one_argument
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f32>
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x128x!tt.ptr<f16>
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_two_loads_one_argument(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32, %q: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x64xf32, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
    %c2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce2 = tt.expand_dims %c2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x128xi32, #rt>
    %cb2 = tt.broadcast %ce2 : tensor<1x128xi32, #rt> -> tensor<64x128xi32, #rt>
    %ss2 = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro2 = arith.muli %re, %ss2 : tensor<64x1xi32, #rt>
    %rb2 = tt.broadcast %ro2 : tensor<64x1xi32, #rt> -> tensor<64x128xi32, #rt>
    %off2 = arith.addi %rb2, %cb2 {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x128xi32, #rt>
    %base2 = tt.splat %q : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>, #rt>
    %ptr2 = tt.addptr %base2, %off2 : tensor<64x128x!tt.ptr<f16>, #rt>, tensor<64x128xi32, #rt>
    %dotb2 = arith.constant dense<0.000000e+00> : tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f32>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %w = tt.load %ptr2 : tensor<64x128x!tt.ptr<f16>, #rt>
      %w_dot = ttg.convert_layout %w : tensor<64x128xf16, #rt> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %w_acc = tt.dot %w_dot, %dotb2, %dotc : tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf32, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>
    }
    tt.return %res#1 : tensor<64x64xf32, #rt>
  }
}

// -----

// COM: A nest that also checks a pitch that is no kernel argument (a computed
// COM: stride) records nothing: a variant would keep that check, and so the
// COM: copy of the nest.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_mixed_nest
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_mixed_nest(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32, %q: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %s2 = arith.addi %stride, %c1 : i32
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %c2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce2 = tt.expand_dims %c2 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb2 = tt.broadcast %ce2 : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %ss2 = tt.splat %s2 : i32 -> tensor<64x1xi32, #rt>
    %ro2 = arith.muli %re, %ss2 : tensor<64x1xi32, #rt>
    %rb2 = tt.broadcast %ro2 : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off2 = arith.addi %rb2, %cb2 {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base2 = tt.splat %q : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr2 = tt.addptr %base2, %off2 : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %dotb2 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %w = tt.load %ptr2 : tensor<64x64x!tt.ptr<f16>, #rt>
      %w_dot = ttg.convert_layout %w : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %w_acc = tt.dot %w_dot, %dotb2, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A load outside any loop, which LowerTo2DBlockLoad guards, is recorded
// COM: too. Turning the versioning off changes nothing for it: there is no loop
// COM: nest to version.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // NOVER: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_no_loop
  // NOVER-LABEL: tt.func public @launch_pitch_no_loop
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"} :
  // NOVER: tt.load {{.*}} {ttig.block_io = "row_major"} :
  tt.func public @launch_pitch_no_loop(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    %out = arith.addf %zero, %v : tensor<64x64xf16, #rt>
    tt.return %out : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: With the facts stated it is stamped as checked, so LowerTo2DBlockLoad
// COM: adds no guard.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_no_loop_stated
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  tt.func public @launch_pitch_no_loop_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    %out = arith.addf %zero, %v : tensor<64x64xf16, #rt>
    tt.return %out : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: An i64 argument used as it is (`sam: tl.int64`) is recorded too.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_i64_argument
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_i64_argument(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i64, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cw = arith.extsi %cb : tensor<64x64xi32, #rt> to tensor<64x64xi64, #rt>
    %rw = arith.extsi %re : tensor<64x1xi32, #rt> to tensor<64x1xi64, #rt>
    %ss = tt.splat %stride : i64 -> tensor<64x1xi64, #rt>
    %ro = arith.muli %rw, %ss : tensor<64x1xi64, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi64, #rt> -> tensor<64x64xi64, #rt>
    %off = arith.addi %rb, %cw {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi64, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi64, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The i64 argument with its facts stated.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: tt.func public @launch_pitch_i64_argument_stated
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @launch_pitch_i64_argument_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i64 {ttig.launch_min = 64 : i64, ttig.launch_max = 8388608 : i64, ttig.launch_multiple_of = 8 : i64}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %cw = arith.extsi %cb : tensor<64x64xi32, #rt> to tensor<64x64xi64, #rt>
    %rw = arith.extsi %re : tensor<64x1xi32, #rt> to tensor<64x1xi64, #rt>
    %ss = tt.splat %stride : i64 -> tensor<64x1xi64, #rt>
    %ro = arith.muli %rw, %ss : tensor<64x1xi64, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi64, #rt> -> tensor<64x64xi64, #rt>
    %off = arith.addi %rb, %cw {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi64, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi64, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A divisor of 0 proves nothing (0 divides no pitch): the check stays, and
// COM: the argument is still recorded for a launch-time variant.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_multiple_zero
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_multiple_zero(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 0 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: An empty range, which no launch satisfies, proves nothing either.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_empty_range
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_empty_range(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 4096 : i32, ttig.launch_max = 128 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The record of a load outside any loop takes the target's pitch
// COM: alignment: 4 bytes, a multiple of 2 f16.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io, ttig.2d_block_io_pitch_alignment = 4 : i32} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 2>
  // NOVER: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 2>
  // CHECK-LABEL: tt.func public @launch_pitch_no_loop_align4
  // NOVER-LABEL: tt.func public @launch_pitch_no_loop_align4
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major"} :
  // NOVER: tt.load {{.*}} {ttig.block_io = "row_major"} :
  tt.func public @launch_pitch_no_loop_align4(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %v = tt.load %ptr : tensor<64x64x!tt.ptr<f16>, #rt>
    %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
    %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
    %out = arith.addf %zero, %v : tensor<64x64xf16, #rt>
    tt.return %out : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The same two loads with the f16 tile first: the record still takes the
// COM: tighter of each limit, here the f32 tile's maximum.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 128, 4194304, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_two_loads_f16_first
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x128x!tt.ptr<f16>
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32} : tensor<64x64x!tt.ptr<f32>
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_two_loads_f16_first(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32, %q: !tt.ptr<f16> {tt.divisibility = 16 : i32}) -> tensor<64x64xf32, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %ss = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
    %c2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce2 = tt.expand_dims %c2 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x128xi32, #rt>
    %cb2 = tt.broadcast %ce2 : tensor<1x128xi32, #rt> -> tensor<64x128xi32, #rt>
    %ss2 = tt.splat %stride : i32 -> tensor<64x1xi32, #rt>
    %ro2 = arith.muli %re, %ss2 : tensor<64x1xi32, #rt>
    %rb2 = tt.broadcast %ro2 : tensor<64x1xi32, #rt> -> tensor<64x128xi32, #rt>
    %off2 = arith.addi %rb2, %cb2 {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x128xi32, #rt>
    %base2 = tt.splat %q : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>, #rt>
    %ptr2 = tt.addptr %base2, %off2 : tensor<64x128x!tt.ptr<f16>, #rt>, tensor<64x128xi32, #rt>
    %dotb2 = arith.constant dense<0.000000e+00> : tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>) : i32 {
      %w = tt.load %ptr2 : tensor<64x128x!tt.ptr<f16>, #rt>
      %w_dot = ttg.convert_layout %w : tensor<64x128xf16, #rt> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %w_acc = tt.dot %w_dot, %dotb2, %dotc : tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %v = tt.load %a : tensor<64x64x!tt.ptr<f32>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf32, #rt> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf32, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf32, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xf32, #rt>
    }
    tt.return %res#1 : tensor<64x64xf32, #rt>
  }
}

// -----

// COM: A `tl.multiple_of` hint on the stride argument (`tt.annotate`) keeps it
// COM: the kernel argument: it is recorded.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_annotated_argument
  // CHECK: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_annotated_argument(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %sa = tt.annotate %stride {tt.divisibility = 16 : i32} : i32
    %ss = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: The stated facts on the argument prove the pitch through the hint too.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-NOT: ttig.runtime_pitch_args
  // CHECK-LABEL: tt.func public @launch_pitch_annotated_argument_stated
  // CHECK-NOT: scf.if
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NOT: scf.if
  // CHECK: tt.return
  tt.func public @launch_pitch_annotated_argument_stated(%p: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride: i32 {ttig.launch_min = 64 : i32, ttig.launch_max = 8388608 : i32, ttig.launch_multiple_of = 8 : i32}, %n: i32) -> tensor<64x64xf16, #rt> {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %dotc = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %sa = tt.annotate %stride {tt.divisibility = 16 : i32} : i32
    %ss = tt.splat %sa : i32 -> tensor<64x1xi32, #rt>
    %ro = arith.muli %re, %ss : tensor<64x1xi32, #rt>
    %rb = tt.broadcast %ro : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %off = arith.addi %rb, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %base = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptr = tt.addptr %base, %off : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %ptr, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>) : i32 {
      %v = tt.load %a : tensor<64x64x!tt.ptr<f16>, #rt>
      %v_dot = ttg.convert_layout %v : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
      %v_acc = tt.dot %v_dot, %dotb, %dotc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
      %na = arith.addf %acc, %v : tensor<64x64xf16, #rt>
      %an = tt.addptr %a, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      scf.yield %an, %na : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf16, #rt>
    }
    tt.return %res#1 : tensor<64x64xf16, #rt>
  }
}

// -----

// COM: A nest that stores, with X's stride a kernel argument and Y's loaded in
// COM: the outer loop: Y's pitch can't be checked ahead of the nest, and its
// COM: loop is inside the versioned nest, so Y keeps no block IO and has no
// COM: check. The nest checks only X's pitch, a kernel argument: it is
// COM: recorded.
#rt = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK: module attributes {{.*}}ttig.runtime_pitch_args = array<i64: 1, 64, 8388608, 8>
  // CHECK-LABEL: tt.func public @launch_pitch_storing_nest
  // CHECK: tt.load {{.*}} {ttig.block_io = "row_major", ttig.block_io_checked_pitch_dim = 0 : i32}
  // CHECK-NEXT: tt.load %{{[^ ]+}} : tensor
  // CHECK: } else {
  // CHECK-NOT: ttig.block_io
  // CHECK: tt.return
  tt.func public @launch_pitch_storing_nest(%px: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %sx: i32, %py: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %strides: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32, %k: i32) {
    %dotb = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #rt>
    %step = arith.constant dense<64> : tensor<64x64xi32, #rt>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #rt}>> -> tensor<1x64xi32, #rt>
    %cb = tt.broadcast %ce : tensor<1x64xi32, #rt> -> tensor<64x64xi32, #rt>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #rt}>> -> tensor<64x1xi32, #rt>
    %sxs = tt.splat %sx : i32 -> tensor<64x1xi32, #rt>
    %rox = arith.muli %re, %sxs : tensor<64x1xi32, #rt>
    %rbx = tt.broadcast %rox : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
    %offx = arith.addi %rbx, %cb {tt.divisibility = dense<[16, 16]> : tensor<2xi32>} : tensor<64x64xi32, #rt>
    %basex = tt.splat %px : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %ptrx = tt.addptr %basex, %offx : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
    %basey = tt.splat %py : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #rt>
    %obase = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>, #rt>
    %optr = tt.addptr %obase, %offx : tensor<64x64x!tt.ptr<f32>, #rt>, tensor<64x64xi32, #rt>
    scf.for %t = %c0 to %n step %c1 : i32 {
      %sp = tt.addptr %strides, %t : !tt.ptr<i32>, i32
      %ld = tt.load %sp : !tt.ptr<i32>
      %sy = arith.muli %ld, %c16 : i32
      %sys = tt.splat %sy : i32 -> tensor<64x1xi32, #rt>
      %roy = arith.muli %re, %sys : tensor<64x1xi32, #rt>
      %rby = tt.broadcast %roy : tensor<64x1xi32, #rt> -> tensor<64x64xi32, #rt>
      %offy = arith.addi %rby, %cb : tensor<64x64xi32, #rt>
      %ptry = tt.addptr %basey, %offy : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
      %res:3 = scf.for %i = %c0 to %k step %c1 iter_args(%qx = %ptrx, %qy = %ptry, %acc = %zero) -> (tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf32, #rt>) : i32 {
        %vx = tt.load %qx : tensor<64x64x!tt.ptr<f16>, #rt>
        %vy = tt.load %qy : tensor<64x64x!tt.ptr<f16>, #rt>
        %vx_dot = ttg.convert_layout %vx : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %vy_dot = ttg.convert_layout %vy : tensor<64x64xf16, #rt> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>>
        %dx = tt.dot %vx_dot, %dotb, %acc : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        %dy = tt.dot %vy_dot, %dotb, %dx : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #rt}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #rt}>> -> tensor<64x64xf32, #rt>
        %nx = tt.addptr %qx, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
        %ny = tt.addptr %qy, %step : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xi32, #rt>
        scf.yield %nx, %ny, %dy : tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64x!tt.ptr<f16>, #rt>, tensor<64x64xf32, #rt>
      }
      tt.store %optr, %res#2 : tensor<64x64x!tt.ptr<f32>, #rt>
    }
    tt.return
  }
}
