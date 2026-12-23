// RUN: env TRITON_INTEL_DISABLE_ANNOTATE_CACHE_CONTROL=0 triton-opt %s -split-input-file -tritonintelgpu-annotate-cache-control | FileCheck %s

// COM: Test a — load that does NOT feed a dot gets CG (cache = 2).
// COM: Store is intentionally left untouched.
// COM: See lane_broadcast_slice_blocked1_no_cg and lane_broadcast_slice_blocked2_no_cg
// COM: below for the contrast: encoded loads where the new gate 3b suppresses cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @streaming_load_gets_cg
  tt.func public @streaming_load_gets_cg(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>, %out: tensor<1024x!tt.ptr<f32>, #blocked1d>) {
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %0 = tt.load %ptr : tensor<1024x!tt.ptr<f32>, #blocked1d>
    // CHECK: tt.store
    // CHECK-NOT: cache_modifier = cg
    tt.store %out, %0 : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Regression guard for PR fixing the lane-broadcast false-negative on
// COM: SliceEncodingAttr-derived loads. The parent layout's lane bases lie
// COM: along the sliced-out axis (dim 1), so all 16 lanes load the same
// COM: address — this is broadcast, not streaming. Gate 3b correctly
// COM: suppresses cg annotation.

#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @lane_broadcast_slice_blocked1_no_cg
  tt.func public @lane_broadcast_slice_blocked1_no_cg(%ptr: tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 1, parent = #blocked1}>>) -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %ptr : tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 1, parent = #blocked1}>>
    tt.return %0 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
  }
}

// -----

// COM: Regression guard for PR fixing the lane-broadcast false-negative on
// COM: SliceEncodingAttr-derived loads. The parent layout's lane bases lie
// COM: along the sliced-out axis (dim 1), so 8 of the lanes (3 of 4 lane
// COM: basis vectors) load the same address — this is broadcast, not streaming.
// COM: Gate 3b correctly suppresses cg annotation.

#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @lane_broadcast_slice_blocked2_no_cg
  tt.func public @lane_broadcast_slice_blocked2_no_cg(%ptr: tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 1, parent = #blocked2}>>) -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %ptr : tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 1, parent = #blocked2}>>
    tt.return %0 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
  }
}

// -----

// COM: Test b — dot-operand loads inside scf.for get evict_last.
// COM: warpsPerCTA = [2, 2] gives both A and B warp-broadcast factor 2 (req 2).
// COM: The pointers are loop-invariant function args, so every address-determining
// COM: operand classifies as Invariant at the enclosing loop -> provenTemporalReuse
// COM: returns true (req 3). Both loads promote.
// COM: (warpsPerCTA = [4, 1] would be rejected: the A operand would have broadcast
// COM: factor 1, failing req 2.)

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @gemm_operand_load_evict_last
  tt.func public @gemm_operand_load_evict_last(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a>,
                                               %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b>,
                                               %c_init: tensor<32x32xf32, #dpas>,
                                               %lb: index, %ub: index, %step: index) -> tensor<32x32xf32, #dpas> {
    // CHECK: scf.for
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas> {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a>
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b>
      %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d : tensor<32x32xf32, #dpas>
    }
    tt.return %r : tensor<32x32xf32, #dpas>
  }
}

// -----

// COM: Test c — load with #blocked encoding converted to #dot_a, dot inside
// COM: scf.for. warpsPerCTA = [1, 4] on the blocked encoding, [2, 2] on the
// COM: dpas. Both loads pass req 2 (factor>=2) and req 3 (provenTemporalReuse,
// COM: via Invariant pointer):
// COM:   - %a_blk: blocked tile per warp = sizePerThread × threadsPerWarp
// COM:     = [1, 16]. With warpsPerCTA = [1, 4] the per-CTA tile is
// COM:     [1, 64], which is *wider than the tensor* (32 cols). Two
// COM:     warps wrap onto each column band → broadcast factor 2 on the
// COM:     LinearLayout (a warp basis is all-zero across out-dims).
// COM:     This is real cross-warp reuse, correctly accepted.
// COM:   - %b: dot_b on dpas#warpsPerCTA=[2,2]; warp basis tiling M is
// COM:     all-zero on B's [K, N] axes. Factor 2.
// COM:
// COM: The factor>=2 gate is *layout-driven*: it inspects the LinearLayout
// COM: directly rather than reading warpsPerCTA heuristically, so
// COM: tile-overflow broadcast (warp tile larger than tensor) is detected
// COM: where a naive Wn-only check would miss it.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @blocked_to_dot_via_convert_warp_broadcast_evict_last
  tt.func public @blocked_to_dot_via_convert_warp_broadcast_evict_last(%aptr: tensor<32x32x!tt.ptr<f16>, #blocked>,
                                                                       %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b>,
                                                                       %c_init: tensor<32x32xf32, #dpas>,
                                                                       %lb: index, %ub: index, %step: index) -> tensor<32x32xf32, #dpas> {
    // CHECK: scf.for
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas> {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %a_blk = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #blocked>
      %a = ttg.convert_layout %a_blk : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #dot_a>
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b>
      %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d : tensor<32x32xf32, #dpas>
    }
    tt.return %r : tensor<32x32xf32, #dpas>
  }
}

// -----

// COM: Test d — store of a tt.dot result (GEMM epilogue) stays NONE.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @gemm_epilogue_store_unchanged
  tt.func public @gemm_epilogue_store_unchanged(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a>,
                                                %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b>,
                                                %cptr: tensor<32x32x!tt.ptr<f32>, #dpas>,
                                                %c: tensor<32x32xf32, #dpas>) {
    %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a>
    %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b>
    %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
    // CHECK: tt.store
    // CHECK-NOT: cache_modifier = cg
    tt.store %cptr, %d : tensor<32x32x!tt.ptr<f32>, #dpas>
    tt.return
  }
}

// -----

// COM: Test e — store of non-dot data is NOT annotated (stores are never
// COM: annotated; see pass docs).

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @streaming_store_unchanged
  tt.func public @streaming_store_unchanged(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>,
                                            %val: tensor<1024xf32, #blocked1d>) {
    // CHECK: tt.store
    // CHECK-NOT: cache_modifier = cg
    tt.store %ptr, %val : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Test f — pure-input kernel: arg is only loaded (no store), no atomics.
// COM: Load should still get .cg (regression check: heuristic must not over-skip).

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @pure_input_load_gets_cg
  tt.func public @pure_input_load_gets_cg(%ptr: tensor<32x!tt.ptr<f32>>) -> tensor<32xf32> {
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %0 = tt.load %ptr : tensor<32x!tt.ptr<f32>>
    tt.return %0 : tensor<32xf32>
  }
}

// -----

// COM: Test g — read-write arg: the same arg is loaded (via tt.addptr) AND
// COM: stored to (via tt.addptr). Load must NOT get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @rw_arg_load_unchanged
  tt.func public @rw_arg_load_unchanged(%base: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                        %offs: tensor<32xi32, #blocked1d>,
                                        %val: tensor<32xf32, #blocked1d>) {
    %p0 = tt.addptr %base, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %p0 : tensor<32x!tt.ptr<f32>, #blocked1d>
    %p1 = tt.addptr %base, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %p1, %val : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Test h — atomic kernel: function contains tt.atomic_rmw on one arg;
// COM: a separate arg is only loaded. Cost-model rule: atomics signal complex
// COM: kernels where L1 reuse may matter, so all loads keep default.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @atomic_kernel_load_unchanged
  tt.func public @atomic_kernel_load_unchanged(%in: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                               %acc: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                               %v: tensor<32xf32, #blocked1d>,
                                               %mask: tensor<32xi1, #blocked1d>) -> tensor<32xf32, #blocked1d> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %in : tensor<32x!tt.ptr<f32>, #blocked1d>
    %1 = tt.atomic_rmw fadd, acq_rel, gpu, %acc, %v, %mask : (tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xf32, #blocked1d>, tensor<32xi1, #blocked1d>) -> tensor<32xf32, #blocked1d>
    tt.return %0 : tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test i — RW arg reached through scf.for iter-arg: arg passed as
// COM: scf.for iter_arg, loaded inside the loop, stored-to elsewhere in the
// COM: same function. Load must NOT get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @rw_arg_via_scf_for_unchanged
  tt.func public @rw_arg_via_scf_for_unchanged(%base: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                               %offs: tensor<32xi32, #blocked1d>,
                                               %val: tensor<32xf32, #blocked1d>,
                                               %lb: index, %ub: index, %step: index)
      -> tensor<32xf32> {
    %init = arith.constant dense<0.0> : tensor<32xf32>
    %res = scf.for %i = %lb to %ub step %step iter_args(%p = %base) -> tensor<32x!tt.ptr<f32>, #blocked1d> {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      %0 = tt.load %p : tensor<32x!tt.ptr<f32>, #blocked1d>
      scf.yield %p : tensor<32x!tt.ptr<f32>, #blocked1d>
    }
    %sp = tt.addptr %base, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp, %val : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %init : tensor<32xf32>
  }
}

// -----

// COM: Test j — mixed kernel: no atomics, two args. DW is RW (loaded and
// COM: stored), X is read-only. Load of X gets .cg; load of DW does not.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @mixed_args_selective_cg
  tt.func public @mixed_args_selective_cg(%DW: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                          %X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                          %offs: tensor<32xi32, #blocked1d>,
                                          %val: tensor<32xf32, #blocked1d>) -> (tensor<32xf32, #blocked1d>, tensor<32xf32, #blocked1d>) {
    %pd = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %dw = tt.load %pd : tensor<32x!tt.ptr<f32>, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %x = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    %sp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp, %val : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %dw, %x : tensor<32xf32, #blocked1d>, tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test k — root peeling through tt.splat: scalar-ptr arg is splatted
// COM: and used for both load (via addptr chain) and store (via addptr chain),
// COM: making the root arg RW. Load must NOT get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @rw_arg_via_splat_unchanged
  tt.func public @rw_arg_via_splat_unchanged(%base: !tt.ptr<f32>,
                                             %offs: tensor<32xi32, #blocked1d>,
                                             %val: tensor<32xf32, #blocked1d>) -> tensor<32xf32, #blocked1d> {
    %splat_l = tt.splat %base : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked1d>
    %lp = tt.addptr %splat_l, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %lp : tensor<32x!tt.ptr<f32>, #blocked1d>
    %splat_s = tt.splat %base : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked1d>
    %sp = tt.addptr %splat_s, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp, %val : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test l — user-provided cache modifier on a load is honored as-is.
// COM: The pass must NOT overwrite `ca` with `cg`, even on a pure-input load
// COM: that would otherwise qualify for `.cg` annotation.

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @user_modifier_ca_preserved
  tt.func public @user_modifier_ca_preserved(%ptr: tensor<32x!tt.ptr<f32>>) -> tensor<32xf32> {
    // CHECK: tt.load {{.*}}cache_modifier = ca
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %ptr {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : tensor<32x!tt.ptr<f32>>
    tt.return %0 : tensor<32xf32>
  }
}

// -----

// COM: Test l2 — user-specified eviction policy (evict_first / evict_last)
// COM: must NOT be overridden. Stamping .cg here would take precedence over the
// COM: lowering (evict_last -> L1C_L3C, evict_first -> Default).

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @user_evict_first_preserved
  tt.func public @user_evict_first_preserved(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %ptr {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: Test l3 — evict_last is also honored: pass must not stamp .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @user_evict_last_preserved
  tt.func public @user_evict_last_preserved(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %ptr {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: Test m — forward-flow filter: X is a read-only arg, but its loaded
// COM: value is combined with DW (an RW arg) and stored back to DW. The
// COM: forward-flow filter blocks .cg on the load of X to preserve L1
// COM: locality for the accumulation pattern. (Load of DW is also blocked,
// COM: but by the RW-arg filter.)

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @value_flows_to_rw_store
  tt.func public @value_flows_to_rw_store(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                          %DW: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                          %offs: tensor<32xi32, #blocked1d>) {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %x = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    %lp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %cur = tt.load %lp : tensor<32x!tt.ptr<f32>, #blocked1d>
    %sum = arith.addf %x, %cur : tensor<32xf32, #blocked1d>
    %sp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp, %sum : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Test n — unresolved producer: the load pointer comes from an op the
// COM: pass does not whitelist (arith.select on pointer tensors). Root
// COM: resolution fails, so the load is conservatively skipped.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @unresolved_producer_skipped
  tt.func public @unresolved_producer_skipped(%a: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                             %b: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                             %cond: i1) -> tensor<32xf32, #blocked1d> {
    %p = arith.select %cond, %a, %b : tensor<32x!tt.ptr<f32>, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %p : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test o — unresolved-store exclusion: a store's pointer cannot be
// COM: traced back to a known root (arith.select). Because the pass cannot
// COM: prove which args are written, it excludes every pointer-typed
// COM: entry-block arg, so the load of X (otherwise eligible) must NOT get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @unresolved_store_excludes_loads
  tt.func public @unresolved_store_excludes_loads(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                 %a: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                 %b: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                 %cond: i1,
                                                 %val: tensor<32xf32, #blocked1d>) -> tensor<32xf32, #blocked1d> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    %sp = arith.select %cond, %a, %b : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.store %sp, %val : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test p — forward-flow through scf.if: loaded value from a read-only
// COM: arg passes through an scf.if result and reaches a store on an excluded
// COM: (RW) arg. The filter must follow yields across scf.if, not just scf.for.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @value_flows_through_scf_if
  tt.func public @value_flows_through_scf_if(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                             %DW: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                             %offs: tensor<32xi32, #blocked1d>,
                                             %cond: i1) {
    %cst = arith.constant dense<0.0> : tensor<32xf32, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %x = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    %res = scf.if %cond -> tensor<32xf32, #blocked1d> {
      scf.yield %x : tensor<32xf32, #blocked1d>
    } else {
      scf.yield %cst : tensor<32xf32, #blocked1d>
    }
    %sp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp, %res : tensor<32x!tt.ptr<f32>, #blocked1d>
    // second store on DW makes DW a RW arg so the above store is on an excluded
    // ptr; without this the DW arg would only be stored (write-only), not RW.
    %lp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    %y = tt.load %lp : tensor<32x!tt.ptr<f32>, #blocked1d>
    %sp2 = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp2, %y : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Test q — atomic_cas in the function. The atomic cost-model filter
// COM: treats atomic_cas the same as atomic_rmw: every pointer arg is
// COM: excluded, so the load of a read-only arg X does NOT get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @atomic_cas_kernel_load_unchanged
  tt.func public @atomic_cas_kernel_load_unchanged(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                   %lock: !tt.ptr<i32>,
                                                   %cmp: i32,
                                                   %val: i32) -> tensor<32xf32, #blocked1d> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    %1 = tt.atomic_cas acq_rel, gpu, %lock, %cmp, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %0 : tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test r — scf.while forward flow: a loaded value from a safe arg X is
// COM: threaded through an scf.while before-region arg and after-region yield
// COM: back into the before region, then stored to an RW arg DW. The
// COM: forward-flow filter must propagate through scf.while init, condition,
// COM: and after-region yield so the load of X does NOT get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @value_flows_through_scf_while
  tt.func public @value_flows_through_scf_while(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                %DW: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                %offs: tensor<32xi32, #blocked1d>,
                                                %n: i32) {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %x = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res:2 = scf.while (%iv = %c0, %acc = %x) : (i32, tensor<32xf32, #blocked1d>) -> (i32, tensor<32xf32, #blocked1d>) {
      %cmp = arith.cmpi slt, %iv, %n : i32
      scf.condition(%cmp) %iv, %acc : i32, tensor<32xf32, #blocked1d>
    } do {
    ^bb0(%iv1: i32, %acc1: tensor<32xf32, #blocked1d>):
      %next = arith.addi %iv1, %c1 : i32
      scf.yield %next, %acc1 : i32, tensor<32xf32, #blocked1d>
    }
    // The while's 2nd result carries %x into this store on the RW arg DW.
    %sp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp, %res#1 : tensor<32x!tt.ptr<f32>, #blocked1d>
    // Second load/store on DW makes DW an RW arg for the skip-arg analysis.
    %lp = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    %y = tt.load %lp : tensor<32x!tt.ptr<f32>, #blocked1d>
    %sp2 = tt.addptr %DW, %offs : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    tt.store %sp2, %y : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Test s — dot_op-encoded load whose value is threaded through an scf.while
// COM: before being consumed by tt.dot. The scf.while is incidental — the
// COM: encoding gate already blocks .cg on the load.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @scf_while_feeds_dot_unchanged
  tt.func public @scf_while_feeds_dot_unchanged(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a>,
                                                %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b>,
                                                %c: tensor<32x32xf32, #dpas>,
                                                %n: i32)
      -> tensor<32x32xf32, #dpas> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res:2 = scf.while (%iv = %c0, %acc = %c) : (i32, tensor<32x32xf32, #dpas>) -> (i32, tensor<32x32xf32, #dpas>) {
      %cmp = arith.cmpi slt, %iv, %n : i32
      scf.condition(%cmp) %iv, %acc : i32, tensor<32x32xf32, #dpas>
    } do {
    ^bb0(%iv1: i32, %acc1: tensor<32x32xf32, #dpas>):
      %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b>
      %d = tt.dot %a, %b, %acc1 : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      %next = arith.addi %iv1, %c1 : i32
      scf.yield %next, %d : i32, tensor<32x32xf32, #dpas>
    }
    tt.return %res#1 : tensor<32x32xf32, #dpas>
  }
}

// -----

// COM: Test t — nested slice encodings: load with Slice<Slice<DotOperandEncoding>>
// COM: to exercise the while-loop unwrap in skipForL1Reuse. Two nested SliceEncodingAttr
// COM: layers are unwrapped to reveal the underlying DotOperandEncodingAttr backed by DPAS,
// COM: confirming that .cg annotation is correctly blocked for doubly-sliced dot operands.

#dpas_3d = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 4, 2], repCluster = [1, 1, 1], A = [1, 8, 16], B = [1, 16, 16], C = [1, 8, 16]}>
#dot_a_3d = #ttg.dot_op<{opIdx = 0, parent = #dpas_3d, kWidth = 1}>
#slice_2d = #ttg.slice<{dim = 0, parent = #dot_a_3d}>
#slice_1d = #ttg.slice<{dim = 0, parent = #slice_2d}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @nested_slice_over_dot_operand
  tt.func public @nested_slice_over_dot_operand(%p: tensor<16x!tt.ptr<f16>, #slice_1d>) {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %0 = tt.load %p : tensor<16x!tt.ptr<f16>, #slice_1d>
    tt.return
  }
}

// -----

// COM: Test u — KV-cache decode regression guard (#6809). Pointer is defined
// COM: outside the scf.for: TemporalReuseAnalysis reports Invariant → reuse on
// COM: the enclosing loop. Load must NOT get .cg even though it is read-only
// COM: and does not feed a dot.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @kv_cache_decode_loop_invariant
  tt.func public @kv_cache_decode_loop_invariant(%kv: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                 %out: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                                 %lb: i32, %ub: i32, %step: i32) {
    scf.for %q = %lb to %ub step %step : i32 {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      %v = tt.load %kv : tensor<32x!tt.ptr<f32>, #blocked1d>
      tt.store %out, %v : tensor<32x!tt.ptr<f32>, #blocked1d>
    }
    tt.return
  }
}

// -----

// COM: Test w — pure streaming in a loop: the pointer advances by exactly
// COM: the tile extent (32) per iteration, so successive tiles are disjoint.
// COM: TemporalReuseAnalysis reports Streaming on the enclosing loop → no
// COM: temporal reuse. Load gets .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @streaming_loop_gets_cg
  tt.func public @streaming_loop_gets_cg(%in: !tt.ptr<f32>,
                                         %out: !tt.ptr<f32>,
                                         %lb: i32, %ub: i32) {
    %c32 = arith.constant 32 : i32
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked1d>
    %s = tt.splat %in : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked1d>
    %sout = tt.splat %out : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked1d>
    %p0 = tt.addptr %s, %r : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    %po0 = tt.addptr %sout, %r : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    scf.for %i = %lb to %ub step %c32 : i32 {
      %iv = tt.splat %i : i32 -> tensor<32xi32, #blocked1d>
      %pp = tt.addptr %p0, %iv : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
      %poo = tt.addptr %po0, %iv : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
      // CHECK: tt.load {{.*}}cache_modifier = cg
      %v = tt.load %pp : tensor<32x!tt.ptr<f32>, #blocked1d>
      tt.store %poo, %v : tensor<32x!tt.ptr<f32>, #blocked1d>
    }
    tt.return
  }
}

// -----

// COM: Test x — two read-only loads of the same arg at different offsets:
// COM: they are cache-hint peers of each other (one pointer root)
// COM: but no peer has a write effect, so `aliasesWritingPeer` returns false
// COM: for both. Both loads get .cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @two_readonly_loads_same_arg
  tt.func public @two_readonly_loads_same_arg(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                              %off0: tensor<32xi32, #blocked1d>,
                                              %off1: tensor<32xi32, #blocked1d>)
      -> (tensor<32xf32, #blocked1d>, tensor<32xf32, #blocked1d>) {
    %p0 = tt.addptr %X, %off0 : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    %p1 = tt.addptr %X, %off1 : tensor<32x!tt.ptr<f32>, #blocked1d>, tensor<32xi32, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %a = tt.load %p0 : tensor<32x!tt.ptr<f32>, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %b = tt.load %p1 : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %a, %b : tensor<32xf32, #blocked1d>, tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Test y — scale-operand LinearEncodingAttr load. Regression guard for
// COM: deletion of the use-site `tt.dot_scaled` scan in the old pass: after
// COM: deletion, the ONLY mechanism that keeps `.cg` off the scale load is
// COM: SpatialReuseAnalysis structurally catching the scale encoding's
// COM: warp-invariant basis (zero warp dim in the LinearLayout). If this test
// COM: ever regresses, `BlockScaledDPAStoLinearLayout`'s warp basis for the
// COM: scale encoding is wrong — not the pass.
// COM:
// COM: The `warp = [[0, 0], [0, 0]]` basis below encodes "every warp reads
// COM: the same coordinates": P1 reports cross-subgroup reuse and the load
// COM: is left with the default cache modifier.

#ll_scale = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4]], lane = [[1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 0], [0, 0]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @scale_encoding_load_unchanged
  tt.func public @scale_encoding_load_unchanged(%sptr: tensor<16x8x!tt.ptr<i8>, #ll_scale>)
      -> tensor<16x8xi8, #ll_scale> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %s = tt.load %sptr : tensor<16x8x!tt.ptr<i8>, #ll_scale>
    tt.return %s : tensor<16x8xi8, #ll_scale>
  }
}

// -----

// COM: Test h — known cross-subgroup reuse on a load that does NOT
// COM: reach a tt.dot. shouldUseEvictLast rejects (requirement 3).
// COM: Gate 3 still suppresses .cg.

#blocked2d_h = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @known_reuse_no_dot_consumer
  tt.func public @known_reuse_no_dot_consumer(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked2d_h>,
                                              %out: tensor<32x32x!tt.ptr<f32>, #blocked2d_h>) {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    // CHECK-NOT: eviction_policy = evict_last
    %0 = tt.load %ptr : tensor<32x32x!tt.ptr<f32>, #blocked2d_h>
    tt.store %out, %0 : tensor<32x32x!tt.ptr<f32>, #blocked2d_h>
    tt.return
  }
}

// -----

// COM: Test i — temporal-only proof, no spatial proof, dot-fed.
// COM: shouldUseEvictLast rejects (requirement 1: spatial-only).
// COM: Documents the conservative scope of the first land.

#blocked2d_i = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 4], warpsPerCTA = [2, 2], order = [1, 0]}>
#dpas_i = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a_i = #ttg.dot_op<{opIdx = 0, parent = #dpas_i, kWidth = 1}>
#dot_b_i = #ttg.dot_op<{opIdx = 1, parent = #dpas_i, kWidth = 2}>
// COM: B operand is passed as a function arg (not loaded inside the loop) so
// COM: the only in-loop load is the temporal-only candidate. Operand-B loads
// COM: with parent dpas warpsPerCTA=[4,1] would otherwise have spatial known
// COM: reuse on N and get evict_last, which is correct behavior but would
// COM: confuse FileCheck-NOT scoping inside the loop body.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @temporal_only_dot_load_no_promote
  tt.func public @temporal_only_dot_load_no_promote(%aptr: tensor<32x32x!tt.ptr<f16>, #blocked2d_i>,
                                                    %b: tensor<32x32xf16, #dot_b_i>,
                                                    %c_init: tensor<32x32xf32, #dpas_i>,
                                                    %lb: index, %ub: index, %step: index) -> tensor<32x32xf32, #dpas_i> {
    %result = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas_i> {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-NOT: eviction_policy = evict_last
      %a_blk = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #blocked2d_i>
      %a = ttg.convert_layout %a_blk : tensor<32x32xf16, #blocked2d_i> -> tensor<32x32xf16, #dot_a_i>
      %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a_i> * tensor<32x32xf16, #dot_b_i> -> tensor<32x32xf32, #dpas_i>
      scf.yield %d : tensor<32x32xf32, #dpas_i>
    }
    tt.return %result : tensor<32x32xf32, #dpas_i>
  }
}

// -----

// COM: Test j — budget overflow: first dot-fed load fits, second
// COM: exceeds the per-loop running total. First gets evict_last,
// COM: second stays at default (Gate 3 still suppresses .cg).
// COM: warpsPerCTA = [2, 2]: both A and B operands have factor 2, so both
// COM: pass the new factor>=2 gate. The budget gate is what decides which
// COM: gets evict_last (account-as-you-go: A admitted, B exceeds).

#dpas_j = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a_j = #ttg.dot_op<{opIdx = 0, parent = #dpas_j, kWidth = 1}>
#dot_b_j = #ttg.dot_op<{opIdx = 1, parent = #dpas_j, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @budget_overflow_first_fits_second_doesnt
  tt.func public @budget_overflow_first_fits_second_doesnt(%aptr: tensor<128x128x!tt.ptr<f16>, #dot_a_j>,
                                                           %bptr: tensor<128x128x!tt.ptr<f16>, #dot_b_j>,
                                                           %c_init: tensor<128x128xf32, #dpas_j>,
                                                           %lb: index, %ub: index, %step: index) -> tensor<128x128xf32, #dpas_j> {
    // CHECK: scf.for
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<128x128xf32, #dpas_j> {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %a = tt.load %aptr : tensor<128x128x!tt.ptr<f16>, #dot_a_j>
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-NOT: eviction_policy = evict_last
      %b = tt.load %bptr : tensor<128x128x!tt.ptr<f16>, #dot_b_j>
      %d = tt.dot %a, %b, %c : tensor<128x128xf16, #dot_a_j> * tensor<128x128xf16, #dot_b_j> -> tensor<128x128xf32, #dpas_j>
      scf.yield %d : tensor<128x128xf32, #dpas_j>
    }
    tt.return %r : tensor<128x128xf32, #dpas_j>
  }
}

// -----

// COM: Test k — single tile exceeds per-load budget cap. Rejected.

#dpas_k = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a_k = #ttg.dot_op<{opIdx = 0, parent = #dpas_k, kWidth = 1}>
#dot_b_k = #ttg.dot_op<{opIdx = 1, parent = #dpas_k, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @per_load_budget_exceeded
  tt.func public @per_load_budget_exceeded(%aptr: tensor<128x256x!tt.ptr<f16>, #dot_a_k>,
                                           %bptr: tensor<256x128x!tt.ptr<f16>, #dot_b_k>,
                                           %c: tensor<128x128xf32, #dpas_k>) -> tensor<128x128xf32, #dpas_k> {
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    // CHECK-NOT: eviction_policy = evict_last
    %a = tt.load %aptr : tensor<128x256x!tt.ptr<f16>, #dot_a_k>
    %b = tt.load %bptr : tensor<256x128x!tt.ptr<f16>, #dot_b_k>
    %d = tt.dot %a, %b, %c : tensor<128x256xf16, #dot_a_k> * tensor<256x128xf16, #dot_b_k> -> tensor<128x128xf32, #dpas_k>
    tt.return %d : tensor<128x128xf32, #dpas_k>
  }
}

// -----

// COM: Test l — `ttig.prefetch` on the same pointer as a dot-fed load must
// COM: NOT block evict_last promotion. ttig.prefetch declares
// COM: `MemWrite<L2Cache>` purely to keep the optimizer from CSE/DCE-ing it;
// COM: it does not mutate observable memory. Treating it as a writing peer
// COM: (the prior bug) blocked Phase 2 promotion in the canonical Pipeline
// COM: shape: pre-prefetch + in-loop prefetch + load on the same pointer.

// COM: warpsPerCTA = [2, 2]: both operands have factor 2, satisfying the
// COM: factor>=2 gate. (warpsPerCTA = [4, 1] would reject the A operand.)

#dpas_l = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a_l = #ttg.dot_op<{opIdx = 0, parent = #dpas_l, kWidth = 1}>
#dot_b_l = #ttg.dot_op<{opIdx = 1, parent = #dpas_l, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @prefetch_same_ptr_does_not_block_evict_last
  tt.func public @prefetch_same_ptr_does_not_block_evict_last(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a_l>,
                                                              %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b_l>,
                                                              %c_init: tensor<32x32xf32, #dpas_l>,
                                                              %lb: index, %ub: index, %step: index) -> tensor<32x32xf32, #dpas_l> {
    ttig.prefetch %aptr {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : tensor<32x32x!tt.ptr<f16>, #dot_a_l>
    ttig.prefetch %bptr {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : tensor<32x32x!tt.ptr<f16>, #dot_b_l>
    // CHECK: scf.for
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas_l> {
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a_l>
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b_l>
      %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a_l> * tensor<32x32xf16, #dot_b_l> -> tensor<32x32xf32, #dpas_l>
      scf.yield %d : tensor<32x32xf32, #dpas_l>
    }
    tt.return %r : tensor<32x32xf32, #dpas_l>
  }
}

// -----

// COM: Test m — Phase 3 broadcast-factor gate. With warpsPerCTA = [4, 1]
// COM: (Wm = 4, Wn = 1), the A operand is loaded into a [M, K] tile that
// COM: warps strictly partition by M (no warp shares any row of A). Even
// COM: though the K axis is "warp-invariant" structurally, the broadcast
// COM: factor is 1 — no real cross-warp reuse — and the new gate must
// COM: REJECT promotion. The B operand has factor 4 (warp basis tiles M
// COM: which doesn't appear on B) and is correctly promoted. This is the
// COM: canonical V.5b over-promotion case.

#dpas_m = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [4, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a_m = #ttg.dot_op<{opIdx = 0, parent = #dpas_m, kWidth = 1}>
#dot_b_m = #ttg.dot_op<{opIdx = 1, parent = #dpas_m, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @factor_one_rejects_evict_last_factor_n_accepts
  tt.func public @factor_one_rejects_evict_last_factor_n_accepts(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a_m>,
                                                                 %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b_m>,
                                                                 %c_init: tensor<32x32xf32, #dpas_m>,
                                                                 %lb: index, %ub: index, %step: index) -> tensor<32x32xf32, #dpas_m> {
    // CHECK: scf.for
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas_m> {
      // A operand: factor = 1 → rejected. Reuse-suspected branch returns
      // false → no annotation set; load stays at default cache + default eviction.
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-NOT: eviction_policy = evict_last
      %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a_m>
      // B operand: factor = 4 → accepted, promoted to evict_last.
      // CHECK: tt.load
      // CHECK-NOT: cache_modifier = cg
      // CHECK-SAME: eviction_policy = evict_last
      %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b_m>
      %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a_m> * tensor<32x32xf16, #dot_b_m> -> tensor<32x32xf32, #dpas_m>
      scf.yield %d : tensor<32x32xf32, #dpas_m>
    }
    tt.return %r : tensor<32x32xf32, #dpas_m>
  }
}

// -----

// COM: Single-warp streaming load must still get CG. With one warp the
// COM: LinearLayout's warp in-dim has no bases, so there is no other warp to
// COM: share lines with; a degenerate "every axis is warp-invariant" answer
// COM: must not be mistaken for cross-subgroup reuse.

#blocked1d_1w = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @single_warp_streaming_load_gets_cg
  tt.func public @single_warp_streaming_load_gets_cg(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d_1w>, %out: tensor<1024x!tt.ptr<f32>, #blocked1d_1w>) {
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %0 = tt.load %ptr : tensor<1024x!tt.ptr<f32>, #blocked1d_1w>
    // CHECK: tt.store
    // CHECK-NOT: cache_modifier = cg
    tt.store %out, %0 : tensor<1024x!tt.ptr<f32>, #blocked1d_1w>
    tt.return
  }
}

// -----

// COM: The single-warp rule is layout-independent: single-warp GEMM operand
// COM: loads have no other warp to share their tiles with, so without temporal
// COM: reuse they get CG like any other load.

#dpas_1w = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [1, 1], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a_1w = #ttg.dot_op<{opIdx = 0, parent = #dpas_1w, kWidth = 1}>
#dot_b_1w = #ttg.dot_op<{opIdx = 1, parent = #dpas_1w, kWidth = 2}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @single_warp_dot_operand_load_gets_cg
  tt.func public @single_warp_dot_operand_load_gets_cg(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a_1w>,
                                                    %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b_1w>,
                                                    %c: tensor<32x32xf32, #dpas_1w>) -> tensor<32x32xf32, #dpas_1w> {
    // CHECK: tt.load {{.*}}cache_modifier = cg
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a_1w>
    %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b_1w>
    %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a_1w> * tensor<32x32xf16, #dot_b_1w> -> tensor<32x32xf32, #dpas_1w>
    tt.return %d : tensor<32x32xf32, #dpas_1w>
  }
}

// -----

// COM: Gather gate. The table load's offset is computed from a tensor the
// COM: kernel loaded (`table[idx[i] / 64]`), so its reuse is data-dependent and
// COM: invisible to the reuse analyses: a small table can be hit by every lane.
// COM: The load must keep the default policy instead of falling through to
// COM: `.cg`. The index load itself is a plain streaming load and still gets `.cg`.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @gather_via_loaded_indices_no_cg
  tt.func public @gather_via_loaded_indices_no_cg(%idx: !tt.ptr<i32>, %table: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %c64 = arith.constant dense<64> : tensor<1024xi32, #blocked1d>
    %r = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked1d>
    %si = tt.splat %idx : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>, #blocked1d>
    %pi = tt.addptr %si, %r : tensor<1024x!tt.ptr<i32>, #blocked1d>, tensor<1024xi32, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %tok = tt.load %pi : tensor<1024x!tt.ptr<i32>, #blocked1d>
    %blk = arith.divsi %tok, %c64 : tensor<1024xi32, #blocked1d>
    %st = tt.splat %table : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>, #blocked1d>
    %pt = tt.addptr %st, %blk : tensor<1024x!tt.ptr<i32>, #blocked1d>, tensor<1024xi32, #blocked1d>
    // CHECK: tt.load
    // CHECK-NOT: cache_modifier = cg
    %v = tt.load %pt : tensor<1024x!tt.ptr<i32>, #blocked1d>
    %so = tt.splat %out : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>, #blocked1d>
    %po = tt.addptr %so, %r : tensor<1024x!tt.ptr<i32>, #blocked1d>, tensor<1024xi32, #blocked1d>
    // CHECK: tt.store
    tt.store %po, %v : tensor<1024x!tt.ptr<i32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Gather gate must not over-trigger: a base offset read by a *scalar*
// COM: load (e.g. a variable-length kernel's per-sequence start) is uniform across the
// COM: tile, so the tile address stays structured and the streaming load
// COM: still gets `.cg`.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @scalar_loaded_offset_streaming_gets_cg
  tt.func public @scalar_loaded_offset_streaming_gets_cg(%seqstart: !tt.ptr<i32>, %in: !tt.ptr<f32>, %out: tensor<1024x!tt.ptr<f32>, #blocked1d>) {
    %start = tt.load %seqstart : !tt.ptr<i32>
    %r = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked1d>
    %base = tt.addptr %in, %start : !tt.ptr<f32>, i32
    %s = tt.splat %base : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked1d>
    %p = tt.addptr %s, %r : tensor<1024x!tt.ptr<f32>, #blocked1d>, tensor<1024xi32, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %v = tt.load %p : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.store %out, %v : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Gather gate must not over-trigger on a tensor read reduced to a scalar
// COM: (e.g. a `tl.sum` over loaded lengths used as a base offset): the scalar
// COM: is uniform across the tile, so the streaming load still gets `.cg`.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @reduced_loaded_offset_streaming_gets_cg
  tt.func public @reduced_loaded_offset_streaming_gets_cg(%lens: tensor<1024x!tt.ptr<i32>, #blocked1d>, %in: !tt.ptr<f32>, %out: tensor<1024x!tt.ptr<f32>, #blocked1d>) {
    %l = tt.load %lens : tensor<1024x!tt.ptr<i32>, #blocked1d>
    %sum = "tt.reduce"(%l) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<1024xi32, #blocked1d>) -> i32
    %base = tt.addptr %in, %sum : !tt.ptr<f32>, i32
    %r = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked1d>
    %sb = tt.splat %base : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked1d>
    %p = tt.addptr %sb, %r : tensor<1024x!tt.ptr<f32>, #blocked1d>, tensor<1024xi32, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %v = tt.load %p : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.store %out, %v : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
}

// -----

// COM: Loads through two distinct args and no write: the args may alias each
// COM: other, but neither load has a writing peer, so both keep `.cg`.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @two_readonly_args_get_cg
  tt.func public @two_readonly_args_get_cg(%X: tensor<32x!tt.ptr<f32>, #blocked1d>,
                                           %Y: tensor<32x!tt.ptr<f32>, #blocked1d>) -> (tensor<32xf32, #blocked1d>, tensor<32xf32, #blocked1d>) {
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %x = tt.load %X : tensor<32x!tt.ptr<f32>, #blocked1d>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %y = tt.load %Y : tensor<32x!tt.ptr<f32>, #blocked1d>
    tt.return %x, %y : tensor<32xf32, #blocked1d>, tensor<32xf32, #blocked1d>
  }
}

// -----

// COM: Dot operand loads through %aptr and %bptr, and a store through %cptr in
// COM: the same loop. The alias gate is the distinct-arguments heuristic: a
// COM: store through another argument does not block, so both loads get
// COM: evict_last.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @dot_loads_store_other_arg_in_loop
  tt.func public @dot_loads_store_other_arg_in_loop(%aptr: tensor<32x32x!tt.ptr<f16>, #dot_a>,
                                                    %bptr: tensor<32x32x!tt.ptr<f16>, #dot_b>,
                                                    %cptr: tensor<32x32x!tt.ptr<f32>, #dpas>,
                                                    %c_init: tensor<32x32xf32, #dpas>,
                                                    %lb: index, %ub: index, %step: index) {
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas> {
      // CHECK: tt.load {{.*}}eviction_policy = evict_last
      // CHECK: tt.load {{.*}}eviction_policy = evict_last
      // CHECK: tt.dot
      %a = tt.load %aptr : tensor<32x32x!tt.ptr<f16>, #dot_a>
      %b = tt.load %bptr : tensor<32x32x!tt.ptr<f16>, #dot_b>
      %d = tt.dot %a, %b, %c : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      tt.store %cptr, %d : tensor<32x32x!tt.ptr<f32>, #dpas>
      scf.yield %d : tensor<32x32xf32, #dpas>
    }
    tt.return
  }
}

// -----

// COM: Descriptor dot operand loads with no write in the function get
// COM: evict_last (contrast for the next case).

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @descriptor_dot_loads_evict_last
  tt.func public @descriptor_dot_loads_evict_last(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>,
                                                  %c_init: tensor<32x32xf32, #dpas>,
                                                  %lb: index, %ub: index, %step: index) -> tensor<32x32xf32, #dpas> {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %da = tt.make_tensor_descriptor %a, [%c32_i32, %c32_i32], [%c32_i64, %c1_i64] : <f16>, <32x32xf16>
    %db = tt.make_tensor_descriptor %b, [%c32_i32, %c32_i32], [%c32_i64, %c1_i64] : <f16>, <32x32xf16>
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas> {
      // CHECK: tt.descriptor_load {{.*}}eviction_policy = evict_last
      // CHECK: tt.descriptor_load {{.*}}eviction_policy = evict_last
      %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16, #dot_a>
      %tb = tt.descriptor_load %db[%c0_i32, %c0_i32] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16, #dot_b>
      %d = tt.dot %ta, %tb, %c : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d : tensor<32x32xf32, #dpas>
    }
    tt.return %r : tensor<32x32xf32, #dpas>
  }
}

// -----

// COM: As above plus a GEMM epilogue descriptor store through %out after the
// COM: loop. The alias gate is the distinct-arguments heuristic: a store
// COM: through another argument does not block, so both loads get evict_last.

#dpas = #ttig.dpas<{repeatCount = 8, systolicDepth = 8, executionSize = 16, opsPerChan = 2, threadsPerWarp = 16, warpsPerCTA = [2, 2], repCluster = [1, 1], A = [8, 16], B = [16, 16], C = [8, 16]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #dpas, kWidth = 1}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #dpas, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @descriptor_dot_loads_store_other_arg
  tt.func public @descriptor_dot_loads_store_other_arg(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %out: !tt.ptr<f32>,
                                                       %c_init: tensor<32x32xf32, #dpas>,
                                                       %lb: index, %ub: index, %step: index) {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %da = tt.make_tensor_descriptor %a, [%c32_i32, %c32_i32], [%c32_i64, %c1_i64] : <f16>, <32x32xf16>
    %db = tt.make_tensor_descriptor %b, [%c32_i32, %c32_i32], [%c32_i64, %c1_i64] : <f16>, <32x32xf16>
    %dc = tt.make_tensor_descriptor %out, [%c32_i32, %c32_i32], [%c32_i64, %c1_i64] : <f32>, <32x32xf32>
    %r = scf.for %i = %lb to %ub step %step iter_args(%c = %c_init) -> tensor<32x32xf32, #dpas> {
      // CHECK: tt.descriptor_load {{.*}}eviction_policy = evict_last
      // CHECK: tt.descriptor_load {{.*}}eviction_policy = evict_last
      // CHECK: tt.dot
      %ta = tt.descriptor_load %da[%c0_i32, %c0_i32] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16, #dot_a>
      %tb = tt.descriptor_load %db[%c0_i32, %c0_i32] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16, #dot_b>
      %d = tt.dot %ta, %tb, %c : tensor<32x32xf16, #dot_a> * tensor<32x32xf16, #dot_b> -> tensor<32x32xf32, #dpas>
      scf.yield %d : tensor<32x32xf32, #dpas>
    }
    tt.descriptor_store %dc[%c0_i32, %c0_i32], %r : !tt.tensordesc<32x32xf32>, tensor<32x32xf32, #dpas>
    tt.return
  }
}

// -----

// COM: Impure inline asm declares a write that names no operand. Its only
// COM: pointer operand is %b, but it also receives %a's address as an i64, so
// COM: it is a writing peer of the load of %a: no hint.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @impure_asm_with_escaped_address_blocks_cg
  tt.func public @impure_asm_with_escaped_address_blocks_cg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %b: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    %ia = tt.ptr_to_int %a : tensor<1024x!tt.ptr<f32>, #blocked1d> -> tensor<1024xi64, #blocked1d>
    %r = tt.elementwise_inline_asm "st.global.b32 [$2], 0;" {constraints = "=r,l,l", packed_element = 1 : i32, pure = false} %b, %ia : tensor<1024x!tt.ptr<f32>, #blocked1d>, tensor<1024xi64, #blocked1d> -> tensor<1024xi32, #blocked1d>
    // CHECK: tt.load %arg0 :
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %v : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: Contrast: the same asm with no pointer operand is a peer of every op.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @impure_asm_without_pointer_blocks_cg
  tt.func public @impure_asm_without_pointer_blocks_cg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %b: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    %ia = tt.ptr_to_int %a : tensor<1024x!tt.ptr<f32>, #blocked1d> -> tensor<1024xi64, #blocked1d>
    %r = tt.elementwise_inline_asm "st.global.b32 [$1], 0;" {constraints = "=r,l", packed_element = 1 : i32, pure = false} %ia : tensor<1024xi64, #blocked1d> -> tensor<1024xi32, #blocked1d>
    // CHECK: tt.load %arg0 :
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %v : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: The same asm with two pointer operands: its effects name no operand
// COM: either, so it is a peer of every op too.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @impure_asm_with_two_pointers_blocks_cg
  tt.func public @impure_asm_with_two_pointers_blocks_cg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %b: tensor<1024x!tt.ptr<f32>, #blocked1d>, %c: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    %r = tt.elementwise_inline_asm "st.global.b32 [$1], 0;" {constraints = "=r,l,l", packed_element = 1 : i32, pure = false} %b, %c : tensor<1024x!tt.ptr<f32>, #blocked1d>, tensor<1024x!tt.ptr<f32>, #blocked1d> -> tensor<1024xi32, #blocked1d>
    // CHECK: tt.load %arg0 :
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %v : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: Impure tt.extern_elementwise declares a write that names no operand:
// COM: like the asm above, it blocks the hint on the load of %a.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @impure_extern_with_escaped_address_blocks_cg
  tt.func public @impure_extern_with_escaped_address_blocks_cg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %b: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    %ia = tt.ptr_to_int %a : tensor<1024x!tt.ptr<f32>, #blocked1d> -> tensor<1024xi64, #blocked1d>
    %r = tt.extern_elementwise %b, %ia {libname = "", libpath = "", pure = false, symbol = "writer"} : (tensor<1024x!tt.ptr<f32>, #blocked1d>, tensor<1024xi64, #blocked1d>) -> tensor<1024xi32, #blocked1d>
    // CHECK: tt.load %arg0 :
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %v : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: A volatile load declares a write that names no operand, but it writes
// COM: nothing: under the distinct-arguments heuristic it is not a peer of the
// COM: load of %a, which keeps its hint. The volatile load itself gets none.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @volatile_load_keeps_cg_on_other_arg
  tt.func public @volatile_load_keeps_cg_on_other_arg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %b: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> (tensor<1024xf32, #blocked1d>, tensor<1024xf32, #blocked1d>) {
    // CHECK: tt.load %arg1 {isVolatile = true} :
    %u = tt.load %b {isVolatile = true} : tensor<1024x!tt.ptr<f32>, #blocked1d>
    // CHECK: tt.load %arg0 {{.*}}cache_modifier = cg
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %u, %v : tensor<1024xf32, #blocked1d>, tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: A tt.descriptor_store through a descriptor built on %pb resolves to
// COM: %pb: distinct from %a, so under the distinct-arguments heuristic it
// COM: does not block the hint on the load of %a.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#blocked2d = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @descriptor_store_other_arg_keeps_cg
  tt.func public @descriptor_store_other_arg_keeps_cg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %pb: !tt.ptr<f16>, %w: tensor<32x32xf16, #blocked2d>) -> tensor<1024xf32, #blocked1d> {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %c32_i64 = arith.constant 32 : i64
    %c1_i64 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %pb, [%c32, %c32], [%c32_i64, %c1_i64] : <f16>, <32x32xf16>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.descriptor_store %d[%c0, %c0], %w : !tt.tensordesc<32x32xf16>, tensor<32x32xf16, #blocked2d>
    tt.return %v : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: The same with a ttig.descriptor_scatter through %pb.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#blocked2d = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked2d}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @ttig_descriptor_scatter_other_arg_keeps_cg
  tt.func public @ttig_descriptor_scatter_other_arg_keeps_cg(%a: tensor<1024x!tt.ptr<f32>, #blocked1d>, %pb: !tt.ptr<f16>, %xo: tensor<32xi32, #slice>, %w: tensor<32x32xf16, #blocked2d>) -> tensor<1024xf32, #blocked1d> {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %c32_i64 = arith.constant 32 : i64
    %c1_i64 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %pb, [%c32, %c32], [%c32_i64, %c1_i64] : <f16>, <1x32xf16>
    // CHECK: tt.load {{.*}}cache_modifier = cg
    %v = tt.load %a : tensor<1024x!tt.ptr<f32>, #blocked1d>
    ttig.descriptor_scatter %d[%xo, %c0], %w : !tt.tensordesc<1x32xf16>, tensor<32xi32, #slice>, i32, tensor<32x32xf16, #blocked2d>
    tt.return %v : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: The lowering ignores the cache hint of a volatile load (always the
// COM: plain path with L1UC_L3C), so the load keeps the default policy.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @volatile_load_keeps_default
  tt.func public @volatile_load_keeps_default(%b: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    // CHECK: tt.load %arg0 {isVolatile = true} :
    %u = tt.load %b {isVolatile = true} : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %u : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: A noinline callee stores through the argument the caller loads. A
// COM: tt.call is a writing peer of the ops sharing a root with its pointer
// COM: operands: no hint.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func private @writer(%p: tensor<1024x!tt.ptr<f32>, #blocked1d>) attributes {noinline = true} {
    %one = arith.constant dense<1.0> : tensor<1024xf32, #blocked1d>
    tt.store %p, %one : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
  // CHECK-LABEL: @acc_call_writes_same_arg
  tt.func public @acc_call_writes_same_arg(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    tt.call @writer(%ptr) : (tensor<1024x!tt.ptr<f32>, #blocked1d>) -> ()
    // CHECK: tt.load %arg0 :
    %0 = tt.load %ptr : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: The callee stores through another argument than the one the caller
// COM: loads. The call shares no root with the load: the load keeps cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func private @writer(%p: tensor<1024x!tt.ptr<f32>, #blocked1d>) attributes {noinline = true} {
    %one = arith.constant dense<1.0> : tensor<1024xf32, #blocked1d>
    tt.store %p, %one : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return
  }
  // CHECK-LABEL: @acc_call_writes_other_arg
  tt.func public @acc_call_writes_other_arg(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>, %out: tensor<1024x!tt.ptr<f32>, #blocked1d>) -> tensor<1024xf32, #blocked1d> {
    tt.call @writer(%out) : (tensor<1024x!tt.ptr<f32>, #blocked1d>) -> ()
    // CHECK: tt.load %arg0 {{.*}}cache_modifier = cg
    %0 = tt.load %ptr : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<1024xf32, #blocked1d>
  }
}

// -----

// COM: The call gets a descriptor of another argument: its pointer is the
// COM: descriptor's base, which shares no root with the load: the load keeps cg.

#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  tt.func private @desc_writer(%d: !tt.tensordesc<1024xf32>) attributes {noinline = true} {
    %c0_i32 = arith.constant 0 : i32
    %one = arith.constant dense<1.0> : tensor<1024xf32, #blocked1d>
    tt.descriptor_store %d[%c0_i32], %one : !tt.tensordesc<1024xf32>, tensor<1024xf32, #blocked1d>
    tt.return
  }
  // CHECK-LABEL: @acc_call_writes_other_arg_desc
  tt.func public @acc_call_writes_other_arg_desc(%ptr: tensor<1024x!tt.ptr<f32>, #blocked1d>, %out: !tt.ptr<f32>, %n: i32) -> tensor<1024xf32, #blocked1d> {
    %c1_i64 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %out, [%n], [%c1_i64] : <f32>, <1024xf32>
    tt.call @desc_writer(%desc) : (!tt.tensordesc<1024xf32>) -> ()
    // CHECK: tt.load %arg0 {{.*}}cache_modifier = cg
    %0 = tt.load %ptr : tensor<1024x!tt.ptr<f32>, #blocked1d>
    tt.return %0 : tensor<1024xf32, #blocked1d>
  }
}
