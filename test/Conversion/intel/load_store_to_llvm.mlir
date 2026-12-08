// RUN: env TRITON_INTEL_PREDICATED_LOAD=1 TRITON_INTEL_PREDICATED_STORE=1  triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s

// COM: Baseline 128-bit vectorization — ttig.support_256b_load_store is NOT set on the module. See load_store_256b_to_llvm.mlir for the widened variant.

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: global_load_with_attributes
  tt.func @global_load_with_attributes(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %9 = tt.load %6 {isVolatile = true} : tensor<256x!tt.ptr<f32>, #blocked0>
    %10 = tt.load %6 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    %12 = tt.load %6 {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    %14 = tt.load %6 {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    %16 = tt.load %6 {cachePolicy = #tt.cache_policy<cache_modifier = cv, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    // COM: isVolatile -> L1UC_L3C.
    // CHECK-COUNT-2: llvm.load volatile {{.*}} <alignment = 16> {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> vector<4xi32>
    // COM: `ca` -> L1C_L3C, the hardware default, so no annotation.
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xi32>
    // COM: `cg` -> L1UC_L3C, and `cs` -> L1S_L3C, both keep L3 cached. Neither is
    // COM: expressible as `nontemporal`, a single bit that IGC turns into LSC
    // COM: `.uc.uc` and so bypasses L3 too (#7843). A plain load carries no
    // COM: annotation for them; see getNonTemporalFlag() for why the per-level
    // COM: decoration cannot be used here either.
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xi32>
    // COM: `cs`
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xi32>
    // COM: `cv` -> L1UC_L3UC, which `nontemporal` does express exactly.
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 16, nontemporal> : !llvm.ptr<1> -> vector<4xi32>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: global_store_with_attributes
  tt.func @global_store_with_attributes(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<256xf32, #blocked0>
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    tt.store %6, %cst : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.store %6, %cst {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.store %6, %cst {cachePolicy = #tt.cache_policy<cache_modifier = wb, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.store %6, %cst {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.store %6, %cst {cachePolicy = #tt.cache_policy<cache_modifier = wt, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<f32>, #blocked0>
    // COM: no cache modifier
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 16> : vector<4xi32>, !llvm.ptr<1>
    // COM: `cg` -> L1UC_L3WB, which asks for L3 write-back. `nontemporal` is a
    // COM: single bit that IGC turns into LSC `.uc.uc`, bypassing L3 too, so it
    // COM: cannot express `cg`; a plain store carries no annotation for it.
    // COM: See getNonTemporalFlag().
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 16> : vector<4xi32>, !llvm.ptr<1>
    // COM: `wb` -> L1WB_L3WB; no annotation.
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 16> : vector<4xi32>, !llvm.ptr<1>
    // COM: `cs` -> L1S_L3S, which keeps the line in L3, so `nontemporal` does
    // COM: not express it either. Unannotated, a documented approximation.
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 16> : vector<4xi32>, !llvm.ptr<1>
    // COM: `wt` -> L1WT_L3WT; no annotation.
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 16> : vector<4xi32>, !llvm.ptr<1>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttig.support_predicated_io} {
  tt.func @load_store_cache_pred(%ptr: tensor<1024x!tt.ptr<f32>, #blocked>, %mask: tensor<1024xi1, #blocked>) {
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = L1UC_L3C} : (!llvm.ptr<1>, i1, i32) -> i32
    %val = tt.load %ptr, %mask {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : tensor<1024x!tt.ptr<f32>, #blocked>
    // CHECK: triton_gen.predicated_store {{.*}} {cache_control = L1WT_L3WT} : (!llvm.ptr<1>, i32, i1) -> ()
    tt.store %ptr, %val, %mask {cachePolicy = #tt.cache_policy<cache_modifier = wt, eviction_policy = evict_normal>} : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: `cs` on a load has a cache control of its own (L1 streaming, L3 cached).
// COM: It used to be missing from the load side of tritonToIntelCacheModifier(),
// COM: so this kernel aborted the compiler on `invalid cache modifier for LoadOp`.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: load_cs_predicated
  tt.func @load_cs_predicated(%ptr: tensor<1024x!tt.ptr<f32>, #blocked>, %mask: tensor<1024xi1, #blocked>) {
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = L1S_L3C} : (!llvm.ptr<1>, i1, i32) -> i32
    %val = tt.load %ptr, %mask {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: evict_first without an explicit cache modifier is ignored (Default) on
// COM: the predicated load path (#8109).

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: load_evict_first_predicated
  tt.func @load_evict_first_predicated(%ptr: tensor<1024x!tt.ptr<f32>, #blocked>, %mask: tensor<1024xi1, #blocked>) {
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = Default} : (!llvm.ptr<1>, i1, i32) -> i32
    %val = tt.load %ptr, %mask {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: evict_last without an explicit cache modifier routes to L1C_L3C on the
// COM: predicated load path and stays temporal on the scalar path.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: load_evict_last_predicated
  tt.func @load_evict_last_predicated(%ptr: tensor<1024x!tt.ptr<f32>, #blocked>, %mask: tensor<1024xi1, #blocked>) {
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = L1C_L3C} : (!llvm.ptr<1>, i1, i32) -> i32
    %val = tt.load %ptr, %mask {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: An explicit cache modifier always wins over the eviction policy hint.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: explicit_cache_wins_over_eviction
  tt.func @explicit_cache_wins_over_eviction(%ptr: tensor<1024x!tt.ptr<f32>, #blocked>, %mask: tensor<1024xi1, #blocked>) {
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = L1UC_L3C} : (!llvm.ptr<1>, i1, i32) -> i32
    %val = tt.load %ptr, %mask {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_last>} : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: broadcast_addr_non_broadcast_mask
  tt.func @broadcast_addr_non_broadcast_mask(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked>
    %c16 = arith.constant dense<16> : tensor<32xi32, #blocked>
    %mask = arith.cmpi sge, %range, %c16 : tensor<32xi32, #blocked>
    %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    // The load's address is broadcast (same for every lane) but its mask is
    // not: IGC's `PredicatedLoad` lowering miscompiles exactly this
    // combination, so it is avoided in favor of a branch-guarded load.
    // CHECK-NOT: triton_gen.predicated_load
    // CHECK: llvm.cond_br
    // CHECK: llvm.load
    // CHECK-NOT: triton_gen.predicated_load
    %val = tt.load %ptr, %mask : tensor<32x!tt.ptr<f32>, #blocked>
    // CHECK: triton_gen.predicated_store
    tt.store %ptr, %val, %mask : tensor<32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: broadcast_addr_broadcast_mask
  tt.func @broadcast_addr_broadcast_mask(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %cond: i1) {
    %mask = tt.splat %cond : i1 -> tensor<32xi1, #blocked>
    %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    // CHECK: triton_gen.predicated_load
    %val = tt.load %ptr, %mask : tensor<32x!tt.ptr<f32>, #blocked>
    // CHECK: triton_gen.predicated_store
    tt.store %ptr, %val, %mask : tensor<32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: evict_first on the non-predicated scalar load path deliberately does NOT
// COM: set the `nontemporal` flag on the underlying llvm.load. These loads are
// COM: spatially coalesced across the subgroup; bypassing L1 defeats intra-line
// COM: reuse and roughly doubles memory traffic (regression #7520). The
// COM: predicated path ignores evict_first too (see load_evict_first_predicated).
// COM: Do not re-add nontemporal here.

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: load_evict_first_scalar
  tt.func @load_evict_first_scalar(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %7 = tt.load %6 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<256x!tt.ptr<f32>, #blocked0>
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xi32>
    // CHECK-NOT: nontemporal
    tt.return
  }
}

// -----

// COM: descriptor_load with evict_first is ignored (Default) on the predicated path.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: descriptor_load_evict_first_predicated
  tt.func @descriptor_load_evict_first_predicated(%desc: !tt.tensordesc<128xf32>) {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = Default} : (!llvm.ptr<1>, i1, i32) -> i32
    %val = tt.descriptor_load %desc[%c0_i32] {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : !tt.tensordesc<128xf32> -> tensor<128xf32, #blocked>
    tt.return
  }
}

// -----

// COM: descriptor_load on a target WITHOUT predicated-I/O support falls back to a
// COM: control-flow-guarded plain llvm.load. `cg` (L1UC_L3C) and `cs` (L1S_L3C)
// COM: both keep L3 cached, so neither may set `nontemporal` -- that is a single
// COM: bit which IGC turns into LSC `.uc.uc`, bypassing L3 too (#7843). They
// COM: therefore emit an unannotated load at the hardware default; see
// COM: getNonTemporalFlag(). `cv` (L1UC_L3UC) keeps the flag, which encodes it
// COM: exactly. The faithfully-decorated lowering is the predicated one, covered
// COM: by descriptor_load_cg_predicated below.

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: descriptor_load_cg_scalar
  tt.func @descriptor_load_cg_scalar(%desc: !tt.tensordesc<256xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %val = tt.descriptor_load %desc[%c0_i32] {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : !tt.tensordesc<256xf32> -> tensor<256xf32, #blocked0>
    // CHECK-COUNT-8: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> i32
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: descriptor_load_cs_scalar
  tt.func @descriptor_load_cs_scalar(%desc: !tt.tensordesc<256xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %val = tt.descriptor_load %desc[%c0_i32] {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.tensordesc<256xf32> -> tensor<256xf32, #blocked0>
    // CHECK-COUNT-8: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> i32
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: descriptor_load_cv_scalar
  tt.func @descriptor_load_cv_scalar(%desc: !tt.tensordesc<256xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %val = tt.descriptor_load %desc[%c0_i32] {cachePolicy = #tt.cache_policy<cache_modifier = cv, eviction_policy = evict_normal>} : !tt.tensordesc<256xf32> -> tensor<256xf32, #blocked0>
    // CHECK-COUNT-8: llvm.load {{.*}} <alignment = 4, nontemporal> : !llvm.ptr<1> -> i32
    tt.return
  }
}

// -----

// COM: On a predicated-I/O target (the default since #7867) descriptor_load
// COM: carries its cache modifier faithfully as a per-level
// COM: SPV_INTEL_cache_controls decoration, so `cg` stays L1UC_L3C rather than
// COM: being flattened onto `nontemporal`.

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: descriptor_load_cg_predicated
  tt.func @descriptor_load_cg_predicated(%desc: !tt.tensordesc<256xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %val = tt.descriptor_load %desc[%c0_i32] {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : !tt.tensordesc<256xf32> -> tensor<256xf32, #blocked0>
    // CHECK-COUNT-8: triton_gen.predicated_load {{.*}} {cache_control = L1UC_L3C} : (!llvm.ptr<1>, i1, i32) -> i32
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: descriptor_load_cs_predicated
  tt.func @descriptor_load_cs_predicated(%desc: !tt.tensordesc<256xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %val = tt.descriptor_load %desc[%c0_i32] {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.tensordesc<256xf32> -> tensor<256xf32, #blocked0>
    // CHECK-COUNT-8: triton_gen.predicated_load {{.*}} {cache_control = L1S_L3C} : (!llvm.ptr<1>, i1, i32) -> i32
    tt.return
  }
}

// -----

// COM: A splat integer 'other' is packed into the fallback word of a masked
// COM: vector load. Negative values must be packed from the element bits, not
// COM: from the sign-extended value: i8 -2 is 0xFEFEFEFE in a 32-bit word and
// COM: 0xFEFE in a 16-bit word, i16 -2 is 0xFFFEFFFE.

#b4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
#b2 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: masked_load_negative_other_i8
  tt.func @masked_load_negative_other_i8(%p: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #b4>
    %s = tt.splat %p : !tt.ptr<i8> -> tensor<64x!tt.ptr<i8>, #b4>
    %a = tt.addptr %s, %r : tensor<64x!tt.ptr<i8>, #b4>, tensor<64xi32, #b4>
    %ns = tt.splat %n : i32 -> tensor<64xi32, #b4>
    %m = arith.cmpi slt, %r, %ns : tensor<64xi32, #b4>
    %o = arith.constant dense<-2> : tensor<64xi8, #b4>
    // CHECK: [[OTHER:%.*]] = llvm.mlir.constant(-16843010 : i32) : i32
    // CHECK: triton_gen.predicated_load {{.*}}, [[OTHER]] {{.*}} : (!llvm.ptr<1>, i1, i32) -> i32
    %v = tt.load %a, %m, %o : tensor<64x!tt.ptr<i8>, #b4>
    tt.return
  }

  // CHECK-LABEL: masked_load_negative_other_i16
  tt.func @masked_load_negative_other_i16(%p: !tt.ptr<i16> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #b2>
    %s = tt.splat %p : !tt.ptr<i16> -> tensor<32x!tt.ptr<i16>, #b2>
    %a = tt.addptr %s, %r : tensor<32x!tt.ptr<i16>, #b2>, tensor<32xi32, #b2>
    %ns = tt.splat %n : i32 -> tensor<32xi32, #b2>
    %m = arith.cmpi slt, %r, %ns : tensor<32xi32, #b2>
    %o = arith.constant dense<-2> : tensor<32xi16, #b2>
    // CHECK: [[OTHER:%.*]] = llvm.mlir.constant(-65538 : i32) : i32
    // CHECK: triton_gen.predicated_load {{.*}}, [[OTHER]] {{.*}} : (!llvm.ptr<1>, i1, i32) -> i32
    %v = tt.load %a, %m, %o : tensor<32x!tt.ptr<i16>, #b2>
    tt.return
  }

  // CHECK-LABEL: masked_load_negative_other_i8_vec2
  tt.func @masked_load_negative_other_i8_vec2(%p: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #b2>
    %s = tt.splat %p : !tt.ptr<i8> -> tensor<32x!tt.ptr<i8>, #b2>
    %a = tt.addptr %s, %r : tensor<32x!tt.ptr<i8>, #b2>, tensor<32xi32, #b2>
    %ns = tt.splat %n : i32 -> tensor<32xi32, #b2>
    %m = arith.cmpi slt, %r, %ns : tensor<32xi32, #b2>
    %o = arith.constant dense<-2> : tensor<32xi8, #b2>
    // CHECK: [[OTHER:%.*]] = llvm.mlir.constant(-258 : i16) : i16
    // CHECK: triton_gen.predicated_load {{.*}}, [[OTHER]] {{.*}} : (!llvm.ptr<1>, i1, i16) -> i16
    %v = tt.load %a, %m, %o : tensor<32x!tt.ptr<i8>, #b2>
    tt.return
  }
}
