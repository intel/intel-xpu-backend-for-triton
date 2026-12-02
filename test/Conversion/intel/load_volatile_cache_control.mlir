// RUN: triton-opt %s -split-input-file --convert-triton-intel-gpu-to-llvm | FileCheck %s

// COM: A volatile load must not hit a stale L1 line (L1 is not coherent across
// COM: Xe-cores), so the plain `llvm.load volatile` carries the per-level
// COM: cache control L1UC_L3C (LSC `.uc.ca`). `cv` keeps its `nontemporal`
// COM: flag (L1UC_L3UC, `.uc.uc`). Non-volatile loads are unchanged.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: volatile_scalar_modifiers
  tt.func public @volatile_scalar_modifiers(%p: !tt.ptr<i64>, %out: !tt.ptr<i64>) {
    // CHECK: llvm.load volatile {{.*}} <alignment = 8> {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> i64
    %v0 = tt.load %p {isVolatile = true} : !tt.ptr<i64>
    tt.store %out, %v0 : !tt.ptr<i64>
    // COM: `ca` asks for L1 caching; volatile wins, as for `cs`.
    // CHECK: llvm.load volatile {{.*}} {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> i64
    %v1 = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>, isVolatile = true} : !tt.ptr<i64>
    tt.store %out, %v1 : !tt.ptr<i64>
    // CHECK: llvm.load volatile {{.*}} {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> i64
    %v2 = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>, isVolatile = true} : !tt.ptr<i64>
    tt.store %out, %v2 : !tt.ptr<i64>
    // CHECK: llvm.load volatile {{.*}} {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> i64
    %v3 = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>, isVolatile = true} : !tt.ptr<i64>
    tt.store %out, %v3 : !tt.ptr<i64>
    // CHECK: llvm.load volatile {{.*}} <alignment = 8, nontemporal> : !llvm.ptr<1> -> i64
    %v4 = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = cv, eviction_policy = evict_normal>, isVolatile = true} : !tt.ptr<i64>
    tt.store %out, %v4 : !tt.ptr<i64>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> i64
    %v5 = tt.load %p : !tt.ptr<i64>
    tt.store %out, %v5 : !tt.ptr<i64>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> i64
    %v6 = tt.load %p {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : !tt.ptr<i64>
    tt.store %out, %v6 : !tt.ptr<i64>
    // CHECK-NOT: DecorationCacheControlINTEL
    // CHECK: llvm.return
    tt.return
  }
}

// -----

// COM: A masked volatile load never takes the predicated path
// COM: (canUsePredicatedInstructions); its branch-guarded plain load is decorated.
// COM: The non-volatile masked load stays predicated with its own cache control.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: volatile_scalar_masked
  tt.func public @volatile_scalar_masked(%p: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %m = arith.cmpi sgt, %n, %c0 : i32
    %z = arith.constant 0.0 : f32
    // CHECK: llvm.cond_br
    // CHECK: llvm.load volatile {{.*}} <alignment = 4> {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> i32
    %v0 = tt.load %p, %m, %z {isVolatile = true} : !tt.ptr<f32>
    tt.store %out, %v0 : !tt.ptr<f32>
    // CHECK: triton_gen.predicated_load {{.*}} {cache_control = Default} : (!llvm.ptr<1>, i1, i32) -> i32
    // CHECK-NOT: DecorationCacheControlINTEL
    // CHECK: llvm.return
    %v1 = tt.load %p, %m, %z : !tt.ptr<f32>
    tt.store %out, %v1 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// COM: Tensor volatile loads take the same vectorized plain-load path. An
// COM: `evict_last` hint (which AnnotateCacheControl may also stamp on a
// COM: volatile load) does not bring back L1 caching.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: volatile_tensor
  tt.func public @volatile_tensor(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %pp = tt.addptr %ps, %r : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %r : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    // CHECK: llvm.load volatile {{.*}} <alignment = 16> {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> vector<4xi32>
    %v1 = tt.load %pp {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>, isVolatile = true} : tensor<64x!tt.ptr<f32>, #blocked>
    tt.store %op, %v1 : tensor<64x!tt.ptr<f32>, #blocked>
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xi32>
    // CHECK-NOT: DecorationCacheControlINTEL
    // CHECK: llvm.return
    %v2 = tt.load %pp : tensor<64x!tt.ptr<f32>, #blocked>
    tt.store %op, %v2 : tensor<64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: A masked tensor volatile load: each branch-guarded vector load is decorated.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_predicated_io} {
  // CHECK-LABEL: volatile_tensor_masked
  tt.func public @volatile_tensor_masked(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c = arith.cmpi sgt, %n, %c0 : i32
    %m = tt.splat %c : i1 -> tensor<64xi1, #blocked>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %pp = tt.addptr %ps, %r : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %r : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    // CHECK-NOT: triton_gen.predicated_load
    // CHECK: llvm.cond_br
    // CHECK-NOT: triton_gen.predicated_load
    // CHECK: llvm.load volatile {{.*}} <alignment = 16> {triton_gen.DecorationCacheControlINTEL = #triton_gen.decoration_cache_control<#triton_gen.load_cache_control<0, Uncached, 0>, #triton_gen.load_cache_control<1, Cached, 0>>} : !llvm.ptr<1> -> vector<4xi32>
    // CHECK-NOT: triton_gen.predicated_load
    // CHECK: llvm.return
    %v = tt.load %pp, %m {isVolatile = true} : tensor<64x!tt.ptr<f32>, #blocked>
    tt.store %op, %v : tensor<64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
