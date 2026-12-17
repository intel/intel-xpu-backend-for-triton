// RUN: triton-opt %s -split-input-file -tritongpu-coalesce -tritonintelgpu-share-descriptor-vector-width | FileCheck %s
// RUN: triton-opt %s -split-input-file -tritongpu-coalesce -tritonintelgpu-share-descriptor-vector-width -tritonintelgpu-remove-layout-conversions -tritonintelgpu-materialize-block-pointer -tritonintelgpu-remove-layout-conversions | FileCheck %s --check-prefix=E2E
// RUN: triton-opt %s -split-input-file -tritongpu-coalesce -tritonintelgpu-share-descriptor-vector-width="max-origins=1" | FileCheck %s --check-prefix=BOUND

// COM: #9082: a scale load meeting the decoded tile at a pointwise op gets its layout.
// COM: The f32 store's width 4 does not override the tile's 16: the widest width wins.
// COM: E2E: the second RLC then keeps the tile's block load at [1, 16].
// CHECK-DAG: #[[$NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
// CHECK-DAG: #[[$WIDE:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 2], warpsPerCTA = [8, 1], order = [1, 0]}>
// E2E: #[[$E2E_WIDE:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 2], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @widen_scale_load
  // E2E-LABEL: @widen_scale_load
  tt.func public @widen_scale_load(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %pitch: i64 {tt.divisibility = 16 : i32}, %out: !tt.tensordesc<128x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<32> : tensor<128x1xi32, #blocked>
    %desc = tt.make_tensor_descriptor %arg0, [%c128_i32, %c32_i32], [%pitch, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<128x32xi8>
    // CHECK: %[[TILE:.*]] = tt.descriptor_load {{.*}} -> tensor<128x32xi8, #[[$WIDE]]>
    // CHECK-NEXT: %[[TILE_N:.*]] = ttg.convert_layout %[[TILE]] : tensor<128x32xi8, #[[$WIDE]]> -> tensor<128x32xi8, #[[$NARROW]]>
    // CHECK-NEXT: %[[TILE_F:.*]] = arith.uitofp %[[TILE_N]]
    // E2E: tt.descriptor_load {{.*}} {ttig.block_io = "row_major"{{.*}} -> tensor<128x32xi8, #[[$E2E_WIDE]]>
    %tile = tt.descriptor_load %desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %tile_f = arith.uitofp %tile : tensor<128x32xi8, #blocked> to tensor<128x32xf32, #blocked>
    %rows = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rows_2d = tt.expand_dims %rows {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %offs = arith.muli %rows_2d, %cst : tensor<128x1xi32, #blocked>
    %base = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x1x!tt.ptr<i8>, #blocked>
    %row_ptrs = tt.addptr %base, %offs : tensor<128x1x!tt.ptr<i8>, #blocked>, tensor<128x1xi32, #blocked>
    // CHECK: %[[PTRS:.*]] = tt.broadcast
    // CHECK-NEXT: %[[PTRS_C:.*]] = ttg.convert_layout %[[PTRS]] : tensor<128x32x!tt.ptr<i8>, #[[$NARROW]]> -> tensor<128x32x!tt.ptr<i8>, #[[$NARROW]]>
    // CHECK-NEXT: %[[PTRS_W:.*]] = ttg.convert_layout %[[PTRS_C]] : tensor<128x32x!tt.ptr<i8>, #[[$NARROW]]> -> tensor<128x32x!tt.ptr<i8>, #[[$WIDE]]>
    // CHECK-NEXT: %[[SCALE:.*]] = tt.load %[[PTRS_W]] : tensor<128x32x!tt.ptr<i8>, #[[$WIDE]]>
    // CHECK-NEXT: %[[SCALE_N:.*]] = ttg.convert_layout %[[SCALE]] : tensor<128x32xi8, #[[$WIDE]]> -> tensor<128x32xi8, #[[$NARROW]]>
    // CHECK-NEXT: %[[SCALE_F8:.*]] = tt.bitcast %[[SCALE_N]]
    // CHECK-NEXT: %[[SCALE_F:.*]] = tt.fp_to_fp %[[SCALE_F8]]
    // CHECK-NEXT: arith.mulf %[[TILE_F]], %[[SCALE_F]] : tensor<128x32xf32, #[[$NARROW]]>
    %ptrs = tt.broadcast %row_ptrs : tensor<128x1x!tt.ptr<i8>, #blocked> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    %scale = tt.load %ptrs : tensor<128x32x!tt.ptr<i8>, #blocked>
    %scale_f8 = tt.bitcast %scale : tensor<128x32xi8, #blocked> -> tensor<128x32xf8E4M3FN, #blocked>
    %scale_f = tt.fp_to_fp %scale_f8 : tensor<128x32xf8E4M3FN, #blocked> -> tensor<128x32xf32, #blocked>
    %prod = arith.mulf %tile_f, %scale_f : tensor<128x32xf32, #blocked>
    tt.descriptor_store %out[%c0_i32, %c0_i32], %prod : !tt.tensordesc<128x32xf32>, tensor<128x32xf32, #blocked>
    tt.return
  }
}

// -----

// COM: A bf16 store is a sink, in elements: the load reaching its source gets 8, not 16.
// COM: A store starts nothing: the load sharing a constant with its source stays narrow.
// CHECK-DAG: #[[$SINK_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
// CHECK-DAG: #[[$BF16_STORE:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @store_contributes_in_elements
  // E2E-LABEL: @store_contributes_in_elements
  tt.func public @store_contributes_in_elements(%arg0: !tt.tensordesc<128x32xbf16>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<1.000000e+00> : tensor<128x32xbf16, #blocked>
    %0 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$BF16_STORE]]>
    %1 = tt.load %0 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %2 = arith.sitofp %1 : tensor<128x32xi8, #blocked> to tensor<128x32xbf16, #blocked>
    %3 = arith.addf %2, %cst : tensor<128x32xbf16, #blocked>
    tt.descriptor_store %arg0[%c0_i32, %c0_i32], %3 : !tt.tensordesc<128x32xbf16>, tensor<128x32xbf16, #blocked>
    %4 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$SINK_NARROW]]>
    %5 = tt.load %4 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %6 = arith.sitofp %5 : tensor<128x32xi8, #blocked> to tensor<128x32xbf16, #blocked>
    %7 = arith.addf %6, %cst : tensor<128x32xbf16, #blocked>
    tt.return
  }
}

// -----

// COM: The load gets the max width it meets: 16 from the i8 tile after 8 from bf16.
// CHECK: #[[$MAX_WIDE:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 2], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @max_width
  tt.func public @max_width(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.tensordesc<128x32xbf16>, %arg2: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %1 = tt.descriptor_load %arg1[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xbf16> -> tensor<128x32xbf16, #blocked>
    %2 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$MAX_WIDE]]>
    %3 = tt.load %2 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %4 = arith.sitofp %3 : tensor<128x32xi8, #blocked> to tensor<128x32xbf16, #blocked>
    %5 = arith.mulf %4, %1 : tensor<128x32xbf16, #blocked>
    %6 = arith.fptosi %5 : tensor<128x32xbf16, #blocked> to tensor<128x32xi8, #blocked>
    %7 = arith.muli %6, %0 : tensor<128x32xi8, #blocked>
    tt.return
  }
}

// -----

// COM: No backward or sibling walk: a shared constant does not relate the load and tile.
// CHECK: #[[$SIB_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @no_sibling_walk
  tt.func public @no_sibling_walk(%arg0: !tt.tensordesc<128x32xf16>, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<1.000000e+00> : tensor<128x32xf16, #blocked>
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xf16> -> tensor<128x32xf16, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<128x32x!tt.ptr<f16>, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<f16>, #[[$SIB_NARROW]]>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<f16>, #blocked>
    %3 = arith.addf %2, %cst : tensor<128x32xf16, #blocked>
    %4 = arith.addf %0, %cst : tensor<128x32xf16, #blocked>
    tt.return
  }
}

// -----

// COM: No load widens: provenance stops at tt.addptr, tt.gather, impure inline asm,
// COM: dot_op tensors and a change of order.
// CHECK: #[[$PTR_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
#col = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 1], warpsPerCTA = [1, 8], order = [0, 1]}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @stops
  tt.func public @stops(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK-COUNT-5: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$PTR_NARROW]]>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %3 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    %4 = tt.addptr %3, %2 : tensor<128x32x!tt.ptr<i8>, #blocked>, tensor<128x32xi8, #blocked>
    %5 = tt.addptr %4, %0 : tensor<128x32x!tt.ptr<i8>, #blocked>, tensor<128x32xi8, #blocked>
    %6 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %7 = arith.extsi %0 : tensor<128x32xi8, #blocked> to tensor<128x32xi32, #blocked>
    %8 = tt.gather %6[%7] {axis = 0 : i32} : (tensor<128x32xi8, #blocked>, tensor<128x32xi32, #blocked>) -> tensor<128x32xi8, #blocked>
    %9 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %10 = tt.elementwise_inline_asm "" {constraints = "=r,r,r", packed_element = 4 : i32, pure = false} %9, %0 : tensor<128x32xi8, #blocked>, tensor<128x32xi8, #blocked> -> tensor<128x32xi8, #blocked>
    %11 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %12 = ttg.convert_layout %11 : tensor<128x32xi8, #blocked> -> tensor<128x32xi8, #dot>
    %13 = ttg.convert_layout %0 : tensor<128x32xi8, #blocked> -> tensor<128x32xi8, #dot>
    %14 = arith.muli %12, %13 : tensor<128x32xi8, #dot>
    %15 = ttg.convert_layout %0 : tensor<128x32xi8, #blocked> -> tensor<128x32xi8, #col>
    %16 = ttg.convert_layout %15 : tensor<128x32xi8, #col> -> tensor<128x32xi8, #blocked>
    %17 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %18 = arith.muli %16, %17 : tensor<128x32xi8, #blocked>
    tt.return
  }
}

// -----

// COM: Block arguments carry nothing: the load meets the tile only via an iter-arg.
// CHECK: #[[$LOOP_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @no_loop_ties
  tt.func public @no_loop_ties(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$LOOP_NARROW]]>
    %1 = tt.load %0 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %2 = scf.for %arg2 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<128x32xi8, #blocked>) : i32 {
      %3 = tt.descriptor_load %arg0[%arg2, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
      %4 = arith.muli %arg3, %3 : tensor<128x32xi8, #blocked>
      scf.yield %4 : tensor<128x32xi8, #blocked>
    }
    tt.return
  }
}

// -----

// COM: The 256x8 descriptor holds 16 per lane; a load's width is capped at the row's 8.
// COM: A load already at 8 gets no convert beyond Coalesce's.
// COM: Nor does one reaching only a 4-wide f32 sink: widening never narrows.
// CHECK-DAG: #[[$CAP_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
// CHECK-DAG: #[[$CAP8:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK-DAG: #[[$CAP16:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @already_capped
  tt.func public @already_capped(%arg0: !tt.tensordesc<256x8xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: !tt.tensordesc<256x8xf32>) {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: tt.descriptor_load {{.*}} -> tensor<256x8xi8, #[[$CAP16]]>
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<256x8xi8> -> tensor<256x8xi8, #blocked>
    %1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x8xi32, #blocked>
    %3 = tt.broadcast %2 : tensor<1x8xi32, #blocked> -> tensor<256x8xi32, #blocked>
    %4 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<256x8x!tt.ptr<i8>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<256x8x!tt.ptr<i8>, #blocked>, tensor<256x8xi32, #blocked>
    // CHECK: %[[CAPPED_PTRS:.*]] = ttg.convert_layout %{{.*}} : tensor<256x8x!tt.ptr<i8>, #[[$CAP_NARROW]]> -> tensor<256x8x!tt.ptr<i8>, #[[$CAP8]]>
    // CHECK-NEXT: tt.load %[[CAPPED_PTRS]] : tensor<256x8x!tt.ptr<i8>, #[[$CAP8]]>
    %6 = tt.load %5 : tensor<256x8x!tt.ptr<i8>, #blocked>
    %7 = arith.muli %0, %6 : tensor<256x8xi8, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<256x8x!tt.ptr<i8>, #[[$CAP8]]>
    %8 = tt.load %5 : tensor<256x8x!tt.ptr<i8>, #blocked>
    %9 = arith.uitofp %8 : tensor<256x8xi8, #blocked> to tensor<256x8xf32, #blocked>
    tt.descriptor_store %arg2[%c0_i32, %c0_i32], %9 : !tt.tensordesc<256x8xf32>, tensor<256x8xf32, #blocked>
    tt.return
  }
}

// -----

// COM: A load of an iter-arg pointer keeps its width, as in Coalesce. Only Coalesce's
// COM: convert is looked through, so a load of a converted iter arg widens.
// CHECK-DAG: #[[$RAW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
// CHECK-DAG: #[[$VIA_CVT:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 2], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @pointer_provenance
  tt.func public @pointer_provenance(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant dense<32> : tensor<128x32xi32, #blocked>
    %0 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    %1 = scf.for %arg2 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg3 = %0) -> (tensor<128x32x!tt.ptr<i8>, #blocked>) : i32 {
      %2 = tt.descriptor_load %arg0[%arg2, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
      // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$RAW]]>
      %3 = tt.load %arg3 : tensor<128x32x!tt.ptr<i8>, #blocked>
      %4 = arith.muli %2, %3 : tensor<128x32xi8, #blocked>
      %5 = ttg.convert_layout %arg3 : tensor<128x32x!tt.ptr<i8>, #blocked> -> tensor<128x32x!tt.ptr<i8>, #blocked>
      // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$VIA_CVT]]>
      %6 = tt.load %5 : tensor<128x32x!tt.ptr<i8>, #blocked>
      %7 = arith.muli %2, %6 : tensor<128x32xi8, #blocked>
      %8 = tt.addptr %arg3, %cst : tensor<128x32x!tt.ptr<i8>, #blocked>, tensor<128x32xi32, #blocked>
      scf.yield %8 : tensor<128x32x!tt.ptr<i8>, #blocked>
    }
    tt.return
  }
}

// -----

// COM: Stores are never rewritten: the narrow tt.store of the product keeps its width.
// CHECK: #[[$PST_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @pointer_store
  tt.func public @pointer_store(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %3 = arith.muli %0, %2 : tensor<128x32xi8, #blocked>
    // CHECK: tt.store {{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$PST_NARROW]]>
    tt.store %1, %3 : tensor<128x32x!tt.ptr<i8>, #blocked>
    tt.return
  }
}

// -----

// COM: Gather, scatter and reduce do not contribute: the load keeps its width.
// CHECK: #[[$NON_CONTRIB:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @non_contributors
  // BOUND-LABEL: @non_contributors
  tt.func public @non_contributors(%arg0: !tt.tensordesc<1x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, %arg3: !tt.tensordesc<128x32xi8>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_gather %arg0[%arg2, %c0_i32] : (!tt.tensordesc<1x32xi8>, tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, i32) -> tensor<128x32xi8, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$NON_CONTRIB]]>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %3 = arith.muli %0, %2 : tensor<128x32xi8, #blocked>
    tt.descriptor_scatter %arg0[%arg2, %c0_i32], %3 : !tt.tensordesc<1x32xi8>, tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, i32, tensor<128x32xi8, #blocked>
    tt.descriptor_reduce add, %arg3[%c0_i32, %c0_i32], %3 : !tt.tensordesc<128x32xi8>, tensor<128x32xi8, #blocked>
    tt.return
  }
}

// -----

// COM: A value with more than max-origins origins leaves only its function unchanged.
// COM: Origins form a set; a load counts only if a contributor of its key is wider.
// COM: At the default bound all three loads of @bound widen.
// BOUND-DAG: #[[$B_NARROW:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
// BOUND-DAG: #[[$B_WIDE:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: #[[$DEF_WIDE:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @bound_first(
  // BOUND-LABEL: @bound_first(
  tt.func public @bound_first(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // BOUND-COUNT-2: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$B_WIDE]]>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %3 = arith.muli %0, %2 : tensor<128x32xi8, #blocked>
    %4 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %5 = arith.muli %0, %4 : tensor<128x32xi8, #blocked>
    tt.return
  }
  // CHECK-LABEL: @bound(
  // BOUND-LABEL: @bound(
  tt.func public @bound(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %1 = tt.splat %arg3 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // CHECK-COUNT-3: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$DEF_WIDE]]>
    // BOUND-COUNT-3: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$B_NARROW]]>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %3 = arith.muli %0, %2 : tensor<128x32xi8, #blocked>
    %4 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    %5 = tt.load %4 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %6 = tt.splat %arg2 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    %7 = tt.load %6 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %8 = arith.addi %5, %7 : tensor<128x32xi8, #blocked>
    %9 = arith.muli %8, %0 : tensor<128x32xi8, #blocked>
    tt.return
  }
  // CHECK-LABEL: @bound_ok(
  // BOUND-LABEL: @bound_ok(
  tt.func public @bound_ok(%arg0: !tt.tensordesc<128x32xi8>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: !tt.tensordesc<2x32xi8>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xi8> -> tensor<128x32xi8, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>, #blocked>
    // BOUND: tt.load %{{.*}} : tensor<128x32x!tt.ptr<i8>, #[[$B_WIDE]]>
    %2 = tt.load %1 : tensor<128x32x!tt.ptr<i8>, #blocked>
    %3 = arith.muli %0, %2 : tensor<128x32xi8, #blocked>
    %4 = arith.addi %3, %2 : tensor<128x32xi8, #blocked>
    %5 = tt.descriptor_load %arg2[%c0_i32, %c0_i32] : !tt.tensordesc<2x32xi8> -> tensor<2x32xi8, #blocked>
    %6 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<2x32x!tt.ptr<i8>, #blocked>
    %7 = tt.load %6 : tensor<2x32x!tt.ptr<i8>, #blocked>
    %8 = tt.load %6 : tensor<2x32x!tt.ptr<i8>, #blocked>
    %9 = arith.addi %7, %8 : tensor<2x32xi8, #blocked>
    tt.return
  }
}

// -----

// COM: A load reading 128 bits per lane is no candidate: the f32 load keeps its 4.
// COM: Nor is it an origin: at max-origins=1 the 64-bit bf16 load still widens to 8.
// CHECK-DAG: #[[$VEC4:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
// CHECK-DAG: #[[$VEC8:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
// BOUND: #[[$B_VEC8:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL: @at_128_bits
  // BOUND-LABEL: @at_128_bits
  tt.func public @at_128_bits(%arg0: !tt.tensordesc<128x32xbf16>, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 8 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xbf16> -> tensor<128x32xbf16, #blocked>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %3 = tt.broadcast %2 : tensor<1x32xi32, #blocked> -> tensor<128x32xi32, #blocked>
    %4 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x32x!tt.ptr<f32>, #blocked>
    %5 = tt.addptr %4, %3 : tensor<128x32x!tt.ptr<f32>, #blocked>, tensor<128x32xi32, #blocked>
    // CHECK: %[[F32_PTRS:.*]] = ttg.convert_layout %{{.*}} -> tensor<128x32x!tt.ptr<f32>, #[[$VEC4]]>
    // CHECK-NEXT: tt.load %[[F32_PTRS]] : tensor<128x32x!tt.ptr<f32>, #[[$VEC4]]>
    %6 = tt.load %5 : tensor<128x32x!tt.ptr<f32>, #blocked>
    %7 = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<128x32x!tt.ptr<bf16>, #blocked>
    %8 = tt.addptr %7, %3 : tensor<128x32x!tt.ptr<bf16>, #blocked>, tensor<128x32xi32, #blocked>
    // CHECK: %[[BF16_PTRS:.*]] = ttg.convert_layout %{{.*}} : tensor<128x32x!tt.ptr<bf16>, #[[$VEC4]]> -> tensor<128x32x!tt.ptr<bf16>, #[[$VEC8]]>
    // CHECK-NEXT: tt.load %[[BF16_PTRS]] : tensor<128x32x!tt.ptr<bf16>, #[[$VEC8]]>
    // BOUND: tt.load %{{.*}} : tensor<128x32x!tt.ptr<bf16>, #[[$B_VEC8]]>
    %9 = tt.load %8 : tensor<128x32x!tt.ptr<bf16>, #blocked>
    %10 = arith.extf %0 : tensor<128x32xbf16, #blocked> to tensor<128x32xf32, #blocked>
    %11 = arith.mulf %10, %6 : tensor<128x32xf32, #blocked>
    %12 = arith.extf %9 : tensor<128x32xbf16, #blocked> to tensor<128x32xf32, #blocked>
    %13 = arith.addf %11, %12 : tensor<128x32xf32, #blocked>
    tt.store %5, %13 : tensor<128x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// COM: #9092: a bf16 descriptor load takes the width 16 of the fp8 store it feeds,
// COM: though it reads 128 bits per lane. E2E: no convert is left in the chain.
// CHECK-DAG: #[[$DESC16:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [2, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: #[[$DESC8:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
// E2E: #[[$E2E_DESC16:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [2, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @widen_descriptor_load
  // E2E-LABEL: @widen_descriptor_load
  tt.func public @widen_descriptor_load(%arg0: !tt.tensordesc<32x128xbf16>, %arg1: !tt.tensordesc<32x128xf8E4M3FN>) {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: %[[LOAD:.*]] = tt.descriptor_load {{.*}} -> tensor<32x128xbf16, #[[$DESC16]]>
    // CHECK-NEXT: ttg.convert_layout %[[LOAD]] : tensor<32x128xbf16, #[[$DESC16]]> -> tensor<32x128xbf16, #[[$DESC8]]>
    // E2E: tt.descriptor_load {{.*}} -> tensor<32x128xbf16, #[[$E2E_DESC16]]>
    // E2E-NOT: ttg.convert_layout
    %0 = tt.descriptor_load %arg0[%c0_i32, %c0_i32] : !tt.tensordesc<32x128xbf16> -> tensor<32x128xbf16, #blocked>
    %1 = tt.fp_to_fp %0, rounding = rtne : tensor<32x128xbf16, #blocked> -> tensor<32x128xf8E4M3FN, #blocked>
    // CHECK: tt.descriptor_store {{.*}}, tensor<32x128xf8E4M3FN, #[[$DESC16]]>
    // E2E: tt.descriptor_store {{.*}}, tensor<32x128xf8E4M3FN, #[[$E2E_DESC16]]>
    tt.descriptor_store %arg1[%c0_i32, %c0_i32], %1 : !tt.tensordesc<32x128xf8E4M3FN>, tensor<32x128xf8E4M3FN, #blocked>
    tt.return
  }
}
