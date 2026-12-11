// RUN: triton-opt %s --triton-intel-rewrite-tensor-descriptor-to-pointer --split-input-file | FileCheck %s

// Test that shape divisibility attributes from specialization are correctly
// propagated to tt.divisibility on shape block arguments.
// Frontend flattened layout: descriptor, shape[0..rank-1], stride[0..rank-1]
module {
  tt.func public @shape_divisibility(
      %arg0: !tt.tensordesc<128x64xf16>
             {tt.shape.0.divisibility = 128 : i32, tt.shape.1.divisibility = 64 : i32},
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xf16> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16>
    tt.return %0 : tensor<128x64xf16>
  }
}

// CHECK-LABEL: @shape_divisibility
// Descriptor expands to (ptr, 2*rank i64 args, 2 i1 args).
// CHECK-SAME: %[[PTR:[^:]*]]: !tt.ptr<f16> {tt.divisibility = 16 : i32}
// CHECK-SAME: %[[SHAPE0:[^:]*]]: i64
// CHECK-SAME: %[[SHAPE1:[^:]*]]: i64
// CHECK-SAME: %[[STRIDE0:[^:]*]]: i64
// CHECK-SAME: %[[STRIDE1:[^:]*]]: i64
// CHECK-SAME: %[[PAD:[^:]*]]: i1
// CHECK-SAME: %[[ROUND:[^:]*]]: i1
// Frontend shape args (i32) become block arguments shifted by descriptor expansion.
// CHECK-SAME: %[[ORIG_SHAPE0:[^:]*]]: i32 {tt.divisibility = 128 : i32}
// CHECK-SAME: %[[ORIG_SHAPE1:[^:]*]]: i32 {tt.divisibility = 64 : i32}
// Frontend stride args (i64) follow shape args.
// CHECK-SAME: %[[ORIG_STRIDE0:[^:]*]]: i64 {tt.divisibility = 8 : i32}
// CHECK-SAME: %[[ORIG_STRIDE1:[^:]*]]: i64
// CHECK: %[[C1:.*]] = arith.constant 1 : i64
// CHECK: tt.make_tensor_descriptor %[[PTR]], [%[[ORIG_SHAPE0]], %[[ORIG_SHAPE1]]], [%[[ORIG_STRIDE0]], %[[C1]]]
// CHECK-NOT: scf.if

// -----

// Test that NaN padding attribute is correctly handled.
module {
  tt.func public @padding(
      %arg0: !tt.tensordesc<128x64xf16> {tt.padding = 1 : i32},
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xf16> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16>
    tt.return %0 : tensor<128x64xf16>
  }
}

// CHECK-LABEL: @padding
// CHECK: tt.make_tensor_descriptor %{{.*}}, [%{{.*}}, %{{.*}}], [%{{.*}}, %{{.*}}] {padding = 2 : i32}
// CHECK-NOT: scf.if

// -----

// Test that base pointer divisibility is always 16 bytes.
module {
  tt.func public @base_ptr_divisibility(
      %arg0: !tt.tensordesc<128x64xf16>,
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xf16> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16>
    tt.return %0 : tensor<128x64xf16>
  }
}

// CHECK-LABEL: @base_ptr_divisibility
// Base pointer always gets 16-byte divisibility.
// CHECK-SAME: %[[PTR:[^:]*]]: !tt.ptr<f16> {tt.divisibility = 16 : i32}

// -----

// Test that a host descriptor of packed fp4 counts one byte per element: the
// non-last stride gets divisibility 16, as for i8.
module {
  tt.func public @shape_divisibility_fp4x2(
      %arg0: !tt.tensordesc<128x64x!tt.fp4e2m1x2>
             {tt.shape.0.divisibility = 128 : i32, tt.shape.1.divisibility = 64 : i32},
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64x!tt.fp4e2m1x2> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64x!tt.fp4e2m1x2> -> tensor<128x64x!tt.fp4e2m1x2>
    tt.return %0 : tensor<128x64x!tt.fp4e2m1x2>
  }
}

// CHECK-LABEL: @shape_divisibility_fp4x2
// CHECK-SAME: %{{[^:]*}}: !tt.ptr<!tt.fp4e2m1x2> {tt.divisibility = 16 : i32}
// CHECK-SAME: %{{[^:]*}}: i32 {tt.divisibility = 128 : i32}
// CHECK-SAME: %{{[^:]*}}: i32 {tt.divisibility = 64 : i32}
// CHECK-SAME: %{{[^:]*}}: i64 {tt.divisibility = 16 : i32}

// -----

// Test that a rank-1 host descriptor of packed fp4 (frontend layout: descriptor,
// shape, stride) is rewritten without asserting on the element bit width.
module {
  tt.func public @host_desc_fp4x2_rank1(%d: !tt.tensordesc<16x!tt.fp4e2m1x2>, %s: i32, %t: i64) {
    %x = tt.descriptor_load %d[%s] : !tt.tensordesc<16x!tt.fp4e2m1x2> -> tensor<16x!tt.fp4e2m1x2>
    tt.return
  }
}

// CHECK-LABEL: @host_desc_fp4x2_rank1
// CHECK-SAME: %{{[^:]*}}: !tt.ptr<!tt.fp4e2m1x2> {tt.divisibility = 16 : i32}

// -----

// Test that without a specialization key the padding and TF32 rounding come
// from the runtime i1 arguments.
module {
  tt.func public @runtime_flags(
      %arg0: !tt.tensordesc<128x64xf32>,
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xf32> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xf32> -> tensor<128x64xf32>
    tt.return %0 : tensor<128x64xf32>
  }
}

// CHECK-LABEL: @runtime_flags
// CHECK-SAME: %{{[^:]*}}: !tt.ptr<f32> {tt.divisibility = 16 : i32}
// CHECK-SAME: %[[SH0:[^:]*]]: i64, %[[SH1:[^:]*]]: i64, %{{[^:]*}}: i64, %{{[^:]*}}: i64,
// CHECK-SAME: %[[PAD:[^:]*]]: i1, %[[ROUND:[^:]*]]: i1
// CHECK-DAG: %[[NAN:.*]] = arith.constant dense<0x7FC00000> : tensor<128x64xf32>
// CHECK: %[[LOAD:.*]] = tt.descriptor_load
// CHECK: %[[PADDED:.*]] = scf.if %[[PAD]]
// CHECK: tt.splat %[[SH0]]
// CHECK: tt.splat %[[SH1]]
// CHECK: arith.select %{{.*}}, %[[LOAD]], %[[NAN]]
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[LOAD]]
// CHECK: %[[ROUNDED:.*]] = scf.if %[[ROUND]]
// CHECK: tt.bitcast %[[PADDED]]
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[PADDED]]
// CHECK: tt.return %[[ROUNDED]]

// -----

// Test that unspecialized FP8 descriptors honour runtime NaN padding (no TF32 branch).
module {
  tt.func public @runtime_flags_fp8(
      %arg0: !tt.tensordesc<128x64xf8E5M2>,
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xf8E5M2> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xf8E5M2> -> tensor<128x64xf8E5M2>
    tt.return %0 : tensor<128x64xf8E5M2>
  }
}

// CHECK-LABEL: @runtime_flags_fp8
// CHECK-SAME: %[[PAD:[^:]*]]: i1, %{{[^:]*}}: i1
// CHECK-DAG: %[[NAN:.*]] = arith.constant dense<0x7E> : tensor<128x64xf8E5M2>
// CHECK: %[[LOAD:.*]] = tt.descriptor_load
// CHECK: %[[PADDED:.*]] = scf.if %[[PAD]]
// CHECK: arith.select %{{.*}}, %[[LOAD]], %[[NAN]] : tensor<128x64xi1>, tensor<128x64xf8E5M2>
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[LOAD]]
// CHECK-NOT: scf.if
// CHECK: tt.return %[[PADDED]]

// -----

// Test that unspecialized integer descriptors emit neither NaN padding nor TF32 branches.
module {
  tt.func public @runtime_flags_int(
      %arg0: !tt.tensordesc<128x64xi32>,
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xi32> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xi32> -> tensor<128x64xi32>
    tt.return %0 : tensor<128x64xi32>
  }
}

// CHECK-LABEL: @runtime_flags_int
// CHECK: %[[LOAD:.*]] = tt.descriptor_load
// CHECK-NOT: scf.if
// CHECK: tt.return %[[LOAD]]


// -----

// Test that an unspecialized rank-reducing descriptor_load honours both runtime
// NaN padding (reshaped mask) and TF32 rounding.
module {
  tt.func public @runtime_flags_rank_reducing(
      %arg0: !tt.tensordesc<1x16x32xf32>,
      %arg1: i32, %arg2: i32, %arg3: i32,
      %arg4: i64, %arg5: i64, %arg6: i64) -> tensor<16x32xf32> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0, %c0] : !tt.tensordesc<1x16x32xf32> -> tensor<16x32xf32>
    tt.return %0 : tensor<16x32xf32>
  }
}

// CHECK-LABEL: @runtime_flags_rank_reducing
// CHECK-SAME: %[[PAD:[^:]*]]: i1, %[[ROUND:[^:]*]]: i1
// CHECK: %[[LOAD:.*]] = tt.descriptor_load {{.*}} -> tensor<16x32xf32>
// CHECK: %[[PADDED:.*]] = scf.if %[[PAD]] -> (tensor<16x32xf32>)
// CHECK: tt.reshape {{.*}} : tensor<1x16x32xi1> -> tensor<16x32xi1>
// CHECK: arith.select
// CHECK: %[[ROUNDED:.*]] = scf.if %[[ROUND]] -> (tensor<16x32xf32>)
// CHECK: tt.bitcast %[[PADDED]]
// CHECK: tt.return %[[ROUNDED]]

// -----

// Test that without a key a loop swapping between two host descriptors
// synthesizes neither (falls back to pointer lowering instead): the loads read
// both descriptors, so neither one's runtime flags apply. The direct loads make
// both descriptors candidates otherwise.
module {
  tt.func public @for_swapped_descriptor(
      %d0: !tt.tensordesc<16x32xf16>,
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf16>,
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %n: i32) -> (tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %init = arith.constant dense<0.0> : tensor<16x32xf16>
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%cur = %d0, %acc = %init)
        -> (!tt.tensordesc<16x32xf16>, tensor<16x32xf16>) : i32 {
      %v = tt.descriptor_load %cur[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
      scf.yield %d1, %v : !tt.tensordesc<16x32xf16>, tensor<16x32xf16>
    }
    tt.return %a, %b, %res#1 : tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>
  }
}

// CHECK-LABEL: @for_swapped_descriptor
// CHECK-NOT: tt.make_tensor_descriptor
// CHECK-NOT: tt.descriptor_load
// CHECK: tt.return

// -----

// Test that a loop carrying an unkeyed host descriptor unchanged keeps it
// synthesized, with the runtime padding branch inside the loop.
module {
  tt.func public @for_unchanged_descriptor(
      %d0: !tt.tensordesc<16x32xf16>,
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %n: i32) -> tensor<16x32xf16> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %init = arith.constant dense<0.0> : tensor<16x32xf16>
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%cur = %d0, %acc = %init)
        -> (!tt.tensordesc<16x32xf16>, tensor<16x32xf16>) : i32 {
      %v = tt.descriptor_load %cur[%i, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
      scf.yield %cur, %v : !tt.tensordesc<16x32xf16>, tensor<16x32xf16>
    }
    tt.return %res#1 : tensor<16x32xf16>
  }
}

// CHECK-LABEL: @for_unchanged_descriptor
// CHECK-SAME: %[[PAD:[^:]*]]: i1, %{{[^:]*}}: i1
// CHECK: %[[DESC:.*]] = tt.make_tensor_descriptor
// CHECK: scf.for {{.*}} iter_args(%[[CUR:[^ ]*]] = %[[DESC]]
// CHECK: tt.descriptor_load %[[CUR]]
// CHECK: scf.if %[[PAD]]

// -----

// Test that without a key a descriptor merged by scf.if with another one is
// not synthesized, so the merged load takes both runtime flags.
module {
  tt.func public @if_yield_unkeyed(
      %d0: !tt.tensordesc<16x32xf16>,
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf16>,
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %d = scf.if %c -> (!tt.tensordesc<16x32xf16>) {
      scf.yield %d0 : !tt.tensordesc<16x32xf16>
    } else {
      scf.yield %d1 : !tt.tensordesc<16x32xf16>
    }
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    tt.return %a, %b, %v : tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>
  }
}

// CHECK-LABEL: @if_yield_unkeyed
// CHECK-NOT: tt.make_tensor_descriptor
// CHECK-NOT: tt.descriptor_load
// CHECK: tt.return

// -----

// Test that keyed descriptors merged by scf.if are still synthesized: their
// padding is in the maker, so nothing is attached per load. Only the merged
// load, whose makers disagree on padding, takes the pointer path.
module {
  tt.func public @if_yield_keyed(
      %d0: !tt.tensordesc<16x32xf16> {tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf16> {tt.padding = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %d = scf.if %c -> (!tt.tensordesc<16x32xf16>) {
      scf.yield %d0 : !tt.tensordesc<16x32xf16>
    } else {
      scf.yield %d1 : !tt.tensordesc<16x32xf16>
    }
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    tt.return %a, %b, %v : tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>
  }
}

// CHECK-LABEL: @if_yield_keyed
// CHECK: %[[D0:.*]] = tt.make_tensor_descriptor
// CHECK: %[[D1:.*]] = tt.make_tensor_descriptor {{.*}} {padding = 2 : i32}
// CHECK: %[[A:.*]] = tt.descriptor_load %[[D0]]
// CHECK: %[[B:.*]] = tt.descriptor_load %[[D1]]
// CHECK: %[[V:.*]] = tt.load
// CHECK: tt.return %[[A]], %[[B]], %[[V]]

// -----

// Test that a keyed TF32-rounding descriptor merged by scf.if with one that
// does not round is not synthesized: its rounding is attached per load, which
// would also round (or miss) the other descriptor's values.
module {
  tt.func public @if_yield_keyed_round(
      %d0: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf32> {tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %d = scf.if %c -> (!tt.tensordesc<16x32xf32>) {
      scf.yield %d0 : !tt.tensordesc<16x32xf32>
    } else {
      scf.yield %d1 : !tt.tensordesc<16x32xf32>
    }
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    tt.return %a, %b, %v : tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>
  }
}

// CHECK-LABEL: @if_yield_keyed_round
// CHECK-SAME: %{{[^:]*}}: i1, %[[ROUND0:[^:]*]]: i1, %{{[^:]*}}: i32, %{{[^:]*}}: i32,
// CHECK-SAME: %{{[^:]*}}: i64, %{{[^:]*}}: i64, %[[P1:[^:]*]]: !tt.ptr<f32>
// CHECK: %[[D1:.*]] = tt.make_tensor_descriptor %[[P1]]
// CHECK: %[[A:.*]] = tt.load
// CHECK: %[[A_RT:.*]] = scf.if %[[ROUND0]]
// CHECK: %[[B:.*]] = tt.descriptor_load %[[D1]]
// CHECK: %[[MERGED:.*]]:7 = scf.if
// CHECK: %[[V:.*]] = tt.load
// CHECK: %[[V_RT:.*]] = scf.if %[[MERGED]]#6
// CHECK: tt.return %[[A_RT]], %[[B]], %[[V_RT]]

// -----

// Test that keyed descriptors merged by arith.select, which the inliner's
// canonicalizer makes of a trivial scf.if, are still synthesized, as in
// @if_yield_keyed.
module {
  tt.func public @select_keyed(
      %d0: !tt.tensordesc<16x32xf16> {tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf16> {tt.padding = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %d = arith.select %c, %d0, %d1 : !tt.tensordesc<16x32xf16>
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    tt.return %a, %b, %v : tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>
  }
}

// CHECK-LABEL: @select_keyed
// CHECK: %[[D0:.*]] = tt.make_tensor_descriptor
// CHECK: %[[D1:.*]] = tt.make_tensor_descriptor {{.*}} {padding = 2 : i32}
// CHECK: %[[A:.*]] = tt.descriptor_load %[[D0]]
// CHECK: %[[B:.*]] = tt.descriptor_load %[[D1]]
// CHECK: %[[V:.*]] = tt.load
// CHECK: tt.return %[[A]], %[[B]], %[[V]]

// -----

// Test that without a key a descriptor merged by arith.select is not
// synthesized, as in @if_yield_unkeyed.
module {
  tt.func public @select_unkeyed(
      %d0: !tt.tensordesc<16x32xf16>,
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf16>,
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %d = arith.select %c, %d0, %d1 : !tt.tensordesc<16x32xf16>
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    tt.return %a, %b, %v : tensor<16x32xf16>, tensor<16x32xf16>, tensor<16x32xf16>
  }
}

// CHECK-LABEL: @select_unkeyed
// CHECK-NOT: tt.make_tensor_descriptor
// CHECK-NOT: tt.descriptor_load
// CHECK: tt.return

// -----

// Test that a keyed TF32-rounding descriptor merged by arith.select with one
// that does not round is not synthesized, as in @if_yield_keyed_round, while
// the one that does not round keeps its descriptor load.
module {
  tt.func public @select_keyed_tf32(
      %d0: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf32> {tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %d = arith.select %c, %d0, %d1 : !tt.tensordesc<16x32xf32>
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    tt.return %a, %b, %v : tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>
  }
}

// CHECK-LABEL: @select_keyed_tf32
// CHECK-SAME: %{{[^:]*}}: i1, %[[ROUND0:[^:]*]]: i1, %{{[^:]*}}: i32, %{{[^:]*}}: i32,
// CHECK-SAME: %{{[^:]*}}: i64, %{{[^:]*}}: i64, %[[P1:[^:]*]]: !tt.ptr<f32>
// CHECK: %[[D1:.*]] = tt.make_tensor_descriptor %[[P1]]
// CHECK: %[[A:.*]] = tt.load
// CHECK: %[[A_RT:.*]] = scf.if %[[ROUND0]]
// CHECK: %[[B:.*]] = tt.descriptor_load %[[D1]]
// CHECK: %[[MERGED:.*]]:7 = scf.if
// CHECK: %[[V:.*]] = tt.load
// CHECK: %[[V_RT:.*]] = scf.if %[[MERGED]]#6
// CHECK: tt.return %[[A_RT]], %[[B]], %[[V_RT]]

// -----

// Test that unkeyed E8M0 descriptors get no NaN padding branch: the pointer
// lowering zero-fills E8M0 whatever the padding flag (generateOther).
module {
  tt.func public @runtime_flags_e8m0(
      %arg0: !tt.tensordesc<16x32xf8E8M0FNU>,
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<16x32xf8E8M0FNU> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<16x32xf8E8M0FNU> -> tensor<16x32xf8E8M0FNU>
    tt.return %0 : tensor<16x32xf8E8M0FNU>
  }
}

// CHECK-LABEL: @runtime_flags_e8m0
// CHECK: %[[LOAD:.*]] = tt.descriptor_load
// CHECK-NOT: scf.if
// CHECK: tt.return %[[LOAD]]

// -----

// Test that a tt.round_f32_to_tf32 attribute pins the rounding of an unkeyed
// descriptor: no runtime rounding branch, only the runtime padding branch.
module {
  tt.func public @runtime_flags_round_pinned(
      %arg0: !tt.tensordesc<128x64xf32> {tt.round_f32_to_tf32 = 1 : i32},
      %arg1: i32, %arg2: i32,
      %arg3: i64, %arg4: i64) -> tensor<128x64xf32> {
    %c0 = arith.constant 0 : i32
    %0 = tt.descriptor_load %arg0[%c0, %c0] : !tt.tensordesc<128x64xf32> -> tensor<128x64xf32>
    tt.return %0 : tensor<128x64xf32>
  }
}

// CHECK-LABEL: @runtime_flags_round_pinned
// CHECK-SAME: %[[PAD:[^:]*]]: i1, %{{[^:]*}}: i1
// CHECK: %[[LOAD:.*]] = tt.descriptor_load
// CHECK: %[[PADDED:.*]] = scf.if %[[PAD]]
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[LOAD]]
// CHECK-NOT: scf.if
// CHECK: tt.bitcast %[[PADDED]]
// CHECK-NOT: scf.if
// CHECK: tt.return

// -----

// Test that with several host descriptors of mixed rank, some keyed, each
// unkeyed one branches on its own runtime flags and shape.
module {
  tt.func public @mixed_descriptors(
      %d0: !tt.tensordesc<64xf32>, %s00: i32, %t00: i64,
      %x: i32 {tt.divisibility = 16 : i32},
      %d1: !tt.tensordesc<16x32xf16> {tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %d2: !tt.tensordesc<1x16x32xbf16>, %s20: i32, %s21: i32, %s22: i32, %t20: i64, %t21: i64, %t22: i64)
      -> (tensor<64xf32>, tensor<16x32xf16>, tensor<16x32xbf16>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%x] : !tt.tensordesc<64xf32> -> tensor<64xf32>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf16> -> tensor<16x32xf16>
    %c = tt.descriptor_load %d2[%c0, %c0, %c0] : !tt.tensordesc<1x16x32xbf16> -> tensor<16x32xbf16>
    tt.return %a, %b, %c : tensor<64xf32>, tensor<16x32xf16>, tensor<16x32xbf16>
  }
}

// CHECK-LABEL: @mixed_descriptors
// CHECK-SAME: %{{[^:]*}}: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %[[SH0:[^:]*]]: i64, %{{[^:]*}}: i64, %[[PAD0:[^:]*]]: i1, %[[ROUND0:[^:]*]]: i1, %{{[^:]*}}: i32, %{{[^:]*}}: i64,
// CHECK-SAME: %[[X:[^:]*]]: i32 {tt.divisibility = 16 : i32}
// CHECK-SAME: %{{[^:]*}}: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %[[SH20:[^:]*]]: i64, %[[SH21:[^:]*]]: i64, %[[SH22:[^:]*]]: i64, %{{[^:]*}}: i64, %{{[^:]*}}: i64, %{{[^:]*}}: i64, %[[PAD2:[^:]*]]: i1, %{{[^:]*}}: i1,
// CHECK: %[[D0:.*]] = tt.make_tensor_descriptor
// CHECK: %[[D1:.*]] = tt.make_tensor_descriptor
// CHECK: %[[D2:.*]] = tt.make_tensor_descriptor
// CHECK: tt.descriptor_load %[[D0]][%[[X]]]
// CHECK: scf.if %[[PAD0]]
// CHECK: tt.splat %[[SH0]]
// CHECK: scf.if %[[ROUND0]]
// CHECK: %[[B:.*]] = tt.descriptor_load %[[D1]]
// CHECK-NOT: scf.if
// CHECK: tt.descriptor_load %[[D2]]
// CHECK: scf.if %[[PAD2]]
// CHECK: tt.splat %[[SH20]]
// CHECK: tt.splat %[[SH21]]
// CHECK: tt.splat %[[SH22]]
// CHECK: tt.reshape
// CHECK-NOT: scf.if
// CHECK: tt.return %{{.*}}, %[[B]], %{{.*}}


// -----

// Test that two keyed f32 descriptors that both carry tt.round_f32_to_tf32=1
// stay on the descriptor-native path when swapped in scf.for, with each load
// rounded once at compile time.
module {
  tt.func public @for_swapped_both_keyed_tf32(
      %d0: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %n: i32) -> (tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %init = arith.constant dense<0.0> : tensor<16x32xf32>
    %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %d0, %y = %d1, %acc = %init)
        -> (!tt.tensordesc<16x32xf32>, !tt.tensordesc<16x32xf32>, tensor<16x32xf32>) : i32 {
      %v = tt.descriptor_load %x[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
      scf.yield %y, %x, %v : !tt.tensordesc<16x32xf32>, !tt.tensordesc<16x32xf32>, tensor<16x32xf32>
    }
    tt.return %a, %b, %res#2 : tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>
  }
}

// CHECK-LABEL: @for_swapped_both_keyed_tf32
// CHECK: tt.make_tensor_descriptor
// CHECK: tt.make_tensor_descriptor
// CHECK: tt.descriptor_load
// CHECK: tt.bitcast
// CHECK: tt.descriptor_load
// CHECK: tt.bitcast
// CHECK: scf.for
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK-NOT: tt.bitcast
// CHECK: scf.yield
// CHECK-NOT: scf.if


// -----

// Test that two keyed f32 descriptors with tt.round_f32_to_tf32=1 merged via
// arith.select stay on the descriptor-native path, with the merged load
// rounded once at compile time.
module {
  tt.func public @select_both_keyed_tf32(
      %d0: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %d = arith.select %c, %d0, %d1 : !tt.tensordesc<16x32xf32>
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    tt.return %a, %b, %v : tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>
  }
}

// CHECK-LABEL: @select_both_keyed_tf32
// CHECK: tt.make_tensor_descriptor
// CHECK: tt.make_tensor_descriptor
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK: arith.select
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK-NOT: tt.bitcast
// CHECK-NOT: scf.if
// CHECK: tt.return

// -----

// Test that two keyed f32 descriptors with tt.round_f32_to_tf32=1 merged via
// scf.if stay on the descriptor-native path, with the merged load rounded once
// at compile time.
module {
  tt.func public @if_yield_both_keyed_tf32(
      %d0: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s00: i32, %s01: i32, %t00: i64, %t01: i64,
      %d1: !tt.tensordesc<16x32xf32> {tt.round_f32_to_tf32 = 1 : i32, tt.shape.0.divisibility = 16 : i32, tt.shape.1.divisibility = 16 : i32},
      %s10: i32, %s11: i32, %t10: i64, %t11: i64,
      %c: i1) -> (tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>) {
    %c0 = arith.constant 0 : i32
    %a = tt.descriptor_load %d0[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %b = tt.descriptor_load %d1[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    %d = scf.if %c -> (!tt.tensordesc<16x32xf32>) {
      scf.yield %d0 : !tt.tensordesc<16x32xf32>
    } else {
      scf.yield %d1 : !tt.tensordesc<16x32xf32>
    }
    %v = tt.descriptor_load %d[%c0, %c0] : !tt.tensordesc<16x32xf32> -> tensor<16x32xf32>
    tt.return %a, %b, %v : tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>
  }
}

// CHECK-LABEL: @if_yield_both_keyed_tf32
// CHECK: tt.make_tensor_descriptor
// CHECK: tt.make_tensor_descriptor
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK: scf.if
// CHECK: tt.descriptor_load
// CHECK-COUNT-2: tt.bitcast
// CHECK-NOT: tt.bitcast
// CHECK: tt.return
