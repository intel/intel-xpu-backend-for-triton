// RUN: triton-opt %s -split-input-file -triton-intel-fuse-reshape | FileCheck %s

// COM: A reshape that only prepends unit dims folds into the store, which then
// COM: stores the reshape's source (a rank-reduced store); the dead reshape goes.
tt.func public @foldReshapeIntoRankReducedStore(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xbf16>, %arg2: i32, %arg3: i32) {
  %c0_i32 = arith.constant 0 : i32
  %0 = tt.reshape %arg1 : tensor<128x64xbf16> -> tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg3, %c0_i32], %0 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: foldReshapeIntoRankReducedStore
// CHECK-NOT: tt.reshape
// CHECK: tt.descriptor_store %{{.*}}[%arg2, %arg3, %{{.*}}], %arg1 : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: Any number of leading unit dims is dropped, here two.
tt.func public @foldTwoLeadingUnitDims(%arg0: !tt.tensordesc<1x1x128x64xbf16>, %arg1: tensor<128x64xbf16>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xbf16> -> tensor<1x1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2, %arg2], %0 : !tt.tensordesc<1x1x128x64xbf16>, tensor<1x1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: foldTwoLeadingUnitDims
// CHECK: tt.descriptor_store {{.*}}, %arg1 : !tt.tensordesc<1x1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: A reshape with another user still folds into the store, and is kept.
tt.func public @foldKeepsReshapeWithOtherUses(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xbf16>, %arg2: i32) -> tensor<1x128x64xbf16> {
  %0 = tt.reshape %arg1 : tensor<128x64xbf16> -> tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %0 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return %0 : tensor<1x128x64xbf16>
}
// CHECK-LABEL: foldKeepsReshapeWithOtherUses
// CHECK: tt.reshape
// CHECK: tt.descriptor_store {{.*}}, %arg1 :

// -----

// COM: The element counts match, but the block's inner dims (64x128) are not x's.
tt.func public @noFoldInnerShapeMismatch(%arg0: !tt.tensordesc<1x64x128xbf16>, %arg1: tensor<128x64xbf16>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xbf16> -> tensor<1x64x128xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %0 : !tt.tensordesc<1x64x128xbf16>, tensor<1x64x128xbf16>
  tt.return
}
// CHECK-LABEL: noFoldInnerShapeMismatch
// CHECK: tt.descriptor_store {{.*}}, %0 :

// -----

// COM: With zero elements the counts match although the dropped dim is 2, not 1.
tt.func public @noFoldZeroElementNonUnitLeading(%arg0: !tt.tensordesc<2x0x16xbf16>, %arg1: tensor<0x16xbf16>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<0x16xbf16> -> tensor<2x0x16xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %0 : !tt.tensordesc<2x0x16xbf16>, tensor<2x0x16xbf16>
  tt.return
}
// CHECK-LABEL: noFoldZeroElementNonUnitLeading
// CHECK: tt.descriptor_store {{.*}}, %0 :

// -----

// COM: A rank-1 value cannot take the 2D block store, so the 1x64 store stays.
tt.func public @noFoldRank1Source(%arg0: !tt.tensordesc<1x64xbf16>, %arg1: tensor<64xbf16>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<64xbf16> -> tensor<1x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2], %0 : !tt.tensordesc<1x64xbf16>, tensor<1x64xbf16>
  tt.return
}
// CHECK-LABEL: noFoldRank1Source
// CHECK: tt.descriptor_store {{.*}}, %0 :

// -----

// COM: The cast descriptor_store inserts after the reshape is retyped to rank 2,
// COM: so the store is rank-reduced (#9138).
tt.func public @sinkThroughCast(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xf32>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.truncf %0 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkThroughCast
// CHECK-NOT: tt.reshape
// CHECK: %[[CAST:.*]] = arith.truncf %arg1 : tensor<128x64xf32> to tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[CAST]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: tt.expand_dims at axis 0 promotes like the reshape, with no op in between.
tt.func public @sinkExpandDims(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xbf16>, %arg2: i32) {
  %0 = tt.expand_dims %arg1 {axis = 0 : i32} : tensor<128x64xbf16> -> tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %0 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkExpandDims
// CHECK-NOT: tt.expand_dims
// CHECK: tt.descriptor_store {{.*}}, %arg1 : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: A same-shape tt.broadcast is retyped to rank 2 like a widening one.
tt.func public @sinkThroughSameShapeBroadcast(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xbf16>, %arg2: i32) {
  %0 = tt.expand_dims %arg1 {axis = 0 : i32} : tensor<128x64xbf16> -> tensor<1x128x64xbf16>
  %1 = tt.broadcast %0 : tensor<1x128x64xbf16> -> tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkThroughSameShapeBroadcast
// CHECK-NOT: tt.expand_dims
// CHECK: %[[BCAST:.*]] = tt.broadcast %arg1 : tensor<128x64xbf16> -> tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[BCAST]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: tl.broadcast_to of a [None]-promoted row: the broadcast is retyped to rank 2.
tt.func public @sinkThroughWideningBroadcast(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<1x64xbf16>, %arg2: i32) {
  %0 = tt.expand_dims %arg1 {axis = 0 : i32} : tensor<1x64xbf16> -> tensor<1x1x64xbf16>
  %1 = tt.broadcast %0 : tensor<1x1x64xbf16> -> tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkThroughWideningBroadcast
// CHECK-NOT: tt.expand_dims
// CHECK: %[[BCAST:.*]] = tt.broadcast %arg1 : tensor<1x64xbf16> -> tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[BCAST]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: A baddbmm-style epilogue: the constant is rebuilt at rank 2, and the
// COM: rank-3 bias load gets a reshape that is hoisted to the load itself.
tt.func public @sinkThroughEpilogueWithLoadedOperand(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: !tt.tensordesc<1x128x64xbf16>, %arg2: tensor<128x64xf32>, %arg3: i32) {
  %cst = arith.constant dense<2.000000e+00> : tensor<1x128x64xf32>
  %0 = tt.reshape %arg2 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = tt.descriptor_load %arg1[%arg3, %arg3, %arg3] : !tt.tensordesc<1x128x64xbf16> -> tensor<1x128x64xbf16>
  %2 = arith.extf %1 : tensor<1x128x64xbf16> to tensor<1x128x64xf32>
  %3 = arith.mulf %0, %cst : tensor<1x128x64xf32>
  %4 = arith.addf %3, %2 : tensor<1x128x64xf32>
  %5 = arith.truncf %4 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg3, %arg3, %arg3], %5 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkThroughEpilogueWithLoadedOperand
// CHECK-DAG: %[[CST:.*]] = arith.constant dense<2.000000e+00> : tensor<128x64xf32>
// CHECK-DAG: %[[LOAD:.*]] = tt.descriptor_load %arg1{{.*}} -> tensor<1x128x64xbf16>
// CHECK: %[[BIAS:.*]] = tt.reshape %[[LOAD]] : tensor<1x128x64xbf16> -> tensor<128x64xbf16>
// CHECK: %[[EXT:.*]] = arith.extf %[[BIAS]] : tensor<128x64xbf16> to tensor<128x64xf32>
// CHECK: %[[MUL:.*]] = arith.mulf %arg2, %[[CST]] : tensor<128x64xf32>
// CHECK: %[[ADD:.*]] = arith.addf %[[MUL]], %[[EXT]] : tensor<128x64xf32>
// CHECK: %[[OUT:.*]] = arith.truncf %[[ADD]] : tensor<128x64xf32> to tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[OUT]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: The baddbmm epilogue with alpha folded away: the promotion feeds the add directly.
tt.func public @sinkThroughBiasAdd(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: !tt.tensordesc<1x128x64xbf16>, %arg2: tensor<128x64xf32>, %arg3: i32) {
  %0 = tt.reshape %arg2 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = tt.descriptor_load %arg1[%arg3, %arg3, %arg3] : !tt.tensordesc<1x128x64xbf16> -> tensor<1x128x64xbf16>
  %2 = arith.extf %1 : tensor<1x128x64xbf16> to tensor<1x128x64xf32>
  %3 = arith.addf %0, %2 : tensor<1x128x64xf32>
  %4 = arith.truncf %3 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg3, %arg3, %arg3], %4 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkThroughBiasAdd
// CHECK: %[[LOAD:.*]] = tt.descriptor_load %arg1{{.*}} -> tensor<1x128x64xbf16>
// CHECK: %[[BIAS:.*]] = tt.reshape %[[LOAD]] : tensor<1x128x64xbf16> -> tensor<128x64xbf16>
// CHECK: %[[EXT:.*]] = arith.extf %[[BIAS]] : tensor<128x64xbf16> to tensor<128x64xf32>
// CHECK: %[[ADD:.*]] = arith.addf %arg2, %[[EXT]] : tensor<128x64xf32>
// CHECK: %[[OUT:.*]] = arith.truncf %[[ADD]] : tensor<128x64xf32> to tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[OUT]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: A bias used straight from its rank-3 load gets a reshape, which Combine
// COM: folds into the load later.
tt.func public @sinkThroughLoadedOperand(%arg0: !tt.tensordesc<1x128x64xf32>, %arg1: !tt.tensordesc<1x128x64xf32>, %arg2: tensor<128x64xf32>, %arg3: i32) {
  %0 = tt.reshape %arg2 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = tt.descriptor_load %arg1[%arg3, %arg3, %arg3] : !tt.tensordesc<1x128x64xf32> -> tensor<1x128x64xf32>
  %2 = arith.addf %0, %1 : tensor<1x128x64xf32>
  tt.descriptor_store %arg0[%arg3, %arg3, %arg3], %2 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>
  tt.return
}
// CHECK-LABEL: sinkThroughLoadedOperand
// CHECK: %[[LOAD:.*]] = tt.descriptor_load %arg1{{.*}} -> tensor<1x128x64xf32>
// CHECK: %[[BIAS:.*]] = tt.reshape %[[LOAD]] : tensor<1x128x64xf32> -> tensor<128x64xf32>
// CHECK: %[[ADD:.*]] = arith.addf %arg2, %[[BIAS]] : tensor<128x64xf32>
// CHECK: tt.descriptor_store {{.*}}, %[[ADD]] : !tt.tensordesc<1x128x64xf32>, tensor<128x64xf32>

// -----

// COM: A splat operand is rebuilt at rank 2.
tt.func public @sinkThroughSplatOperand(%arg0: !tt.tensordesc<1x128x64xf32>, %arg1: tensor<128x64xf32>, %arg2: f32, %arg3: i32) {
  %0 = tt.splat %arg2 : f32 -> tensor<1x128x64xf32>
  %1 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %2 = arith.mulf %1, %0 : tensor<1x128x64xf32>
  tt.descriptor_store %arg0[%arg3, %arg3, %arg3], %2 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>
  tt.return
}
// CHECK-LABEL: sinkThroughSplatOperand
// CHECK: %[[SPLAT:.*]] = tt.splat %arg2 : f32 -> tensor<128x64xf32>
// CHECK: %[[MUL:.*]] = arith.mulf %arg1, %[[SPLAT]] : tensor<128x64xf32>
// CHECK: tt.descriptor_store {{.*}}, %[[MUL]] : !tt.tensordesc<1x128x64xf32>, tensor<128x64xf32>

// -----

// COM: A promotion with another user is kept for it.
tt.func public @sinkKeepsPromotionWithOtherUses(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xf32>, %arg2: i32) -> tensor<1x128x64xf32> {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.truncf %0 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return %0 : tensor<1x128x64xf32>
}
// CHECK-LABEL: sinkKeepsPromotionWithOtherUses
// CHECK: tt.reshape %arg1
// CHECK: %[[CAST:.*]] = arith.truncf %arg1 : tensor<128x64xf32> to tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[CAST]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: The cast has another user, so it cannot be retyped in place.
tt.func public @noSinkMultiUseOp(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xf32>, %arg2: i32) -> tensor<1x128x64xbf16> {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.truncf %0 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return %1 : tensor<1x128x64xbf16>
}
// CHECK-LABEL: noSinkMultiUseOp
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>

// -----

// COM: Two operands that are neither constants, splats nor loads: only one can
// COM: come from the promotion, so nothing moves.
tt.func public @noSinkTwoOtherOperands(%arg0: !tt.tensordesc<1x128x64xf32>, %arg1: tensor<128x64xf32>, %arg2: tensor<1x128x64xf32>, %arg3: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.addf %0, %arg2 : tensor<1x128x64xf32>
  tt.descriptor_store %arg0[%arg3, %arg3, %arg3], %1 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>
  tt.return
}
// CHECK-LABEL: noSinkTwoOtherOperands
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>

// -----

// COM: A chain of several unary ops sinks as a whole.
tt.func public @sinkThroughUnaryChain(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xf32>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.negf %0 : tensor<1x128x64xf32>
  %2 = math.exp %1 : tensor<1x128x64xf32>
  %3 = arith.truncf %2 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %3 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: sinkThroughUnaryChain
// CHECK-NOT: tt.reshape
// CHECK: %[[NEG:.*]] = arith.negf %arg1 : tensor<128x64xf32>
// CHECK: %[[EXP:.*]] = math.exp %[[NEG]] : tensor<128x64xf32>
// CHECK: %[[CAST:.*]] = arith.truncf %[[EXP]] : tensor<128x64xf32> to tensor<128x64xbf16>
// CHECK: tt.descriptor_store {{.*}}, %[[CAST]] : !tt.tensordesc<1x128x64xbf16>, tensor<128x64xbf16>

// -----

// COM: The block has more leading unit dims than the stored value, so the
// COM: store keeps its rank-3 value.
tt.func public @noSinkBlockShapeMismatch(%arg0: !tt.tensordesc<1x1x128x64xbf16>, %arg1: tensor<128x64xf32>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.truncf %0 : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: noSinkBlockShapeMismatch
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x1x128x64xbf16>, tensor<1x128x64xbf16>

// -----

// COM: Every operand is a constant or a splat, so there is no promotion to
// COM: reach and nothing moves.
tt.func public @noSinkWithoutPromotion(%arg0: !tt.tensordesc<1x128x64xf32>, %arg1: f32, %arg2: i32) {
  %cst = arith.constant dense<1.000000e+00> : tensor<1x128x64xf32>
  %0 = tt.splat %arg1 : f32 -> tensor<1x128x64xf32>
  %1 = arith.addf %0, %cst : tensor<1x128x64xf32>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>
  tt.return
}
// CHECK-LABEL: noSinkWithoutPromotion
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>

// -----

// COM: The sink crosses only elementwise ops and tt.broadcast, so a tt.trans
// COM: keeps the rank-3 store.
tt.func public @noSinkThroughTrans(%arg0: !tt.tensordesc<1x64x128xf32>, %arg1: tensor<128x64xf32>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = tt.trans %0 {order = array<i32: 0, 2, 1>} : tensor<1x128x64xf32> -> tensor<1x64x128xf32>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x64x128xf32>, tensor<1x64x128xf32>
  tt.return
}
// CHECK-LABEL: noSinkThroughTrans
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x64x128xf32>, tensor<1x64x128xf32>

// -----

// COM: Inline asm receives its elements grouped by thread, so it blocks the move.
tt.func public @noSinkThroughInlineAsm(%arg0: !tt.tensordesc<1x128x64xf32>, %arg1: tensor<128x64xf32>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = tt.elementwise_inline_asm "mov.b32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %0 : tensor<1x128x64xf32> -> tensor<1x128x64xf32>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>
  tt.return
}
// CHECK-LABEL: noSinkThroughInlineAsm
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x128x64xf32>, tensor<1x128x64xf32>

// -----

// COM: A rank-indexed hint on an op in the chain would go stale at rank 2.
tt.func public @noSinkThroughHintedOp(%arg0: !tt.tensordesc<1x128x64xbf16>, %arg1: tensor<128x64xf32>, %arg2: i32) {
  %0 = tt.reshape %arg1 : tensor<128x64xf32> -> tensor<1x128x64xf32>
  %1 = arith.truncf %0 {tt.constancy = dense<[1, 1, 1]> : tensor<3xi32>} : tensor<1x128x64xf32> to tensor<1x128x64xbf16>
  tt.descriptor_store %arg0[%arg2, %arg2, %arg2], %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
  tt.return
}
// CHECK-LABEL: noSinkThroughHintedOp
// CHECK: tt.descriptor_store {{.*}}, %1 : !tt.tensordesc<1x128x64xbf16>, tensor<1x128x64xbf16>
