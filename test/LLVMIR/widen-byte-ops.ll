; RUN: triton-llvm-opt -widen-byte-ops %s | FileCheck %s

; Zero-extended chains of i8 and/or/xor/lshr with a constant are done at the
; extended width, with one zext of their i8 leaf.

; The two nibbles of a masked load's byte: one zext of the phi, after the phis.
; CHECK-LABEL: @nibbles
define void @nibbles(i1 %c, i8 %x, ptr %p) {
entry:
  br i1 %c, label %load, label %done
load:
  br label %done
done:
  ; CHECK:      %[[B:.*]] = phi i8 [ %x, %load ], [ 0, %entry ]
  ; CHECK-NEXT: %[[W:.*]] = zext i8 %[[B]] to i16
  ; CHECK-NEXT: %[[LO:.*]] = and i16 %[[W]], 15
  ; CHECK-NEXT: %[[HI:.*]] = lshr i16 %[[W]], 4
  ; CHECK-NEXT: store i16 %[[LO]], ptr %p
  ; CHECK-NEXT: store i16 %[[HI]], ptr %p
  ; CHECK-NEXT: ret void
  %b = phi i8 [ %x, %load ], [ 0, %entry ]
  %lo = and i8 %b, 15
  %hi = lshr i8 %b, 4
  %lo16 = zext nneg i8 %lo to i16
  %hi16 = zext nneg i8 %hi to i16
  store i16 %lo16, ptr %p
  store i16 %hi16, ptr %p
  ret void
}

; A chain of ops, on vectors, extended to i32; the exact and disjoint flags are
; kept.
; CHECK-LABEL: @chain
define <4 x i32> @chain(<4 x i8> %x) {
  ; CHECK:      %[[W:.*]] = zext <4 x i8> %x to <4 x i32>
  ; CHECK-NEXT: %[[S:.*]] = lshr exact <4 x i32> %[[W]], splat (i32 4)
  ; CHECK-NEXT: %[[A:.*]] = and <4 x i32> %[[S]], splat (i32 7)
  ; CHECK-NEXT: %[[O:.*]] = or disjoint <4 x i32> %[[A]], splat (i32 128)
  ; CHECK-NEXT: %[[X:.*]] = xor <4 x i32> %[[O]], splat (i32 1)
  ; CHECK-NEXT: ret <4 x i32> %[[X]]
  %s = lshr exact <4 x i8> %x, splat (i8 4)
  %a = and <4 x i8> %s, splat (i8 7)
  %o = or disjoint <4 x i8> %a, splat (i8 128)
  %e = xor <4 x i8> %o, splat (i8 1)
  %w = zext <4 x i8> %e to <4 x i32>
  ret <4 x i32> %w
}

; A widened mask is dropped when its users read only bits it keeps: the
; nibble's bits are shifted to an fp16 exponent and sign, as in the e2m1 decode.
; The shifts lose the nuw/nsw flags that only held for the masked value.
; CHECK-LABEL: @nibble_bits
define void @nibble_bits(i8 %x, ptr %p) {
  ; CHECK:      %[[W:.*]] = zext i8 %x to i16
  ; CHECK-NEXT: %e = shl i16 %[[W]], 9
  ; CHECK-NEXT: %em = and i16 %e, 3584
  ; CHECK-NEXT: %s = shl i16 %[[W]], 12
  ; CHECK-NEXT: %sm = and i16 %s, -32768
  ; CHECK-NEXT: %r = or disjoint i16 %em, %sm
  ; CHECK-NEXT: store i16 %r, ptr %p
  ; CHECK-NEXT: ret void
  %lo = and i8 %x, 15
  %lo16 = zext i8 %lo to i16
  %e = shl nuw nsw i16 %lo16, 9
  %em = and i16 %e, 3584
  %s = shl nuw i16 %lo16, 12
  %sm = and i16 %s, -32768
  %r = or disjoint i16 %em, %sm
  store i16 %r, ptr %p
  ret void
}

; One leaf extended to two widths gets a zext to each.
; CHECK-LABEL: @two_widths
define void @two_widths(i8 %x, ptr %p) {
  ; CHECK:      %[[W32:.*]] = zext i8 %x to i32
  ; CHECK-NEXT: %[[W16:.*]] = zext i8 %x to i16
  ; CHECK-NEXT: %[[LO:.*]] = and i16 %[[W16]], 15
  ; CHECK-NEXT: store i16 %[[LO]], ptr %p
  ; CHECK-NEXT: %[[HI:.*]] = lshr i32 %[[W32]], 4
  ; CHECK-NEXT: store i32 %[[HI]], ptr %p
  ; CHECK-NEXT: ret void
  %lo = and i8 %x, 15
  %lo16 = zext i8 %lo to i16
  store i16 %lo16, ptr %p
  %hi = lshr i8 %x, 4
  %hi32 = zext i8 %hi to i32
  store i32 %hi32, ptr %p
  ret void
}

; A mask whose only user is a narrower mask is dropped too.
; CHECK-LABEL: @mask_of_mask
define i16 @mask_of_mask(i8 %x) {
  ; CHECK:      %[[W:.*]] = zext i8 %x to i16
  ; CHECK-NEXT: %m = and i16 %[[W]], 7
  ; CHECK-NEXT: ret i16 %m
  %lo = and i8 %x, 15
  %lo16 = zext i8 %lo to i16
  %m = and i16 %lo16, 7
  ret i16 %m
}

; Dropping a mask also drops the flags further down that only held for the
; masked value: with x = 0xf0 and y = 0xf0000000 the add wraps.
; CHECK-LABEL: @flags_below_dropped_mask
define i32 @flags_below_dropped_mask(i8 %x, i32 %y, i16 %v, ptr %p) {
  ; CHECK:      %[[W:.*]] = zext i8 %x to i32
  ; CHECK-NEXT: %s = shl i32 %[[W]], 24
  ; CHECK-NEXT: %r = add i32 %s, %y
  ; CHECK-NEXT: %t = trunc i32 %r to i16
  ; CHECK-NEXT: %o = or disjoint i16 %t, %v
  ; CHECK-NEXT: store i16 %o, ptr %p
  ; CHECK-NEXT: %m = and i32 %r, 268435455
  ; CHECK-NEXT: ret i32 %m
  %a = and i8 %x, 15
  %z = zext nneg i8 %a to i32
  %s = shl nuw nsw i32 %z, 24
  %r = add nuw i32 %s, %y
  %t = trunc nuw i32 %r to i16
  %o = or disjoint i16 %t, %v
  store i16 %o, ptr %p
  %m = and i32 %r, 268435455
  ret i32 %m
}

; A mask whose cleared bits are read stays, and so do the flags of its shifts.
; CHECK-LABEL: @mask_kept
define i16 @mask_kept(i8 %x) {
  ; CHECK:      %[[W:.*]] = zext i8 %x to i16
  ; CHECK-NEXT: %[[A:.*]] = and i16 %[[W]], 15
  ; CHECK-NEXT: %e = shl nuw nsw i16 %[[A]], 9
  ; CHECK-NEXT: ret i16 %e
  %lo = and i8 %x, 15
  %lo16 = zext i8 %lo to i16
  %e = shl nuw nsw i16 %lo16, 9
  ret i16 %e
}

; Left alone: an op with another user, a shift left (its bits above 8 would
; differ), a non-constant operand, and an extension to i64.
; CHECK-LABEL: @unchanged
define void @unchanged(i8 %x, i8 %y, ptr %p) {
  ; CHECK: %a = and i8 %x, 15
  ; CHECK: zext i8 %a to i16
  ; CHECK: store i8 %a
  ; CHECK: %s = shl i8 %x, 4
  ; CHECK: zext i8 %s to i16
  ; CHECK: %v = and i8 %x, %y
  ; CHECK: zext i8 %v to i16
  ; CHECK: %l = lshr i8 %x, 4
  ; CHECK: zext i8 %l to i64
  %a = and i8 %x, 15
  %a16 = zext i8 %a to i16
  store i16 %a16, ptr %p
  store i8 %a, ptr %p
  %s = shl i8 %x, 4
  %s16 = zext i8 %s to i16
  store i16 %s16, ptr %p
  %v = and i8 %x, %y
  %v16 = zext i8 %v to i16
  store i16 %v16, ptr %p
  %l = lshr i8 %x, 4
  %l64 = zext i8 %l to i64
  store i64 %l64, ptr %p
  ret void
}
