; RUN: triton-llvm-opt -expand-subbyte-vector-bitcast %s | FileCheck %s

; A `bitcast <K x i1> to <M x iN>` or `to iN` (N<8) tested only with icmp eq/ne
; <const> (through extractelement for a vector) is rewritten onto the source i1
; lanes, so no sub-byte integer type reaches the SPIR-V translator. A bitcast
; with any other user is replaced by its value built from the lanes in i8, so
; no sub-byte bitcast from i1 lanes is left.

; "any of the first two lanes set": icmp ne <lane0>, 0 lowers to
; not((not bit0) and (not bit1)), i.e. bit0 or bit1, over the source i1 lanes.
; CHECK-LABEL: @any_of_first_two
define i1 @any_of_first_two(<4 x float> %v) {
; CHECK:       [[CMP:%.*]] = fcmp ule <4 x float> %v,
; CHECK-NEXT:  [[B0:%.*]] = extractelement <4 x i1> [[CMP]], i64 0
; CHECK-NEXT:  [[N0:%.*]] = xor i1 [[B0]], true
; CHECK-NEXT:  [[B1:%.*]] = extractelement <4 x i1> [[CMP]], i64 1
; CHECK-NEXT:  [[N1:%.*]] = xor i1 [[B1]], true
; CHECK-NEXT:  [[AND:%.*]] = and i1 [[N0]], [[N1]]
; CHECK-NEXT:  [[NE:%.*]] = xor i1 [[AND]], true
; CHECK-NEXT:  ret i1 [[NE]]
  %cmp = fcmp ule <4 x float> %v, <float 1.0, float 1.0, float poison, float poison>
  %bc = bitcast <4 x i1> %cmp to <2 x i2>
  %e = extractelement <2 x i2> %bc, i64 0
  %ne = icmp ne i2 %e, 0
  ret i1 %ne
}

; icmp eq <lane1>, 3 (both bits set): (bit2 and bit3).
; CHECK-LABEL: @lane_one_eq_three
define i1 @lane_one_eq_three(<4 x i1> %bits) {
; CHECK-NOT:    i2
; CHECK:       [[B2:%.*]] = extractelement <4 x i1> %bits, i64 2
; CHECK:       [[B3:%.*]] = extractelement <4 x i1> %bits, i64 3
; CHECK:       [[AND:%.*]] = and i1 [[B2]], [[B3]]
; CHECK:       ret i1 [[AND]]
  %bc = bitcast <4 x i1> %bits to <2 x i2>
  %e = extractelement <2 x i2> %bc, i64 1
  %eq = icmp eq i2 %e, 3
  ret i1 %eq
}

; A wider (>=8-bit) integer vector bitcast is left untouched.
; CHECK-LABEL: @vec_i8_untouched
define i8 @vec_i8_untouched(<4 x i16> %v) {
; CHECK:       [[BC:%.*]] = bitcast <4 x i16> %v to <8 x i8>
; CHECK:       extractelement <8 x i8> [[BC]]
  %bc = bitcast <4 x i16> %v to <8 x i8>
  %e = extractelement <8 x i8> %bc, i64 0
  ret i8 %e
}

; A scalar sub-byte result is a single lane compared directly. This is the OR
; over the two elements a thread holds of a tensor assert condition (#9270):
; icmp ne %bc, 0 lowers to not((not bit0) and (not bit1)).
; CHECK-LABEL: @scalar_any_of_two
define i1 @scalar_any_of_two(<2 x i64> %v) {
; CHECK:       [[CMP:%.*]] = icmp ugt <2 x i64> %v, splat (i64 29999)
; CHECK-NEXT:  [[B0:%.*]] = extractelement <2 x i1> [[CMP]], i64 0
; CHECK-NEXT:  [[N0:%.*]] = xor i1 [[B0]], true
; CHECK-NEXT:  [[B1:%.*]] = extractelement <2 x i1> [[CMP]], i64 1
; CHECK-NEXT:  [[N1:%.*]] = xor i1 [[B1]], true
; CHECK-NEXT:  [[AND:%.*]] = and i1 [[N0]], [[N1]]
; CHECK-NEXT:  [[NE:%.*]] = xor i1 [[AND]], true
; CHECK-NEXT:  ret i1 [[NE]]
  %cmp = icmp ugt <2 x i64> %v, splat (i64 29999)
  %bc = bitcast <2 x i1> %cmp to i2
  %ne = icmp ne i2 %bc, 0
  ret i1 %ne
}

; icmp eq %bc, 5 (0b101): bits 0 and 2 set, bit 1 clear. Every compare of the
; same bitcast is rewritten.
; CHECK-LABEL: @scalar_eq_five_and_ne_zero
define i1 @scalar_eq_five_and_ne_zero(<3 x i1> %bits) {
; CHECK-NOT:   i3
; CHECK:       [[B0:%.*]] = extractelement <3 x i1> %bits, i64 0
; CHECK-NEXT:  [[B1:%.*]] = extractelement <3 x i1> %bits, i64 1
; CHECK-NEXT:  [[N1:%.*]] = xor i1 [[B1]], true
; CHECK-NEXT:  [[A1:%.*]] = and i1 [[B0]], [[N1]]
; CHECK-NEXT:  [[B2:%.*]] = extractelement <3 x i1> %bits, i64 2
; CHECK-NEXT:  [[EQ:%.*]] = and i1 [[A1]], [[B2]]
; CHECK-NEXT:  [[C0:%.*]] = extractelement <3 x i1> %bits, i64 0
; CHECK-NEXT:  [[D0:%.*]] = xor i1 [[C0]], true
; CHECK-NEXT:  [[C1:%.*]] = extractelement <3 x i1> %bits, i64 1
; CHECK-NEXT:  [[D1:%.*]] = xor i1 [[C1]], true
; CHECK-NEXT:  [[E1:%.*]] = and i1 [[D0]], [[D1]]
; CHECK-NEXT:  [[C2:%.*]] = extractelement <3 x i1> %bits, i64 2
; CHECK-NEXT:  [[D2:%.*]] = xor i1 [[C2]], true
; CHECK-NEXT:  [[E2:%.*]] = and i1 [[E1]], [[D2]]
; CHECK-NEXT:  [[NE:%.*]] = xor i1 [[E2]], true
; CHECK-NEXT:  [[R:%.*]] = and i1 [[EQ]], [[NE]]
; CHECK-NEXT:  ret i1 [[R]]
  %bc = bitcast <3 x i1> %bits to i3
  %eq = icmp eq i3 %bc, 5
  %ne = icmp ne i3 %bc, 0
  %r = and i1 %eq, %ne
  ret i1 %r
}

; A bitcast with any user that is not icmp eq/ne <const> is replaced by its
; value built from the lanes in i8 (bit i from lane i), its compares included.
; CHECK-LABEL: @scalar_other_user_from_lanes
define i32 @scalar_other_user_from_lanes(<2 x i1> %bits) {
; CHECK-NEXT:  [[B0:%.*]] = extractelement <2 x i1> %bits, i64 0
; CHECK-NEXT:  [[Z0:%.*]] = zext i1 [[B0]] to i8
; CHECK-NEXT:  [[B1:%.*]] = extractelement <2 x i1> %bits, i64 1
; CHECK-NEXT:  [[Z1:%.*]] = zext i1 [[B1]] to i8
; CHECK-NEXT:  [[S1:%.*]] = shl i8 [[Z1]], 1
; CHECK-NEXT:  [[OR:%.*]] = or i8 [[Z0]], [[S1]]
; CHECK-NEXT:  [[V:%.*]] = trunc i8 [[OR]] to i2
; CHECK-NEXT:  [[NE:%.*]] = icmp ne i2 [[V]], 0
; CHECK-NEXT:  [[Z:%.*]] = zext i2 [[V]] to i32
  %bc = bitcast <2 x i1> %bits to i2
  %ne = icmp ne i2 %bc, 0
  %z = zext i2 %bc to i32
  %s = select i1 %ne, i32 %z, i32 7
  ret i32 %s
}

; The `^` over the two elements a thread holds: LLVM forms
; `trunc (ctpop (bitcast <2 x i1> to i2)) to i1` (#9270).
; CHECK-LABEL: @scalar_ctpop_from_lanes
define i1 @scalar_ctpop_from_lanes(<2 x i1> %bits) {
; CHECK-NEXT:  [[B0:%.*]] = extractelement <2 x i1> %bits, i64 0
; CHECK-NEXT:  [[Z0:%.*]] = zext i1 [[B0]] to i8
; CHECK-NEXT:  [[B1:%.*]] = extractelement <2 x i1> %bits, i64 1
; CHECK-NEXT:  [[Z1:%.*]] = zext i1 [[B1]] to i8
; CHECK-NEXT:  [[S1:%.*]] = shl i8 [[Z1]], 1
; CHECK-NEXT:  [[OR:%.*]] = or i8 [[Z0]], [[S1]]
; CHECK-NEXT:  [[V:%.*]] = trunc i8 [[OR]] to i2
; CHECK-NEXT:  [[P:%.*]] = call i2 @llvm.ctpop.i2(i2 [[V]])
; CHECK-NEXT:  [[T:%.*]] = trunc i2 [[P]] to i1
; CHECK-NEXT:  ret i1 [[T]]
  %bc = bitcast <2 x i1> %bits to i2
  %p = call i2 @llvm.ctpop.i2(i2 %bc)
  %t = trunc i2 %p to i1
  ret i1 %t
}

; With four elements per thread the `^` reads lane 0 of a `<2 x i2>`. The whole
; vector is built: lane j from source lanes 2j and 2j+1.
; CHECK-LABEL: @vec_ctpop_from_lanes
define i1 @vec_ctpop_from_lanes(<4 x i1> %bits) {
; CHECK-NEXT:  [[B0:%.*]] = extractelement <4 x i1> %bits, i64 0
; CHECK-NEXT:  [[Z0:%.*]] = zext i1 [[B0]] to i8
; CHECK-NEXT:  [[B1:%.*]] = extractelement <4 x i1> %bits, i64 1
; CHECK-NEXT:  [[Z1:%.*]] = zext i1 [[B1]] to i8
; CHECK-NEXT:  [[S1:%.*]] = shl i8 [[Z1]], 1
; CHECK-NEXT:  [[O0:%.*]] = or i8 [[Z0]], [[S1]]
; CHECK-NEXT:  [[T0:%.*]] = trunc i8 [[O0]] to i2
; CHECK-NEXT:  [[V0:%.*]] = insertelement <2 x i2> poison, i2 [[T0]], i64 0
; CHECK-NEXT:  [[B2:%.*]] = extractelement <4 x i1> %bits, i64 2
; CHECK-NEXT:  [[Z2:%.*]] = zext i1 [[B2]] to i8
; CHECK-NEXT:  [[B3:%.*]] = extractelement <4 x i1> %bits, i64 3
; CHECK-NEXT:  [[Z3:%.*]] = zext i1 [[B3]] to i8
; CHECK-NEXT:  [[S3:%.*]] = shl i8 [[Z3]], 1
; CHECK-NEXT:  [[O1:%.*]] = or i8 [[Z2]], [[S3]]
; CHECK-NEXT:  [[T1:%.*]] = trunc i8 [[O1]] to i2
; CHECK-NEXT:  [[V1:%.*]] = insertelement <2 x i2> [[V0]], i2 [[T1]], i64 1
; CHECK-NEXT:  [[E:%.*]] = extractelement <2 x i2> [[V1]], i64 0
; CHECK-NEXT:  [[P:%.*]] = call i2 @llvm.ctpop.i2(i2 [[E]])
  %bc = bitcast <4 x i1> %bits to <2 x i2>
  %e = extractelement <2 x i2> %bc, i64 0
  %p = call i2 @llvm.ctpop.i2(i2 %e)
  %t = trunc i2 %p to i1
  ret i1 %t
}

; Neither an ordered compare nor a compare with a non-constant is rewritten
; onto the lanes; they read the built value.
; CHECK-LABEL: @scalar_non_equality_from_lanes
define i1 @scalar_non_equality_from_lanes(<2 x i1> %bits) {
; CHECK-NOT:   bitcast
; CHECK:       [[V:%.*]] = trunc i8 {{%.*}} to i2
; CHECK-NEXT:  icmp ult i2 [[V]], -2
  %bc = bitcast <2 x i1> %bits to i2
  %lt = icmp ult i2 %bc, 2
  ret i1 %lt
}

; Three lanes: bit 2 comes from lane 2, shifted by 2.
; CHECK-LABEL: @scalar_compare_with_value_from_lanes
define i1 @scalar_compare_with_value_from_lanes(<3 x i1> %bits, i3 %x) {
; CHECK-NEXT:  [[B0:%.*]] = extractelement <3 x i1> %bits, i64 0
; CHECK-NEXT:  [[Z0:%.*]] = zext i1 [[B0]] to i8
; CHECK-NEXT:  [[B1:%.*]] = extractelement <3 x i1> %bits, i64 1
; CHECK-NEXT:  [[Z1:%.*]] = zext i1 [[B1]] to i8
; CHECK-NEXT:  [[S1:%.*]] = shl i8 [[Z1]], 1
; CHECK-NEXT:  [[O1:%.*]] = or i8 [[Z0]], [[S1]]
; CHECK-NEXT:  [[B2:%.*]] = extractelement <3 x i1> %bits, i64 2
; CHECK-NEXT:  [[Z2:%.*]] = zext i1 [[B2]] to i8
; CHECK-NEXT:  [[S2:%.*]] = shl i8 [[Z2]], 2
; CHECK-NEXT:  [[O2:%.*]] = or i8 [[O1]], [[S2]]
; CHECK-NEXT:  [[V:%.*]] = trunc i8 [[O2]] to i3
; CHECK-NEXT:  icmp eq i3 [[V]], %x
  %bc = bitcast <3 x i1> %bits to i3
  %eq = icmp eq i3 %bc, %x
  ret i1 %eq
}

; A bitcast with no users is erased too.
; CHECK-LABEL: @unused_bitcast_erased
define void @unused_bitcast_erased(<2 x i1> %bits) {
; CHECK-NEXT:  ret void
  %bc = bitcast <2 x i1> %bits to i2
  ret void
}

; A scalar of 8 bits or more is not a sub-byte type and is left untouched.
; CHECK-LABEL: @scalar_i8_untouched
define i1 @scalar_i8_untouched(<8 x i1> %bits) {
; CHECK:       [[BC:%.*]] = bitcast <8 x i1> %bits to i8
; CHECK-NEXT:  [[NE:%.*]] = icmp ne i8 [[BC]], 0
; CHECK-NEXT:  ret i1 [[NE]]
  %bc = bitcast <8 x i1> %bits to i8
  %ne = icmp ne i8 %bc, 0
  ret i1 %ne
}
