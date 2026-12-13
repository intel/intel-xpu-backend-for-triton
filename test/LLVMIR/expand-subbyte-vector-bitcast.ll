; RUN: triton-llvm-opt -expand-subbyte-vector-bitcast %s | FileCheck %s

; A `bitcast <K x i1> to <M x iN>` (N<8) read back via extractelement and tested
; with icmp eq/ne <const> is rewritten onto the source i1 lanes, so no sub-byte
; integer type (scalar iN or <M x iN> vector) reaches the SPIR-V translator

; "any of the first two lanes set": icmp ne <lane0>, 0 lowers to
; not((not bit0) and (not bit1)), i.e. bit0 or bit1, over the source i1 lanes.
; CHECK-LABEL: @any_of_first_two
define i1 @any_of_first_two(<4 x float> %v) {
; CHECK-NOT:   bitcast <4 x i1> {{.*}} to <2 x i2>
; CHECK-NOT:   extractelement <2 x i2>
; CHECK-NOT:    i2
; CHECK:       [[CMP:%.*]] = fcmp ule <4 x float> %v,
; CHECK:       [[B0:%.*]] = extractelement <4 x i1> [[CMP]], i64 0
; CHECK:       [[N0:%.*]] = xor i1 [[B0]], true
; CHECK:       [[B1:%.*]] = extractelement <4 x i1> [[CMP]], i64 1
; CHECK:       [[N1:%.*]] = xor i1 [[B1]], true
; CHECK:       [[AND:%.*]] = and i1 [[N0]], [[N1]]
; CHECK:       [[NE:%.*]] = xor i1 [[AND]], true
; CHECK:       ret i1 [[NE]]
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
; CHECK-NOT:   i2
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

; A scalar result with any user that is not icmp eq/ne <const> is left
; untouched, including its compares.
; CHECK-LABEL: @scalar_other_user_untouched
define i32 @scalar_other_user_untouched(<2 x i1> %bits) {
; CHECK:       [[BC:%.*]] = bitcast <2 x i1> %bits to i2
; CHECK-NEXT:  [[NE:%.*]] = icmp ne i2 [[BC]], 0
; CHECK-NEXT:  [[Z:%.*]] = zext i2 [[BC]] to i32
  %bc = bitcast <2 x i1> %bits to i2
  %ne = icmp ne i2 %bc, 0
  %z = zext i2 %bc to i32
  %s = select i1 %ne, i32 %z, i32 7
  ret i32 %s
}

; Neither an ordered compare nor a compare with a non-constant is rewritten.
; CHECK-LABEL: @scalar_non_equality_untouched
define i1 @scalar_non_equality_untouched(<2 x i1> %bits) {
; CHECK:       [[BC:%.*]] = bitcast <2 x i1> %bits to i2
; CHECK-NEXT:  icmp ult i2 [[BC]], -2
  %bc = bitcast <2 x i1> %bits to i2
  %lt = icmp ult i2 %bc, 2
  ret i1 %lt
}

; CHECK-LABEL: @scalar_compare_with_value_untouched
define i1 @scalar_compare_with_value_untouched(<2 x i1> %bits, i2 %x) {
; CHECK:       [[BC:%.*]] = bitcast <2 x i1> %bits to i2
; CHECK-NEXT:  icmp eq i2 [[BC]], %x
  %bc = bitcast <2 x i1> %bits to i2
  %eq = icmp eq i2 %bc, %x
  ret i1 %eq
}

; A scalar of 8 bits or more is no sub-byte type and is left untouched.
; CHECK-LABEL: @scalar_i8_untouched
define i1 @scalar_i8_untouched(<8 x i1> %bits) {
; CHECK:       [[BC:%.*]] = bitcast <8 x i1> %bits to i8
; CHECK-NEXT:  [[NE:%.*]] = icmp ne i8 [[BC]], 0
; CHECK-NEXT:  ret i1 [[NE]]
  %bc = bitcast <8 x i1> %bits to i8
  %ne = icmp ne i8 %bc, 0
  ret i1 %ne
}
