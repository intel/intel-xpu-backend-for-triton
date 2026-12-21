; RUN: triton-llvm-opt -expand-subbyte-bitwise-and %s | FileCheck %s

; CHECK-LABEL: @and_i4
define i4 @and_i4(i4 %a, i4 %b) {
; CHECK-NOT: and i4
; CHECK:     [[A32:%.*]] = zext i4 %a to i32
; CHECK:     [[B32:%.*]] = zext i4 %b to i32
; CHECK:     [[R32:%.*]] = and i32 [[A32]], [[B32]]
; CHECK:     [[RES:%.*]] = trunc i32 [[R32]] to i4
; CHECK:     ret i4 [[RES]]
  %r = and i4 %a, %b
  ret i4 %r
}

; CHECK-LABEL: @and_i3
define i3 @and_i3(i3 %a, i3 %b) {
; CHECK-NOT: and i3
; CHECK:     [[A32:%.*]] = zext i3 %a to i32
; CHECK:     [[B32:%.*]] = zext i3 %b to i32
; CHECK:     [[R32:%.*]] = and i32 [[A32]], [[B32]]
; CHECK:     [[RES:%.*]] = trunc i32 [[R32]] to i3
; CHECK:     ret i3 [[RES]]
  %r = and i3 %a, %b
  ret i3 %r
}

; CHECK-LABEL: @and_i2
define i2 @and_i2(i2 %a, i2 %b) {
; CHECK-NOT: and i2
; CHECK:     [[A32:%.*]] = zext i2 %a to i32
; CHECK:     [[B32:%.*]] = zext i2 %b to i32
; CHECK:     [[R32:%.*]] = and i32 [[A32]], [[B32]]
; CHECK:     [[RES:%.*]] = trunc i32 [[R32]] to i2
; CHECK:     ret i2 [[RES]]
  %r = and i2 %a, %b
  ret i2 %r
}

; `and i1` is not touched: the SPIR-V translator emits it as OpLogicalAnd on
; OpTypeBool.
; CHECK-LABEL: @and_i1
define i1 @and_i1(i1 %a, i1 %b) {
; CHECK-NEXT: [[R:%.*]] = and i1 %a, %b
; CHECK-NEXT: ret i1 [[R]]
  %r = and i1 %a, %b
  ret i1 %r
}

; CHECK-LABEL: @and_v4i1
define <4 x i1> @and_v4i1(<4 x i1> %a, <4 x i1> %b) {
; CHECK-NEXT: [[R:%.*]] = and <4 x i1> %a, %b
; CHECK-NEXT: ret <4 x i1> [[R]]
  %r = and <4 x i1> %a, %b
  ret <4 x i1> %r
}

; >=8-bit `and` is not touched.
; CHECK-LABEL: @and_i8
define i8 @and_i8(i8 %a, i8 %b) {
; CHECK: and i8 %a, %b
  %r = and i8 %a, %b
  ret i8 %r
}

; Vector sub-byte `and` is widened element-wise via <K x i32>.
; CHECK-LABEL: @and_v4i4
define <4 x i4> @and_v4i4(<4 x i4> %a, <4 x i4> %b) {
; CHECK-NOT: and <4 x i4>
; CHECK:     [[A32:%.*]] = zext <4 x i4> %a to <4 x i32>
; CHECK:     [[B32:%.*]] = zext <4 x i4> %b to <4 x i32>
; CHECK:     [[R32:%.*]] = and <4 x i32> [[A32]], [[B32]]
; CHECK:     [[RES:%.*]] = trunc <4 x i32> [[R32]] to <4 x i4>
; CHECK:     ret <4 x i4> [[RES]]
  %r = and <4 x i4> %a, %b
  ret <4 x i4> %r
}
