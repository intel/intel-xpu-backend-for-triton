; RUN: triton-llvm-opt -expand-subbyte-ctpop %s | FileCheck %s
; RUN: triton-llvm-opt -expand-subbyte-vector-bitcast -expand-subbyte-ctpop %s | FileCheck %s --check-prefix=BOTH

; IGC crashes on a sub-byte llvm.ctpop (#9270), so it is widened through i32.

; CHECK-LABEL: @ctpop_i2
define i1 @ctpop_i2(i2 %x) {
; CHECK-NEXT:  [[Z:%.*]] = zext i2 %x to i32
; CHECK-NEXT:  [[P:%.*]] = call i32 @llvm.ctpop.i32(i32 [[Z]])
; CHECK-NEXT:  [[T:%.*]] = trunc i32 [[P]] to i2
; CHECK-NEXT:  [[R:%.*]] = trunc i2 [[T]] to i1
; CHECK-NEXT:  ret i1 [[R]]
  %p = call i2 @llvm.ctpop.i2(i2 %x)
  %r = trunc i2 %p to i1
  ret i1 %r
}

; CHECK-LABEL: @ctpop_v2i3
define <2 x i3> @ctpop_v2i3(<2 x i3> %x) {
; CHECK-NEXT:  [[Z:%.*]] = zext <2 x i3> %x to <2 x i32>
; CHECK-NEXT:  [[P:%.*]] = call <2 x i32> @llvm.ctpop.v2i32(<2 x i32> [[Z]])
; CHECK-NEXT:  [[T:%.*]] = trunc <2 x i32> [[P]] to <2 x i3>
; CHECK-NEXT:  ret <2 x i3> [[T]]
  %p = call <2 x i3> @llvm.ctpop.v2i3(<2 x i3> %x)
  ret <2 x i3> %p
}

; 8 bits or more are left untouched.
; CHECK-LABEL: @ctpop_i8_untouched
define i8 @ctpop_i8_untouched(i8 %x) {
; CHECK-NEXT:  [[P:%.*]] = call i8 @llvm.ctpop.i8(i8 %x)
; CHECK-NEXT:  ret i8 [[P]]
  %p = call i8 @llvm.ctpop.i8(i8 %x)
  ret i8 %p
}

; The `^` over the two elements a thread holds, as LLVM forms it: with both
; rewrites neither the bitcast from i1 lanes nor the sub-byte ctpop is left.
; BOTH-LABEL: @xor_of_two_lanes
; BOTH-NOT:    bitcast
; BOTH-NOT:    ctpop.i2
; BOTH:        call i32 @llvm.ctpop.i32
; BOTH-NOT:    bitcast
; BOTH-NOT:    ctpop.i2
; BOTH:        ret i1
define i1 @xor_of_two_lanes(<2 x i1> %bits) {
  %bc = bitcast <2 x i1> %bits to i2
  %p = call i2 @llvm.ctpop.i2(i2 %bc)
  %t = trunc i2 %p to i1
  ret i1 %t
}
