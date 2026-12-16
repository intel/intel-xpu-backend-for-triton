; RUN: triton-llvm-opt -expand-subbyte-vector-bitcast %s | FileCheck %s

; The rewrite assumes the little-endian lane order of SPIR-V targets, so a
; big-endian module is left untouched.
target datalayout = "E"

; CHECK-LABEL: @big_endian_untouched
define i1 @big_endian_untouched(<2 x i1> %bits) {
; CHECK-NEXT:  [[BC:%.*]] = bitcast <2 x i1> %bits to i2
; CHECK-NEXT:  [[NE:%.*]] = icmp ne i2 [[BC]], 0
; CHECK-NEXT:  ret i1 [[NE]]
  %bc = bitcast <2 x i1> %bits to i2
  %ne = icmp ne i2 %bc, 0
  ret i1 %ne
}
