// RUN: triton-opt %s --convert-triton-intel-gpu-to-llvm | FileCheck %s

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @fma_rn
  tt.func public @fma_rn(%ptr: !tt.ptr<f32>, %arg0: f32, %arg1: f32, %arg2: f32) {
    // CHECK: llvm.intr.fma
    %0 = math.fma %arg0, %arg1, %arg2 : f32
    tt.store %ptr, %0 : !tt.ptr<f32>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @fma_rz
  tt.func public @fma_rz(%ptr: !tt.ptr<f32>, %arg0: f32, %arg1: f32, %arg2: f32) {
    // CHECK: llvm.call spir_funccc @llvm.genx.GenISA.fma.rtz.f32(%arg1, %arg2, %arg3) {{.*}}memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none
    %0 = math.fma %arg0, %arg1, %arg2 toward_zero : f32
    tt.store %ptr, %0 : !tt.ptr<f32>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @fma_rd
  tt.func public @fma_rd(%ptr: !tt.ptr<f64>, %arg0: f64, %arg1: f64, %arg2: f64) {
    // CHECK: llvm.call spir_funccc @llvm.genx.GenISA.fma.rtn.f64(%arg1, %arg2, %arg3) {{.*}}memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none
    %0 = math.fma %arg0, %arg1, %arg2 downward : f64
    tt.store %ptr, %0 : !tt.ptr<f64>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @fma_ru
  tt.func public @fma_ru(%ptr: !tt.ptr<f32>, %arg0: f32, %arg1: f32, %arg2: f32) {
    // CHECK: llvm.call spir_funccc @llvm.genx.GenISA.fma.rtp.f32(%arg1, %arg2, %arg3) {{.*}}memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none
    %0 = math.fma %arg0, %arg1, %arg2 upward : f32
    tt.store %ptr, %0 : !tt.ptr<f32>
    tt.return
  }
}
