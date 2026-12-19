// RUN: triton-opt %s --split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefixes=CHECK,SCAN-ON
// RUN: env TRITON_INTEL_SUBGROUP_SCAN=0 triton-opt %s --split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s --check-prefixes=CHECK,SCAN-OFF

// COM: `tt.scan` lowers to the hardware sub-group scan when the scan axis covers
// COM: every lane of the sub-group, and to the generic shuffle chain otherwise.
// COM: The group operation operand is checked explicitly, not just the symbol:
// COM: Reduce/InclusiveScan/ExclusiveScan share one symbol and differ only in
// COM: that constant (0/1/2), so a symbol-only check would accept a wrong scan.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_1d_i32_add
  tt.func public @scan_1d_i32_add(%f : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // SCAN-ON:          [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT:     [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT:     llvm.call spir_funccc @_Z27__spirv_GroupNonUniformIAddiij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    // SCAN-ON-NOT:      sub_group_shuffle_up
    // SCAN-OFF-NOT:     GroupNonUniform
    // SCAN-OFF-COUNT-5: llvm.call spir_funccc @_Z20sub_group_shuffle_upij
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi32, #blocked>
  }
}

// -----

// COM: `arith.addf` keeps the shuffle scan even when the axis fills the sub-group.
// COM: The hardware add scan seeds with +0.0 and turns a prefix of only -0.0 into
// COM: +0.0 (intel-xpu-backend-for-triton#9237); the shuffle scan has no seed, so it keeps the sign of zero.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_1d_f32_add
  tt.func public @scan_1d_f32_add(%f : tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked> {
    // CHECK-NOT:     GroupNonUniform
    // CHECK-COUNT-5: llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xf32, #blocked>
  }
}

// -----

// COM: `reverse = true` flips the lane order before and after the in-warp phase.
// COM: A forward inclusive scan between the two flips is the reverse scan.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_1d_f32_mul_reverse
  tt.func public @scan_1d_f32_mul_reverse(%f : tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked> {
    // SCAN-ON:      [[FLIP:%.*]] = llvm.call spir_funccc @_Z21sub_group_shuffle_xorfj
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: [[SCANNED:%.*]] = llvm.call spir_funccc @_Z27__spirv_GroupNonUniformFMuliif([[SUBGROUP]], [[INCLUSIVE]], [[FLIP]]) {{.*}} : (i32, i32, f32) -> f32
    // SCAN-ON:      llvm.call spir_funccc @_Z21sub_group_shuffle_xorfj([[SCANNED]], %{{.*}})
    // SCAN-ON-NOT:  sub_group_shuffle_up
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.mulf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = true} : (tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xf32, #blocked>
  }
}

// -----

// COM: More than one element per thread: the intra-thread scan runs first, then a
// COM: single builtin scans the per-thread totals. The one remaining shuffle_up is
// COM: the intra-thread carry, not part of the in-warp scan.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_1d_multi_elem_per_thread
  tt.func public @scan_1d_multi_elem_per_thread(%f : tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    // SCAN-ON:         [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT:    [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT:    llvm.call spir_funccc @_Z27__spirv_GroupNonUniformIAddiij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    // SCAN-ON-COUNT-1: llvm.call spir_funccc @_Z20sub_group_shuffle_upij
    // SCAN-ON-NOT:     sub_group_shuffle_up
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<128xi32, #blocked>
  }
}

// -----

// COM: More than one warp along the scan axis: the builtin replaces the in-warp
// COM: phase only, the cross-warp phase still goes through shared memory.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_1d_multi_axis_warp
  tt.func public @scan_1d_multi_axis_warp(%f : tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: [[WARPTOTAL:%.*]] = llvm.call spir_funccc @_Z27__spirv_GroupNonUniformIAddiij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    // SCAN-ON:      llvm.store [[WARPTOTAL]], %{{.*}} : i32, !llvm.ptr<3>
    // SCAN-ON:      triton_gen.barrier {mem_fence = Local}
    // SCAN-ON:      llvm.load %{{.*}} : !llvm.ptr<3> -> i32
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<128xi32, #blocked>
  }
}

// -----

// COM: Op and element type coverage. `i1` uses the logical group ops.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_f32_mul
  tt.func public @scan_f32_mul(%f : tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z27__spirv_GroupNonUniformFMuliif([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, f32) -> f32
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.mulf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xf32, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i32_mul
  tt.func public @scan_i32_mul(%f : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z27__spirv_GroupNonUniformIMuliij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.muli %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi32, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i32_maxsi
  tt.func public @scan_i32_maxsi(%f : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z27__spirv_GroupNonUniformSMaxiij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.maxsi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi32, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i32_minui
  tt.func public @scan_i32_minui(%f : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z27__spirv_GroupNonUniformUMiniij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.minui %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi32, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i32_andi
  tt.func public @scan_i32_andi(%f : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z33__spirv_GroupNonUniformBitwiseAndiij([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i32) -> i32
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.andi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi32, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_andi
  tt.func public @scan_i1_andi(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z33__spirv_GroupNonUniformLogicalAndiib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.andi %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_ori
  tt.func public @scan_i1_ori(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z32__spirv_GroupNonUniformLogicalOriib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.ori %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_xori
  tt.func public @scan_i1_xori(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z33__spirv_GroupNonUniformLogicalXoriib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.xori %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_muli
  tt.func public @scan_i1_muli(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z33__spirv_GroupNonUniformLogicalAndiib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.muli %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }
}

// -----

// COM: Negative: the scan axis holds 16 of the 32 lanes. The builtin scans the
// COM: whole sub-group all-or-nothing and SPIR-V has no portable clustered scan,
// COM: so the shuffle chain must be kept.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_2d_subwarp_axis
  tt.func public @scan_2d_subwarp_axis(%f : tensor<2x16xi32, #blocked>) -> tensor<2x16xi32, #blocked> {
    // CHECK-NOT:      GroupNonUniform
    // CHECK-COUNT-4:  llvm.call spir_funccc @_Z20sub_group_shuffle_upij
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 1 : i32, reverse = false} : (tensor<2x16xi32, #blocked>) -> tensor<2x16xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<2x16xi32, #blocked>
  }
}

// -----

// COM: Negative: only 8 lanes hold unique data even though the encoding names 32
// COM: threads per warp, so the gate must use the unique-data lane count.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_1d_subwarp_axis
  tt.func public @scan_1d_subwarp_axis(%f : tensor<8xi32, #blocked>) -> tensor<8xi32, #blocked> {
    // CHECK-NOT:     GroupNonUniform
    // CHECK-COUNT-3: llvm.call spir_funccc @_Z20sub_group_shuffle_upij
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<8xi32, #blocked>) -> tensor<8xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<8xi32, #blocked>
  }
}

// -----

// COM: Negative: a tuple scan would need one builtin per component; not supported.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_multi_operand
  tt.func public @scan_multi_operand(%f : tensor<32xi32, #blocked>, %h : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // CHECK-NOT:      GroupNonUniform
    // CHECK-COUNT-10: llvm.call spir_funccc @_Z20sub_group_shuffle_upij
    %g:2 = "tt.scan" (%f, %h) ({
    ^bb0(%a0: i32, %a1: i32, %b0: i32, %b1: i32):
      %r0 = arith.addi %a0, %b0 : i32
      %r1 = arith.addi %a1, %b1 : i32
      tt.scan.return %r0, %r1 : i32, i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>)
    // CHECK: llvm.return
    tt.return %g#0 : tensor<32xi32, #blocked>
  }
}

// -----

// COM: Negative: the combine region is not a single binary op on the block args.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_select_combine
  tt.func public @scan_select_combine(%f : tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    // CHECK-NOT:     GroupNonUniform
    // CHECK-COUNT-5: llvm.call spir_funccc @_Z20sub_group_shuffle_upij
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.cmpi slt, %a, %b : i32
      %r = arith.select %c, %b, %a : i32
      tt.scan.return %r : i32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi32, #blocked>
  }
}

// -----

// COM: `i1` add is mod 2 and signed `i1` true is -1, so add scans with Xor,
// COM: maxsi with And and minsi with Or.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_addi
  tt.func public @scan_i1_addi(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:          [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT:     [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT:     llvm.call spir_funccc @_Z33__spirv_GroupNonUniformLogicalXoriib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    // SCAN-OFF-NOT:     GroupNonUniform
    // SCAN-OFF-COUNT-5: llvm.call spir_funccc @_Z20sub_group_shuffle_upcj
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.addi %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_maxsi
  tt.func public @scan_i1_maxsi(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z33__spirv_GroupNonUniformLogicalAndiib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.maxsi %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_i1_minsi
  tt.func public @scan_i1_minsi(%f : tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked> {
    // SCAN-ON:      [[SUBGROUP:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // SCAN-ON-NEXT: [[INCLUSIVE:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // SCAN-ON-NEXT: llvm.call spir_funccc @_Z32__spirv_GroupNonUniformLogicalOriib([[SUBGROUP]], [[INCLUSIVE]], %{{.*}}) {{.*}} : (i32, i32, i1) -> i1
    %g = "tt.scan" (%f) ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.minsi %a, %b : i1
      tt.scan.return %r : i1
    }) {axis = 0 : i32, reverse = false} : (tensor<32xi1, #blocked>) -> tensor<32xi1, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xi1, #blocked>
  }
}

// -----

// COM: Negative: SPIR-V group FMax/FMin pick the numeric operand like
// COM: `arith.maxnumf`/`minnumf`, but leave an all-NaN set undefined, which a scan
// COM: hits on every leading-NaN prefix. Rejected rather than lowered to them.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_f32_maxnumf
  tt.func public @scan_f32_maxnumf(%f : tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked> {
    // CHECK-NOT:     GroupNonUniformFMax
    // CHECK-COUNT-5: llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maxnumf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xf32, #blocked>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_f32_minnumf
  tt.func public @scan_f32_minnumf(%f : tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked> {
    // CHECK-NOT:     GroupNonUniformFMin
    // CHECK-COUNT-5: llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.minnumf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = false} : (tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32xf32, #blocked>
  }
}

// -----

// COM: The CI `prefix_sums` 32x64 tile scanned along the rows: two lanes, four
// COM: warps and four register blocks hold the axis. The in-warp phase only shifts
// COM: lanes by a fixed distance, and one shared-memory round with a single barrier
// COM: combines the warps and the blocks: no shuffle with a computed lane index
// COM: and no butterfly exchange of the totals.

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_2d_axis0_warps_and_blocks
  tt.func public @scan_2d_axis0_warps_and_blocks(%f : tensor<32x64xf32, #blocked>) -> tensor<32x64xf32, #blocked> {
    // CHECK-NOT: sub_group_shuffle_xor
    // CHECK-NOT: @_Z17sub_group_shufflefj
    // CHECK:     llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    // CHECK-NOT: sub_group_shuffle_xor
    // CHECK-NOT: @_Z17sub_group_shufflefj
    // CHECK:     triton_gen.barrier {mem_fence = Local}
    // CHECK-NOT: sub_group_shuffle_xor
    // CHECK-NOT: @_Z17sub_group_shufflefj
    // CHECK-NOT: triton_gen.barrier
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = false} : (tensor<32x64xf32, #blocked>) -> tensor<32x64xf32, #blocked>
    // CHECK: llvm.return
    tt.return %g : tensor<32x64xf32, #blocked>
  }
}

// -----

// COM: Layouts other than blocked take core's scan lowering, which shuffles through
// COM: `TargetInfo::shuffleUp` and `shuffleDown`: a sub-group shuffle by the round's
// COM: distance d = 1, 2, 4, 8, selected where the source lane is in bounds, which
// COM: the target derives from the lane id: lane >= d up, lane < 16 - d down.

#linear = #ttg.linear<{register = [], lane = [[1], [2], [4], [8]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @scan_linear_16_lanes(
  tt.func public @scan_linear_16_lanes(%f : tensor<16xf32, #linear>) -> tensor<16xf32, #linear> {
    // CHECK-NOT: GroupNonUniform
    // COM: Skip the index computation of the layout, which also masks with 15.
    // CHECK:     llvm.xor
    // CHECK:     [[B1:%.*]] = llvm.mlir.constant(1 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE1:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN1:%.*]] = llvm.icmp "sge" [[LANE1]], [[B1]] : i32
    // CHECK:     llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    // CHECK:     llvm.select [[IN1]]
    // CHECK:     [[B2:%.*]] = llvm.mlir.constant(2 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE2:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN2:%.*]] = llvm.icmp "sge" [[LANE2]], [[B2]] : i32
    // CHECK:     llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    // CHECK:     llvm.select [[IN2]]
    // CHECK:     [[B4:%.*]] = llvm.mlir.constant(4 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE4:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN4:%.*]] = llvm.icmp "sge" [[LANE4]], [[B4]] : i32
    // CHECK:     llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    // CHECK:     llvm.select [[IN4]]
    // CHECK:     [[B8:%.*]] = llvm.mlir.constant(8 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE8:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN8:%.*]] = llvm.icmp "sge" [[LANE8]], [[B8]] : i32
    // CHECK:     llvm.call spir_funccc @_Z20sub_group_shuffle_upfj
    // CHECK:     llvm.select [[IN8]]
    // CHECK-NOT: sub_group_shuffle_down
    // CHECK:     llvm.return
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = false} : (tensor<16xf32, #linear>) -> tensor<16xf32, #linear>
    tt.return %g : tensor<16xf32, #linear>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @scan_linear_16_lanes_reverse(
  tt.func public @scan_linear_16_lanes_reverse(%f : tensor<16xf32, #linear>) -> tensor<16xf32, #linear> {
    // CHECK-NOT: GroupNonUniform
    // COM: Skip the index computation of the layout, which also masks with 15.
    // CHECK:     llvm.xor
    // CHECK:     [[B1:%.*]] = llvm.mlir.constant(15 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE1:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN1:%.*]] = llvm.icmp "ult" [[LANE1]], [[B1]] : i32
    // CHECK:     llvm.call spir_funccc @_Z22sub_group_shuffle_downfj
    // CHECK:     llvm.select [[IN1]]
    // CHECK:     [[B2:%.*]] = llvm.mlir.constant(14 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE2:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN2:%.*]] = llvm.icmp "ult" [[LANE2]], [[B2]] : i32
    // CHECK:     llvm.call spir_funccc @_Z22sub_group_shuffle_downfj
    // CHECK:     llvm.select [[IN2]]
    // CHECK:     [[B4:%.*]] = llvm.mlir.constant(12 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE4:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN4:%.*]] = llvm.icmp "ult" [[LANE4]], [[B4]] : i32
    // CHECK:     llvm.call spir_funccc @_Z22sub_group_shuffle_downfj
    // CHECK:     llvm.select [[IN4]]
    // CHECK:     [[B8:%.*]] = llvm.mlir.constant(8 : i32) : i32
    // CHECK:     llvm.call spir_funccc @_Z12get_local_idj
    // CHECK:     [[LANE8:%.*]] = llvm.and %{{.*}}, %{{.*}} : i32
    // CHECK:     [[IN8:%.*]] = llvm.icmp "ult" [[LANE8]], [[B8]] : i32
    // CHECK:     llvm.call spir_funccc @_Z22sub_group_shuffle_downfj
    // CHECK:     llvm.select [[IN8]]
    // CHECK-NOT: sub_group_shuffle_up
    // CHECK:     llvm.return
    %g = "tt.scan" (%f) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.scan.return %r : f32
    }) {axis = 0 : i32, reverse = true} : (tensor<16xf32, #linear>) -> tensor<16xf32, #linear>
    tt.return %g : tensor<16xf32, #linear>
  }
}
