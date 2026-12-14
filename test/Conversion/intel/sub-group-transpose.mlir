// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm --convert-tritongen-to-llvm | FileCheck %s

// COM: Rows are 16-byte aligned, as sub-group block writes require (#9244). The sub-group synchronizes before
// COM: and after the per-lane row loads (scope Subgroup = 3, AcquireRelease | WorkgroupMemory = 264).

// Basic 16x16 transpose test

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_f16(
  tt.func @test_f16(%arg0: tensor<16x16xf16, #blocked>) -> tensor<16x16xf16, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f16 to i16
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i16
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i16
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi16>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i16 to f16
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #blocked1>
    tt.return %0 : tensor<16x16xf16, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_bf16(
  tt.func @test_bf16(%arg0: tensor<16x16xbf16, #blocked>) -> tensor<16x16xbf16, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : bf16 to i16
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i16
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i16
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi16>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i16 to bf16
    %0 = ttg.convert_layout %arg0 : tensor<16x16xbf16, #blocked> -> tensor<16x16xbf16, #blocked1>
    tt.return %0 : tensor<16x16xbf16, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_f32(
  tt.func @test_f32(%arg0: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #blocked1>
    tt.return %0 : tensor<16x16xf32, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_i8(
  tt.func @test_i8(%arg0: tensor<16x16xi8, #blocked>) -> tensor<16x16xi8, #blocked1> {
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi8>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<16x16xi8, #blocked> -> tensor<16x16xi8, #blocked1>
    tt.return %0 : tensor<16x16xi8, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_i64(
  tt.func @test_i64(%arg0: tensor<16x16xi64, #blocked>) -> tensor<16x16xi64, #blocked1> {
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i64
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_ulPU3AS3mm(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_ulPU3AS3mm(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_ulPU3AS3mm(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i64
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi64>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<16x16xi64, #blocked> -> tensor<16x16xi64, #blocked1>
    tt.return %0 : tensor<16x16xi64, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_ptr(
  tt.func @test_ptr(%arg0: tensor<16x16x!tt.ptr<f32>, #blocked>) -> tensor<16x16x!tt.ptr<f32>, #blocked1> {
    // CHECK-COUNT-16:  llvm.ptrtoint %{{.*}} : !llvm.ptr<1> to i64
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i64
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_ulPU3AS3mm(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_ulPU3AS3mm(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_ulPU3AS3mm(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i64
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi64>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.inttoptr %{{.*}} : i64 to !llvm.ptr<1>
    %0 = ttg.convert_layout %arg0 : tensor<16x16x!tt.ptr<f32>, #blocked> -> tensor<16x16x!tt.ptr<f32>, #blocked1>
    tt.return %0 : tensor<16x16x!tt.ptr<f32>, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_i1(
  tt.func @test_i1(%arg0: tensor<16x16xi1, #blocked>) -> tensor<16x16xi1, #blocked1> {
    // CHECK-COUNT-16:  llvm.zext %{{.*}} : i1 to i8
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi8>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.trunc %{{.*}} : i8 to i1
    %0 = ttg.convert_layout %arg0 : tensor<16x16xi1, #blocked> -> tensor<16x16xi1, #blocked1>
    tt.return %0 : tensor<16x16xi1, #blocked1>
  }
}

// -----

// Test with two sub-groups in the first dimension.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [2, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<32x16xf32, #blocked>) -> tensor<32x16xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<32x16xf32, #blocked> -> tensor<32x16xf32, #blocked1>
    tt.return %0 : tensor<32x16xf32, #blocked1>
  }
}

// -----

// Test with two sub-groups in the second dimension.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<16x32xf32, #blocked>) -> tensor<16x32xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #blocked1>
    tt.return %0 : tensor<16x32xf32, #blocked1>
  }
}

// -----

// Test with four sub-groups in each dimension.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [4, 4], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<64x64xf32, #blocked>) -> tensor<64x64xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked1>
    tt.return %0 : tensor<64x64xf32, #blocked1>
  }
}

// -----

// Test with four sub-groups in each dimension and an additional dimension.

#blocked = #ttg.blocked<{sizePerThread = [16, 1, 1], threadsPerWarp = [1, 16, 1], warpsPerCTA = [4, 4, 1], order = [0, 1, 2]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16, 1], threadsPerWarp = [16, 1, 1], warpsPerCTA = [4, 4, 1], order = [0, 1, 2]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<64x64x1xf32, #blocked>) -> tensor<64x64x1xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<64x64x1xf32, #blocked> -> tensor<64x64x1xf32, #blocked1>
    tt.return %0 : tensor<64x64x1xf32, #blocked1>
  }
}
// -----

// Test with four sub-groups in each dimension and sliced layout.

#blocked = #ttg.blocked<{sizePerThread = [16, 1, 1], threadsPerWarp = [1, 16, 1], warpsPerCTA = [4, 4, 1], order = [0, 1, 2]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [4, 4], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<64x64xf32, #ttg.slice<{dim = 2, parent = #blocked}>>) -> tensor<64x64xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf32, #ttg.slice<{dim = 2, parent = #blocked}>> -> tensor<64x64xf32, #blocked1>
    tt.return %0 : tensor<64x64xf32, #blocked1>
  }
}

// -----

// Test with one sub-group and double-sliced layout.

#blocked = #ttg.blocked<{sizePerThread = [16, 1, 1, 1, 1], threadsPerWarp = [1, 16, 1, 1, 1], warpsPerCTA = [1, 1, 1, 1, 1], order = [1, 2, 3, 4, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16, 1], threadsPerWarp = [16, 1, 1], warpsPerCTA = [1, 1, 1], order = [1, 2, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<16x16x1xf32, #ttg.slice<{dim = 2, parent = #ttg.slice<{dim = 4, parent = #blocked}>}>>) -> tensor<16x16x1xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<16x16x1xf32, #ttg.slice<{dim = 2, parent = #ttg.slice<{dim = 4, parent = #blocked}>}>> -> tensor<16x16x1xf32, #blocked1>
    tt.return %0 : tensor<16x16x1xf32, #blocked1>
  }
}

// -----

// Test with four sub-groups in each dimension and double-sliced layout.

#blocked = #ttg.blocked<{sizePerThread = [16, 1, 1, 1, 1], threadsPerWarp = [1, 16, 1, 1, 1], warpsPerCTA = [4, 1, 1, 4, 1], order = [1, 2, 3, 4, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16, 1], threadsPerWarp = [16, 1, 1], warpsPerCTA = [4, 1, 4], order = [1, 2, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<64x16x4xf32, #ttg.slice<{dim = 2, parent = #ttg.slice<{dim = 4, parent = #blocked}>}>>) -> tensor<64x16x4xf32, #blocked1> {
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(256 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 15 more stores:
    // CHECK-COUNT-15:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-16:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<64x16x4xf32, #ttg.slice<{dim = 2, parent = #ttg.slice<{dim = 4, parent = #blocked}>}>> -> tensor<64x16x4xf32, #blocked1>
    tt.return %0 : tensor<64x16x4xf32, #blocked1>
  }
}

// -----

// Test transposition with 32 elements per work-item.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<32x16xf32, #blocked>) -> tensor<32x16xf32, #blocked1> {
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: Offset is double as before as we have double the rows.
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(512 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<32x16xf32, #blocked> -> tensor<32x16xf32, #blocked1>
    tt.return %0 : tensor<32x16xf32, #blocked1>
  }
}

// -----

// Test transposition with 32 elements per work-item with a different layout.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<16x32xf32, #blocked>) -> tensor<16x32xf32, #blocked1> {
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: Offset is double as before as we have double the rows.
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(512 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<16x32xf32, #blocked> -> tensor<16x32xf32, #blocked1>
    tt.return %0 : tensor<16x32xf32, #blocked1>
  }
}

// -----

// Test transposition with 32 elements per work-item and two warps in each dimension.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [2, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test(
  tt.func @test(%arg0: tensor<32x64xf32, #blocked>) -> tensor<32x64xf32, #blocked1> {
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: Offset is double as before as we have double the rows.
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(512 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked1>
    tt.return %0 : tensor<32x64xf32, #blocked1>
  }
}

// -----

// Test no workgroup barrier is inserted when back to back transpositions are performed: the sub-group barrier after
// the first transposition's row loads orders them before the second transposition's stores.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [2, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @test_back_to_back
  tt.func @test_back_to_back(%arg0: tensor<32x64xf32, #blocked>, %arg1: tensor<32x64xf32, #blocked>) -> (tensor<32x64xf32, #blocked1>, tensor<32x64xf32, #blocked1>) {
    // CHECK-NOT:       _Z7barrierj
    // CHECK-COUNT-32:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       _Z7barrierj
    // CHECK:           llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii
    // CHECK-NOT:       _Z7barrierj
    // CHECK-COUNT-2:   llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK-NOT:       {{_Z7barrierj|llvm.store}}
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-NOT:       _Z7barrierj
    // CHECK-COUNT-32:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       _Z7barrierj
    // CHECK:           llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked1>
    %1 = ttg.convert_layout %arg1 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked1>
    tt.return %0, %1 : tensor<32x64xf32, #blocked1>, tensor<32x64xf32, #blocked1>
  }
}

// -----

// Test transposition with sub-group size 32.

#blocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.grf_register_size = 64 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32(
  tt.func @test_32(%arg0: tensor<64x64xf32, #blocked>) -> tensor<64x64xf32, #blocked1> {
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: Offset changes with increased number of columns:
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(1024 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[32]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(32 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           %[[VAL_62:.*]] = llvm.getelementptr inbounds %[[VAL_61]][1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, vector<16xi32>
    // CHECK:           llvm.load %[[VAL_62]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           %[[VAL_63:.*]] = llvm.getelementptr inbounds %[[VAL_62]][1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, vector<16xi32>
    // CHECK:           %[[VAL_64:.*]] = llvm.getelementptr inbounds %[[VAL_63]][992] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i32
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked1>
    tt.return %0 : tensor<64x64xf32, #blocked1>
  }
}

// -----

// Test transposition of sub-dword elements with sub-group size 32: rows are not padded (32 bytes for i8, 64 for
// i16) and both per-lane row loads carry the 16-byte alignment (#8749, #9244).

#blocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.grf_register_size = 64 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32_i8(
  tt.func @test_32_i8(%arg0: tensor<32x32xi8, #blocked>) -> tensor<32x32xi8, #blocked1> {
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: 32 rows of 32 bytes per sub-group:
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(1024 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[32]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(32 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi8>
    // CHECK:           %[[VAL_62:.*]] = llvm.getelementptr inbounds %[[VAL_61]][1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, vector<16xi8>
    // CHECK:           llvm.load %[[VAL_62]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi8>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<32x32xi8, #blocked> -> tensor<32x32xi8, #blocked1>
    tt.return %0 : tensor<32x32xi8, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32_i16(
  tt.func @test_32_i16(%arg0: tensor<32x32xi16, #blocked>) -> tensor<32x32xi16, #blocked1> {
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: 32 rows of 32 elements (64 bytes) per sub-group:
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(1024 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i16
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[32]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_usPU3AS3tt(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(32 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i16
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi16>
    // CHECK:           %[[VAL_62:.*]] = llvm.getelementptr inbounds %[[VAL_61]][1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, vector<16xi16>
    // CHECK:           llvm.load %[[VAL_62]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi16>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<32x32xi16, #blocked> -> tensor<32x32xi16, #blocked1>
    tt.return %0 : tensor<32x32xi16, #blocked1>
  }
}

// -----

// Test transposition of i8 with sub-group size 8: the only case here whose rows are padded. The 8-byte rows grow to
// 16 bytes, so the block writes and the per-lane row loads stay 16-byte aligned (#9244).

#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [1, 8], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 8 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_8_i8(
  tt.func @test_8_i8(%arg0: tensor<8x8xi8, #blocked>) -> tensor<8x8xi8, #blocked1> {
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: 8 rows of 16 bytes per sub-group:
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(128 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 7 more stores:
    // CHECK-COUNT-7:   llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_ucPU3AS3hh(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<8xi8>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<8x8xi8, #blocked> -> tensor<8x8xi8, #blocked1>
    tt.return %0 : tensor<8x8xi8, #blocked1>
  }
}

// -----

// Test transposition with two contiguous rows.

#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [16, 1], warpsPerCTA = [4, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [16, 2], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_2_cont(
  tt.func @test_2_cont(%arg0: tensor<64x64xf32, #blocked>) -> tensor<64x64xf32, #blocked1> {
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : f32 to i32
    // CHECK:           %[[VAL_34:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK:           %[[SMEM_0:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK:           %[[VAL_35:.*]] = llvm.getelementptr %[[SMEM_0]]{{\[}}%[[VAL_34]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK:           %[[VAL_36:.*]] = llvm.call spir_funccc @_Z16get_sub_group_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_37:.*]] = llvm.zext %[[VAL_36]] : i32 to i64
    // CHECK:           %[[VAL_38:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[VAL_39:.*]] = llvm.zext %[[VAL_38]] : i32 to i64
    // COM: Offset changes with increased number of columns:
    // CHECK:           %[[VAL_40:.*]] = llvm.mlir.constant(512 : i64) : i64
    // CHECK:           %[[VAL_41:.*]] = llvm.mul %[[VAL_37]], %[[VAL_40]] : i64
    // CHECK:           %[[VAL_42:.*]] = llvm.getelementptr inbounds %[[VAL_35]]{{\[}}%[[VAL_41]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(%[[VAL_42]]
    // COM: Check offset:
    // CHECK:           llvm.getelementptr inbounds %{{.*}}[16]
    // COM: Check there are 31 more stores:
    // CHECK-COUNT-31:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK:           %[[VAL_59:.*]] = llvm.mlir.constant(32 : i64) : i64
    // CHECK:           %[[VAL_60:.*]] = llvm.mul %[[VAL_39]], %[[VAL_59]] : i64
    // CHECK:           %[[VAL_61:.*]] = llvm.getelementptr inbounds %[[VAL_42]]{{\[}}%[[VAL_60]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_61]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           %[[VAL_62:.*]] = llvm.getelementptr inbounds %[[VAL_61]][1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, vector<16xi32>
    // CHECK:           %[[VAL_64:.*]] = llvm.getelementptr inbounds %[[VAL_62]][0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.load %[[VAL_64]] <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-32:  llvm.bitcast %{{.*}} : i32 to f32
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked1>
    tt.return %0 : tensor<64x64xf32, #blocked1>
  }
}

// -----

// Test no workgroup barrier is introduced between transpositions with two contiguous rows: the sub-group barrier
// after the first transposition's row loads orders them before the second transposition's stores.

#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [16, 1], warpsPerCTA = [4, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [16, 2], threadsPerWarp = [1, 16], warpsPerCTA = [4, 2], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_2_cont_back_2_back(
  tt.func @test_2_cont_back_2_back(%arg0: tensor<64x64xf32, #blocked>, %arg1: tensor<64x64xf32, #blocked>) -> (tensor<64x64xf32, #blocked1>, tensor<64x64xf32, #blocked1>) {
    // CHECK-NOT:       _Z7barrierj
    // CHECK-COUNT-32:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       _Z7barrierj
    // CHECK:           llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii
    // CHECK-NOT:       _Z7barrierj
    // CHECK-COUNT-2:   llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK-NOT:       {{_Z7barrierj|llvm.store}}
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-NOT:       _Z7barrierj
    // CHECK-COUNT-32:  llvm.call spir_funccc @_Z30intel_sub_group_block_write_uiPU3AS3jj(
    // CHECK-NOT:       _Z7barrierj
    // CHECK:           llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked1>
    %1 = ttg.convert_layout %arg1 : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked1>
    tt.return %0, %1 : tensor<64x64xf32, #blocked1>, tensor<64x64xf32, #blocked1>
  }
}

// -----

// COM: A conversion marked `force_warp_shuffle` stays in registers even when it
// COM: is a sub-group transpose. Lowerings create such conversions after the
// COM: shared memory allocation ran, so none was allocated for them.

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @test_force_warp_shuffle(
  tt.func @test_force_warp_shuffle(%arg0: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked1> {
    // CHECK-NOT: !llvm.ptr<3>
    // CHECK:     sub_group_shuffle
    // CHECK-NOT: !llvm.ptr<3>
    %0 = ttg.convert_layout %arg0 {force_warp_shuffle} : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #blocked1>
    // CHECK:     llvm.return
    tt.return %0 : tensor<16x16xf32, #blocked1>
  }
}

// -----

// COM: IGC rejects SIMD32 block writes with 32-byte GRF registers, and Triton falls back to the per-lane path when the
// COM: size is unknown, as here: each lane stores its element of the row, then the sub-group synchronizes before and
// COM: after the per-lane row loads (scope Subgroup = 3, AcquireRelease | WorkgroupMemory = 264).

#blocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32_no_block_write_f32(
  tt.func @test_32_no_block_write_f32(%arg0: tensor<32x32xf32, #blocked>) -> tensor<32x32xf32, #blocked1> {
    // CHECK-NOT:       intel_sub_group_block_write
    // CHECK:           %[[LANE:.*]] = llvm.call spir_funccc @_Z22get_sub_group_local_id() {no_unwind, will_return} : () -> i32
    // CHECK:           %[[LANE64:.*]] = llvm.zext %[[LANE]] : i32 to i64
    // CHECK:           %[[P0:.*]] = llvm.getelementptr inbounds %{{.*}}{{\[}}%[[LANE64]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i32
    // CHECK:           llvm.store %{{.*}}, %[[P0]] <alignment = 4> : i32, !llvm.ptr<3>
    // CHECK-COUNT-31:  llvm.store %{{.*}}, %{{.*}} <alignment = 4> : i32, !llvm.ptr<3>
    // CHECK-NOT:       llvm.store
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-2:   llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-NOT:       intel_sub_group_block_write
    %0 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.return %0 : tensor<32x32xf32, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32_no_block_write_i8(
  tt.func @test_32_no_block_write_i8(%arg0: tensor<32x32xi8, #blocked>) -> tensor<32x32xi8, #blocked1> {
    // CHECK-NOT:       intel_sub_group_block_write
    // CHECK:           llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i8, !llvm.ptr<3>
    // CHECK-COUNT-31:  llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i8, !llvm.ptr<3>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-2:   llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<16xi8>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<32x32xi8, #blocked> -> tensor<32x32xi8, #blocked1>
    tt.return %0 : tensor<32x32xi8, #blocked1>
  }

  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32_no_block_write_i16(
  tt.func @test_32_no_block_write_i16(%arg0: tensor<32x32xi16, #blocked>) -> tensor<32x32xi16, #blocked1> {
    // CHECK-NOT:       intel_sub_group_block_write
    // CHECK-COUNT-32:  llvm.store %{{.*}}, %{{.*}} <alignment = 2> : i16, !llvm.ptr<3>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-2:   llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<16xi16>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<32x32xi16, #blocked> -> tensor<32x32xi16, #blocked1>
    tt.return %0 : tensor<32x32xi16, #blocked1>
  }
}

// -----

// COM: The same module with an explicit 32-byte GRF and the 2D block IO flag still takes the fallback.

#blocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.grf_register_size = 32 : i32, ttig.support_2d_block_io} {
  // CHECK-LABEL:   llvm.func spir_kernelcc @test_32_grf32_with_2d_block_io(
  tt.func @test_32_grf32_with_2d_block_io(%arg0: tensor<32x32xf32, #blocked>) -> tensor<32x32xf32, #blocked1> {
    // CHECK-NOT:       intel_sub_group_block_write
    // CHECK-COUNT-32:  llvm.store %{{.*}}, %{{.*}} <alignment = 4> : i32, !llvm.ptr<3>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    // CHECK-COUNT-2:   llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<16xi32>
    // CHECK:           [[SCOPE1:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SCOPE2:%.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK-NEXT:      [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // CHECK-NEXT:      llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii([[SCOPE1]], [[SCOPE2]], [[SEM]])
    %0 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.return %0 : tensor<32x32xf32, #blocked1>
  }
}
