// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm | FileCheck %s
// RUN: triton-opt %s -split-input-file --intel-allocate-shared-memory --convert-triton-intel-gpu-to-llvm --convert-tritongen-to-llvm | FileCheck %s --check-prefix=LLVM

// Test basic 32-bit atomic CAS, result broadcast by sub-group shuffle
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {

  // CHECK-DAG: llvm.func spir_funccc @_Z17sub_group_shuffleij(i32, i32) -> i32 attributes {convergent, no_unwind, will_return}
  // CHECK-DAG: llvm.func spir_funccc @_Z12get_local_idj(i32) -> i64 attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return}
  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_i32_global
  // CHECK-SAME: (%arg0: !llvm.ptr<1> {tt.pointee_type = i32}, %arg1: i32, %arg2: i32, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> i32
  // CHECK-SAME: attributes {intel_reqd_sub_group_size = 32 : i32, reqd_work_group_size = array<i32: 32, 1, 1>}
  tt.func @test_atomic_cas_i32_global(%ptr: !tt.ptr<i32>, %cmp: i32, %val: i32) -> i32 {

    // CHECK: %[[TID_CALL:.*]] = llvm.call spir_funccc @_Z12get_local_idj
    // CHECK: %[[TID:.*]] = llvm.trunc %[[TID_CALL]] : i64 to i32
    // CHECK: %[[THREAD_MASK:.*]] = llvm.and %[[TID]], %{{.*}} : i32
    // CHECK: %[[IS_THREAD_0:.*]] = llvm.icmp "eq" %{{.*}}, %{{.*}} : i32
    // CHECK: llvm.cond_br %{{.*}}, ^bb{{[0-9]+}}, ^bb{{[0-9]+}}

    // CHECK: %[[C21:.*]] = llvm.bitcast %arg1 : i32 to i32
    // CHECK: %[[C22:.*]] = llvm.bitcast %arg2 : i32 to i32
    // CHECK: %[[RESULT:.*]] = llvm.cmpxchg %arg0, %[[C21]], %[[C22]] acq_rel monotonic : !llvm.ptr<1>, i32
    // CHECK: %[[EXTRACT:.*]] = llvm.extractvalue %[[RESULT]][0] : !llvm.struct<(i32, i1)>

    // CHECK: ^bb2(%[[PHI_RESULT:.*]]: i32):
    // CHECK: %[[RESULT_CAST:.*]] = llvm.bitcast %[[PHI_RESULT]] : i32 to i32
    // CHECK: %[[LANE0:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[FINAL_RESULT:.*]] = llvm.call spir_funccc @_Z17sub_group_shuffleij(%[[RESULT_CAST]], %[[LANE0]])
    // CHECK: llvm.return %[[FINAL_RESULT]] : i32

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %0 : i32
  }
}

// -----

// Test 64-bit atomic CAS
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {

  // CHECK-DAG: llvm.func spir_funccc @_Z17sub_group_shufflelj(i64, i32) -> i64 attributes {convergent, no_unwind, will_return}
  // CHECK-DAG: llvm.func spir_funccc @_Z12get_local_idj(i32) -> i64 attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return}
  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_i64_global
  // CHECK-SAME: (%arg0: !llvm.ptr<1> {tt.pointee_type = i64}, %arg1: i64, %arg2: i64, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> i64
  // CHECK-SAME: attributes {intel_reqd_sub_group_size = 32 : i32, reqd_work_group_size = array<i32: 32, 1, 1>}
  tt.func @test_atomic_cas_i64_global(%ptr: !tt.ptr<i64>, %cmp: i64, %val: i64) -> i64 {

    // CHECK: %[[TID_CALL:.*]] = llvm.call spir_funccc @_Z12get_local_idj
    // CHECK: %[[TID:.*]] = llvm.trunc %[[TID_CALL]] : i64 to i32
    // CHECK: %[[THREAD_MASK:.*]] = llvm.and %[[TID]], %{{.*}} : i32
    // CHECK: %[[IS_THREAD_0:.*]] = llvm.icmp "eq" %{{.*}}, %{{.*}} : i32
    // CHECK: llvm.cond_br %{{.*}}, ^bb{{[0-9]+}}, ^bb{{[0-9]+}}

    // CHECK: %[[C21:.*]] = llvm.bitcast %arg1 : i64 to i64
    // CHECK: %[[C22:.*]] = llvm.bitcast %arg2 : i64 to i64
    // CHECK: %[[RESULT:.*]] = llvm.cmpxchg %arg0, %[[C21]], %[[C22]] acq_rel monotonic : !llvm.ptr<1>, i64
    // CHECK: %[[EXTRACT:.*]] = llvm.extractvalue %[[RESULT]][0] : !llvm.struct<(i64, i1)>

    // CHECK: ^bb2(%[[PHI_RESULT:.*]]: i64):
    // CHECK: %[[RESULT_CAST:.*]] = llvm.bitcast %[[PHI_RESULT]] : i64 to i64
    // CHECK: %[[LANE0:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[FINAL_RESULT:.*]] = llvm.call spir_funccc @_Z17sub_group_shufflelj(%[[RESULT_CAST]], %[[LANE0]])
    // CHECK: llvm.return %[[FINAL_RESULT]] : i64

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<i64>, i64, i64) -> i64
    tt.return %0 : i64
  }
}

// -----
// Test tensor atomic CAS
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {

  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_tensor
  // CHECK-SAME: (%arg0: !llvm.struct<(ptr<1>)>, %arg1: !llvm.struct<(i32)>, %arg2: !llvm.struct<(i32)>, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> !llvm.struct<(i32)>
  // CHECK-SAME: attributes {intel_reqd_sub_group_size = 32 : i32, reqd_work_group_size = array<i32: 32, 1, 1>}
  tt.func @test_atomic_cas_tensor(%ptr: tensor<32x!tt.ptr<i32>, #blocked>,
                                  %cmp: tensor<32xi32, #blocked>,
                                  %val: tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {

    // CHECK: %[[PTR:.*]] = llvm.extractvalue %arg0[0] : !llvm.struct<(ptr<1>)>
    // CHECK: %[[CMP:.*]] = llvm.extractvalue %arg1[0] : !llvm.struct<(i32)>
    // CHECK: %[[VAL:.*]] = llvm.extractvalue %arg2[0] : !llvm.struct<(i32)>

    // CHECK: %[[C0_1:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[C0_2:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK-NOT: llvm.call spir_funccc @_Z12get_local_idj

    // CHECK: %[[CMP_CAST:.*]] = llvm.bitcast %[[CMP]] : i32 to i32
    // CHECK: %[[VAL_CAST:.*]] = llvm.bitcast %[[VAL]] : i32 to i32

    // CHECK: %[[ATOMIC:.*]] = llvm.cmpxchg %[[PTR]], %[[CMP_CAST]], %[[VAL_CAST]] acq_rel monotonic : !llvm.ptr<1>, i32
    // CHECK: %[[RESULT:.*]] = llvm.extractvalue %[[ATOMIC]][0] : !llvm.struct<(i32, i1)>

    // CHECK: %[[RESULT_CAST:.*]] = llvm.bitcast %[[RESULT]] : i32 to i32
    // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i32)>
    // CHECK: %[[PACKED:.*]] = llvm.insertvalue %[[RESULT_CAST]], %[[UNDEF]][0] : !llvm.struct<(i32)>
    // CHECK: llvm.return %[[PACKED]] : !llvm.struct<(i32)>

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (tensor<32x!tt.ptr<i32>, #blocked>, tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    tt.return %0 : tensor<32xi32, #blocked>
  }
}

// -----

// Test 16-bit atomic CAS with hardware support
module attributes {ttig.support_16bit_atomics = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 2 : i32} {

  // CHECK-DAG: llvm.func spir_funccc @_Z17sub_group_shufflesj(i16, i32) -> i16 attributes {convergent, no_unwind, will_return}
  // CHECK-DAG: llvm.func spir_funccc @_Z12get_local_idj(i32) -> i64 attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return}
  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_i16_hw_support
  // CHECK-SAME: (%arg0: !llvm.ptr<1> {tt.pointee_type = i16}, %arg1: i16, %arg2: i16, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> i16
  // CHECK-SAME: attributes {intel_reqd_sub_group_size = 32 : i32, reqd_work_group_size = array<i32: 32, 1, 1>}
  tt.func @test_atomic_cas_i16_hw_support(%ptr: !tt.ptr<i16>, %cmp: i16, %val: i16) -> i16 {

    // CHECK: %[[C0_1:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[C0_2:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[TID_CALL:.*]] = llvm.call spir_funccc @_Z12get_local_idj(%[[C0_2]])
    // CHECK-SAME: {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return} : (i32) -> i64
    // CHECK: %[[TID:.*]] = llvm.trunc %[[TID_CALL]] : i64 to i32
    // CHECK: %[[C31:.*]] = llvm.mlir.constant(31 : i32) : i32
    // CHECK: %[[THREAD_MASK:.*]] = llvm.and %[[TID]], %[[C31]] : i32

    // CHECK: %[[C32:.*]] = llvm.mlir.constant(32 : i32) : i32
    // CHECK: %[[C0_3:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[C0_4:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[NEG1_1:.*]] = llvm.mlir.constant(-1 : i32) : i32
    // CHECK: %[[AND1:.*]] = llvm.and %[[THREAD_MASK]], %[[NEG1_1]] : i32
    // CHECK: %[[CMP1:.*]] = llvm.icmp "eq" %[[AND1]], %[[C0_1]] : i32
    // CHECK: %[[NEG1_2:.*]] = llvm.mlir.constant(-1 : i32) : i32
    // CHECK: %[[AND2:.*]] = llvm.and %[[C0_3]], %[[NEG1_2]] : i32
    // CHECK: %[[CMP2:.*]] = llvm.icmp "eq" %[[AND2]], %[[C0_1]] : i32
    // CHECK: %[[AND_CMP12:.*]] = llvm.and %[[CMP1]], %[[CMP2]] : i1
    // CHECK: %[[NEG1_3:.*]] = llvm.mlir.constant(-1 : i32) : i32
    // CHECK: %[[AND3:.*]] = llvm.and %[[C0_4]], %[[NEG1_3]] : i32
    // CHECK: %[[CMP3:.*]] = llvm.icmp "eq" %[[AND3]], %[[C0_1]] : i32
    // CHECK: %[[FINAL_CMP:.*]] = llvm.and %[[AND_CMP12]], %[[CMP3]] : i1

    // CHECK: %[[C0_I16:.*]] = llvm.mlir.constant(0 : i16) : i16
    // CHECK: llvm.cond_br %[[FINAL_CMP]], ^bb1, ^bb2(%[[C0_I16]] : i16)

    // CHECK: ^bb1:
    // CHECK: %[[CMP_CAST:.*]] = llvm.bitcast %arg1 : i16 to i16
    // CHECK: %[[VAL_CAST:.*]] = llvm.bitcast %arg2 : i16 to i16

    // Direct atomic compare-exchange on 16-bit value (hardware supported)
    // CHECK: %[[CMPXCHG:.*]] = llvm.cmpxchg %arg0, %[[CMP_CAST]], %[[VAL_CAST]] acq_rel monotonic : !llvm.ptr<1>, i16
    // CHECK: %[[RESULT:.*]] = llvm.extractvalue %[[CMPXCHG]][0] : !llvm.struct<(i16, i1)>
    // CHECK: llvm.br ^bb2(%[[RESULT]] : i16)

    // CHECK: ^bb2(%[[PHI_RESULT:.*]]: i16):
    // CHECK: %[[RESULT_CAST:.*]] = llvm.bitcast %[[PHI_RESULT]] : i16 to i16
    // CHECK: %[[LANE0:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[FINAL_RESULT:.*]] = llvm.call spir_funccc @_Z17sub_group_shufflesj(%[[RESULT_CAST]], %[[LANE0]])
    // CHECK: llvm.return %[[FINAL_RESULT]] : i16

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<i16>, i16, i16) -> i16
    tt.return %0 : i16
  }
}

// -----

// Test 16-bit atomic CAS with emulation (no hardware support)
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 2 : i32} {

  // CHECK-DAG: llvm.func spir_funccc @_Z17sub_group_shufflesj(i16, i32) -> i16 attributes {convergent, no_unwind, will_return}
  // CHECK-DAG: llvm.func spir_funccc @_Z12get_local_idj(i32) -> i64 attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return}
  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_i16_emulated
  // CHECK-SAME: (%arg0: !llvm.ptr<1> {tt.pointee_type = i16}, %arg1: i16, %arg2: i16, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> i16
  tt.func @test_atomic_cas_i16_emulated(%ptr: !tt.ptr<i16>, %cmp: i16, %val: i16) -> i16 {

    // Same emulation pattern as hardware support version but without hardware optimization
    // CHECK: llvm.bitcast %{{.*}} : i32 to vector<2xi16>
    // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2xi16>
    // CHECK: llvm.icmp "eq" %{{.*}}, %{{.*}} : i16
    // CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} acq_rel monotonic : !llvm.ptr<1>, i32

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<i16>, i16, i16) -> i16
    tt.return %0 : i16
  }
}

// -----

// Test f16 atomic CAS with emulation
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 2 : i32} {

  // CHECK-DAG: llvm.func spir_funccc @_Z17sub_group_shuffleDhj(f16, i32) -> f16 attributes {convergent, no_unwind, will_return}
  // CHECK-DAG: llvm.func spir_funccc @_Z12get_local_idj(i32) -> i64 attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return}
  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_f16_emulated
  // CHECK-SAME: (%arg0: !llvm.ptr<1> {tt.pointee_type = f16}, %arg1: f16, %arg2: f16, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> f16
  tt.func @test_atomic_cas_f16_emulated(%ptr: !tt.ptr<f16>, %cmp: f16, %val: f16) -> f16 {

    // CHECK: %[[I16_ZERO:.*]] = llvm.mlir.constant(0 : i16) : i16
    // CHECK: llvm.cond_br %{{.*}}, ^bb1, ^bb4(%[[I16_ZERO]] : i16)

    // CHECK: %[[CMP_CAST:.*]] = llvm.bitcast %arg1 : f16 to i16
    // CHECK: %[[VAL_CAST:.*]] = llvm.bitcast %arg2 : f16 to i16

    // CHECK: %{{.*}} = llvm.bitcast %{{.*}} : i32 to vector<2xi16>
    // CHECK: %[[CURRENT_I16:.*]] = llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2xi16>

    // CHECK: %[[I16_EQ:.*]] = llvm.icmp "eq" %[[CURRENT_I16]], %[[CMP_CAST]] : i16
    // CHECK: llvm.cond_br %[[I16_EQ]], ^bb3, ^bb4(%[[CURRENT_I16]] : i16)

    // CHECK: %[[NEW_I16:.*]] = llvm.insertelement %[[VAL_CAST]], %{{.*}}[%{{.*}} : i32] : vector<2xi16>
    // CHECK: %{{.*}} = llvm.bitcast %[[NEW_I16]] : vector<2xi16> to i32
    // CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} acq_rel monotonic : !llvm.ptr<1>, i32

    // CHECK: %[[RESULT_F16:.*]] = llvm.bitcast %{{.*}} : i16 to f16
    // CHECK: %[[FINAL_RESULT:.*]] = llvm.call spir_funccc @_Z17sub_group_shuffleDhj(%[[RESULT_F16]], %{{.*}})
    // CHECK: llvm.return %[[FINAL_RESULT]] : f16

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<f16>, f16, f16) -> f16
    tt.return %0 : f16
  }
}

// -----

// Test bf16 atomic CAS with emulation
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 2 : i32} {

  // CHECK-DAG: llvm.func spir_funccc @_Z17sub_group_shufflesj(i16, i32) -> i16 attributes {convergent, no_unwind, will_return}
  // CHECK-DAG: llvm.func spir_funccc @_Z12get_local_idj(i32) -> i64 attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, will_return}
  // CHECK-DAG: llvm.mlir.global internal @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_bf16_emulated
  // CHECK-SAME: (%arg0: !llvm.ptr<1> {tt.pointee_type = bf16}, %arg1: bf16, %arg2: bf16, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>) -> bf16
  tt.func @test_atomic_cas_bf16_emulated(%ptr: !tt.ptr<bf16>, %cmp: bf16, %val: bf16) -> bf16 {

    // CHECK: %[[I16_ZERO:.*]] = llvm.mlir.constant(0 : i16) : i16
    // CHECK: llvm.cond_br %{{.*}}, ^bb1, ^bb4(%[[I16_ZERO]] : i16)

    // CHECK: %[[CMP_CAST:.*]] = llvm.bitcast %arg1 : bf16 to i16
    // CHECK: %[[VAL_CAST:.*]] = llvm.bitcast %arg2 : bf16 to i16

    // CHECK: %{{.*}} = llvm.bitcast %{{.*}} : i32 to vector<2xi16>
    // CHECK: %[[CURRENT_I16:.*]] = llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2xi16>

    // CHECK: %[[I16_EQ:.*]] = llvm.icmp "eq" %[[CURRENT_I16]], %[[CMP_CAST]] : i16
    // CHECK: llvm.cond_br %[[I16_EQ]], ^bb3, ^bb4(%[[CURRENT_I16]] : i16)

    // CHECK: %[[NEW_I16:.*]] = llvm.insertelement %[[VAL_CAST]], %{{.*}}[%{{.*}} : i32] : vector<2xi16>
    // CHECK: %{{.*}} = llvm.bitcast %[[NEW_I16]] : vector<2xi16> to i32
    // CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} acq_rel monotonic : !llvm.ptr<1>, i32

    // CHECK: %[[RESULT_BF16:.*]] = llvm.bitcast %{{.*}} : i16 to bf16
    // CHECK: %[[RESULT_I16:.*]] = llvm.bitcast %[[RESULT_BF16]] : bf16 to i16
    // CHECK: %[[SHUFFLED:.*]] = llvm.call spir_funccc @_Z17sub_group_shufflesj(%[[RESULT_I16]], %{{.*}})
    // CHECK: %[[FINAL_RESULT:.*]] = llvm.bitcast %[[SHUFFLED]] : i16 to bf16
    // CHECK: llvm.return %[[FINAL_RESULT]] : bf16

    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<bf16>, bf16, bf16) -> bf16
    tt.return %0 : bf16
  }
}

// -----

// Test acq_rel atomic CAS with the result broadcast through shared memory.
// Membar assumes the lowering emits a barrier before release/acq_rel atomics,
// so the barrier must precede the shared memory store of the CAS result.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {

  // CHECK-LABEL: llvm.func spir_kernelcc @test_atomic_cas_acq_rel_multi_warp
  // LLVM-LABEL: llvm.func spir_kernelcc @test_atomic_cas_acq_rel_multi_warp
  tt.func @test_atomic_cas_acq_rel_multi_warp(%ptr: !tt.ptr<i32>, %cmp: i32, %val: i32) -> i32 {
    // CHECK: llvm.fence syncscope("device") release
    // CHECK-NEXT: triton_gen.barrier {mem_fence = Local}
    // LLVM: llvm.fence syncscope("device") release
    // LLVM: [[RELEASE_SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // LLVM-NEXT: llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii(%{{.*}}, %{{.*}}, [[RELEASE_SEM]])
    // CHECK: llvm.cmpxchg %arg0, %{{.*}}, %{{.*}} acq_rel monotonic : !llvm.ptr<1>, i32
    // LLVM: llvm.cmpxchg
    // CHECK: llvm.store %{{.*}}, %{{.*}} : i32, !llvm.ptr<3>
    // CHECK: triton_gen.barrier {mem_fence = Local}
    // CHECK-NEXT: llvm.fence syncscope("workgroup") acquire
    // LLVM: [[ACQUIRE_SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // LLVM-NEXT: llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii(%{{.*}}, %{{.*}}, [[ACQUIRE_SEM]])
    // LLVM-NEXT: llvm.fence syncscope("workgroup") acquire
    // CHECK: llvm.load %{{.*}} : !llvm.ptr<3> -> i32
    // LLVM: llvm.load %{{.*}} : !llvm.ptr<3> -> i32
    %0 = tt.atomic_cas acq_rel, gpu, %ptr, %cmp, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %0 : i32
  }
}

// -----

// COM: Replicated warps require a tensor result broadcast through shared memory.
#replicatedWarps = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16]], warp = [[0], [0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_rmw_tensor_acquire_broadcast
  // LLVM-LABEL: llvm.func spir_kernelcc @atomic_rmw_tensor_acquire_broadcast
  tt.func @atomic_rmw_tensor_acquire_broadcast(%ptr: tensor<32x!tt.ptr<i32>, #replicatedWarps>, %val: tensor<32xi32, #replicatedWarps>) -> tensor<32xi32, #replicatedWarps> {
    // CHECK: llvm.atomicrmw add {{.*}} acquire
    // CHECK: llvm.store {{.*}}!llvm.ptr<3>
    // CHECK: triton_gen.barrier {mem_fence = Local}
    // CHECK-NEXT: llvm.fence syncscope("workgroup") acquire
    // CHECK: llvm.load {{.*}}!llvm.ptr<3>
    // CHECK: llvm.return
    // LLVM: llvm.atomicrmw add {{.*}} acquire
    // LLVM: llvm.store {{.*}}!llvm.ptr<3>
    // LLVM: [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // LLVM-NEXT: llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii(%{{.*}}, %{{.*}}, [[SEM]])
    // LLVM-NEXT: llvm.fence syncscope("workgroup") acquire
    // LLVM: llvm.load {{.*}}!llvm.ptr<3>
    // LLVM: llvm.return
    %old = tt.atomic_rmw add, acquire, gpu, %ptr, %val : (tensor<32x!tt.ptr<i32>, #replicatedWarps>, tensor<32xi32, #replicatedWarps>) -> tensor<32xi32, #replicatedWarps>
    tt.return %old : tensor<32xi32, #replicatedWarps>
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_rmw_tensor_relaxed_broadcast
  // LLVM-LABEL: llvm.func spir_kernelcc @atomic_rmw_tensor_relaxed_broadcast
  tt.func @atomic_rmw_tensor_relaxed_broadcast(%ptr: tensor<32x!tt.ptr<i32>, #replicatedWarps>, %val: tensor<32xi32, #replicatedWarps>) -> tensor<32xi32, #replicatedWarps> {
    // CHECK: llvm.atomicrmw add {{.*}} monotonic
    // CHECK: llvm.store {{.*}}!llvm.ptr<3>
    // CHECK: triton_gen.barrier {mem_fence = Local}
    // CHECK-NOT: llvm.fence
    // CHECK: llvm.load {{.*}}!llvm.ptr<3>
    // CHECK-NOT: llvm.fence
    // CHECK: llvm.return
    // LLVM: llvm.atomicrmw add {{.*}} monotonic
    // LLVM: llvm.store {{.*}}!llvm.ptr<3>
    // LLVM: [[SEM:%.*]] = llvm.mlir.constant(264 : i32) : i32
    // LLVM-NEXT: llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii(%{{.*}}, %{{.*}}, [[SEM]])
    // LLVM-NOT: llvm.fence
    // LLVM: llvm.load {{.*}}!llvm.ptr<3>
    // LLVM-NOT: llvm.fence
    // LLVM: llvm.return
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %val : (tensor<32x!tt.ptr<i32>, #replicatedWarps>, tensor<32xi32, #replicatedWarps>) -> tensor<32xi32, #replicatedWarps>
    tt.return %old : tensor<32xi32, #replicatedWarps>
  }
}

// -----

// COM: Release hand-off uses the atomic scope before the common local barrier.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_store_release_cta
  tt.func @atomic_store_release_cta(%ptr: !tt.ptr<i32>, %value: i32) {
    // CHECK: llvm.fence syncscope("workgroup") release
    // CHECK-NEXT: triton_gen.barrier {mem_fence = Local}
    // CHECK: llvm.fence syncscope("workgroup") release
    // CHECK: llvm.store {{.*}} atomic syncscope("workgroup") monotonic
    tt.atomic_store release, cta, %ptr, %value : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_store_release_gpu
  tt.func @atomic_store_release_gpu(%ptr: !tt.ptr<i32>, %value: i32) {
    // CHECK: llvm.fence syncscope("device") release
    // CHECK-NEXT: triton_gen.barrier {mem_fence = Local}
    // CHECK: llvm.fence syncscope("device") release
    // CHECK: llvm.store {{.*}} atomic syncscope("device") monotonic
    tt.atomic_store release, gpu, %ptr, %value : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_store_release_sys
  tt.func @atomic_store_release_sys(%ptr: !tt.ptr<i32>, %value: i32) {
    // CHECK: llvm.fence release
    // CHECK-NEXT: triton_gen.barrier {mem_fence = Local}
    // CHECK: llvm.fence release
    // CHECK: llvm.store {{.*}} atomic monotonic
    tt.atomic_store release, sys, %ptr, %value : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_store_release_i16
  tt.func @atomic_store_release_i16(%ptr: !tt.ptr<i16>, %value: i16) {
    // CHECK: llvm.fence syncscope("device") release
    // CHECK-NEXT: triton_gen.barrier {mem_fence = Local}
    // CHECK: llvm.fence syncscope("device") release
    // CHECK: llvm.cmpxchg {{.*}} monotonic monotonic
    tt.atomic_store release, gpu, %ptr, %value : !tt.ptr<i16>
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_load_acquire_unused
  tt.func @atomic_load_acquire_unused(%ptr: !tt.ptr<i32>) {
    // CHECK-NOT: llvm.fence {{.*}} release
    // CHECK: llvm.fence syncscope("device") acquire
    // CHECK: triton_gen.barrier {mem_fence = Local}
    // CHECK-NEXT: llvm.fence syncscope("workgroup") acquire
    %0 = tt.atomic_load acquire, gpu, %ptr : (!tt.ptr<i32>) -> i32
    tt.return
  }

  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_store_relaxed_gpu
  tt.func @atomic_store_relaxed_gpu(%ptr: !tt.ptr<i32>, %value: i32) {
    // CHECK-NOT: llvm.fence
    // CHECK-NOT: triton_gen.barrier
    // CHECK: llvm.store {{.*}} atomic syncscope("device") monotonic
    // CHECK-NOT: triton_gen.barrier
    // CHECK: llvm.return
    tt.atomic_store relaxed, gpu, %ptr, %value : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: llvm.func spir_kernelcc @atomic_store_release_single_warp
  tt.func @atomic_store_release_single_warp(%ptr: !tt.ptr<i32>, %value: i32) {
    // CHECK-NOT: llvm.fence
    // CHECK: triton_gen.barrier {mem_fence = Local}
    // CHECK-NOT: triton_gen.barrier
    // CHECK: llvm.fence syncscope("device") release
    // CHECK: llvm.store {{.*}} atomic syncscope("device") monotonic
    tt.atomic_store release, gpu, %ptr, %value : !tt.ptr<i32>
    tt.return
  }
}
