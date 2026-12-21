// RUN: triton-opt %s -split-input-file -triton-intel-licm | FileCheck %s

// A loop-invariant tt.load leaves its loop unless an op in the loop may
// clobber it (mayClobberGlobalRead).

// CHECK-LABEL: @licm_prefetch_in_loop
// CHECK: %[[CMP:.*]] = arith.cmpi slt
// CHECK: %[[MASK:.*]] = tt.splat %[[CMP]]
// CHECK: tt.load %arg0, %[[MASK]]
// CHECK: scf.for
// CHECK: ttig.prefetch
// CHECK-NOT: tt.load
// CHECK: scf.yield
tt.func @licm_prefetch_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %p: tensor<1024x!tt.ptr<f32>>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    ttig.prefetch %p {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : tensor<1024x!tt.ptr<f32>>
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %arg6, %2 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @licm_local_barrier_in_loop
// CHECK: %[[CMP:.*]] = arith.cmpi slt
// CHECK: %[[MASK:.*]] = tt.splat %[[CMP]]
// CHECK: tt.load %arg0, %[[MASK]]
// CHECK: scf.for
// CHECK: ttg.barrier local
// CHECK-NOT: tt.load
// CHECK: scf.yield
tt.func @licm_local_barrier_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    ttg.barrier local
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %arg6, %2 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

// COM: ttg.barrier with global_read orders global memory: the load stays.
// CHECK-LABEL: @licm_global_read_barrier_in_loop
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.barrier local|global_read
// CHECK: tt.load %arg0 :
tt.func @licm_global_read_barrier_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    ttg.barrier local|global_read
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %arg6, %2 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

// COM: Distinct kernel arguments may point into one buffer: the load stays.
// CHECK-LABEL: @licm_store_other_arg_in_loop
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load %arg0 :
// CHECK: tt.store %arg1
tt.func @licm_store_other_arg_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %q: tensor<1024x!tt.ptr<f32>>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    tt.store %q, %2 : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %arg6, %2 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

// COM: Split barriers come only from the software pipeliner: the load leaves.
// CHECK-LABEL: @licm_split_barrier_in_loop
// CHECK: %[[CMP:.*]] = arith.cmpi slt
// CHECK: %[[MASK:.*]] = tt.splat %[[CMP]]
// CHECK: tt.load %arg0, %[[MASK]]
// CHECK: scf.for
// CHECK: triton_gen.split_barrier_arrive
// CHECK-NOT: tt.load
// CHECK: triton_gen.split_barrier_wait
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32} {
tt.func @licm_split_barrier_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %b = triton_gen.split_barrier_arrive
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %arg6, %2 : tensor<1024xf32>
    triton_gen.split_barrier_wait %b
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}
}

// -----

// COM: mayClobberGlobalRead looks into nested regions: a store in an scf.if keeps the load.
// CHECK-LABEL: @licm_store_in_if_in_loop
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load %arg0 :
// CHECK: scf.if
// CHECK: tt.store %arg1
tt.func @licm_store_in_if_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %q: tensor<1024x!tt.ptr<f32>>, %c: i1, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    scf.if %c {
      tt.store %q, %2 : tensor<1024x!tt.ptr<f32>>
    }
    %4 = arith.addf %arg6, %2 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}
