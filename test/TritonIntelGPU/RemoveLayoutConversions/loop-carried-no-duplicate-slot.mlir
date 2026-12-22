// RUN: env -u TRITON_INTEL_REMOVELAYOUTCONVERSION_SUPPORT_FOR_LOOP triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions 2>&1 | FileCheck %s --enable-var-scope
// RUN: env TRITON_INTEL_REMOVELAYOUTCONVERSION_SUPPORT_FOR_LOOP=1 triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions 2>&1 | FileCheck %s --enable-var-scope

// COM: Removing the in-loop convert of a loop-carried value used to add a second
// COM: loop slot in the new layout and keep the old one alive for the users after
// COM: the loop. The two slots carried the same value, and the lowering to LLVM
// COM: left a tensor -> tensor cast chain it could not fold (issue #9238). When
// COM: nothing in the loop uses the old slot outside the removed slice, the loop
// COM: must carry the value once and the users after the loop read that slot.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4]], lane = [[0, 0], [0, 0], [0, 0], [0, 0]], warp = [[0, 0], [0, 8]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0]], lane = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8]], warp = [[0, 0, 0], [0, 8, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[1], [2], [4]], lane = [[0], [0], [0], [0]], warp = [[0], [8]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @loop_carried_single_slot
  // CHECK:       %[[RES:.+]] = scf.for {{.*}} iter_args(%{{[^,)]+}} = %{{[^,)]+}}) ->
  // CHECK-NOT:   ttg.convert_layout
  // CHECK:       scf.yield
  // CHECK:       tt.reshape %[[RES]]
  tt.func public @loop_carried_single_slot(%out: !tt.ptr<f32>, %x: tensor<1x16x1xf32, #linear1>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %init = arith.constant dense<0xFF800000> : tensor<1x16xf32, #linear>
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%m = %init) -> (tensor<1x16xf32, #linear>) : i32 {
      %cvt = ttg.convert_layout %m : tensor<1x16xf32, #linear> -> tensor<1x16xf32, #ttg.slice<{dim = 2, parent = #linear1}>>
      %e = tt.expand_dims %cvt {axis = 2 : i32} : tensor<1x16xf32, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<1x16x1xf32, #linear1>
      %mx = arith.maxnumf %e, %x : tensor<1x16x1xf32, #linear1>
      %r = tt.reshape %mx : tensor<1x16x1xf32, #linear1> -> tensor<1x16xf32, #linear>
      scf.yield %r : tensor<1x16xf32, #linear>
    }
    %p0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %p1 = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    %p2 = tt.addptr %p1, %p0 : tensor<16x!tt.ptr<f32>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.reshape %res : tensor<1x16xf32, #linear> -> tensor<16xf32, #linear2>
    %vb = ttg.convert_layout %v : tensor<16xf32, #linear2> -> tensor<16xf32, #blocked>
    tt.store %p2, %vb : tensor<16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4]], lane = [[0, 0], [0, 0], [0, 0], [0, 0]], warp = [[0, 0], [0, 8]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0]], lane = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8]], warp = [[0, 0, 0], [0, 8, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[1], [2], [4]], lane = [[0], [0], [0], [0]], warp = [[0], [8]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  // COM: An op of the slice sits between the loop-carried value and the convert.
  // COM: It is cloned into the new layout, so the old slot is still dead.
  // CHECK-LABEL: @loop_carried_slice_op_before_convert
  // CHECK:       %[[RES:.+]] = scf.for {{.*}} iter_args(%{{[^,)]+}} = %{{[^,)]+}}) ->
  // CHECK-NOT:   ttg.convert_layout
  // CHECK:       scf.yield
  // CHECK:       tt.reshape %[[RES]]
  tt.func public @loop_carried_slice_op_before_convert(%out: !tt.ptr<f32>, %x: tensor<1x16x1xf32, #linear1>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %init = arith.constant dense<1.000000e+00> : tensor<1x16xf32, #linear>
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%m = %init) -> (tensor<1x16xf32, #linear>) : i32 {
      %n = arith.negf %m : tensor<1x16xf32, #linear>
      %cvt = ttg.convert_layout %n : tensor<1x16xf32, #linear> -> tensor<1x16xf32, #ttg.slice<{dim = 2, parent = #linear1}>>
      %e = tt.expand_dims %cvt {axis = 2 : i32} : tensor<1x16xf32, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<1x16x1xf32, #linear1>
      %mx = arith.maxnumf %e, %x : tensor<1x16x1xf32, #linear1>
      %r = tt.reshape %mx : tensor<1x16x1xf32, #linear1> -> tensor<1x16xf32, #linear>
      scf.yield %r : tensor<1x16xf32, #linear>
    }
    %p0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %p1 = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    %p2 = tt.addptr %p1, %p0 : tensor<16x!tt.ptr<f32>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.reshape %res : tensor<1x16xf32, #linear> -> tensor<16xf32, #linear2>
    %vb = ttg.convert_layout %v : tensor<16xf32, #linear2> -> tensor<16xf32, #blocked>
    tt.store %p2, %vb : tensor<16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [4], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4]], lane = [[0, 0], [0, 0], [0, 0], [0, 0]], warp = [[0, 0], [0, 8]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0]], lane = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8]], warp = [[0, 0, 0], [0, 8, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[1], [2], [4]], lane = [[0], [0], [0], [0]], warp = [[0], [8]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32} {
  // COM: Another op in the loop needs the carried value in the old layout, so both
  // COM: slots are really needed and the loop keeps both.
  // CHECK-LABEL: @loop_carried_other_in_loop_user
  // CHECK:       scf.for {{.*}} iter_args(%{{[^,)]+}} = %{{[^,)]+}}, %{{[^,)]+}} = %{{[^,)]+}}) ->
  tt.func public @loop_carried_other_in_loop_user(%out: !tt.ptr<f32>, %side: !tt.ptr<f32>, %x: tensor<1x16x1xf32, #linear1>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %init = arith.constant dense<0xFF800000> : tensor<1x16xf32, #linear>
    %p0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %s1 = tt.splat %side : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    %s2 = tt.addptr %s1, %p0 : tensor<16x!tt.ptr<f32>, #blocked>, tensor<16xi32, #blocked>
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%m = %init) -> (tensor<1x16xf32, #linear>) : i32 {
      %sv = tt.reshape %m : tensor<1x16xf32, #linear> -> tensor<16xf32, #linear2>
      %svb = ttg.convert_layout %sv : tensor<16xf32, #linear2> -> tensor<16xf32, #blocked>
      tt.store %s2, %svb : tensor<16x!tt.ptr<f32>, #blocked>
      %cvt = ttg.convert_layout %m : tensor<1x16xf32, #linear> -> tensor<1x16xf32, #ttg.slice<{dim = 2, parent = #linear1}>>
      %e = tt.expand_dims %cvt {axis = 2 : i32} : tensor<1x16xf32, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<1x16x1xf32, #linear1>
      %mx = arith.maxnumf %e, %x : tensor<1x16x1xf32, #linear1>
      %r = tt.reshape %mx : tensor<1x16x1xf32, #linear1> -> tensor<1x16xf32, #linear>
      scf.yield %r : tensor<1x16xf32, #linear>
    }
    %o1 = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    %o2 = tt.addptr %o1, %p0 : tensor<16x!tt.ptr<f32>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.reshape %res : tensor<1x16xf32, #linear> -> tensor<16xf32, #linear2>
    %vb = ttg.convert_layout %v : tensor<16xf32, #linear2> -> tensor<16xf32, #blocked>
    tt.store %o2, %vb : tensor<16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
