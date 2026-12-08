// RUN: triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions | FileCheck %s --implicit-check-not=ttg.convert_layout

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/9094
// COM: Two [2, 1] index loads, each feeding a gather address and a tl.device_assert bounds check, as Inductor emits for
// COM: indirect indexing. Coalesce gives the index loads their own layout. Forward propagation after rematerializing
// COM: the index pointer into that layout rewrote the bounds checks with converted operands. That left the checks in
// COM: another layout than the gather, converted before each assert, and the index loaded a second time for them.
// COM: All of it now ends up in the gather's layout, and each index is loaded once.

// CHECK-LABEL: tt.func public @min_gather_kernel
// CHECK-COUNT-2: tt.load {{.*}} : tensor<2x1x!tt.ptr<i64>
// CHECK-NOT:     tt.load {{.*}} : tensor<2x1x!tt.ptr<i64>
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 2], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.grf_register_size = 64 : i32, ttig.max_grf_mode = "256", ttig.min_sg_size = 16 : i32, ttig.support_16bit_atomics, ttig.support_2d_block_io, ttig.support_bfloat16_arithmetic, ttig.support_bfloat16_conversion, ttig.support_predicated_io, ttig.support_rounded_divide_sqrt, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"} {
  tt.func public @min_gather_kernel(%arg0: !tt.ptr<i64>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<128> : tensor<2x1xi64, #blocked>
    %cst_0 = arith.constant dense<true> : tensor<2x1xi1, #blocked>
    %cst_1 = arith.constant dense<1024> : tensor<2x1xi64, #blocked>
    %cst_2 = arith.constant dense<0> : tensor<2x1xi64, #blocked>
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<2x128xf32, #blocked1>
    %cst_4 = arith.constant dense<128> : tensor<2x1xi32, #blocked>
    %cst_5 = arith.constant dense<1> : tensor<2x1xi32, #blocked>
    %0 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #blocked2>
    %1 = ttg.convert_layout %0 : tensor<2xi32, #blocked2> -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<2x1xi32, #blocked3>
    %3 = ttg.convert_layout %2 : tensor<2x1xi32, #blocked3> -> tensor<2x1xi32, #blocked>
    %4 = ttg.convert_layout %2 : tensor<2x1xi32, #blocked3> -> tensor<2x1xi32, #blocked>
    %5 = ttg.convert_layout %2 : tensor<2x1xi32, #blocked3> -> tensor<2x1xi32, #blocked>
    %6 = ttg.convert_layout %2 : tensor<2x1xi32, #blocked3> -> tensor<2x1xi32, #blocked>
    %7 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked2>
    %8 = ttg.convert_layout %7 : tensor<128xi32, #blocked2> -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x128xi32, #blocked4>
    %10 = ttg.convert_layout %9 : tensor<1x128xi32, #blocked4> -> tensor<1x128xi32, #blocked1>
    %11 = ttg.convert_layout %9 : tensor<1x128xi32, #blocked4> -> tensor<1x128xi32, #blocked1>
    %12 = ttg.convert_layout %9 : tensor<1x128xi32, #blocked4> -> tensor<1x128xi32, #blocked1>
    %13 = arith.cmpi slt, %6, %cst_5 : tensor<2x1xi32, #blocked>
    %14 = arith.cmpi sge, %5, %cst_5 : tensor<2x1xi32, #blocked>
    %15 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>, #blocked1>
    %16 = tt.addptr %15, %12 : tensor<1x128x!tt.ptr<f32>, #blocked1>, tensor<1x128xi32, #blocked1>
    %17 = arith.muli %4, %cst_4 : tensor<2x1xi32, #blocked>
    %18 = tt.broadcast %16 : tensor<1x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %19 = tt.broadcast %17 : tensor<2x1xi32, #blocked> -> tensor<2x128xi32, #blocked>
    %20 = ttg.convert_layout %19 : tensor<2x128xi32, #blocked> -> tensor<2x128xi32, #blocked1>
    %21 = ttg.convert_layout %19 : tensor<2x128xi32, #blocked> -> tensor<2x128xi32, #blocked1>
    %22 = ttg.convert_layout %19 : tensor<2x128xi32, #blocked> -> tensor<2x128xi32, #blocked1>
    %23 = tt.addptr %18, %22 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi32, #blocked1>
    %24 = tt.broadcast %13 : tensor<2x1xi1, #blocked> -> tensor<2x128xi1, #blocked>
    %25 = ttg.convert_layout %24 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %26 = ttg.convert_layout %24 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %27 = ttg.convert_layout %24 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %28 = ttg.convert_layout %23 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %29 = ttg.convert_layout %27 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked1>
    %30 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked1>
    %31 = tt.load %28, %29, %30 : tensor<2x128x!tt.ptr<f32>, #blocked1>
    %32 = tt.splat %arg0 : !tt.ptr<i64> -> tensor<2x1x!tt.ptr<i64>, #blocked>
    %33 = tt.addptr %32, %3 : tensor<2x1x!tt.ptr<i64>, #blocked>, tensor<2x1xi32, #blocked>
    %34 = ttg.convert_layout %33 : tensor<2x1x!tt.ptr<i64>, #blocked> -> tensor<2x1x!tt.ptr<i64>, #blocked5>
    %35 = ttg.convert_layout %13 : tensor<2x1xi1, #blocked> -> tensor<2x1xi1, #blocked5>
    %36 = ttg.convert_layout %cst_2 : tensor<2x1xi64, #blocked> -> tensor<2x1xi64, #blocked5>
    %37 = tt.load %34, %35, %36 : tensor<2x1x!tt.ptr<i64>, #blocked5>
    %38 = ttg.convert_layout %37 : tensor<2x1xi64, #blocked5> -> tensor<2x1xi64, #blocked>
    %39 = arith.cmpi slt, %38, %cst_2 : tensor<2x1xi64, #blocked>
    %40 = arith.addi %38, %cst_1 : tensor<2x1xi64, #blocked>
    %41 = arith.select %39, %40, %38 : tensor<2x1xi1, #blocked>, tensor<2x1xi64, #blocked>
    %42 = arith.cmpi sge, %41, %cst_2 : tensor<2x1xi64, #blocked>
    %43 = arith.cmpi slt, %41, %cst_1 : tensor<2x1xi64, #blocked>
    %44 = arith.andi %42, %43 : tensor<2x1xi1, #blocked>
    %45 = arith.xori %13, %cst_0 : tensor<2x1xi1, #blocked>
    %46 = arith.ori %44, %45 : tensor<2x1xi1, #blocked>
    %47 = tt.broadcast %46 : tensor<2x1xi1, #blocked> -> tensor<2x128xi1, #blocked>
    %48 = ttg.convert_layout %47 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    tt.assert %48, "oob" : tensor<2x128xi1, #blocked1>
    %49 = arith.muli %41, %cst : tensor<2x1xi64, #blocked>
    %50 = tt.broadcast %49 : tensor<2x1xi64, #blocked> -> tensor<2x128xi64, #blocked>
    %51 = ttg.convert_layout %50 : tensor<2x128xi64, #blocked> -> tensor<2x128xi64, #blocked1>
    %52 = tt.addptr %18, %51 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi64, #blocked1>
    %53 = ttg.convert_layout %52 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %54 = ttg.convert_layout %26 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked1>
    %55 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked1>
    %56 = tt.load %53, %54, %55 : tensor<2x128x!tt.ptr<f32>, #blocked1>
    %57 = arith.addf %31, %56 : tensor<2x128xf32, #blocked1>
    %58 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>, #blocked1>
    %59 = tt.addptr %58, %11 : tensor<1x128x!tt.ptr<f32>, #blocked1>, tensor<1x128xi32, #blocked1>
    %60 = tt.broadcast %59 : tensor<1x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %61 = tt.addptr %60, %21 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi32, #blocked1>
    %62 = tt.broadcast %14 : tensor<2x1xi1, #blocked> -> tensor<2x128xi1, #blocked>
    %63 = ttg.convert_layout %62 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %64 = ttg.convert_layout %62 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %65 = ttg.convert_layout %61 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %66 = ttg.convert_layout %64 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked1>
    %67 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked1>
    %68 = tt.load %65, %66, %67 : tensor<2x128x!tt.ptr<f32>, #blocked1>
    %69 = ttg.convert_layout %33 : tensor<2x1x!tt.ptr<i64>, #blocked> -> tensor<2x1x!tt.ptr<i64>, #blocked5>
    %70 = ttg.convert_layout %14 : tensor<2x1xi1, #blocked> -> tensor<2x1xi1, #blocked5>
    %71 = ttg.convert_layout %cst_2 : tensor<2x1xi64, #blocked> -> tensor<2x1xi64, #blocked5>
    %72 = tt.load %69, %70, %71 : tensor<2x1x!tt.ptr<i64>, #blocked5>
    %73 = ttg.convert_layout %72 : tensor<2x1xi64, #blocked5> -> tensor<2x1xi64, #blocked>
    %74 = arith.cmpi slt, %73, %cst_2 : tensor<2x1xi64, #blocked>
    %75 = arith.addi %73, %cst_1 : tensor<2x1xi64, #blocked>
    %76 = arith.select %74, %75, %73 : tensor<2x1xi1, #blocked>, tensor<2x1xi64, #blocked>
    %84 = arith.muli %76, %cst : tensor<2x1xi64, #blocked>
    %85 = tt.broadcast %84 : tensor<2x1xi64, #blocked> -> tensor<2x128xi64, #blocked>
    %86 = ttg.convert_layout %85 : tensor<2x128xi64, #blocked> -> tensor<2x128xi64, #blocked1>
    %87 = tt.addptr %60, %86 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi64, #blocked1>
    %88 = ttg.convert_layout %87 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %89 = ttg.convert_layout %63 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked1>
    %90 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked1>
    %91 = tt.load %88, %89, %90 : tensor<2x128x!tt.ptr<f32>, #blocked1>
    %92 = arith.addf %68, %91 : tensor<2x128xf32, #blocked1>
    %93 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>, #blocked1>
    %94 = tt.addptr %93, %10 : tensor<1x128x!tt.ptr<f32>, #blocked1>, tensor<1x128xi32, #blocked1>
    %95 = tt.broadcast %94 : tensor<1x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %96 = tt.addptr %95, %20 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi32, #blocked1>
    %97 = arith.select %25, %57, %92 : tensor<2x128xi1, #blocked1>, tensor<2x128xf32, #blocked1>
    %98 = ttg.convert_layout %96 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %99 = ttg.convert_layout %97 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked1>
    tt.store %98, %99 : tensor<2x128x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}
