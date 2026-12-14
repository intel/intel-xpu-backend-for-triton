// RUN: triton-opt %s -split-input-file -tritonintelgpu-remove-layout-conversions | FileCheck %s --implicit-check-not=ttg.convert_layout

// COM: https://github.com/intel/intel-xpu-backend-for-triton/issues/9094
// COM: Two [2, 1] index loads, each feeding a gather address and a tl.device_assert bounds check, as Inductor emits for
// COM: indirect indexing. Coalesce gives the index loads their own layout. Rematerializing the index pointer in that
// COM: layout must not propagate it into the bounds checks, whose other operands are not available in it. All of it
// COM: ends up in the gather's layout, with no convert, and each index is loaded once.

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

// -----

// COM: The load's convert is removed by rematerializing its address in the load's layout. The index also feeds an
// COM: assert through a select whose condition is a scalar: a scalar operand needs no layout, so the select and the
// COM: compare follow the index into the load's layout and the index is computed once.
// CHECK-LABEL: tt.func public @select_with_scalar_condition
// CHECK-COUNT-1: tt.make_range
// CHECK-NOT:     tt.make_range
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 16], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [2, 8], order = [1, 0]}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @select_with_scalar_condition(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %flag: i1) {
    %cst = arith.constant dense<2048> : tensor<1x2048xi32, #blocked>
    %zero = arith.constant dense<0> : tensor<1x2048xi32, #blocked>
    %0 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<2048xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x2048xi32, #blocked>
    %2 = arith.select %flag, %1, %zero : tensor<1x2048xi32, #blocked>
    %3 = arith.cmpi slt, %2, %cst : tensor<1x2048xi32, #blocked>
    tt.assert %3, "oob" : tensor<1x2048xi1, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x2048x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %1 : tensor<1x2048x!tt.ptr<f16>, #blocked>, tensor<1x2048xi32, #blocked>
    %6 = ttg.convert_layout %5 : tensor<1x2048x!tt.ptr<f16>, #blocked> -> tensor<1x2048x!tt.ptr<f16>, #blocked1>
    %7 = tt.load %6 : tensor<1x2048x!tt.ptr<f16>, #blocked1>
    tt.print " " {hex = false, isSigned = array<i32: 0>} : %7 : tensor<1x2048xf16, #blocked1>
    tt.return
  }
}

// -----

// COM: As above, but the assert compares two values computed from the index. Neither has been rematerialized; both
// COM: are already being propagated into the load's layout, so the compare follows them.
// CHECK-LABEL: tt.func public @compare_of_two_propagated_values
// CHECK-COUNT-1: tt.make_range
// CHECK-NOT:     tt.make_range
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 16], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [2, 8], order = [1, 0]}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @compare_of_two_propagated_values(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<2048> : tensor<1x2048xi32, #blocked>
    %c3 = arith.constant dense<3> : tensor<1x2048xi32, #blocked>
    %0 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<2048xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x2048xi32, #blocked>
    %2 = arith.addi %1, %cst : tensor<1x2048xi32, #blocked>
    %3 = arith.muli %1, %c3 : tensor<1x2048xi32, #blocked>
    %4 = arith.cmpi slt, %2, %3 : tensor<1x2048xi32, #blocked>
    tt.assert %4, "oob" : tensor<1x2048xi1, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x2048x!tt.ptr<f16>, #blocked>
    %6 = tt.addptr %5, %1 : tensor<1x2048x!tt.ptr<f16>, #blocked>, tensor<1x2048xi32, #blocked>
    %7 = ttg.convert_layout %6 : tensor<1x2048x!tt.ptr<f16>, #blocked> -> tensor<1x2048x!tt.ptr<f16>, #blocked1>
    %8 = tt.load %7 : tensor<1x2048x!tt.ptr<f16>, #blocked1>
    tt.print " " {hex = false, isSigned = array<i32: 0>} : %8 : tensor<1x2048xf16, #blocked1>
    tt.return
  }
}

// -----

// COM: The issue's kernel when its pointers are 16-byte aligned, as with torch tensors: Coalesce vectorizes the
// COM: gathers (sizePerThread = [1, 4]), and the bounds checks stay in the layout the asserts have. No convert is left.
// COM: Each index is loaded twice, once in the gathers' layout and once in the asserts' layout, as upstream's pass
// COM: also does: a single load would need a convert across warps, or the asserts in the gathers' layout.
// CHECK-LABEL: tt.func public @aligned_min_gather_kernel
// CHECK-COUNT-4: tt.load {{.*}} : tensor<2x1x!tt.ptr<i64>
// CHECK-NOT:     tt.load {{.*}} : tensor<2x1x!tt.ptr<i64>
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 2], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = 64 : i32, ttig.grf_register_size = 64 : i32, ttig.max_grf_mode = "256", ttig.min_sg_size = 16 : i32, ttig.support_2d_block_io, ttig.support_bfloat16_arithmetic, ttig.support_bfloat16_conversion, ttig.support_predicated_io, ttig.support_rounded_divide_sqrt, ttig.support_subgroup_matrix_multiply_accumulate, ttig.target_arch = "spir64"} {
  tt.func public @aligned_min_gather_kernel(%arg0: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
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
    %28 = ttg.convert_layout %23 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked5>
    %29 = ttg.convert_layout %27 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked5>
    %30 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked5>
    %31 = tt.load %28, %29, %30 : tensor<2x128x!tt.ptr<f32>, #blocked5>
    %32 = ttg.convert_layout %31 : tensor<2x128xf32, #blocked5> -> tensor<2x128xf32, #blocked1>
    %33 = tt.splat %arg0 : !tt.ptr<i64> -> tensor<2x1x!tt.ptr<i64>, #blocked>
    %34 = tt.addptr %33, %3 : tensor<2x1x!tt.ptr<i64>, #blocked>, tensor<2x1xi32, #blocked>
    %35 = ttg.convert_layout %34 : tensor<2x1x!tt.ptr<i64>, #blocked> -> tensor<2x1x!tt.ptr<i64>, #blocked6>
    %36 = ttg.convert_layout %13 : tensor<2x1xi1, #blocked> -> tensor<2x1xi1, #blocked6>
    %37 = ttg.convert_layout %cst_2 : tensor<2x1xi64, #blocked> -> tensor<2x1xi64, #blocked6>
    %38 = tt.load %35, %36, %37 : tensor<2x1x!tt.ptr<i64>, #blocked6>
    %39 = ttg.convert_layout %38 : tensor<2x1xi64, #blocked6> -> tensor<2x1xi64, #blocked>
    %40 = arith.cmpi slt, %39, %cst_2 : tensor<2x1xi64, #blocked>
    %41 = arith.addi %39, %cst_1 : tensor<2x1xi64, #blocked>
    %42 = arith.select %40, %41, %39 : tensor<2x1xi1, #blocked>, tensor<2x1xi64, #blocked>
    %43 = arith.cmpi sge, %42, %cst_2 : tensor<2x1xi64, #blocked>
    %44 = arith.cmpi slt, %42, %cst_1 : tensor<2x1xi64, #blocked>
    %45 = arith.andi %43, %44 : tensor<2x1xi1, #blocked>
    %46 = arith.xori %13, %cst_0 : tensor<2x1xi1, #blocked>
    %47 = arith.ori %45, %46 : tensor<2x1xi1, #blocked>
    %48 = tt.broadcast %47 : tensor<2x1xi1, #blocked> -> tensor<2x128xi1, #blocked>
    %49 = ttg.convert_layout %48 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    tt.assert %49, "oob" : tensor<2x128xi1, #blocked1>
    %50 = arith.muli %42, %cst : tensor<2x1xi64, #blocked>
    %51 = tt.broadcast %50 : tensor<2x1xi64, #blocked> -> tensor<2x128xi64, #blocked>
    %52 = ttg.convert_layout %51 : tensor<2x128xi64, #blocked> -> tensor<2x128xi64, #blocked1>
    %53 = tt.addptr %18, %52 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi64, #blocked1>
    %54 = ttg.convert_layout %53 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked5>
    %55 = ttg.convert_layout %26 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked5>
    %56 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked5>
    %57 = tt.load %54, %55, %56 : tensor<2x128x!tt.ptr<f32>, #blocked5>
    %58 = ttg.convert_layout %57 : tensor<2x128xf32, #blocked5> -> tensor<2x128xf32, #blocked1>
    %59 = arith.addf %32, %58 : tensor<2x128xf32, #blocked1>
    %60 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>, #blocked1>
    %61 = tt.addptr %60, %11 : tensor<1x128x!tt.ptr<f32>, #blocked1>, tensor<1x128xi32, #blocked1>
    %62 = tt.broadcast %61 : tensor<1x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %63 = tt.addptr %62, %21 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi32, #blocked1>
    %64 = tt.broadcast %14 : tensor<2x1xi1, #blocked> -> tensor<2x128xi1, #blocked>
    %65 = ttg.convert_layout %64 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %66 = ttg.convert_layout %64 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    %67 = ttg.convert_layout %63 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked5>
    %68 = ttg.convert_layout %66 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked5>
    %69 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked5>
    %70 = tt.load %67, %68, %69 : tensor<2x128x!tt.ptr<f32>, #blocked5>
    %71 = ttg.convert_layout %70 : tensor<2x128xf32, #blocked5> -> tensor<2x128xf32, #blocked1>
    %72 = ttg.convert_layout %34 : tensor<2x1x!tt.ptr<i64>, #blocked> -> tensor<2x1x!tt.ptr<i64>, #blocked6>
    %73 = ttg.convert_layout %14 : tensor<2x1xi1, #blocked> -> tensor<2x1xi1, #blocked6>
    %74 = ttg.convert_layout %cst_2 : tensor<2x1xi64, #blocked> -> tensor<2x1xi64, #blocked6>
    %75 = tt.load %72, %73, %74 : tensor<2x1x!tt.ptr<i64>, #blocked6>
    %76 = ttg.convert_layout %75 : tensor<2x1xi64, #blocked6> -> tensor<2x1xi64, #blocked>
    %77 = arith.cmpi slt, %76, %cst_2 : tensor<2x1xi64, #blocked>
    %78 = arith.addi %76, %cst_1 : tensor<2x1xi64, #blocked>
    %79 = arith.select %77, %78, %76 : tensor<2x1xi1, #blocked>, tensor<2x1xi64, #blocked>
    %80 = arith.cmpi sge, %79, %cst_2 : tensor<2x1xi64, #blocked>
    %81 = arith.cmpi slt, %79, %cst_1 : tensor<2x1xi64, #blocked>
    %82 = arith.andi %80, %81 : tensor<2x1xi1, #blocked>
    %83 = arith.xori %14, %cst_0 : tensor<2x1xi1, #blocked>
    %84 = arith.ori %82, %83 : tensor<2x1xi1, #blocked>
    %85 = tt.broadcast %84 : tensor<2x1xi1, #blocked> -> tensor<2x128xi1, #blocked>
    %86 = ttg.convert_layout %85 : tensor<2x128xi1, #blocked> -> tensor<2x128xi1, #blocked1>
    tt.assert %86, "oob" : tensor<2x128xi1, #blocked1>
    %87 = arith.muli %79, %cst : tensor<2x1xi64, #blocked>
    %88 = tt.broadcast %87 : tensor<2x1xi64, #blocked> -> tensor<2x128xi64, #blocked>
    %89 = ttg.convert_layout %88 : tensor<2x128xi64, #blocked> -> tensor<2x128xi64, #blocked1>
    %90 = tt.addptr %62, %89 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi64, #blocked1>
    %91 = ttg.convert_layout %90 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked5>
    %92 = ttg.convert_layout %65 : tensor<2x128xi1, #blocked1> -> tensor<2x128xi1, #blocked5>
    %93 = ttg.convert_layout %cst_3 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked5>
    %94 = tt.load %91, %92, %93 : tensor<2x128x!tt.ptr<f32>, #blocked5>
    %95 = ttg.convert_layout %94 : tensor<2x128xf32, #blocked5> -> tensor<2x128xf32, #blocked1>
    %96 = arith.addf %71, %95 : tensor<2x128xf32, #blocked1>
    %97 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>, #blocked1>
    %98 = tt.addptr %97, %10 : tensor<1x128x!tt.ptr<f32>, #blocked1>, tensor<1x128xi32, #blocked1>
    %99 = tt.broadcast %98 : tensor<1x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked1>
    %100 = tt.addptr %99, %20 : tensor<2x128x!tt.ptr<f32>, #blocked1>, tensor<2x128xi32, #blocked1>
    %101 = arith.select %25, %59, %96 : tensor<2x128xi1, #blocked1>, tensor<2x128xf32, #blocked1>
    %102 = ttg.convert_layout %100 : tensor<2x128x!tt.ptr<f32>, #blocked1> -> tensor<2x128x!tt.ptr<f32>, #blocked5>
    %103 = ttg.convert_layout %101 : tensor<2x128xf32, #blocked1> -> tensor<2x128xf32, #blocked5>
    tt.store %102, %103 : tensor<2x128x!tt.ptr<f32>, #blocked5>
    tt.return
  }
}

// -----

// COM: As @select_with_scalar_condition, but the bound is a runtime scalar, as Inductor emits under dynamic shapes
// COM: (`tmp < ks0`). The splat's convert folds into a splat, so the compare follows the index into the load's
// COM: layout.
// CHECK-LABEL: tt.func public @splat_bound
// CHECK-COUNT-1: tt.make_range
// CHECK-NOT:     tt.make_range
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 16], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [2, 8], order = [1, 0]}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @splat_bound(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %n: i32) {
    %bound = tt.splat %n : i32 -> tensor<1x2048xi32, #blocked>
    %0 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<2048xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x2048xi32, #blocked>
    %2 = arith.cmpi slt, %1, %bound : tensor<1x2048xi32, #blocked>
    tt.assert %2, "oob" : tensor<1x2048xi1, #blocked>
    %3 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x2048x!tt.ptr<f16>, #blocked>
    %4 = tt.addptr %3, %1 : tensor<1x2048x!tt.ptr<f16>, #blocked>, tensor<1x2048xi32, #blocked>
    %5 = ttg.convert_layout %4 : tensor<1x2048x!tt.ptr<f16>, #blocked> -> tensor<1x2048x!tt.ptr<f16>, #blocked1>
    %6 = tt.load %5 : tensor<1x2048x!tt.ptr<f16>, #blocked1>
    tt.print " " {hex = false, isSigned = array<i32: 0>} : %6 : tensor<1x2048xf16, #blocked1>
    tt.return
  }
}

// -----

// COM: The compare's other operand is a tt.make_range, whose convert folds into a make_range: the compare follows the
// COM: index into the load's layout, and only the index and the bound are made.
// CHECK-LABEL: tt.func public @make_range_bound
// CHECK-COUNT-2: tt.make_range
// CHECK-NOT:     tt.make_range
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [16], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [16], order = [0]}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @make_range_bound(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %bound = tt.make_range {end = 2049 : i32, start = 1 : i32} : tensor<2048xi32, #blocked>
    %1 = arith.cmpi slt, %0, %bound : tensor<2048xi32, #blocked>
    tt.assert %1, "oob" : tensor<2048xi1, #blocked>
    %2 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<2048x!tt.ptr<f16>, #blocked>
    %3 = tt.addptr %2, %0 : tensor<2048x!tt.ptr<f16>, #blocked>, tensor<2048xi32, #blocked>
    %4 = ttg.convert_layout %3 : tensor<2048x!tt.ptr<f16>, #blocked> -> tensor<2048x!tt.ptr<f16>, #blocked1>
    %5 = tt.load %4 : tensor<2048x!tt.ptr<f16>, #blocked1>
    tt.print " " {hex = false, isSigned = array<i32: 0>} : %5 : tensor<2048xf16, #blocked1>
    tt.return
  }
}

// -----

// COM: The bound is a constant that is not a splat. Its convert does not fold, so the compare stays in the assert's
// COM: layout and the index is computed in both layouts, with no convert.
// CHECK-LABEL: tt.func public @non_splat_constant_bound
// CHECK-COUNT-2: tt.make_range
// CHECK-NOT:     tt.make_range
// CHECK:         tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [2, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @non_splat_constant_bound(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %bound = arith.constant dense<[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]]> : tensor<1x32xi32, #blocked>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %2 = arith.cmpi slt, %1, %bound : tensor<1x32xi32, #blocked>
    tt.assert %2, "oob" : tensor<1x32xi1, #blocked>
    %3 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>, #blocked>
    %4 = tt.addptr %3, %1 : tensor<1x32x!tt.ptr<f16>, #blocked>, tensor<1x32xi32, #blocked>
    %5 = ttg.convert_layout %4 : tensor<1x32x!tt.ptr<f16>, #blocked> -> tensor<1x32x!tt.ptr<f16>, #blocked1>
    %6 = tt.load %5 : tensor<1x32x!tt.ptr<f16>, #blocked1>
    tt.print " " {hex = false, isSigned = array<i32: 0>} : %6 : tensor<1x32xf16, #blocked1>
    tt.return
  }
}
