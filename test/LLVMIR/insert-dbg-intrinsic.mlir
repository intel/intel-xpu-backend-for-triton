// RUN: triton-opt %s -split-input-file -o - --mlir-print-debuginfo --mlir-use-nameloc-as-prefix --enable-line-info --extract-variable-info | FileCheck %s

#loc = loc("01-vector-add.py":30:0)
#loc7 = loc("x_ptr"(#loc))
#loc8 = loc("y_ptr"(#loc))
#loc9 = loc("out_ptr"(#loc))
#loc10 = loc("n_elements"(#loc))
// CHECK: #llvm.di_local_variable<{{.*}}, name = "x_ptr", {{.*}}>
// CHECK: #llvm.di_local_variable<{{.*}}, name = "y_ptr", {{.*}}>
// CHECK: #llvm.di_local_variable<{{.*}}, name = "out_ptr", {{.*}}>
// CHECK: #llvm.di_local_variable<{{.*}}, name = "n_elements", {{.*}}>
// CHECK: #llvm.di_subprogram<{{.*}} retainedNodes = {{.*}}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32 } {
  llvm.func @add_kernel(%arg0: !llvm.ptr<1> {tt.pointee_type = f32} loc(#loc7),
                        %arg1: !llvm.ptr<1> {tt.pointee_type = f32} loc(#loc8),
                        %arg2: !llvm.ptr<1> {tt.pointee_type = f32} loc(#loc9),
                        %arg3: i32 loc(#loc10), %arg4: !llvm.ptr<1>) {
    // CHECK: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %x_ptr :
    // CHECK: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %y_ptr :
    // CHECK: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %out_ptr :
    // CHECK: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %n_elements :
    %constant_i32 = llvm.mlir.constant(3 : i32) : i32

    // CHECK: %pid = rocdl.workgroup.id.x
    // CHECK-NEXT: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %pid :
    %pid = rocdl.workgroup.id.x : i32 loc(#loc14)

    // CHECK: %block_start = llvm.mul %pid
    // CHECK-NEXT: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %block_start :
    %block_start = llvm.mul %pid, %constant_i32 : i32 loc(#loc15)

    // CHECK: %offsets = llvm.add %block_start
    // CHECK-NEXT: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %offsets :
    %offsets = llvm.add %block_start, %constant_i32 : i32 loc(#loc16)
    %mask = llvm.icmp "slt" %offsets, %arg3 : i32 loc(#loc17)

    llvm.return
  }
}
#loc2 = loc("01-vector-add.py":39:10)
#loc3 = loc("01-vector-add.py":44:18)
#loc5 = loc("01-vector-add.py":45:14)
#loc6 = loc("01-vector-add.py":47:11)
#loc14 = loc("pid"(#loc2))
#loc15 = loc("block_start"(#loc3))
#loc16 = loc("offsets"(#loc5))
#loc17 = loc("mask"(#loc6))


// -----

// COM: Check llvm struct, llvm array can be successfully converted to DIType
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK: #llvm.di_basic_type<tag = DW_TAG_base_type, name = "int"
  // CHECK: #llvm.di_composite_type<tag = DW_TAG_structure_type, name = "struct"
  // CHECK: #llvm.di_composite_type<tag = DW_TAG_array_type, name = "array"
  // CHECK: #llvm.di_derived_type<tag = DW_TAG_pointer_type, name = "pointer"
  llvm.func @multi_arg_type_kernel(%arg0: !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>,
                                %arg1: !llvm.array<4 x i8>,
                                %arg2: !llvm.ptr<1> {tt.pointee_type = i16},
                                %arg3: i32) attributes {noinline = false} {
    %constant_i32 = llvm.mlir.constant(3 : i32) : i32
    %pid = rocdl.workgroup.id.x : i32
    %block_start = llvm.mul %pid, %constant_i32 : i32
    %offsets = llvm.add %block_start, %constant_i32 : i32
    %mask = llvm.icmp "slt" %offsets, %arg3 : i32
    llvm.return
  }
}

// -----

// COM: A tensor value (a struct holding the thread's elements) is described as
// COM: one array variable, with one fragment per element.
#loc = loc("tensor.py":1:0)
#loc1 = loc("tensor.py":2:0)
#loc2 = loc("tensor.py":3:0)
#loc3 = loc("x"(#loc1))
#loc4 = loc("y"(#loc2))
// CHECK: #[[FLOAT:di_basic_type[0-9]*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "float", sizeInBits = 32, encoding = DW_ATE_float>
// CHECK: #[[ARRAY:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, {{.*}}baseType = #[[FLOAT]], sizeInBits = 64, elements = #llvm.di_subrange<count = 2 : i64>>
// CHECK: #[[X:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "x", {{.*}}type = #[[ARRAY]]>
// CHECK-NOT: name = "x"
// CHECK: llvm.func @tensor_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @tensor_kernel(%arg0: f32, %arg1: f32) {
    // CHECK: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(0, 32)]> = %arg0 : f32
    // CHECK: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(32, 32)]> = %arg1 : f32
    %0 = llvm.mlir.undef : !llvm.struct<(f32, f32)> loc(#loc3)
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(f32, f32)> loc(#loc3)
    %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(f32, f32)> loc(#loc3)
    %3 = llvm.extractvalue %2[0] : !llvm.struct<(f32, f32)> loc(#loc4)
    llvm.return
  } loc(#loc)
}

// -----

// COM: With one element per thread, the variable keeps the element's scalar
// COM: type and gets no fragment: LLVM rejects a fragment that covers the
// COM: entire variable.
#loc = loc("tensor.py":1:0)
#loc1 = loc("tensor.py":2:0)
#loc2 = loc("tensor.py":3:0)
#loc3 = loc("x"(#loc1))
#loc4 = loc("y"(#loc2))
// CHECK: #[[INT:di_basic_type[0-9]*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "int", sizeInBits = 32, encoding = DW_ATE_signed>
// CHECK-NOT: DW_TAG_array_type
// CHECK: #[[X:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "x", {{.*}}type = #[[INT]]>
// CHECK: llvm.func @single_element_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @single_element_kernel(%arg0: i32) {
    // CHECK: llvm.intr.dbg.value #[[X]] = %arg0 : i32
    %0 = llvm.mlir.undef : !llvm.struct<(i32)> loc(#loc3)
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(i32)> loc(#loc3)
    %2 = llvm.extractvalue %1[0] : !llvm.struct<(i32)> loc(#loc4)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A variable reassigned from itself (`acc = acc + a`) keeps a dbg.value
// COM: for each definition. Only an intermediate used on its own line
// COM: (`%t` below) is skipped.
#loc = loc("reassign.py":1:0)
#loc1 = loc("reassign.py":2:0)
#loc2 = loc("reassign.py":3:0)
#loc3 = loc("acc"(#loc1))
#loc4 = loc("acc"(#loc2))
// CHECK: llvm.func @reassign_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @reassign_kernel(%arg0: i32, %arg1: i32) {
    // CHECK: %[[T:.*]] = llvm.mul %arg0
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} = %[[T]] :
    // CHECK: %[[ACC0:.*]] = llvm.add %[[T]]
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[ACC0]] : i32
    // CHECK: %[[ACC1:.*]] = llvm.add %[[ACC0]]
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[ACC1]] : i32
    %t = llvm.mul %arg0, %arg1 : i32 loc(#loc3)
    %0 = llvm.add %t, %arg1 : i32 loc(#loc3)
    %1 = llvm.add %0, %arg1 : i32 loc(#loc4)
    llvm.return
  } loc(#loc)
}

// -----

// COM: An element produced by a same-size bitcast is bound to the bitcast's
// COM: source first and then to the bitcast: IGC gives the bitcast no location,
// COM: and LLVM's optimizations can leave the source as poison.
#loc = loc("bitcast.py":1:0)
#loc1 = loc("bitcast.py":2:0)
#loc2 = loc("x"(#loc1))
// CHECK: llvm.func @bitcast_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @bitcast_kernel(%arg0: i32, %arg1: i32) {
    %0 = llvm.bitcast %arg0 : i32 to f32
    %1 = llvm.bitcast %arg1 : i32 to f32
    // CHECK: llvm.intr.dbg.value #[[X:di_local_variable[0-9]*]] #llvm.di_expression<[DW_OP_LLVM_fragment(0, 32)]> = %arg0 : i32
    // CHECK-NEXT: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(0, 32)]> = %{{.*}} : f32
    // CHECK-NEXT: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(32, 32)]> = %arg1 : i32
    // CHECK-NEXT: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(32, 32)]> = %{{.*}} : f32
    %2 = llvm.mlir.undef : !llvm.struct<(f32, f32)> loc(#loc2)
    %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f32)> loc(#loc2)
    %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f32)> loc(#loc2)
    llvm.return
  } loc(#loc)
}
