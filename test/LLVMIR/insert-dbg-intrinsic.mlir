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

    // COM: A bool is widened to a byte, which IGC can give a location.
    // CHECK: %mask = llvm.icmp "slt" %offsets
    // CHECK-NEXT: %[[MASK8:.*]] = llvm.zext %mask : i1 to i8
    // CHECK-NEXT: llvm.intr.dbg.value #di_local_variable{{([0-9]*)?}} = %[[MASK8]] : i8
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

// -----

// COM: A statement split over lines: `x = load(..., mask=offs < n)` with the
// COM: mask on the next line. Its sub-expression (`%t`, line 3) is used by the
// COM: statement's value (line 2), so it is not a variable of its own, even
// COM: when CSE shares it with another statement (the unnamed `llvm.sub`).
#loc = loc("split.py":1:0)
#loc1 = loc("split.py":2:0)
#loc2 = loc("split.py":3:0)
#loc3 = loc("split.py":4:0)
#loc4 = loc("x"(#loc1))
#loc5 = loc("x"(#loc2))
// CHECK: llvm.func @split_statement_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @split_statement_kernel(%arg0: i32, %arg1: i32) {
    // CHECK: %[[T:.*]] = llvm.mul %arg0
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} = %[[T]] :
    // CHECK: %[[X:.*]] = llvm.add %[[T]]
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[X]] : i32
    // CHECK-NOT: llvm.intr.dbg.value
    // CHECK: llvm.return
    %t = llvm.mul %arg0, %arg1 : i32 loc(#loc5)
    %0 = llvm.add %t, %arg1 : i32 loc(#loc4)
    %1 = llvm.sub %t, %arg0 : i32 loc(#loc3)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A bf16 element is a 16-bit float named `__bf16`, matching the 16-bit
// COM: fragments of its array.
#loc = loc("bf16.py":1:0)
#loc1 = loc("bf16.py":2:0)
#loc2 = loc("x"(#loc1))
// CHECK: #[[BF16:di_basic_type[0-9]*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "__bf16", sizeInBits = 16, encoding = DW_ATE_float>
// CHECK: #[[ARRAY:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, {{.*}}baseType = #[[BF16]], sizeInBits = 32, elements = #llvm.di_subrange<count = 2 : i64>>
// CHECK: llvm.func @bf16_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @bf16_kernel(%arg0: bf16, %arg1: bf16) {
    // CHECK: llvm.intr.dbg.value #{{.*}} #llvm.di_expression<[DW_OP_LLVM_fragment(0, 16)]> = %arg0 : bf16
    // CHECK: llvm.intr.dbg.value #{{.*}} #llvm.di_expression<[DW_OP_LLVM_fragment(16, 16)]> = %arg1 : bf16
    %0 = llvm.mlir.undef : !llvm.struct<(bf16, bf16)> loc(#loc2)
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(bf16, bf16)> loc(#loc2)
    %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(bf16, bf16)> loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A scalar defined by a same-size bitcast (`y = s.to(tl.int32,
// COM: bitcast=True)`) is bound to the source first, then to the bitcast.
#loc = loc("scalar_bitcast.py":1:0)
#loc1 = loc("scalar_bitcast.py":2:0)
#loc2 = loc("y"(#loc1))
// CHECK: llvm.func @scalar_bitcast_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @scalar_bitcast_kernel(%arg0: f32) {
    // CHECK: %[[Y:.*]] = llvm.bitcast %arg0 : f32 to i32
    // CHECK-NEXT: llvm.intr.dbg.value #[[VAR:di_local_variable[0-9]*]] = %arg0 : f32
    // CHECK-NEXT: llvm.intr.dbg.value #[[VAR]] = %[[Y]] : i32
    %0 = llvm.bitcast %arg0 : f32 to i32 loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A struct of mixed scalars (e.g. a tensor descriptor) is one structure
// COM: variable with a member per field at naturally aligned offsets, and a
// COM: fragment per member.
#loc = loc("struct.py":1:0)
#loc1 = loc("struct.py":2:0)
#loc2 = loc("desc"(#loc1))
// CHECK-DAG: #[[M0:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_0", {{.*}}sizeInBits = 32>
// CHECK-DAG: #[[M1:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_1", {{.*}}sizeInBits = 64, offsetInBits = 64>
// CHECK-DAG: #[[M2:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_member, name = "_2", baseType = #{{.*}}, sizeInBits = 64, offsetInBits = 128>
// CHECK-DAG: #[[STRUCT:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_structure_type, {{.*}}sizeInBits = 192, elements = #[[M0]], #[[M1]], #[[M2]]>
// CHECK-DAG: #[[DESC:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "desc", {{.*}}type = #[[STRUCT]]>
// CHECK: llvm.func @mixed_struct_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @mixed_struct_kernel(%arg0: i32, %arg1: i64, %arg2: !llvm.ptr<1>) {
    // CHECK: llvm.intr.dbg.value #[[DESC]] #llvm.di_expression<[DW_OP_LLVM_fragment(0, 32)]> = %arg0 : i32
    // CHECK: llvm.intr.dbg.value #[[DESC]] #llvm.di_expression<[DW_OP_LLVM_fragment(64, 64)]> = %arg1 : i64
    // CHECK: llvm.intr.dbg.value #[[DESC]] #llvm.di_expression<[DW_OP_LLVM_fragment(128, 64)]> = %arg2 : !llvm.ptr<1>
    %0 = llvm.mlir.undef : !llvm.struct<(i32, i64, ptr<1>)> loc(#loc2)
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(i32, i64, ptr<1>)> loc(#loc2)
    %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(i32, i64, ptr<1>)> loc(#loc2)
    %3 = llvm.insertvalue %arg2, %2[2] : !llvm.struct<(i32, i64, ptr<1>)> loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: The lowering of a sub-expression (the mask on line 3) leaves some of
// COM: its per-element scalars unused (`%dead`); they are not variables.
#loc = loc("dead.py":1:0)
#loc1 = loc("dead.py":2:0)
#loc2 = loc("dead.py":3:0)
#loc3 = loc("x"(#loc1))
#loc4 = loc("x"(#loc2))
// CHECK: llvm.func @dead_element_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @dead_element_kernel(%arg0: i32, %arg1: i32, %arg2: f32) {
    // CHECK: %[[DEAD:.*]] = llvm.icmp "slt" %arg1
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} = %[[DEAD]]
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} : i8
    // CHECK: llvm.return
    %m0 = llvm.icmp "slt" %arg0, %arg1 : i32 loc(#loc4)
    %dead = llvm.icmp "slt" %arg1, %arg0 : i32 loc(#loc4)
    %0 = llvm.mlir.undef : !llvm.struct<(i1, i1)> loc(#loc4)
    %1 = llvm.insertvalue %m0, %0[0] : !llvm.struct<(i1, i1)> loc(#loc4)
    %2 = llvm.insertvalue %m0, %1[1] : !llvm.struct<(i1, i1)> loc(#loc4)
    %3 = llvm.extractvalue %2[0] : !llvm.struct<(i1, i1)> loc(#loc3)
    %4 = llvm.select %3, %arg2, %arg2 : i1, f32 loc(#loc3)
    %5 = llvm.mlir.undef : !llvm.struct<(f32, f32)> loc(#loc3)
    %6 = llvm.insertvalue %4, %5[0] : !llvm.struct<(f32, f32)> loc(#loc3)
    %7 = llvm.insertvalue %4, %6[1] : !llvm.struct<(f32, f32)> loc(#loc3)
    llvm.return
  } loc(#loc)
}

// -----

// COM: Bools, including bool arguments, are described in their storage size
// COM: from the data layout (a byte) and bound to a zext. The subprogram's
// COM: signature (from LLVMDIScope, which describes an i1) uses it as well.
#loc = loc("bool.py":1:0)
#loc1 = loc("bool.py":2:0)
#loc2 = loc("flag"(#loc))
#loc3 = loc("m"(#loc1))
// CHECK: #[[BOOL:di_basic_type[0-9]*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "bool", sizeInBits = 8, encoding = DW_ATE_boolean>
// CHECK: #[[SIG:di_subroutine_type[0-9]*]] = #llvm.di_subroutine_type<callingConvention = DW_CC_normal, types = #di_null_type, #[[BOOL]], #{{.*}}>
// CHECK: name = "flag", {{.*}}arg = 1, type = #[[BOOL]]>
// CHECK: #llvm.di_subprogram<recId = {{[^,]*}}, id = {{.*}}name = "bool_kernel", {{.*}}type = #[[SIG]]
// CHECK: name = "flag", {{.*}}arg = 1, type = #[[BOOL]]>
// CHECK: name = "m", {{.*}}type = #[[BOOL]]>
// CHECK: llvm.func @bool_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @bool_kernel(%arg0: i1 loc(#loc2), %arg1: i32, %arg2: i32) {
    // CHECK: %[[FLAG8:.*]] = llvm.zext %{{.*}} : i1 to i8
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[FLAG8]] : i8
    // CHECK: %[[M:.*]] = llvm.icmp
    // CHECK-NEXT: %[[M8:.*]] = llvm.zext %[[M]] : i1 to i8
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[M8]] : i8
    %0 = llvm.icmp "slt" %arg1, %arg2 : i32 loc(#loc3)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A pointer value gets a pointer type.
#loc = loc("pointer.py":1:0)
#loc1 = loc("pointer.py":2:0)
#loc2 = loc("p"(#loc1))
// CHECK: #[[PTR:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_pointer_type, {{.*}}sizeInBits = 64
// CHECK: name = "p", {{.*}}type = #[[PTR]]>
// CHECK: llvm.func @pointer_value_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @pointer_value_kernel(%arg0: !llvm.ptr<1>, %arg1: i32) {
    // CHECK: %[[P:.*]] = llvm.getelementptr
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[P]] : !llvm.ptr<1>
    %0 = llvm.getelementptr %arg0[%arg1] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32 loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A value of a non-LLVM type (an `unrealized_conversion_cast` left by the
// COM: lowering) cannot be bound and gets no variable.
#loc = loc("cast.py":1:0)
#loc1 = loc("cast.py":2:0)
#loc2 = loc("q"(#loc1))
// CHECK-NOT: name = "q"
// CHECK: llvm.func @non_llvm_type_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @non_llvm_type_kernel(%arg0: !llvm.ptr<1>) {
    // CHECK-NOT: llvm.intr.dbg.value
    // CHECK: llvm.return
    %0 = builtin.unrealized_conversion_cast %arg0 : !llvm.ptr<1> to !tt.ptr<f32> loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: Lowering a tensor op also produces per-element scalars with the
// COM: variable's name and line (`%e`). The tensor variable describes them, so
// COM: they get no scalar variable.
#loc = loc("elements.py":1:0)
#loc1 = loc("elements.py":2:0)
#loc2 = loc("x"(#loc1))
// CHECK: name = "x", {{.*}}type = #di_composite_type
// CHECK-NOT: name = "x"
// CHECK: llvm.func @per_element_scalar_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @per_element_scalar_kernel(%arg0: f32, %arg1: f32) {
    // CHECK: %[[E:.*]] = llvm.fadd
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} = %[[E]] :
    // CHECK: llvm.return
    %e = llvm.fadd %arg0, %arg1 : f32 loc(#loc2)
    %u = llvm.fmul %e, %e : f32
    %0 = llvm.mlir.undef : !llvm.struct<(f32, f32)> loc(#loc2)
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(f32, f32)> loc(#loc2)
    %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(f32, f32)> loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A tensor returned by a noinline function is a call, not an insertvalue
// COM: chain: each element is read with a new extractvalue. The lowering's
// COM: conversion casts carry the variable's name; they are looked through,
// COM: so the call still counts as the statement's value.
#loc = loc("call.py":1:0)
#loc1 = loc("call.py":2:0)
#loc2 = loc("x"(#loc1))
// CHECK: #[[X:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "x", {{.*}}type = #di_composite_type
// CHECK: llvm.func @call_result_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @helper() -> !llvm.struct<(f32, f32)>
  llvm.func @call_result_kernel(%arg0: !llvm.ptr<1>) {
    // CHECK: %[[C:.*]] = llvm.call @helper()
    // CHECK-NEXT: %[[E0:.*]] = llvm.extractvalue %[[C]][0]
    // CHECK-NEXT: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(0, 32)]> = %[[E0]] : f32
    // CHECK-NEXT: %[[E1:.*]] = llvm.extractvalue %[[C]][1]
    // CHECK-NEXT: llvm.intr.dbg.value #[[X]] #llvm.di_expression<[DW_OP_LLVM_fragment(32, 32)]> = %[[E1]] : f32
    %0 = llvm.call @helper() : () -> !llvm.struct<(f32, f32)> loc(#loc2)
    %1 = builtin.unrealized_conversion_cast %0 : !llvm.struct<(f32, f32)> to tensor<2xf32> loc(#loc2)
    %2 = builtin.unrealized_conversion_cast %1 : tensor<2xf32> to !llvm.struct<(f32, f32)>
    llvm.store %2, %arg0 : !llvm.struct<(f32, f32)>, !llvm.ptr<1>
    llvm.return
  } loc(#loc)
}

// -----

// COM: Ops inlined from a @triton.jit helper (`y = v * 2; return y + 1`)
// COM: belong to the caller's statement: `a = helper(x)` then `b = helper(a)`.
// COM: `a` and `b` are described by the helper's result; the helper's own `y`
// COM: gets no variable (it would need a scope per call site).
#loc = loc("inline.py":1:0)
#loc1 = loc("inline.py":2:0)
#loc2 = loc("inline.py":3:0)
#loc3 = loc("inline.py":10:0)
#loc4 = loc("inline.py":11:0)
#loc5 = loc("y"(#loc1))
#loc6 = loc("a"(#loc3))
#loc7 = loc("b"(#loc4))
#loc8 = loc(callsite(#loc5 at #loc6))
#loc9 = loc(callsite(#loc2 at #loc6))
#loc10 = loc(callsite(#loc5 at #loc7))
#loc11 = loc(callsite(#loc2 at #loc7))
// CHECK-NOT: name = "y"
// CHECK-DAG: #[[VA:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "a"
// CHECK-DAG: #[[VB:di_local_variable[0-9]*]] = #llvm.di_local_variable<{{.*}}name = "b"
// CHECK-NOT: name = "y"
// CHECK: llvm.func @inlined_helper_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @inlined_helper_kernel(%arg0: f32, %arg1: f32) {
    // CHECK: %[[Y0:.*]] = llvm.fmul %arg0
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} = %[[Y0]] :
    // CHECK: %[[A:.*]] = llvm.fadd %[[Y0]]
    // CHECK-NEXT: llvm.intr.dbg.value #[[VA]] = %[[A]] : f32
    // CHECK: %[[Y1:.*]] = llvm.fmul %[[A]]
    // CHECK-NOT: llvm.intr.dbg.value {{.*}} = %[[Y1]] :
    // CHECK: %[[B:.*]] = llvm.fadd %[[Y1]]
    // CHECK-NEXT: llvm.intr.dbg.value #[[VB]] = %[[B]] : f32
    %0 = llvm.fmul %arg0, %arg1 : f32 loc(#loc8)
    %1 = llvm.fadd %0, %arg1 : f32 loc(#loc9)
    %2 = llvm.fmul %1, %arg1 : f32 loc(#loc10)
    %3 = llvm.fadd %2, %arg1 : f32 loc(#loc11)
    llvm.return
  } loc(#loc)
}

// -----

// COM: Lowering a reduction (`s = tl.sum(x)`) leaves unused pure values with
// COM: the statement's name (constants, lane arithmetic). The statement's used
// COM: value describes `s`; the leftovers get no variable.
#loc = loc("reduce.py":1:0)
#loc1 = loc("reduce.py":2:0)
#loc2 = loc("s"(#loc1))
// CHECK-COUNT-1: name = "s"
// CHECK-NOT: name = "s"
// CHECK: llvm.func @reduction_leftover_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @reduction_leftover_kernel(%arg0: !llvm.ptr<3>, %arg1: i32, %arg2: !llvm.ptr<1>) {
    // CHECK-NOT: llvm.intr.dbg.value
    // CHECK: %[[S:.*]] = llvm.load %arg0
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[S]] : f32
    // CHECK-NOT: llvm.intr.dbg.value
    // CHECK: llvm.return
    %0 = llvm.mlir.constant(0 : i32) : i32 loc(#loc2)
    %1 = llvm.udiv %arg1, %arg1 : i32 loc(#loc2)
    %2 = llvm.mlir.constant(true) : i1 loc(#loc2)
    %3 = llvm.load %arg0 : !llvm.ptr<3> -> f32 loc(#loc2)
    llvm.store %3, %arg2 : f32, !llvm.ptr<1>
    llvm.return
  } loc(#loc)
}

// -----

// COM: A loop takes the name of its loop-carried variable (`acc`), so the
// COM: branches and the induction variable update lowered from it carry `acc`
// COM: with the line of the loop. The loop body's `acc` is passed to the block
// COM: argument `acc` and is described; the loop's own values are not.
#loc = loc("loop.py":1:0)
#loc1 = loc("loop.py":2:0)
#loc2 = loc("loop.py":3:0)
#loc3 = loc("loop.py":4:0)
#loc4 = loc("acc"(#loc1))
#loc5 = loc("acc"(#loc2))
#loc6 = loc("acc"(#loc3))
#loc7 = loc("k"(#loc2))
// CHECK-COUNT-1: name = "acc"
// CHECK-NOT: name = "acc"
// CHECK: llvm.func @loop_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @loop_kernel(%arg0: i32, %arg1: i32) {
    // CHECK-NOT: llvm.intr.dbg.value
    // CHECK: %[[ACC:.*]] = llvm.add %acc, %arg0
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} = %[[ACC]] : i32
    // CHECK-NOT: llvm.intr.dbg.value
    // CHECK: llvm.return
    llvm.br ^bb1(%arg0, %arg1 : i32, i32) loc(#loc5)
  ^bb1(%k: i32 loc(#loc7), %acc: i32 loc(#loc4)):
    %0 = llvm.icmp "slt" %k, %arg1 : i32 loc(#loc5)
    llvm.cond_br %0, ^bb2, ^bb3 loc(#loc5)
  ^bb2:
    %1 = llvm.add %acc, %arg0 : i32 loc(#loc6)
    %2 = llvm.add %k, %arg0 : i32 loc(#loc5)
    llvm.br ^bb1(%2, %1 : i32, i32) loc(#loc5)
  ^bb3:
    llvm.return
  } loc(#loc)
}

// -----

// COM: A tensor of bools is an array of bools in their storage size, with one
// COM: zext per element.
#loc = loc("bool_tensor.py":1:0)
#loc1 = loc("bool_tensor.py":2:0)
#loc2 = loc("m"(#loc1))
// CHECK: #[[BOOL:di_basic_type[0-9]*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "bool", sizeInBits = 8, encoding = DW_ATE_boolean>
// CHECK: #[[ARRAY:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, {{.*}}baseType = #[[BOOL]], sizeInBits = 16, elements = #llvm.di_subrange<count = 2 : i64>>
// CHECK: name = "m", {{.*}}type = #[[ARRAY]]>
// CHECK: llvm.func @bool_tensor_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @bool_tensor_kernel(%arg0: i32, %arg1: i32) {
    // CHECK: %[[M0:.*]] = llvm.zext %{{.*}} : i1 to i8
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} #llvm.di_expression<[DW_OP_LLVM_fragment(0, 8)]> = %[[M0]] : i8
    // CHECK: %[[M1:.*]] = llvm.zext %{{.*}} : i1 to i8
    // CHECK-NEXT: llvm.intr.dbg.value #{{.*}} #llvm.di_expression<[DW_OP_LLVM_fragment(8, 8)]> = %[[M1]] : i8
    %0 = llvm.icmp "slt" %arg0, %arg1 : i32 loc(#loc2)
    %1 = llvm.icmp "sgt" %arg0, %arg1 : i32 loc(#loc2)
    %2 = llvm.mlir.undef : !llvm.struct<(i1, i1)> loc(#loc2)
    %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(i1, i1)> loc(#loc2)
    %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(i1, i1)> loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A tensor of pointers is an array of pointers, sized from the data
// COM: layout.
#loc = loc("pointer_tensor.py":1:0)
#loc1 = loc("pointer_tensor.py":2:0)
#loc2 = loc("p"(#loc1))
// CHECK: #[[PTR:di_derived_type[0-9]*]] = #llvm.di_derived_type<tag = DW_TAG_pointer_type, {{.*}}sizeInBits = 64
// CHECK: #[[ARRAY:di_composite_type[0-9]*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, {{.*}}baseType = #[[PTR]], sizeInBits = 128, elements = #llvm.di_subrange<count = 2 : i64>>
// CHECK: name = "p", {{.*}}type = #[[ARRAY]]>
// CHECK: llvm.func @pointer_tensor_kernel
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @pointer_tensor_kernel(%arg0: !llvm.ptr<1>, %arg1: !llvm.ptr<1>) {
    // CHECK: llvm.intr.dbg.value #{{.*}} #llvm.di_expression<[DW_OP_LLVM_fragment(0, 64)]> = %arg0 : !llvm.ptr<1>
    // CHECK: llvm.intr.dbg.value #{{.*}} #llvm.di_expression<[DW_OP_LLVM_fragment(64, 64)]> = %arg1 : !llvm.ptr<1>
    %0 = llvm.mlir.undef : !llvm.struct<(ptr<1>, ptr<1>)> loc(#loc2)
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(ptr<1>, ptr<1>)> loc(#loc2)
    %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(ptr<1>, ptr<1>)> loc(#loc2)
    llvm.return
  } loc(#loc)
}

// -----

// COM: A bool result is described in its storage size, like bool arguments.
// COM: With no variables in the function, its aliases print after it.
#loc = loc("bool_result.py":1:0)
// CHECK: llvm.func @bool_result_func
// CHECK: #[[BOOL:di_basic_type[0-9]*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "bool", sizeInBits = 8, encoding = DW_ATE_boolean>
// CHECK: #[[SIG:di_subroutine_type[0-9]*]] = #llvm.di_subroutine_type<callingConvention = DW_CC_normal, types = #[[BOOL]], #{{.*}}, #{{.*}}>
// CHECK: #llvm.di_subprogram<recId = {{[^,]*}}, id = {{.*}}name = "bool_result_func", {{.*}}type = #[[SIG]]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  llvm.func @bool_result_func(%arg0: i32, %arg1: i32) -> i1 {
    %0 = llvm.icmp "slt" %arg0, %arg1 : i32
    llvm.return %0 : i1
  } loc(#loc)
}
