// RUN: triton-opt %s --tritonintelgpu-materialize-block-pointer | FileCheck %s

// COM: A pointer load or store with a constant row stride is stamped for block
// COM: IO only if its pitch is one the 2D block lowerings take: 64 bytes to
// COM: 2^24, in multiples of the target's pitch alignment (#9184). Below 64
// COM: bytes the load would stay a gather with a stamp that still steers the
// COM: layout passes.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 16 : i32, ttig.support_2d_block_io} {
  // COM: 16 f16 columns, stride 16: a 32-byte pitch.
  // CHECK-LABEL: @pitch_32_bytes
  tt.func @pitch_32_bytes(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 16 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load
    // CHECK-NOT: ttig.block_io
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store
    // CHECK-NOT: ttig.block_io
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }

  // COM: A multiple of 16 bytes below the minimum.
  // CHECK-LABEL: @pitch_48_bytes
  tt.func @pitch_48_bytes(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 24 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load
    // CHECK-NOT: ttig.block_io
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store
    // CHECK-NOT: ttig.block_io
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }

  // COM: The minimum pitch.
  // CHECK-LABEL: @pitch_64_bytes
  tt.func @pitch_64_bytes(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 32 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store {{.*}}ttig.block_io = "row_major"
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }

  // COM: 2^24 bytes, the largest pitch.
  // CHECK-LABEL: @pitch_max
  tt.func @pitch_max(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 8388608 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store {{.*}}ttig.block_io = "row_major"
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }

  // COM: The next 16-byte multiple above 2^24 bytes.
  // CHECK-LABEL: @pitch_above_max
  tt.func @pitch_above_max(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 8388616 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load
    // CHECK-NOT: ttig.block_io
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store
    // CHECK-NOT: ttig.block_io
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }

  // COM: A zero stride is a broadcast: the lowerings use a dummy pitch for it.
  // CHECK-LABEL: @pitch_zero_stride
  tt.func @pitch_zero_stride(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 0 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load {{.*}}ttig.block_io = "row_major"
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store {{.*}}ttig.block_io = "row_major"
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }

  // COM: At least 64 bytes but not a multiple of 16.
  // CHECK-LABEL: @pitch_unaligned
  tt.func @pitch_unaligned(%base: !tt.ptr<f16> {tt.divisibility = 64 : i32}) {
    %s = arith.constant 36 : i32
    %rows = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %stride = tt.splat %s : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rowoff = arith.muli %rows, %stride : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %r : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<32x16xi32, #blocked>
    %p = tt.splat %base : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    %ptr = tt.addptr %p, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
    // CHECK: tt.load
    // CHECK-NOT: ttig.block_io
    %v = tt.load %ptr : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.store
    // CHECK-NOT: ttig.block_io
    tt.store %ptr, %v : tensor<32x16x!tt.ptr<f16>, #blocked>
    // CHECK: tt.return
    tt.return
  }
}
