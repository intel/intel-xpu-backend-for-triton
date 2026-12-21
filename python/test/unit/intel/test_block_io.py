import itertools
import os
import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_compile_warmup, is_xpu, xpu_properties
from triton._C.libtriton import ir as triton_ir
from triton.backends.intel.compiler import XPUBackend, XPUOptions
from triton.backends.intel.native import intel
from triton.language.semantic import TritonSemantic


@pytest.mark.parametrize("arch, expected", [("cri", 4), ("ptl_h", 16), ("bmg", 16), ("pvc", 16), ("unknown", 16)])
@pytest.mark.parametrize("override", [None, 4, 16])
def test_block_io_pitch_alignment_target(arch, expected, override):
    backend = object.__new__(XPUBackend)
    backend.device_arch = arch
    target = {"arch": arch, "sub_group_sizes": [16, 32], "__intel_already_queried_extensions__": True}
    if override is not None:
        target["block_io_pitch_alignment"] = override
        expected = override
    backend.properties = backend.parse_target(target)
    assert backend.properties["block_io_pitch_alignment"] == expected
    assert backend.get_codegen_implementation(None)["tensor_descriptor_pitch_alignment"]() == expected


@pytest.mark.parametrize("arch, expected", [("cri", 4), ("bmg", 64), ("pvc", 64), ("unknown", 64)])
@pytest.mark.parametrize("override", [None, 4, 64])
def test_block_io_base_alignment_target(arch, expected, override):
    backend = object.__new__(XPUBackend)
    backend.device_arch = arch
    target = {"arch": arch, "sub_group_sizes": [16, 32], "__intel_already_queried_extensions__": True}
    if override is not None:
        target["block_io_base_alignment"] = override
        expected = override
    assert backend.parse_target(target)["block_io_base_alignment"] == expected


def test_block_io_cri_alignments_in_ttgir(tmp_path):
    backend = object.__new__(XPUBackend)
    backend.device_arch = "cri"
    properties = backend.parse_target({"sub_group_sizes": [16, 32], "__intel_already_queried_extensions__": True})
    context = triton_ir.context()
    triton_ir.load_dialects(context)
    backend.load_dialects(context)
    source = tmp_path / "empty.mlir"
    source.write_text("module { tt.func @empty() { tt.return } }")
    module = triton_ir.parse_mlir_module(str(source), context)
    options = intel.passes.ttgpuir.AnnotateModuleOptions()
    backend.annotate_module(options, properties, XPUOptions())
    pm = triton_ir.pass_manager(context)
    intel.passes.ttgpuir.add_triton_annotate_module(pm, options)
    pm.run(module, "test_cri_alignments")
    assert "ttig.2d_block_io_base_alignment = 4 : i32" in str(module)
    assert "ttig.2d_block_io_pitch_alignment = 4 : i32" in str(module)


@pytest.mark.parametrize("alignment", [0, 3, 8, 32])
def test_block_io_pitch_alignment_invalid(alignment):
    backend = object.__new__(XPUBackend)
    backend.device_arch = "cri"
    with pytest.raises(ValueError, match="block_io_pitch_alignment must be 4 or 16 bytes"):
        backend.parse_target({"block_io_pitch_alignment": alignment})


@pytest.mark.parametrize("alignment", [None, 4, 16])
@pytest.mark.parametrize("stride", [2540, 2541, 2544])
def test_block_io_pitch_alignment_frontend(alignment, stride):
    codegen_fns = {} if alignment is None else {"tensor_descriptor_pitch_alignment": lambda: alignment}
    semantic = TritonSemantic(SimpleNamespace(codegen_fns=codegen_fns))
    expected_alignment = alignment or 16
    if stride * 2 % expected_alignment == 0:
        semantic._check_tensor_descriptor_alignment_static([tl.constexpr(stride), tl.constexpr(1)], 2)
    else:
        with pytest.raises(ValueError, match=f"strides must be {expected_alignment}-byte aligned"):
            semantic._check_tensor_descriptor_alignment_static([tl.constexpr(stride), tl.constexpr(1)], 2)


@pytest.mark.parametrize("alignment", [4, 16])
def test_block_io_pitch_alignment_ttir(alignment, tmp_path):
    backend = object.__new__(XPUBackend)
    context = triton_ir.context()
    triton_ir.load_dialects(context)
    backend.load_dialects(context)
    source = tmp_path / "empty.mlir"
    source.write_text("module { tt.func @empty() { tt.return } }")
    module = triton_ir.parse_mlir_module(str(source), context)
    module.context = context
    backend.make_ttir(module, {"target": SimpleNamespace(arch={})}, XPUOptions(),
                      {"block_io_pitch_alignment": alignment})
    assert f"ttig.2d_block_io_pitch_alignment = {alignment} : i32" in str(module)

    options = intel.passes.ttgpuir.AnnotateModuleOptions()
    options.block_io_pitch_alignment = alignment
    pm = triton_ir.pass_manager(context)
    intel.passes.ttgpuir.add_triton_annotate_module(pm, options)
    pm.run(module, "test_pitch_alignment")
    assert f"ttig.2d_block_io_pitch_alignment = {alignment} : i32" in str(module)


@pytest.fixture(autouse=True)
def triton_block_io(monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS", "1")
    yield


class DpasLayout:

    def __init__(self, repeatCount, systolic_depth, execution_size, ops_per_chan, threads_per_warp, warps_per_cta,
                 rep_cluster):
        self.repeatCount = repeatCount
        self.systolic_depth = systolic_depth
        self.execution_size = execution_size
        self.ops_per_chan = ops_per_chan
        self.threads_per_warp = threads_per_warp
        self.warps_per_cta = warps_per_cta
        self.rep_cluster = rep_cluster

    def __str__(self):
        return f"#ttig.dpas<{{repeatCount={self.repeatCount}, systolicDepth={self.systolic_depth}, executionSize = {self.execution_size}, opsPerChan = {self.ops_per_chan}, threadsPerWarp = {self.threads_per_warp}, warpsPerCTA={self.warps_per_cta}, repCluster={self.rep_cluster}}}>"


class DotOperandLayout:

    def __init__(self, parent, op_idx, k_width):
        self.parent = parent
        self.op_idx = op_idx
        self.k_width = k_width
        self.threads_per_warp = parent.threads_per_warp

    def __str__(self):
        return f"#ttg.dot_op<{{parent={self.parent}, opIdx={self.op_idx}, kWidth={self.k_width}}}>"


class SliceLayout:

    def __init__(self, dim, parent):
        self.dim = dim
        self.parent = parent
        self.threads_per_warp = parent.threads_per_warp

    def __str__(self):
        return f"#ttg.slice<{{dim = {self.dim}, parent = {self.parent}}}>"


class BlockedLayout:

    def __init__(self, size_per_thread, threads_per_warp, warps_per_cta, order):
        self.sz_per_thread = size_per_thread
        self.threads_per_warp = threads_per_warp
        self.warps_per_cta = warps_per_cta
        self.order = order

    def __str__(self):
        return f"#ttg.blocked<{{sizePerThread={self.sz_per_thread}, threadsPerWarp={self.threads_per_warp}, warpsPerCTA={self.warps_per_cta}, order={self.order}}}>"


def warps_per_cta(layout):
    if isinstance(layout, (SliceLayout, DotOperandLayout)):
        return warps_per_cta(layout.parent)
    else:
        return layout.warps_per_cta


layouts = [
    BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0]),
    # 4 lanes along the contiguous dim: the block count, not the 64-byte row, limits 32-bit and 64-bit loads
    BlockedLayout([1, 1], [8, 4], [4, 1], [1, 0]),
    BlockedLayout([1, 2], [8, 4], [4, 1], [1, 0]),
    # DPAS layout
    DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=16,
               warps_per_cta=[1, 4], rep_cluster=[1, 2]),
    DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=16,
               warps_per_cta=[8, 4], rep_cluster=[4, 2]),
    DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=16,
               warps_per_cta=[4, 4], rep_cluster=[2, 1]),
    DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=32,
               warps_per_cta=[4, 1], rep_cluster=[2, 2]),
    DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=32,
               warps_per_cta=[2, 2], rep_cluster=[1, 1]),
    # DotOp A
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=16,
                          warps_per_cta=[1, 2], rep_cluster=[4, 1]), op_idx=0, k_width=1),
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=2, threads_per_warp=16,
                          warps_per_cta=[4, 2], rep_cluster=[2, 1]), op_idx=0, k_width=1),
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=4, threads_per_warp=16,
                          warps_per_cta=[4, 8], rep_cluster=[1, 1]), op_idx=0, k_width=2),
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=32,
                          warps_per_cta=[2, 2], rep_cluster=[1, 1]), op_idx=0, k_width=1),
    # DotOp B
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=16,
                          warps_per_cta=[2, 2], rep_cluster=[1, 1]), op_idx=1, k_width=1),
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=2, threads_per_warp=16,
                          warps_per_cta=[4, 4], rep_cluster=[2, 2]), op_idx=1, k_width=2),
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=4, threads_per_warp=16,
                          warps_per_cta=[8, 4], rep_cluster=[4, 4]), op_idx=1, k_width=4),
    DotOperandLayout(
        parent=DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=1, threads_per_warp=32,
                          warps_per_cta=[4, 8], rep_cluster=[4, 1]), op_idx=1, k_width=1),
    # Slice layout
    SliceLayout(dim=1, parent=BlockedLayout([1, 4, 1], [2, 1, 16], [2, 1, 2], [2, 1, 0])),
]


@pytest.mark.parametrize("offset", [0, 4, 8])
@pytest.mark.skipif(not is_xpu(), reason="2D block loads are specific to the XPU backend")
def test_packed_pointer_load_base_alignment(offset: int, device: str, tmp_path: pathlib.Path):
    props = xpu_properties()
    if not props["has_2d_block_io"] or 32 not in props["sub_group_sizes"]:
        pytest.skip("Requires 2D block I/O and subgroup size 32")
    if props["block_io_base_alignment"] > 4:
        pytest.skip("Requires a device with at most 4-byte 2D block I/O base alignment")

    ir = f"""
    #blocked = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}}>
    module attributes {{ttg.target = "xpu", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttig.2d_block_io_base_alignment = {props["block_io_base_alignment"]} : i32, ttig.support_2d_block_io}} {{
      tt.func public @packed_load(%src: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
        %stride = arith.constant dense<64> : tensor<32x1xi32, #blocked>
        %dststride = arith.constant dense<32> : tensor<32x1xi32, #blocked>
        %offset = arith.constant {offset} : i32
        %r = tt.make_range {{end = 32 : i32, start = 0 : i32}} : tensor<32xi32, #ttg.slice<{{dim = 1, parent = #blocked}}>>
        %row = tt.expand_dims %r {{axis = 1 : i32}} : tensor<32xi32, #ttg.slice<{{dim = 1, parent = #blocked}}>> -> tensor<32x1xi32, #blocked>
        %c = tt.make_range {{end = 32 : i32, start = 0 : i32}} : tensor<32xi32, #ttg.slice<{{dim = 0, parent = #blocked}}>>
        %col = tt.expand_dims %c {{axis = 0 : i32}} : tensor<32xi32, #ttg.slice<{{dim = 0, parent = #blocked}}>> -> tensor<1x32xi32, #blocked>
        %cols = tt.broadcast %col : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
        %start = tt.addptr %src, %offset : !tt.ptr<i8>, i32
        %rows = arith.muli %row, %stride : tensor<32x1xi32, #blocked>
        %base = tt.splat %start : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>, #blocked>
        %rowptr = tt.addptr %base, %rows : tensor<32x1x!tt.ptr<i8>, #blocked>, tensor<32x1xi32, #blocked>
        %rowptrs = tt.broadcast %rowptr : tensor<32x1x!tt.ptr<i8>, #blocked> -> tensor<32x32x!tt.ptr<i8>, #blocked>
        %srcptr = tt.addptr %rowptrs, %cols : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
        %v = tt.load %srcptr {{ttig.block_io = "row_major"}} : tensor<32x32x!tt.ptr<i8>, #blocked>
        %outrows = arith.muli %row, %dststride : tensor<32x1xi32, #blocked>
        %outrow = tt.broadcast %outrows : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
        %outoff = arith.addi %outrow, %cols : tensor<32x32xi32, #blocked>
        %outbase = tt.splat %dst : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #blocked>
        %outptr = tt.addptr %outbase, %outoff : tensor<32x32x!tt.ptr<i8>, #blocked>, tensor<32x32xi32, #blocked>
        tt.store %outptr, %v : tensor<32x32x!tt.ptr<i8>, #blocked>
        tt.return
      }}
    }}
    """
    path = tmp_path / "packed_load.ttgir"
    path.write_text(ir)
    kernel = triton.compile(str(path), options={"num_warps": 4, "warp_size": 32})
    calls = [
        line for line in kernel.asm["llir"].splitlines()
        if re.search(r"call.*(?:Subgroup2DBlockLoad|LSC2DBlockRead)", line)
    ]
    assert calls, "Expected a d64 2D block load"
    for call in calls:
        if "Subgroup2DBlockLoad" in call:
            assert re.search(r"Subgroup2DBlockLoad\w*\(i32 8,", call), call
        else:
            args = call.split("LSC2DBlockRead", 1)[1].split("(", 1)[1].split(")", 1)[0].split(",")
            assert args[6].strip() == "i32 64", call

    src = (torch.arange(32 * 64, dtype=torch.int32, device=device) % 251 - 125).to(torch.int8)
    dst = torch.empty((32, 32), dtype=torch.int8, device=device)
    assert src.data_ptr() % 64 == 0
    kernel[(1, 1, 1)](src, dst)
    assert torch.equal(dst, src.reshape(32, 64)[:, offset:offset + 32])


@pytest.mark.parametrize("M, N", [[M, N] for M, N in itertools.product([64, 128], [64, 128])])
@pytest.mark.parametrize("dtype_str", ["float32", "float16", "int8"])
@pytest.mark.parametrize("layout", layouts)
@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture")
@pytest.mark.skipif(not is_xpu(), reason="Block store tests are specific to the XPU backend")
@pytest.mark.enable_warmup
def test_block_io(M, N, dtype_str, layout, transpose, device, tmp_path: pathlib.Path):
    assert os.environ["TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS"] == "1"
    warps = warps_per_cta(layout)
    num_warps = int(np.prod(warps))
    threads_per_warp = layout.threads_per_warp
    threads_per_warp = int(np.prod(threads_per_warp))

    ty = {"float32": "f32", "float16": "f16", "bfloat16": "i16", "int8": "i8"}[dtype_str]

    support_block_io = xpu_properties()['has_2d_block_io']

    block_io = "\"column_major\"" if transpose else "\"row_major\""

    load_ops = f"""
            %src_base = tt.splat %src : !tt.ptr<{ty}> -> tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            %src_ptr = tt.addptr %src_base, {"%col_major_off" if transpose else "%row_major_off" } : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>, tensor<{M}x{N}xi32, #layout>
            %store_val = tt.load %src_ptr {{ttig.block_io = {block_io}}} : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            """
    store_ops = f"""
            %dst_base = tt.splat %dst : !tt.ptr<{ty}> -> tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            %dst_ptr = tt.addptr %dst_base, %row_major_off : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>, tensor<{M}x{N}xi32, #layout>
            tt.store %dst_ptr, %store_val {{ttig.block_io = "row_major"}} : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            """

    ir = f"""
    #layout = {layout}
    module attributes {{{"ttig.support_2d_block_io," if support_block_io else ""} "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {num_warps} : i32, ttg.target = "xpu", "ttg.threads-per-warp" = {threads_per_warp} : i32}} {{
        tt.func public @block_store(%src: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}) {{

            %M_i64 = arith.constant {M} : i64
            %N_i64 = arith.constant {N} : i64
            %c1_i64 = arith.constant 1 : i64
            %c0_i32 = arith.constant 0 : i32

            %stride_N = arith.constant dense<{N}> : tensor<{M}x1xi32, #layout>
            %1 = tt.make_range {{end = {M} : i32, start = 0 : i32}} : tensor<{M}xi32, #ttg.slice<{{dim = 1, parent = #layout}}>>
            %2 = tt.expand_dims %1 {{axis = 1 : i32}} : tensor<{M}xi32, #ttg.slice<{{dim = 1, parent = #layout}}>> -> tensor<{M}x1xi32, #layout>
            %row_stride = arith.muli %2, %stride_N : tensor<{M}x1xi32, #layout>
            %4 = tt.make_range {{end = {N} : i32, start = 0 : i32}} : tensor<{N}xi32, #ttg.slice<{{dim = 0, parent = #layout}}>>
            %5 = tt.expand_dims %4 {{axis = 0 : i32}} : tensor<{N}xi32, #ttg.slice<{{dim = 0, parent = #layout}}>> -> tensor<1x{N}xi32, #layout>
            %6 = tt.broadcast %row_stride : tensor<{M}x1xi32, #layout> -> tensor<{M}x{N}xi32, #layout>
            %7 = tt.broadcast %5 : tensor<1x{N}xi32, #layout> -> tensor<{M}x{N}xi32, #layout>
            %row_major_off = arith.addi %6, %7 : tensor<{M}x{N}xi32, #layout>

            %stride_M = arith.constant dense<{M}> : tensor<1x{N}xi32, #layout>
            %col_stride = arith.muli %5, %stride_M : tensor<1x{N}xi32, #layout>
            %8 = tt.broadcast %2 : tensor<{M}x1xi32, #layout> -> tensor<{M}x{N}xi32, #layout>
            %9 = tt.broadcast %col_stride : tensor<1x{N}xi32, #layout> -> tensor<{M}x{N}xi32, #layout>
            %col_major_off = arith.addi %8, %9 : tensor<{M}x{N}xi32, #layout>

            {load_ops}
            {store_ops}

            tt.return
        }}
    }}
    """

    torch_dtype = getattr(torch, dtype_str)
    if torch_dtype.is_floating_point:
        a = torch.randn((M, N), dtype=torch_dtype, device=device)
    else:
        a = torch.randint(low=-127, high=128, size=(M, N), dtype=torch_dtype, device=device)

    x = torch.empty_like(a)

    temp_file = tmp_path / "test_block_io.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    a = a.permute(1, 0).contiguous().permute(1, 0) if transpose else a

    kernel[(1, 1, 1)](a, x)
    assert torch.equal(a, x)

    if support_block_io and not is_compile_warmup():
        if isinstance(layout, DotOperandLayout):
            if (layout.op_idx == 0 and layout.k_width == 2) and dtype_str == "float32":
                # The tile width is too large for block load/store
                return
        llir = kernel.asm["llir"]
        assert 'spirv_Subgroup2DBlockStoreINTEL' in llir or 'GenISA.LSC2DBlockWrite' in llir
        load_count = llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead')
        assert load_count > 0 or transpose


# Row bound 60 has constancy 4, which clamps the operand-C tile to 4 rows (#8895).
@pytest.mark.parametrize("dtype_str", ["float16", "int8"])
@pytest.mark.parametrize("layout",
                         [DpasLayout(8, 8, 16, 1, 16, [1, 4], [1, 2]),
                          DpasLayout(8, 8, 16, 1, 32, [4, 1], [2, 2])])
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture")
@pytest.mark.skipif(not is_xpu(), reason="Block store tests are specific to the XPU backend")
@pytest.mark.enable_warmup
def test_block_io_masked_dpas_c(dtype_str, layout, device, tmp_path: pathlib.Path):
    M, N, bound = 64, 64, 60
    ty = {"float32": "f32", "float16": "f16", "bfloat16": "i16", "int8": "i8"}[dtype_str]
    zero = "0.000000e+00" if ty.startswith("f") else "0"
    s0, s1 = "#ttg.slice<{dim = 0, parent = #layout}>", "#ttg.slice<{dim = 1, parent = #layout}>"
    support_block_io = xpu_properties()['has_2d_block_io']
    ir = f"""
    #layout = {layout}
    module attributes {{{"ttig.support_2d_block_io," if support_block_io else ""} "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {int(np.prod(warps_per_cta(layout)))} : i32, ttg.target = "xpu", "ttg.threads-per-warp" = {int(np.prod(layout.threads_per_warp))} : i32}} {{
        tt.func public @k(%src: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}) {{
            %stride_N = arith.constant dense<{N}> : tensor<{M}x1xi32, #layout>
            %1 = tt.make_range {{end = {M} : i32, start = 0 : i32}} : tensor<{M}xi32, {s1}>
            %2 = tt.expand_dims %1 {{axis = 1 : i32}} : tensor<{M}xi32, {s1}> -> tensor<{M}x1xi32, #layout>
            %row_stride = arith.muli %2, %stride_N : tensor<{M}x1xi32, #layout>
            %4 = tt.make_range {{end = {N} : i32, start = 0 : i32}} : tensor<{N}xi32, {s0}>
            %5 = tt.expand_dims %4 {{axis = 0 : i32}} : tensor<{N}xi32, {s0}> -> tensor<1x{N}xi32, #layout>
            %6 = tt.broadcast %row_stride : tensor<{M}x1xi32, #layout> -> tensor<{M}x{N}xi32, #layout>
            %7 = tt.broadcast %5 : tensor<1x{N}xi32, #layout> -> tensor<{M}x{N}xi32, #layout>
            %off = arith.addi %6, %7 : tensor<{M}x{N}xi32, #layout>
            %bnd = arith.constant dense<{bound}> : tensor<{M}xi32, {s1}>
            %m1 = arith.cmpi slt, %1, %bnd : tensor<{M}xi32, {s1}>
            %m2 = tt.expand_dims %m1 {{axis = 1 : i32}} : tensor<{M}xi1, {s1}> -> tensor<{M}x1xi1, #layout>
            %mask = tt.broadcast %m2 : tensor<{M}x1xi1, #layout> -> tensor<{M}x{N}xi1, #layout>
            %other = arith.constant dense<{zero}> : tensor<{M}x{N}x{ty}, #layout>
            %sb = tt.splat %src : !tt.ptr<{ty}> -> tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            %sp = tt.addptr %sb, %off : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>, tensor<{M}x{N}xi32, #layout>
            %v = tt.load %sp, %mask, %other {{ttig.block_io = "row_major"}} : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            %db = tt.splat %dst : !tt.ptr<{ty}> -> tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            %dp = tt.addptr %db, %off : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>, tensor<{M}x{N}xi32, #layout>
            tt.store %dp, %v {{ttig.block_io = "row_major"}} : tensor<{M}x{N}x!tt.ptr<{ty}>, #layout>
            tt.return
        }}
    }}
    """

    torch_dtype = getattr(torch, dtype_str)
    if torch_dtype.is_floating_point:
        a = torch.randn((M, N), dtype=torch_dtype, device=device)
    else:
        a = torch.randint(low=-127, high=128, size=(M, N), dtype=torch_dtype, device=device)
    x = torch.empty_like(a)
    temp_file = tmp_path / "test_block_io_masked_dpas_c.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))
    kernel[(1, 1, 1)](a, x)
    assert torch.equal(x, torch.where(torch.arange(M, device=device)[:, None] < bound, a, torch.zeros_like(a)))
    if support_block_io and not is_compile_warmup():
        llir = kernel.asm["llir"]
        assert 'spirv_Subgroup2DBlockLoad' in llir or 'GenISA.LSC2DBlockRead' in llir


# The 2D block I/O tile covers only the inner two dimensions, so every leading
# dimension needs its own stride from the tensor descriptor. Re-deriving it from the
# 2D surface parameters steps a leading dimension by the wrong amount whenever its
# stride differs from `shapes[-2] * strides[-2]`, reading the wrong slice with no
# diagnostic (issue #7882). Only the rank-4 shape below has such a dimension; the
# dense rank-3 shapes agree with the re-derived value and act as controls.
@pytest.mark.parametrize("shape", [[64, 64, 32], [128, 128, 16], [4, 64, 64, 32]])
@pytest.mark.parametrize("dtype_str", ["float32", "float16", "int8"])
@pytest.mark.parametrize("block_io", ["row_major", "column_major"])
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture")
@pytest.mark.skipif(not is_xpu(), reason="Block store tests are specific to the XPU backend")
@pytest.mark.enable_warmup
def test_block_io_nd(shape, dtype_str, block_io, device, tmp_path: pathlib.Path):
    rank = len(shape)
    ty = {"float32": "f32", "float16": "f16", "bfloat16": "i16", "int8": "i8"}[dtype_str]
    torch_dtype = getattr(torch, dtype_str)
    support_block_io = xpu_properties()['has_2d_block_io']

    # A transposed load reads along the tile's second-to-last dimension, so that
    # dimension has to vary fastest and, below 32 bits, pack to d32 per lane, or the
    # tile is rejected and never becomes a block load at all.
    transpose = block_io == "column_major"
    size_per_thread, order = [1] * rank, list(reversed(range(rank)))
    if transpose:
        size_per_thread[rank - 2] = 4 // torch_dtype.itemsize
        order[0], order[1] = order[1], order[0]
    layout = BlockedLayout(size_per_thread, [1, 2, 16] if rank == 3 else [1, 1, 2, 16],
                           [8, 4, 1] if rank == 3 else [4, 2, 4, 1], order)

    # A transposed load reads the descriptor block, whose inner two dimensions are
    # swapped relative to the stored tile, in the layout tt.trans maps to `layout`. The
    # source is twice as deep and read at index `batch`, so that leading stride is both
    # folded into the base pointer and walked by the result layout.
    perm = list(range(rank - 2)) + [rank - 1, rank - 2]

    def swap(v):
        return [v[p] for p in perm]

    load_layout = BlockedLayout(swap(layout.sz_per_thread), swap(layout.threads_per_warp), swap(layout.warps_per_cta),
                                [perm[o] for o in order]) if transpose else layout
    desc_shape = shape[:-2] + [shape[-1], shape[-2]] if transpose else list(shape)
    batch = desc_shape[0]
    src_shape = [2 * batch] + desc_shape[1:]

    def consts(name, values, mlir_ty):
        return "\n            ".join(f"%{name}{i} = arith.constant {v} : {mlir_ty}" for i, v in enumerate(values))

    def refs(name):
        return ", ".join(f"%{name}{i}" for i in range(rank))

    def dense_strides(s):
        return list(np.cumprod([1] + s[:0:-1]))[::-1]

    src_type = "x".join(str(s) for s in desc_shape) + f"x{ty}"
    dst_type = "x".join(str(s) for s in shape) + f"x{ty}"
    load = (f'tt.descriptor_load %src_desc[{refs("src_off")}] {{ttig.block_io = "row_major", padding = 1 : i32}} : '
            f'!tt.tensordesc<{src_type}> -> tensor<{src_type}, #load_layout>')
    if transpose:
        load = (
            f"%tile = {load}\n            %val = tt.trans %tile {{order = array<i32: {', '.join(map(str, perm))}>}} : "
            f"tensor<{src_type}, #load_layout> -> tensor<{dst_type}, #layout>")
    else:
        load = f"%val = {load}"

    ir = f"""
    #layout = {layout}
    #load_layout = {load_layout}
    module attributes {{{"ttig.support_2d_block_io," if support_block_io else ""} "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {int(np.prod(warps_per_cta(layout)))} : i32, ttg.target = "xpu", "ttg.threads-per-warp" = {int(np.prod(layout.threads_per_warp))} : i32}} {{
        tt.func public @block_store(%src: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}) {{
            {consts("src_dim", src_shape, "i32")}
            {consts("src_str", dense_strides(src_shape), "i64")}
            {consts("src_off", [batch] + [0] * (rank - 1), "i32")}
            {consts("dst_dim", shape, "i32")}
            {consts("dst_str", dense_strides(shape), "i64")}
            {consts("dst_off", [0] * rank, "i32")}

            %src_desc = tt.make_tensor_descriptor %src, [{refs("src_dim")}], [{refs("src_str")}] : !tt.ptr<{ty}>, !tt.tensordesc<{src_type}>
            {load}

            %dst_desc = tt.make_tensor_descriptor %dst, [{refs("dst_dim")}], [{refs("dst_str")}] : !tt.ptr<{ty}>, !tt.tensordesc<{dst_type}>
            tt.descriptor_store %dst_desc[{refs("dst_off")}], %val {{ttig.block_io = "row_major"}} : !tt.tensordesc<{dst_type}>, tensor<{dst_type}, #layout>

            tt.return
        }}
    }}
    """

    if torch_dtype.is_floating_point:
        a = torch.randn(src_shape, dtype=torch_dtype, device=device)
    else:
        a = torch.randint(low=-127, high=128, size=src_shape, dtype=torch_dtype, device=device)

    x = torch.empty(shape, dtype=torch_dtype, device=device)

    temp_file = tmp_path / "test_block_io_nd.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    kernel[(1, 1, 1)](a, x)
    tile = a[batch:2 * batch]
    assert torch.equal(tile.transpose(-2, -1) if transpose else tile, x)

    if support_block_io and not is_compile_warmup():
        llir = kernel.asm["llir"]
        load_count = llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead')
        assert load_count > 0


# An out-of-bounds descriptor read must return the padding value in ANY dimension, batch
# dimensions included. The batch offset is folded into the base pointer, which escapes the
# hardware surface clamp entirely, so it needs its own boundary check (issue #7922).
#
# The source is allocated DEEPER than the shape DECLARED on the descriptor and the extra
# planes hold a sentinel, so a sentinel coming back is direct proof the check was skipped.
OOB_SENTINEL = 7.0
OOB_TILE_SHAPE = [64, 64, 32]
# The declared batch extent differs from the tile extent (64), so an implementation that
# bounds the batch dimension by the tile extent instead of the declared extent is caught.
OOB_DECLARED_SHAPE = [32, 64, 32]
OOB_ALLOC_SHAPE = [128, 64, 32]
# Offset 31 against declared extent 32 leaves exactly ONE plane in bounds and 33 out, so
# per-sub-tile predication is required and an all-or-nothing check fails. That one valid
# plane also keeps the test from passing vacuously on an all-padding result.
OOB_OFFSETS = [31, 0, 0]


def expected_oob_tile(src, pad_value):
    """Result element `r` reads descriptor coordinate `OOB_OFFSETS[d] + r_d`, and is the
    padding value unless EVERY coordinate lies inside the declared shape."""
    grids = torch.meshgrid(*[torch.arange(s, device=src.device) for s in OOB_TILE_SHAPE], indexing="ij")

    coords, valid = [], torch.ones(OOB_TILE_SHAPE, dtype=torch.bool, device=src.device)
    for d, grid in enumerate(grids):
        c = grid.long() + OOB_OFFSETS[d]
        valid &= (c >= 0) & (c < OOB_DECLARED_SHAPE[d])
        # Clamp so the gather itself stays inside the allocation; masked out below.
        coords.append(c.clamp(0, src.shape[d] - 1))

    pad = torch.tensor(pad_value, dtype=src.dtype, device=src.device)
    return torch.where(valid, src[tuple(coords)], pad)


@pytest.mark.parametrize("padding", ["zero", "nan"])
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block loads not supported on this architecture")
@pytest.mark.skipif(not is_xpu(), reason="Block load tests are specific to the XPU backend")
def test_block_io_nd_out_of_bounds(padding, device, tmp_path: pathlib.Path):
    ty, torch_dtype = "f16", torch.float16
    rank = len(OOB_TILE_SHAPE)
    layout = BlockedLayout([1, 1, 1], [1, 2, 16], [8, 4, 1], [2, 1, 0])

    def consts(name, values, mlir_ty):
        return "\n            ".join(f"%{name}{i} = arith.constant {v} : {mlir_ty}" for i, v in enumerate(values))

    def refs(name):
        return ", ".join(f"%{name}{i}" for i in range(rank))

    def dense_strides(s):
        return list(np.cumprod([1] + s[:0:-1]))[::-1]

    # PAD_ZERO = 1, PAD_NAN = 2. The option is declared on the descriptor; the block IO
    # rewrite propagates it onto the load as `ttig.desc_padding`.
    pad_nan = padding == "nan"
    desc_pad = " {padding = 2 : i32}" if pad_nan else ""
    load_pad = ", ttig.desc_padding = 2 : i32" if pad_nan else ""

    tile_type = "x".join(str(s) for s in OOB_TILE_SHAPE) + f"x{ty}"

    # Dims come from the declared shape but strides are dense over the whole allocation,
    # so an out-of-range batch index lands on sentinel memory, not an unmapped page.
    ir = f"""
    #layout = {layout}
    module attributes {{ttig.support_2d_block_io, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {int(np.prod(warps_per_cta(layout)))} : i32, ttg.target = "xpu", "ttg.threads-per-warp" = {int(np.prod(layout.threads_per_warp))} : i32}} {{
        tt.func public @block_load_oob(%src: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<{ty}> {{tt.divisibility = 16 : i32}}) {{
            {consts("src_dim", OOB_DECLARED_SHAPE, "i32")}
            {consts("src_str", dense_strides(OOB_ALLOC_SHAPE), "i64")}
            {consts("src_off", OOB_OFFSETS, "i32")}
            {consts("dst_dim", OOB_TILE_SHAPE, "i32")}
            {consts("dst_str", dense_strides(OOB_TILE_SHAPE), "i64")}
            {consts("dst_off", [0] * rank, "i32")}

            %src_desc = tt.make_tensor_descriptor %src, [{refs("src_dim")}], [{refs("src_str")}]{desc_pad} : !tt.ptr<{ty}>, !tt.tensordesc<{tile_type}>
            %val = tt.descriptor_load %src_desc[{refs("src_off")}] {{ttig.block_io = "row_major"{load_pad}}} : !tt.tensordesc<{tile_type}> -> tensor<{tile_type}, #layout>

            %dst_desc = tt.make_tensor_descriptor %dst, [{refs("dst_dim")}], [{refs("dst_str")}] : !tt.ptr<{ty}>, !tt.tensordesc<{tile_type}>
            tt.descriptor_store %dst_desc[{refs("dst_off")}], %val {{ttig.block_io = "row_major"}} : !tt.tensordesc<{tile_type}>, tensor<{tile_type}, #layout>

            tt.return
        }}
    }}
    """

    src = torch.full(OOB_ALLOC_SHAPE, OOB_SENTINEL, dtype=torch_dtype, device=device)
    # The per-plane ramp keeps a correct read distinguishable from a constant fill.
    plane_ramp = torch.arange(OOB_DECLARED_SHAPE[0], dtype=torch_dtype, device=device) * 0.01
    src[:32, :64, :32] = 3.0 + plane_ramp.reshape(-1, 1, 1)
    x = torch.full(OOB_TILE_SHAPE, -1.0, dtype=torch_dtype, device=device)

    temp_file = tmp_path / "test_block_io_nd_out_of_bounds.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    kernel[(1, 1, 1)](src, x)
    expect = expected_oob_tile(src, float("nan") if pad_nan else 0.0)
    torch.testing.assert_close(
        x, expect, rtol=0, atol=0, equal_nan=True,
        msg=lambda default: f"{default}\nsentinel leaked into {int((x == OOB_SENTINEL).sum())} element(s)")

    # Without this the tile could have been lowered to a gather, which predicates every
    # element anyway and would pass while leaving the block load path untested.
    llir = kernel.asm["llir"]
    load_count = llir.count('spirv_Subgroup2DBlockLoad') + llir.count('GenISA.LSC2DBlockRead')
    assert load_count > 0


# A rank-reducing block store must apply its batch index and drop an out-of-range one (issue #8516).
# An odd plane stride would misalign the rebased 2D block message, so that store stays generic.
@pytest.mark.parametrize("stride_kind, batch", [("aligned", 1), ("aligned", 5), ("aligned", -1), ("odd", 1)])
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block stores not supported on this architecture",
                   run=False)
@pytest.mark.skipif(not is_xpu(), reason="Block store tests are specific to the XPU backend")
def test_block_io_rank_reduced_store(batch, stride_kind, device, tmp_path: pathlib.Path):
    M, N, planes = 32, 32, 4
    stride = M * N + 8 if stride_kind == "aligned" else M * N + 1
    layout = DpasLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=2, threads_per_warp=16,
                        warps_per_cta=[1, 1], rep_cluster=[4, 2])
    tile = f"{M}x{N}xf16"

    # Only the store is tagged; the load carries the desc_padding MaterializeBlockPointer would stamp.
    ir = f"""
    #layout = {layout}
    module attributes {{ttig.support_2d_block_io, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 16 : i32}} {{
        tt.func public @rank_reduced_store(%src: !tt.ptr<f16> {{tt.divisibility = 16 : i32}}, %dst: !tt.ptr<f16> {{tt.divisibility = 16 : i32}}, %batch: i32) {{
            %c0_i32 = arith.constant 0 : i32
            %planes = arith.constant {planes} : i32
            %m = arith.constant {M} : i32
            %n = arith.constant {N} : i32
            %n_i64 = arith.constant {N} : i64
            %c1_i64 = arith.constant 1 : i64
            %stride = arith.constant {stride} : i64

            %src_desc = tt.make_tensor_descriptor %src, [%m, %n], [%n_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<{tile}>
            %val = tt.descriptor_load %src_desc[%c0_i32, %c0_i32] {{ttig.desc_padding = 1 : i32}} : !tt.tensordesc<{tile}> -> tensor<{tile}, #layout>

            %dst_desc = tt.make_tensor_descriptor %dst, [%planes, %m, %n], [%stride, %n_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<1x{tile}>
            tt.descriptor_store %dst_desc[%batch, %c0_i32, %c0_i32], %val {{ttig.block_io = "row_major"}} : !tt.tensordesc<1x{tile}>, tensor<{tile}, #layout>

            tt.return
        }}
    }}
    """

    temp_file = tmp_path / "test_block_io_rank_reduced_store.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    # The base sits two dense planes in, so batch -1 still lands inside the buffer.
    src = torch.arange(M * N, device=device).to(torch.float16).reshape(M, N)
    buf = torch.full((9 * M * N, ), -1.0, dtype=torch.float16, device=device)
    base = 2 * M * N
    kernel[(1, 1, 1)](src, buf[base:], batch)

    expect = torch.full_like(buf, -1.0)
    if 0 <= batch < planes:
        start = base + batch * stride
        expect[start:start + M * N] = src.flatten()
    hit = (buf != -1).nonzero().flatten().tolist()
    assert torch.equal(buf, expect), f"wrote [{hit[0]}, {hit[-1]}]" if hit else "wrote nothing"

    # The TTGIR-text path skips MaterializeBlockPointer, so only the LLVM lowering can decline `odd`.
    llir = kernel.asm["llir"]
    block_store = 'spirv_Subgroup2DBlockStoreINTEL' in llir or 'GenISA.LSC2DBlockWrite' in llir
    assert block_store == (stride_kind == "aligned")


@triton.jit
def _rank_reduced_store_kernel(src_ptr, dst_ptr, B, stride_b, batch, M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)[:, None]
    # dot(I, src) is src exactly, and gives the stored value the DPAS layout a 2D block store takes.
    eye = (rows == tl.arange(0, M)[None, :]).to(tl.bfloat16)
    x = tl.dot(eye, tl.load(src_ptr + rows * N + tl.arange(0, N)[None, :])).to(tl.bfloat16)
    desc = tl.make_tensor_descriptor(dst_ptr, shape=[B, M, N], strides=[stride_b, N, 1], block_shape=[1, M, N])
    desc.store([batch, 0, 0], x.reshape([1, M, N]))


# A runtime plane stride without a divisibility hint is trusted under the 16-byte descriptor contract, which keeps
# the rebase 4-byte aligned; plane 3 starts 48 bytes past a 64-byte boundary (#8516).
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block stores not supported on this architecture",
                   run=False)
@pytest.mark.skipif(not is_xpu(), reason="Block store tests are specific to the XPU backend")
def test_block_io_rank_reduced_store_runtime_stride(device, with_allocator):
    B, M, N, batch = 4, 32, 64, 3
    stride_b = M * N + 8
    # Normal bf16 bit patterns, compared as int16 so the check is exact.
    src = (torch.arange(M * N, device=device) + 0x3F80).to(torch.int16)
    buf = torch.full(((B + 1) * stride_b, ), -1, dtype=torch.int16, device=device)
    kernel = _rank_reduced_store_kernel[(1, )](src.view(torch.bfloat16), buf.view(torch.bfloat16), B, stride_b, batch,
                                               M, N)

    expect = torch.full_like(buf, -1)
    expect[batch * stride_b:batch * stride_b + M * N] = src
    assert torch.equal(buf, expect)
    llir = kernel.asm["llir"]
    assert 'spirv_Subgroup2DBlockStoreINTEL' in llir or 'GenISA.LSC2DBlockWrite' in llir


@triton.jit
def _promoted_store_kernel(src_ptr, bias_ptr, dst_ptr, B, stride_b, batch, M: tl.constexpr, N: tl.constexpr,
                           MODE: tl.constexpr):
    rows = tl.arange(0, M)[:, None]
    eye = (rows == tl.arange(0, M)[None, :]).to(tl.bfloat16)
    acc = tl.dot(eye, tl.load(src_ptr + rows * N + tl.arange(0, N)[None, :]))
    desc = tl.make_tensor_descriptor(dst_ptr, shape=[B, M, N], strides=[stride_b, N, 1], block_shape=[1, M, N])
    if MODE == "reshape_then_cast":
        out = acc.reshape([1, M, N]).to(tl.bfloat16)
    elif MODE == "expand_dims":
        out = acc.to(tl.bfloat16)[None, :, :]
    else:
        bias_desc = tl.make_tensor_descriptor(bias_ptr, shape=[B, M, N], strides=[stride_b, N, 1],
                                              block_shape=[1, M, N])
        out = (acc.reshape([1, M, N]) + bias_desc.load([batch, 0, 0]).to(tl.float32)).to(tl.bfloat16)
    desc.store([batch, 0, 0], out)


# A reshape or [None] promotion with a cast or an epilogue must not keep the store from taking 2D blocks (#9138).
@pytest.mark.parametrize("mode", ["reshape_then_cast", "expand_dims", "epilogue"])
@pytest.mark.xfail(not xpu_properties()['has_2d_block_io'], reason="Block stores not supported on this architecture",
                   run=False)
@pytest.mark.skipif(not is_xpu(), reason="Block store tests are specific to the XPU backend")
def test_block_io_rank_reduced_store_promoted(mode, device, with_allocator):
    B, M, N, batch = 4, 32, 64, 3
    stride_b = M * N + 8
    src = torch.randn(M, N, device=device).to(torch.bfloat16)
    bias = torch.randn((B + 1) * stride_b, device=device).to(torch.bfloat16)
    buf = torch.zeros((B + 1) * stride_b, dtype=torch.bfloat16, device=device)
    kernel = _promoted_store_kernel[(1, )](src, bias, buf, B, stride_b, batch, M, N, mode)

    plane = slice(batch * stride_b, batch * stride_b + M * N)
    out = src.float()
    if mode == "epilogue":
        out = out + bias[plane].float().reshape(M, N)
    expect = torch.zeros_like(buf)
    expect[plane] = out.to(torch.bfloat16).flatten()
    assert torch.equal(buf, expect)
    llir = kernel.asm["llir"]
    assert 'spirv_Subgroup2DBlockStoreINTEL' in llir or 'GenISA.LSC2DBlockWrite' in llir
