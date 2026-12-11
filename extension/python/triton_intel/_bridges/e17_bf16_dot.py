"""Bridge for opening E17: a bf16 dot accumulator on the Intel backend.

Tracking: intel/intel-xpu-backend-for-triton#8264 (not yet filed upstream).
Retire: when core's `TritonSemantic.dot` asks `codegen_fns["supports_bf16_dot_accumulator"]` (the
opening), `install()` does nothing.

Why. `tl.dot(..., out_dtype=tl.bfloat16)` (or a bf16 accumulator) raises in core's
`TritonSemantic.dot`; the fork allows it when `options.backend_name == "intel"`.

How. `TritonSemantic.dot` is wrapped: Intel dots with a bf16 accumulator go to
`_dot_bf16_accumulator`, a copy of core's `dot` at triton-lang/triton a75aa4e54e4b whose bf16
branch is the fork's; every other call goes to core's own `dot`. The copy is installed only while
core's `dot` is byte-identical to the one it was copied from (`_CORE_DOT_SHA256`); otherwise the
bridge stays off and bf16 accumulators raise as in core.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import warnings

tl = None  # triton.language.core, bound by install(): this module is imported during `import triton`

_CORE_DOT_SHA256 = "1b57f7215099fe98e98602ebefc09b457e84cde83b23bd6305812ba81bb8d004"
_installed = False


def _dot_bf16_accumulator(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype):
    assert lhs.type.is_block() and rhs.type.is_block(), "dot operands must be block tensors (not scalars)"

    if lhs.dtype.is_fp8() and rhs.dtype.is_fp8():
        # All combinations of supported fp8 x fp8 are permitted
        pass
    else:
        assert lhs.dtype in (tl.int8, tl.uint8, tl.float16, tl.bfloat16, tl.float32,
                             tl.float64), f"Unsupported lhs dtype {lhs.dtype}"
        assert rhs.dtype in (tl.int8, tl.uint8, tl.float16, tl.bfloat16, tl.float32,
                             tl.float64), f"Unsupported rhs dtype {rhs.dtype}"
        assert lhs.dtype == rhs.dtype, f"Both operands must be same dtype. Got {lhs.dtype} and {rhs.dtype}"

    if lhs.dtype.is_fp8e4b15() or rhs.dtype.is_fp8e4b15():
        if "fp8e4b15" in self.builder.options.deprecated_fp8_dot_operand_dtypes:
            warnings.warn(
                "the use of fp8e4b15 is deprecated on Hopper and later architectures and can cause significant slow down. It will be removed in a future triton release"
            )
        # We upcast because there's no fp8e4b15 type in MLIR
        lhs = self.cast(lhs, tl.float16)
        rhs = self.cast(rhs, tl.float16)

    uses_fp8e4b8 = lhs.dtype.is_fp8e4b8() or rhs.dtype.is_fp8e4b8()
    uses_fp8e5b16 = lhs.dtype.is_fp8e5b16() or rhs.dtype.is_fp8e5b16()
    if uses_fp8e4b8 or uses_fp8e5b16:
        type_name = "fp8e4b8" if uses_fp8e4b8 else "fp8e5b16"
        if type_name in self.builder.options.deprecated_fp8_dot_operand_dtypes:
            arch = self.builder.options.arch
            warnings.warn(
                f"{type_name} is AMD gfx942 specific and not supported on {arch} so it's upcasted to fp16 and can cause significant slow down. "
                f"Please use OCP fp8 variants on {arch} for performance")
            lhs = self.cast(lhs, tl.float16)
            rhs = self.cast(rhs, tl.float16)

    if input_precision is None:
        input_precision = self.builder.options.default_dot_input_precision

    if out_dtype is None:
        out_dtype = tl.float32 if acc is None else acc.type.element_ty

    input_precision = self._str_to_dot_input_precision(input_precision)

    lhs_rank = len(lhs.shape)
    rhs_rank = len(rhs.shape)
    assert lhs_rank == rhs_rank == 2 or lhs_rank == rhs_rank == 3, f"Both inputs must be either 2D or 3D; (lhs: {lhs.shape} vs rhs: {rhs.shape})"
    assert lhs.shape[-1].value == rhs.shape[
        -2].value, f"First input shape ({lhs.shape}) and second input shape {rhs.shape} are not compatible for matmul (second index of first shape ({lhs.shape[-1].value}) must be equal to first index of second shape ({rhs.shape[-2].value})"
    assert self.builder.codegen_fns.get(
        "min_dot_size") is not None, "target doesn't provide lower shape bounds for dot."
    min_dot_size = self.builder.codegen_fns["min_dot_size"](lhs.type, rhs.type)
    assert lhs.shape[-2].value >= min_dot_size[0] and lhs.shape[-1].value >= min_dot_size[2] \
        and rhs.shape[-1].value >= min_dot_size[1], \
            f"Input shapes should have M >= {min_dot_size[0]}, N >= {min_dot_size[1]} and K >= {min_dot_size[2]}"
    if lhs.type.scalar.is_int():
        assert lhs.type.scalar == tl.int8, "only int8 supported!"
        _0 = self.builder.get_int32(0)
        ret_scalar_ty = tl.int32
    elif out_dtype.is_bf16():
        _0 = self.builder.get_bf16(0)
        ret_scalar_ty = tl.bfloat16
    elif lhs.type.scalar.is_fp32() or lhs.type.scalar.is_bf16():
        _0 = self.builder.get_fp32(0)
        ret_scalar_ty = tl.float32
    elif lhs.type.scalar.is_fp64():
        _0 = self.builder.get_fp64(0)
        ret_scalar_ty = tl.float64
    else:
        _0 = self.builder.get_fp16(0) if out_dtype.is_fp16() else self.builder.get_fp32(0)
        ret_scalar_ty = out_dtype

    M = lhs.type.shape[-2]
    N = rhs.type.shape[-1]
    K = lhs.type.shape[-1]
    B = lhs.type.shape[0] if lhs_rank == 3 else None
    ret_ty = tl.block_type(ret_scalar_ty, [B, M, N] if B else [M, N])
    if acc is None:
        acc_handle = self.builder.create_splat(ret_ty.to_ir(self.builder), _0)
    else:
        acc_handle = acc.handle
        assert acc.type.shape == ret_ty.shape, \
            f"expected accumulator shape {ret_ty.shape}, got {acc.type.shape}"
        assert acc.type.element_ty == ret_ty.element_ty, \
            f"expected accumulator dtype {ret_ty.element_ty} for {lhs.dtype} operands, got {acc.type.element_ty}; " \
            f"use a {ret_ty.element_ty} accumulator, or accumulate with acc += tl.dot(a, b).to(acc.dtype)"
        assert acc.type.element_ty == out_dtype, \
            f"expected accumulator dtype {out_dtype}, got {acc.type.element_ty}; " \
            f"pass out_dtype={acc.type.element_ty} to use this accumulator dtype"

    # max_num_imprecise_acc only applies to fp8 -> fp32 dot on sm_90
    if max_num_imprecise_acc is None:
        if lhs.dtype.is_fp8() and rhs.dtype.is_fp8():
            max_num_imprecise_acc = self.builder.options.max_num_imprecise_acc_default
        else:
            max_num_imprecise_acc = 0
    else:
        if lhs.dtype.is_fp8() and rhs.dtype.is_fp8() and max_num_imprecise_acc > K:
            raise ValueError(f"max_num_imprecise_acc ({max_num_imprecise_acc}) must be <= K ({K})")

    return self.make_tensor(
        self.builder.create_dot(lhs.handle, rhs.handle, acc_handle, input_precision, max_num_imprecise_acc), ret_ty)


def install(semantic) -> str:
    global _installed, tl
    if _installed:
        return "bridge"
    from triton.language import core as tl
    core_dot = semantic.TritonSemantic.dot
    source = inspect.getsource(core_dot)
    if "supports_bf16_dot_accumulator" in source:
        return "core"
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != _CORE_DOT_SHA256:
        return f"off: core's TritonSemantic.dot changed (sha256 {digest[:12]}), the copy needs an update"

    @functools.wraps(core_dot)
    def dot(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype):
        acc_dtype = out_dtype if out_dtype is not None else (tl.float32 if acc is None else acc.type.element_ty)
        if (acc_dtype.is_bf16() and getattr(self.builder.options, "backend_name", None) == "intel"
                and ((lhs.dtype.is_bf16() and rhs.dtype.is_bf16()) or (lhs.dtype.is_fp8() and rhs.dtype.is_fp8()))):
            return _dot_bf16_accumulator(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype)
        return core_dot(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype)

    dot._triton_intel_e17 = True
    semantic.TritonSemantic.dot = dot
    _installed = True
    return "bridge"
