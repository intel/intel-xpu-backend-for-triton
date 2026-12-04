import torch
import triton
import triton.language as tl


def test_regression_9044_div_rn_constant_operands(device, fresh_triton_cache_scope):
    """A division of two constants is constant-folded while the module is
    translated to LLVM IR. No instruction is left to carry its rounding-mode
    decoration. Caused compilation bug with "'llvm.fdiv' op Expecting a
    single instruction".
    https://github.com/intel/intel-xpu-backend-for-triton/issues/9044.
    """

    @triton.jit
    def kernel(out_ptr):
        a = tl.full([1], 0.0, tl.float32)
        b = tl.full([1], 1.0, tl.float32)
        c = tl.math.fdiv(a, b, ieee_rounding=True)
        tl.store(out_ptr + tl.arange(0, 1), c)

    out = torch.empty(1, dtype=torch.float32, device=device)
    with fresh_triton_cache_scope():
        kernel[(1, )](out)
