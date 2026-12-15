import pytest
import signal
import torch
import triton.language as tl
import triton
import sys
import subprocess
import os
from triton._internal_testing import ChildProcessExitError, is_interpreter, run_in_process
from triton.runtime.errors import InterpreterError

pytestmark = pytest.mark.usefixtures("process_pool")

# XPU device-side asserts abort the process: SIGABRT on POSIX, STATUS_STACK_BUFFER_OVERRUN on Windows.
XPU_ASSERT_EXIT_CODES = (0xC0000409, ) if sys.platform == "win32" else (-signal.SIGABRT, )
# On Windows, some executed asserts (observed in two test_device_assert cases on A770 and B580)
# terminate the process with STATUS_BREAKPOINT instead.
XPU_DEVICE_ASSERT_EXIT_CODES = XPU_ASSERT_EXIT_CODES + ((0x80000003, ) if sys.platform == "win32" else ())


def _assert_xpu_assert_aborts(fn, args, message, env=None):
    # XPU device-side asserts abort the child, so it dies without returning a result (issue #2755).
    with pytest.raises(ChildProcessExitError) as exc_info:
        run_in_process(fn, args, env=env)
    assert exc_info.value.exitcode in XPU_ASSERT_EXIT_CODES, exc_info.value
    stderr = exc_info.value.driver_stderr_output
    assert f"Assertion `{message}` failed" in stderr, stderr


def _run_expect_zero_device_assert(device):
    triton.knobs.refresh_knobs()
    x = torch.ones([16], dtype=torch.float32, device=device)
    out = torch.empty_like(x)

    @triton.jit
    def _kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        y = tl.load(x_ptr + offsets)
        y = tl.expect_zero(y, offsets == 0)
        tl.store(out_ptr + offsets, y)

    _kernel[(1, )](x, out, BLOCK_SIZE=16)
    if device == 'xpu':
        # Wait on the stream: since pytorch/pytorch#191900 `torch.xpu.synchronize()` is a
        # device-wide `ext_oneapi_wait_and_throw()`, which does not report the assert.
        torch.xpu.current_stream().synchronize()
    else:
        getattr(torch, device).synchronize()


@pytest.mark.interpreter
def test_expect_zero_device_assert(device):
    if device == 'xpu':
        _assert_xpu_assert_aborts(_run_expect_zero_device_assert, (device, ),
                                  "expect_zero expected x == 0 where mask is true", env={"TRITON_DEBUG": "1"})
        return

    result = run_in_process(_run_expect_zero_device_assert, (device, ), env={"TRITON_DEBUG": "1"})
    expected_error = InterpreterError if is_interpreter() else RuntimeError
    assert isinstance(result.exc, expected_error)


@pytest.mark.interpreter
@pytest.mark.parametrize('cond', [True, False])
@pytest.mark.parametrize('mask', [True, False, None])
@pytest.mark.parametrize('opt_flag', [True, False, None])
@pytest.mark.parametrize('env_var', [True, False])
@pytest.mark.parametrize('jit_flag', [True, False])
def test_device_assert(cond, mask, opt_flag, env_var, jit_flag, device):
    """Temporary subprocess solution due to:
    https://github.com/pytorch/pytorch/issues/142135"""

    is_debug = env_var or (opt_flag if opt_flag is not None else jit_flag)

    should_fail = not cond and is_debug and mask is not False
    kernel_file = os.path.join(os.path.dirname(__file__), "test_debug_kernels.py")
    mask_str = "None" if mask is None else str(mask)
    opt_flag_str = "None" if opt_flag is None else str(opt_flag)

    env = os.environ.copy()
    env["TRITON_DEBUG"] = str(int(env_var))

    result = subprocess.run(
        [sys.executable, kernel_file, "device_assert",
         str(cond), mask_str, opt_flag_str,
         str(jit_flag), device], capture_output=True, text=True, env=env)

    if should_fail:
        if device == 'xpu':
            assert result.returncode in XPU_DEVICE_ASSERT_EXIT_CODES, (
                f"Expected abort exit code in {XPU_DEVICE_ASSERT_EXIT_CODES} but got {result.returncode}. "
                f"stdout: {result.stdout}, stderr: {result.stderr}")
        else:
            assert result.returncode == 1, (f"Expected runtime error but got unexpected exit code {result.returncode}. "
                                            f"stdout: {result.stdout}, stderr: {result.stderr}")
    else:
        assert result.returncode == 0, (f"Expected success but got unexpected exit code {result.returncode}. "
                                        f"stdout: {result.stdout}, stderr: {result.stderr}")


@pytest.mark.interpreter
def test_device_assert_barrier(device):
    """Subprocess solution to handle XPU SIGABRT from device_assert infrastructure.
    See: https://github.com/pytorch/pytorch/issues/142135"""
    kernel_file = os.path.join(os.path.dirname(__file__), "test_debug_kernels.py")

    env = os.environ.copy()
    env["TRITON_DEBUG"] = "1"

    result = subprocess.run([sys.executable, kernel_file, "device_assert_barrier", device], capture_output=True,
                            text=True, env=env)

    assert result.returncode == 0, (f"Expected success but got exit code {result.returncode}. "
                                    f"stdout: {result.stdout}, stderr: {result.stderr}")


@pytest.mark.parametrize("cond", [False, True])
def test_static_assert(cond):

    @triton.jit
    def _kernel(COND: tl.constexpr):
        tl.static_assert(COND)

    if not cond:
        with pytest.raises(triton.compiler.errors.CompileTimeAssertionFailure):
            _kernel[(1, )](cond)
        return

    _kernel[(1, )](cond)


def _run_overflow(x, y, x_dtype, y_dtype, debug, op, device):
    if op == "add":

        @triton.jit
        def tri_func(X, Y, Z):
            tl.store(Z, tl.load(X) + tl.load(Y))

        ref_func = lambda lhs, rhs: lhs + rhs
    elif op == "mul":

        @triton.jit
        def tri_func(X, Y, Z):
            tl.store(Z, tl.load(X) * tl.load(Y))

        ref_func = lambda lhs, rhs: lhs * rhs
    else:
        assert op == "sub"

        @triton.jit
        def tri_func(X, Y, Z):
            tl.store(Z, tl.load(X) - tl.load(Y))

        ref_func = lambda lhs, rhs: lhs - rhs

    x = torch.tensor([x], dtype=getattr(torch, x_dtype), device=device)
    y = torch.tensor([y], dtype=getattr(torch, y_dtype), device=device)
    z = torch.empty_like(x)
    tri_func[(1, )](x, y, z, debug=debug)
    getattr(torch, device).synchronize()
    assert int(z) == int(ref_func(x, y))


def _assert_overflow_result(result, debug, should_overflow, dtype, op):
    if should_overflow and debug:
        assert isinstance(result.exc, RuntimeError)
        # CUDA can report a device assertion as an unspecified launch failure.
        # Check the diagnostic as well so unrelated launch failures cannot pass.
        assert any(msg in str(result.exc)
                   for msg in ["device-side assert", "unspecified launch failure"]), str(result.exc)
        assert f"{dtype} overflow detected for operation {op}" in result.driver_stderr_output, result.driver_stderr_output
        return

    assert result.exc is None, result.exc


def _check_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, op, device):
    args = (x, y, x_dtype, y_dtype, debug, op, device)
    if should_overflow and debug and device == 'xpu':
        _assert_xpu_assert_aborts(_run_overflow, args, f"{x_dtype} overflow detected for operation {op}")
        return

    result = run_in_process(_run_overflow, args)
    _assert_overflow_result(result, debug, should_overflow, x_dtype, op)


# integer overflow sanitization


@pytest.mark.parametrize("x, y, x_dtype, y_dtype, debug, should_overflow", [
    (-2**31, -1, 'int32', 'int32', False, False),
    (-2**31, -1, 'int32', 'int32', True, True),
    (2**31 - 1, 1, 'int32', 'int32', True, True),
    (2**31 - 1, 100, 'int32', 'int32', True, True),
    (-2**31, 0, 'int32', 'int32', True, False),
    (-2**31, 2, 'int32', 'int32', True, False),
    (0, -1, 'int32', 'int32', True, False),
    (-2**15, -1, 'int16', 'int16', True, True),
    (2**15 - 1, 1, 'int16', 'int16', True, True),
])
def test_sanitize_int_add_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, device):
    _check_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, "add", device)


# mul overflow


@pytest.mark.parametrize("x, y, x_dtype, y_dtype, debug, should_overflow", [
    (2**30, 4, 'int32', 'int32', False, False),
    (2**30, 4, 'int32', 'int32', True, True),
    (2**30, 2, 'int32', 'int32', True, True),
    (-2**30, -4, 'int32', 'int32', True, True),
    (-2**31, 1, 'int32', 'int32', True, False),
    (-2**30, 2, 'int32', 'int32', True, False),
])
def test_sanitize_int_mul_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, device):
    _check_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, "mul", device)


# sub overflow


@pytest.mark.parametrize("x, y, x_dtype, y_dtype, debug, should_overflow", [
    (-2**31, 1, 'int32', 'int32', False, False),
    (-2**31, 1, 'int32', 'int32', True, True),
    (2**31 - 1, -1, 'int32', 'int32', True, True),
    (2**31 - 1, 1, 'int32', 'int32', True, False),
    (-2**31, -1, 'int32', 'int32', True, False),
])
def test_sanitize_int_sub_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, device):
    _check_overflow(x, y, x_dtype, y_dtype, debug, should_overflow, "sub", device)
