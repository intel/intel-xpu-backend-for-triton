import contextlib
import json
import os
import types
import warnings
import weakref
from contextlib import contextmanager

# `-p triton._compile_warmup` imports this module before the test modules do, so `torch` would be the first to pull in
# `numpy`. With that import order (not otherwise) the softmax-ieee-float16 cases of `test_dot` return wrong results on
# XPU, with the same SPIR-V and an empty cache. Import `numpy` first, as the test modules do.
import numpy  # noqa: F401
import pytest
import torch
from torch.overrides import TorchFunctionMode

import triton

# `fresh_knobs` deletes TRITON_XPU_GEN_NATIVE_CODE for the duration of any test that
# uses it, but warmup's compile runs in a separate pool-worker process that never sees
# that deletion -- flipping `generate_native_code`, and therefore the compile hash,
# between warmup and the real run. Snapshot the ambient value before any test can
# delete it, so `pytest_runtest_call` below can restore it for `enable_warmup` tests.
_AMBIENT_GEN_NATIVE_CODE = triton.knobs.intel.gen_native_code
_NO_OVERRIDE = object()


def _emulate_xpu_device_queries():
    """Answer what `torch.xpu` cannot serve without a device (queries, the device guard) from the offline target."""
    arch = lambda: triton.runtime.driver.active.get_current_target().arch
    torch.xpu.get_device_capability = lambda device=None: dict(arch())
    torch.xpu.get_device_properties = lambda device=None: types.SimpleNamespace(**arch())
    torch.xpu.device = lambda device: contextlib.nullcontext()
    # Tests that guard on a device (`pytest.skip("XPU is not available")`) would otherwise not warm anything.
    torch.xpu.is_available = lambda: True


# Read once: `fresh_knobs` deletes every knob env var for the duration of a test, which would turn the emulation off
# half way (autograd would take the real path while `Function.apply` stays replaced).
_OFFLINE = bool(triton.knobs.intel.target_json)

if _OFFLINE:
    _emulate_xpu_device_queries()

_GRAD_FLAG = "_triton_warmup_requires_grad"
_GRAD_NODE = "_triton_warmup_node"
_REQUIRES_GRAD = torch._C.TensorBase.requires_grad
_GRAD = torch._C.TensorBase.grad


def _requests_grad(name, func, args, kwargs):
    """Whether a torch call makes a tensor require grad."""
    if kwargs and kwargs.get("requires_grad"):
        return True
    if name == "requires_grad_":
        return bool(args[1] if len(args) > 1 else (kwargs or {}).get("requires_grad", True))
    return name == "__set__" and getattr(func, "__self__", None) is _REQUIRES_GRAD and len(args) == 2 and bool(args[1])


class _EmulatedContext:
    """Stands in for the autograd context: `save_for_backward` and `saved_tensors` without the C++ graph."""

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

    def __getattr__(self, name):
        # Optional hooks such as `mark_non_differentiable` or `set_materialize_grads` do not matter for warmup.
        if name.startswith(("mark_", "set_", "save_")):
            return lambda *args, **kwargs: None
        raise AttributeError(name)


def _emulated_apply(cls, *args, **kwargs):
    """`Function.apply` without the autograd graph, which needs the XPU runtime to build.

    Remembers how to call `backward`, so that `Tensor.backward` on an output can launch the backward kernels.

    Not emulated (no warmed test needs it): a loss that combines the outputs of several Functions only runs the
    backward of the first one (`_inherit_autograd_node` keeps one node per tensor), and a Function that defines
    `setup_context` or reads `ctx.needs_input_grad` in `backward` fails, as `forward` is called with the stand-in context.
    """
    from triton._compile_warmup_state import _COMPILE_WARMUP_ACTIVE

    if not _COMPILE_WARMUP_ACTIVE.get():
        return super(torch.autograd.Function, cls).apply(*args, **kwargs)
    context = _EmulatedContext()
    outputs = cls.forward(context, *args, **kwargs)
    if any(getattr(arg, _GRAD_FLAG, False) for arg in args):
        outputs_tuple = outputs if isinstance(outputs, tuple) else (outputs, )
        for index, output in enumerate(outputs_tuple):
            if isinstance(output, torch.Tensor):
                setattr(output, _GRAD_FLAG, True)
                setattr(output, _GRAD_NODE, (cls, context, args, index, len(outputs_tuple), output.shape, output.dtype))
    return outputs


if _OFFLINE:
    # Installed at import time, as modules bind `Function.apply` when they are imported (`attention = _attention.apply`).
    torch.autograd.Function.apply = classmethod(_emulated_apply)


def _emulated_backward(tensor, gradient):
    """Run `backward` of the `Function` that produced `tensor` and hand the results to its inputs."""
    node = getattr(tensor, _GRAD_NODE, None)
    if node is None:
        return
    cls, context, args, index, count, shape, dtype = node
    if gradient.shape != shape or gradient.dtype != dtype:
        # `tensor` came from the output through a cast or view; autograd would hand `backward` the output's layout.
        gradient = torch.empty(shape, dtype=dtype, device=gradient.device)
    gradients = [None] * count
    gradients[index] = gradient
    results = cls.backward(context, *gradients)
    results = results if isinstance(results, tuple) else (results, )
    for arg, result in zip(args, results):
        if isinstance(arg, torch.Tensor) and getattr(arg, _GRAD_FLAG, False) and result is not None:
            if getattr(arg, _GRAD_NODE, None) is None:
                arg.grad = result
            else:
                _emulated_backward(arg, result)


def _basic_getitem(tensor, index):
    """`tensor[index]` for ints, slices, `None` and `...`, or None for any other index.

    `Tensor.__getitem__` takes a device guard in C++ that fails when no device is visible, even for a fake
    tensor, while `as_strided` does not. Indexing a `meta` tensor of the same layout gives the layout of the result.
    """
    index = index if isinstance(index, tuple) else (index, )
    if not all(item is None or item is Ellipsis or isinstance(item, (int, slice)) for item in index):
        return None
    try:
        view = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device="meta")[index]
    except (IndexError, ValueError):
        return None
    return tensor.as_strided(view.shape, view.stride(), tensor.storage_offset() + view.storage_offset())


class _FakeCudaTensorMode(TorchFunctionMode):
    """Preserve CUDA allocation alignment and view offsets in fake pointers."""

    _STORAGE_ALIGNMENT = 256
    _STORAGE_STRIDE = 1 << 20

    def __init__(self):
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        self.fake_mode = FakeTensorMode(allow_fallback_kernels=False, allow_non_fake_inputs=True)
        self.fake_tensor_type = FakeTensor
        self.storage_pointers = weakref.WeakKeyDictionary()
        self.next_storage_pointer = self._STORAGE_STRIDE + self._STORAGE_ALIGNMENT

    def __enter__(self):
        self.fake_mode.__enter__()
        try:
            return super().__enter__()
        except BaseException as error:
            self.fake_mode.__exit__(type(error), error, error.__traceback__)
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.fake_mode.__exit__(exc_type, exc_value, traceback)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        # Recording autograd history of a fake tensor needs the XPU runtime, so autograd is emulated instead: a tensor
        # that requires grad is only flagged, and `Function.apply` and `Tensor.backward` call the user's code directly.
        if _OFFLINE:
            if _requests_grad(name, func, args, kwargs):
                kwargs = {key: value for key, value in (kwargs or {}).items() if key != "requires_grad"}
                if name == "__set__":
                    setattr(args[0], _GRAD_FLAG, True)
                    return None
                result = args[0] if name == "requires_grad_" else func(*args, **kwargs)
                setattr(result, _GRAD_FLAG, True)
                return result
            if name == "backward" and args and isinstance(args[0], self.fake_tensor_type):
                gradient = args[1] if len(args) > 1 else (kwargs or {}).get("gradient")
                _emulated_backward(args[0], gradient if gradient is not None else torch.ones_like(args[0]))
                return None
            if name == "__get__" and getattr(func, "__self__", None) is _GRAD and isinstance(
                    args[0], self.fake_tensor_type):
                result = func(*args)
                if result is None and getattr(args[0], _GRAD_FLAG, False):
                    result = torch.empty_like(args[0])
                return result
        # These need a device guard that fails without a GPU, so they apply to the offline mode only: warmups on a
        # GPU runner run the real torch calls.
        if _OFFLINE:
            # `torch.tensor(data, device=...)` takes a device guard in C++ before the fake mode can intercept it, which
            # allocates on (or, without a GPU, aborts for) the real device, and so does copying a real tensor there.
            # Warmup never reads the values, so build only the metadata on the CPU and return an empty fake tensor.
            if name in ("tensor", "as_tensor") and kwargs and kwargs.get("device") is not None:
                device = kwargs["device"]
                if torch.device(device).type != "cpu":
                    host = func(*args, **{**kwargs, "device": None})
                    # Keep the strides: a transposed numpy array gives a transposed tensor, which specializes differently.
                    return torch.empty_strided(host.shape, host.stride(), dtype=host.dtype, device=device)
            if name == "__getitem__" and len(args) == 2 and isinstance(args[0], self.fake_tensor_type):
                result = _basic_getitem(args[0], args[1])
                if result is not None:
                    return result
            # Writes into a fake tensor cannot matter, as the values are never read, and these two take a device guard.
            if name in ("__setitem__", "copy_") and isinstance(args[0], self.fake_tensor_type):
                return args[0] if name == "copy_" else None
            # Moving to an accelerator copies under a device guard too; a no-op move returns the tensor itself.
            if name == "to" and isinstance(args[0], torch.Tensor):
                device, dtype, _, memory_format = torch._C._nn._parse_to(*args[1:], **(kwargs or {}))
                if device is not None and device.type != "cpu":
                    tensor = args[0]
                    if (tensor.device.type == device.type and device.index in (None, tensor.device.index)
                            and dtype in (None, tensor.dtype)):
                        return tensor
                    # `to` keeps the strides of a dense source, but makes a non-dense one contiguous (`preserve_format`),
                    # and honours an explicit `memory_format`.
                    layout = torch.empty_strided(tensor.shape, tensor.stride(), device="meta")
                    stride = torch.empty_like(layout, memory_format=memory_format or torch.preserve_format).stride()
                    return torch.empty_strided(tensor.shape, stride, dtype=dtype or tensor.dtype, device=device)
            # Same device guard problem: a non-contiguous tensor is copied under one.
            if name == "contiguous" and isinstance(args[0], self.fake_tensor_type) and not args[0].is_contiguous():
                return args[0].clone(memory_format=(kwargs or {}).get("memory_format", torch.contiguous_format))
        if name == "data_ptr":
            tensor = args[0]
            storage = tensor.untyped_storage()
            pointer = self.storage_pointers.get(storage)
            if pointer is None:
                pointer = self.next_storage_pointer
                self.next_storage_pointer += self._STORAGE_STRIDE
                self.storage_pointers[storage] = pointer
            return pointer + tensor.storage_offset() * tensor.element_size()
        is_fake = any(isinstance(argument, self.fake_tensor_type) for argument in args)
        if name in ("allclose", "equal") and is_fake:
            return True
        if name == "__bool__" and is_fake and args[0].dtype == torch.bool:
            return getattr(args[0], "_triton_warmup_truth", True)
        if name in ("all", "any") and is_fake:
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor) and result.numel() == 1:
                result._triton_warmup_truth = name == "all"
            return result
        result = func(*args, **(kwargs or {}))
        if _OFFLINE and "detach" not in name:
            self._inherit_autograd_node(result, args)
        return result

    def _inherit_autograd_node(self, result, args):
        """An op on the output of an emulated `Function` (`.half()`, a view) still backpropagates into it."""
        node = next((node for arg in args if (node := getattr(arg, _GRAD_NODE, None))), None)
        if node and isinstance(result, self.fake_tensor_type) and all(arg is not result for arg in args):
            setattr(result, _GRAD_FLAG, True)
            setattr(result, _GRAD_NODE, node)


class _WarmupCompiledKernel:
    """Stand-in for the `CompiledKernel` of a textual IR kernel compiled by the warmup pool.

    Launching is a no-op and there is no `asm`/`metadata`: tests must skip such checks under `is_compile_warmup()`.
    """

    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


@contextmanager
def compile_warmup_only(dispatcher=None):
    """Capture launch specializations without GPU allocations or kernel execution."""
    from torch._subclasses.fake_tensor import FakeTensor
    from triton._compile_warmup_state import _COMPILE_WARMUP_ACTIVE

    def fake_assert_close(*args, **kwargs):
        if not any(isinstance(value, FakeTensor) for value in args):
            previous_assert_close(*args, **kwargs)

    def fake_do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean"):
        # Timing needs a device and means nothing here; run `fn` once so its launches are captured. The result is a
        # nonzero placeholder, as benchmarks divide by it.
        fn()
        if quantiles is not None:
            return [1.0] * len(quantiles)
        return [1.0] if return_mode == "all" else 1.0

    def dispatch(kernel, grid, *args, **kwargs):
        if dispatcher is None:
            return kernel.warmup(*args, grid=grid, **kwargs)
        return dispatcher.dispatch(*args, kernel=kernel, grid=grid, test=dispatcher.current_test, **kwargs)

    def warmup_compile(src, target=None, options=None, _env_vars=None):
        # Textual IR kernels (`triton.compile(path)`) are compiled here rather than at launch, so route them
        # to the pool; the returned stand-in ignores launches. Anything else, e.g. an `ASTSource` passed
        # directly (`test_regression_7925`) or a call with an explicit target, passes through to the real
        # `compile`. Kernels launched as `kernel[grid](...)` are captured by `dispatch` instead.
        if not isinstance(src, str) or target is not None or _env_vars is not None:
            return previous_compile(src, target=target, options=options, _env_vars=_env_vars)
        if dispatcher is None:
            previous_compile(src, options=options)
        else:
            dispatcher.dispatch_ir(src, options=options, test=dispatcher.current_test)
        return _WarmupCompiledKernel()

    with triton.knobs.runtime.scope(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Accessing the data pointer of FakeTensor.*")
        with _FakeCudaTensorMode():
            previous_getitem = triton.KernelInterface.__getitem__
            previous_assert_close = torch.testing.assert_close
            previous_do_bench = triton.testing.do_bench
            if _OFFLINE:
                triton.testing.do_bench = fake_do_bench
            triton.KernelInterface.__getitem__ = lambda kernel, grid: lambda *args, **kwargs: dispatch(
                kernel, grid, *args, **kwargs)
            torch.testing.assert_close = fake_assert_close
            previous_compile = triton.compiler.compile
            triton.compile = triton.compiler.compile = warmup_compile
            active_token = _COMPILE_WARMUP_ACTIVE.set(True)
            try:
                yield
            finally:
                _COMPILE_WARMUP_ACTIVE.reset(active_token)
                triton.compile = triton.compiler.compile = previous_compile
                triton.KernelInterface.__getitem__ = previous_getitem
                torch.testing.assert_close = previous_assert_close
                triton.testing.do_bench = previous_do_bench


@contextmanager
def process_pool_compile_warmup(*, workers, directory, phase):
    from triton._compile_warmup_pool import ProcessPoolWarmupDispatcher

    dispatcher = ProcessPoolWarmupDispatcher(max_workers=workers, trace_directory=directory, phase=phase)
    dispatcher.current_test = None
    try:
        with compile_warmup_only(dispatcher):
            yield dispatcher
    finally:
        dispatcher.finish()


class CompilationTrace:

    def __init__(self, directory, phase, test=None):
        self.directory = directory
        self.phase = phase
        self.test = test
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"{phase}-{os.getpid()}.jsonl")

    def __call__(self, *, src, metadata, metadata_group, times, cache_hit):
        function = getattr(src, "fn", None)
        kernel = getattr(function, "_fn_name", src.name)
        record = {
            "phase": self.phase,
            "test": self.test,
            "kernel": kernel,
            "hash": metadata["hash"],
            "source_hash": src.hash(),
            "cache_hit": cache_hit,
            "duration_us": times.total,
            "worker": os.environ.get("PYTEST_XDIST_WORKER", "main"),
            "gpu": os.environ.get("HIP_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"),
            "compiler_worker": os.environ.get("TRITON_WARMUP_COMPILER_WORKER"),
            "cache_dir": triton.knobs.cache.dir,
        }
        with open(self.path, "a", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")


def pytest_addoption(parser):
    parser.addoption("--warmup-only", action="store_true", help="compile explicitly enabled tests without execution")
    parser.addoption("--warmup-workers", type=int, default=1, help="maximum shared compiler processes")
    parser.addoption("--warmup-phase", action="append", default=[], metavar="PATH=PHASE",
                     help="associate a test path with its runtime suite")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes(config, specs):
    requested = os.environ.get("TRITON_TEST_NUM_GPUS")
    if not requested:
        return

    visibility_variable = "HIP_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"
    visible = os.environ.get("TRITON_TEST_VISIBLE_GPUS", os.environ.get(visibility_variable))
    if visible:
        devices = [device.strip() for device in visible.split(",") if device.strip()]
    else:
        devices = [str(index) for index in range(int(requested))]

    for index, spec in enumerate(specs):
        spec.env[visibility_variable] = devices[index % int(requested)]


def _cache_phase_for_item(item):
    phase = os.environ.get("TRITON_CI_CACHE_PHASE", "unclassified")
    root = os.path.abspath(str(item.config.rootpath))
    path = os.path.relpath(os.path.abspath(str(item.path)), root)
    for rule in item.config.getoption("--warmup-phase"):
        prefix, separator, configured_phase = rule.rpartition("=")
        if not separator or not prefix or not configured_phase:
            raise pytest.UsageError(f"invalid --warmup-phase {rule!r}; expected PATH=PHASE")
        prefix = os.path.normpath(prefix)
        if path == prefix or path.startswith(prefix + os.sep):
            phase = configured_phase
    return phase


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--warmup-only"):
        return

    selected = []
    deselected = []
    target = None
    capability = None
    for item in items:
        marker = item.get_closest_marker("enable_warmup")
        excluded = item.get_closest_marker("disable_warmup")
        if marker is None or excluded is not None:
            deselected.append(item)
            continue
        minimum = marker.kwargs.get("min_capability")
        if minimum is not None:
            if target is None:
                target = triton.runtime.driver.active.get_current_target()
            if target.backend == "cuda":
                if capability is None:
                    capability = torch.cuda.get_device_capability()[0]
                if capability < minimum:
                    deselected.append(item)
                    continue
        selected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    selected.sort(key=lambda item: item.get_closest_marker("enable_warmup").kwargs.get("priority", 0), reverse=True)
    capture_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    items[:] = [item for worker in range(capture_workers) for item in selected[worker::capture_workers]]


@pytest.fixture(scope="session", autouse=True)
def compile_warmup(request):
    if not request.config.getoption("--warmup-only"):
        yield
        return

    directory = os.environ.get("TRITON_CI_COMPILE_TRACE_DIR")
    phase = os.environ.get("TRITON_CI_CACHE_PHASE", "warmup-unit")
    workers = request.config.getoption("--warmup-workers")
    with process_pool_compile_warmup(workers=workers, directory=directory, phase=phase) as dispatcher:
        request.config._triton_warmup_dispatcher = dispatcher
        try:
            yield
        finally:
            del request.config._triton_warmup_dispatcher


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    directory = os.environ.get("TRITON_CI_COMPILE_TRACE_DIR")
    phase = _cache_phase_for_item(item)
    is_warmed = (item.get_closest_marker("enable_warmup") is not None
                 and item.get_closest_marker("disable_warmup") is None)
    previous_listener = triton.knobs.compilation.listener
    if directory:
        triton.knobs.compilation.listener = CompilationTrace(directory, phase, item.nodeid)
        if not item.config.getoption("--warmup-only") and is_warmed:
            path = os.path.join(directory, f"{phase}-{os.getpid()}.tests")
            with open(path, "a", encoding="utf-8") as output:
                output.write(json.dumps({"phase": phase, "test": item.nodeid}, sort_keys=True) + "\n")

    if is_warmed:
        # Capture whether gen_native_code had an instance override at all, not just its
        # resolved value.
        previous_gen_native_code = triton.knobs.intel.__dict__.get("gen_native_code", _NO_OVERRIDE)
        triton.knobs.intel.gen_native_code = _AMBIENT_GEN_NATIVE_CODE

    dispatcher = getattr(item.config, "_triton_warmup_dispatcher", None)
    if dispatcher is not None:
        previous_test = dispatcher.current_test
        previous_phase = dispatcher.current_phase
        dispatcher.current_test = item.nodeid
        dispatcher.current_phase = phase

    try:
        result = yield
        if dispatcher is not None:
            dispatcher.record_test(item.nodeid, phase)
        return result
    finally:
        if dispatcher is not None:
            dispatcher.current_test = previous_test
            dispatcher.current_phase = previous_phase
        if is_warmed:
            if previous_gen_native_code is _NO_OVERRIDE:
                del triton.knobs.intel.gen_native_code
            else:
                triton.knobs.intel.gen_native_code = previous_gen_native_code
        triton.knobs.compilation.listener = previous_listener


def summarize_compile_trace(directory):
    records = []
    attempted_tests = {}
    if os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if name.endswith(".jsonl"):
                with open(path, encoding="utf-8") as source:
                    records.extend(json.loads(line) for line in source if line.strip())
            elif name.endswith(".tests"):
                with open(path, encoding="utf-8") as source:
                    for line in source:
                        if line.strip():
                            attempted = json.loads(line)
                            attempted_tests.setdefault(attempted["phase"], set()).add(attempted["test"])

    records_by_phase = {}
    for record in records:
        records_by_phase.setdefault(record["phase"], []).append(record)

    warmup_records = [record for record in records if record["phase"].startswith("warmup-")]
    all_warmed_hashes = {record["hash"] for record in warmup_records}
    all_warmed_entries = {(record["cache_dir"], record["hash"]) for record in warmup_records}
    all_warmed_tests = {record["test"] for record in warmup_records if record.get("test") is not None}
    for name, tests in attempted_tests.items():
        if name.startswith("warmup-"):
            all_warmed_tests.update(tests)

    runtime_records = [record for record in records if not record["phase"].startswith("warmup-")]
    globally_used_hashes = {
        record["hash"]
        for record in runtime_records
        if record["cache_hit"] and (record["cache_dir"], record["hash"]) in all_warmed_entries
    }
    summaries = {}
    phase_names = set(records_by_phase) | set(attempted_tests)
    phase_names.update(name.removeprefix("warmup-") for name in tuple(phase_names) if name.startswith("warmup-"))
    for name in sorted(phase_names):
        events = records_by_phase.get(name, [])
        misses = [record for record in events if not record["cache_hit"]]
        is_warmup_phase = name.startswith("warmup-")
        matching = [] if is_warmup_phase else records_by_phase.get(f"warmup-{name}", [])
        warmed_hashes = {record["hash"] for record in matching}
        warmed_tests = {record["test"] for record in matching if record.get("test") is not None}
        if not is_warmup_phase:
            warmed_tests.update(attempted_tests.get(f"warmup-{name}", set()))
        warmed_test_events = [] if is_warmup_phase else [
            record for record in events if record.get("test") in warmed_tests
        ]
        warmed_test_hits = [
            record for record in warmed_test_events
            if record["cache_hit"] and (record["cache_dir"], record["hash"]) in all_warmed_entries
        ]
        incomplete_tests = {
            record["test"]
            for record in warmed_test_events
            if not record["cache_hit"] or (record["cache_dir"], record["hash"]) not in all_warmed_entries
        }
        runtime_tests = {record.get("test") for record in events} | attempted_tests.get(name, set())
        missing_tests = warmed_tests - runtime_tests if not is_warmup_phase else set()
        runtime_warmed_entries = set() if is_warmup_phase else all_warmed_entries
        warmed_events = [record for record in events if (record["cache_dir"], record["hash"]) in runtime_warmed_entries]
        warmed_hits = sum(record["cache_hit"] for record in warmed_events)
        summaries[name] = {
            "events": len(events),
            "disk_hits": sum(record["cache_hit"] for record in events),
            "disk_misses": len(misses),
            "warmed_hits": warmed_hits,
            "warmed_misses": len(warmed_events) - warmed_hits,
            "warmed_test_events": len(warmed_test_events),
            "warmed_test_hits": len(warmed_test_hits),
            "warmed_test_misses": len(warmed_test_events) - len(warmed_test_hits),
            "incomplete_warmed_test_count": len(incomplete_tests),
            "incomplete_warmed_tests": sorted(incomplete_tests)[:20],
            "missing_warmed_test_count": len(missing_tests),
            "missing_warmed_tests": sorted(missing_tests)[:20],
            "unused_warmup_hashes": len(warmed_hashes - globally_used_hashes),
            "compile_seconds": round(sum(record["duration_us"] for record in misses) / 1_000_000, 3),
        }

    return {
        "phases": summaries,
        "warmup_hashes": len(all_warmed_hashes),
        "warmup_tests": len(all_warmed_tests),
        "unused_warmup_hashes": len(all_warmed_hashes - globally_used_hashes),
    }


def _require_complete_warmup(report):
    runtime = {name: summary for name, summary in report["phases"].items() if not name.startswith("warmup-")}
    if not runtime or not any(summary["warmed_test_events"] for summary in runtime.values()):
        raise SystemExit("warmup did not produce any compiler events in warmed runtime tests")

    incomplete = {
        name: summary["incomplete_warmed_tests"]
        for name, summary in runtime.items()
        if summary["warmed_test_misses"]
    }
    if incomplete:
        raise SystemExit(f"warmed runtime tests were not complete cache hits: {json.dumps(incomplete, sort_keys=True)}")

    missing = {
        name: summary["missing_warmed_tests"]
        for name, summary in runtime.items()
        if summary["missing_warmed_test_count"]
    }
    if missing:
        raise SystemExit(f"marked warmup tests were not executed: {json.dumps(missing, sort_keys=True)}")

    if report.get("unused_warmup_hashes", 0):
        raise SystemExit(f"warmup produced {report['unused_warmup_hashes']} unused specializations")
