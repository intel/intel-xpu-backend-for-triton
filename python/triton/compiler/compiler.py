from __future__ import annotations
import hashlib
import json
from .._C.libtriton import get_cache_invalidating_env_vars, ir, llvm
from ..backends import backends
from ..backends.compiler import Language
from ..backends.compiler import BaseBackend, GPUTarget
from .. import __version__, knobs
from ..runtime.autotuner import OutOfResources
from ..runtime.cache import get_cache_manager, get_dump_manager, get_override_manager, get_cache_key, triton_key
from ..runtime.driver import driver
from ..tools.disasm import get_sass, get_spvdis
from pathlib import Path
import re
import functools
import os
import time
import copy

# - ^\s*tt\.func\s+ : match the start of the string, any leading whitespace, the keyword func,
#    and any following whitespace
# - (public\s+)? : optionally match the keyword public and any following whitespace
# - (@\w+) : match an @ symbol followed by one or more word characters
#   (letters, digits, or underscores), and capture it as group 1 (the function name)
# - (\((?:%\w+: \S+(?: \{\S+ = \S+ : \S+\})?(?:, )?)*\)) : match a pair of parentheses enclosing
#   zero or more arguments separated by commas, and capture it as group 2 (the argument list)
# - (attributes \{[\S\s]+\})? : optionally match attributes enclosed in braces and capture it as group 3
ptx_prototype_pattern = r"\.(?:visible|extern)\s+\.(?:entry|func)\s+(\w+)\s*\(([^)]*)\)"
prototype_pattern = {
    "ptx": ptx_prototype_pattern,
}

ptx_arg_type_pattern = r"\.param\s+\.(\w+)"
arg_type_pattern = {
    "ptx": ptx_arg_type_pattern,
}


def convert_type_repr(x):
    # Currently we only capture the pointer type and assume the pointer is on global memory.
    # TODO: Capture and support shared memory space
    match = re.search(r'!tt\.ptr<([^,]+)', x)
    tma = re.search(r'tt.nv_tma_desc = 1', x)
    if tma is not None:
        return 'nvTmaDesc'
    x = re.sub(r' {[^}]+}', '', x)
    if match is not None:
        return '*' + convert_type_repr(match.group(1))
    return x


class ASTSource:

    def __init__(self, fn, signature, constexprs=None, attrs=None) -> None:
        self.fn = fn
        self.language = Language.TRITON
        self.ext = "ttir"
        self.name = fn.__name__
        self.signature = signature
        self.constants = dict()
        if constexprs is not None:
            for k, v in constexprs.items():
                k = (fn.arg_names.index(k), ) if isinstance(k, str) else k
                assert isinstance(k, tuple)
                self.constants[k] = v
        self.attrs = attrs or dict()
        for k in self.signature.keys():
            if not isinstance(k, str):
                raise TypeError("Signature keys must be string")

    def hash(self):
        sorted_sig = [v for k, v in sorted(self.signature.items())]
        get_key = lambda x: x.cache_key if hasattr(x, 'cache_key') else str(x)
        constants_key = '-'.join([get_key(v) for k, v in sorted(self.constants.items())])
        key = f"{self.fn.cache_key}-{str(self.attrs)}-{sorted_sig}-{constants_key}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def make_ir(self, target: GPUTarget, options, codegen_fns, module_map, context):
        from .code_generator import ast_to_ttir
        return ast_to_ttir(self.fn, self, context=context, options=options, codegen_fns=codegen_fns,
                           module_map=module_map)

    def parse_options(self):
        return dict()


class IRSource:

    def __init__(self, path, context, backend):
        self.path = path
        path = Path(path)
        self.ext = path.suffix[1:]
        self.language = Language.GLUON if self.ext == "glir" else Language.TRITON
        self.src = path.read_text()
        ir.load_dialects(context)
        backend.load_dialects(context)

        # We don't have a easy-to-use PTX parser that we can use, so keep that regex for now.
        # TODO - replace with a proper parser
        if self.ext == "ptx":
            match = re.search(prototype_pattern[self.ext], self.src, re.MULTILINE)
            self.name = match.group(1)
            signature = match.group(2)
            types = re.findall(arg_type_pattern[self.ext], signature)
            self.signature = {k: convert_type_repr(ty) for k, ty in enumerate(types)}
        else:
            self.module = ir.parse_mlir_module(self.path, context)
            fn_name = self.module.get_entry_func_name()
            self.name = "@" + fn_name
            funcOp = self.module.get_function(fn_name)
            func_ty = self.module.get_function_signature(funcOp)
            self.signature = {k: ty for k, ty in enumerate(func_ty)}

    def hash(self):
        return hashlib.sha256(f"{self.ext}-{self.src}".encode("utf-8")).hexdigest()

    def make_ir(self, target: GPUTarget, options, codegen_fns, module_map, context):
        self.module.context = context
        return self.module

    def parse_options(self):
        if self.ext in ("glir", "ttgir"):
            num_warps = self.module.get_int_attr("ttg.num-warps")
            assert num_warps is not None, "Unable to parse ttg.num-warps attribute"
            options = {'num_warps': num_warps}
            num_ctas = self.module.get_int_attr("ttg.num-ctas")
            if num_ctas is not None:
                options['num_ctas'] = num_ctas
            return options
        return dict()


@functools.lru_cache()
def max_shared_mem(device):
    return driver.active.utils.get_device_properties(device)["max_shared_mem"]


def parse(full_name, ext, context):
    if ext in ("ttir", "glir", "ttgir"):
        module = ir.parse_mlir_module(full_name, context)
        module.context = context
        return module
    if ext == "llir" or ext == "ptx" or ext == "amdgcn":
        return Path(full_name).read_text()
    if ext == "cubin" or ext == "hsaco" or ext == "zebin":
        return Path(full_name).read_bytes()
    if ext == "spv":
        return Path(full_name).read_bytes()


def read_file(full_name, ext):
    if ext in ["cubin", "hsaco", "spv", "zebin"]:
        return Path(full_name).read_bytes()
    else:
        return Path(full_name).read_text()


def filter_traceback(e: BaseException):
    """
    Removes code_generator.py and related files from tracebacks.

    These are uninteresting to the user -- "just show me *my* code!"
    """
    if knobs.compilation.front_end_debugging:
        return

    if e.__cause__ is not None:
        filter_traceback(e.__cause__)
    if e.__context__ is not None:
        filter_traceback(e.__context__)

    # If a user has a file that matches one of these, they're out of luck.
    BAD_FILES = [
        "/triton/compiler/code_generator.py",
        "/ast.py",
    ]
    BAD_FILES = [bad_file.replace("/", os.sep) for bad_file in BAD_FILES]

    tb = e.__traceback__
    frames = []
    while tb is not None:
        if not any(f for f in BAD_FILES if tb.tb_frame.f_code.co_filename.endswith(f)):
            frames.append(tb)
        tb = tb.tb_next

    for (cur_frame, next_frame) in zip(frames, frames[1:]):
        cur_frame.tb_next = next_frame

    if not frames:
        e.__traceback__ = None
    else:
        frames[-1].tb_next = None
        e.__traceback__ = frames[0]


class CompileTimer:

    def __init__(self) -> None:
        # #5665:
        #   - time.time() ticks every 15.6ms on Windows
        #   - store_results returns ~us, so every value below 15600us will not be counted.
        #   - perf_counter_ns ticks every ~100ns, fine enough to see us-scale durations.
        self.start: int = time.perf_counter_ns()
        self.ir_initialization_end: int | None = None
        self.lowering_stage_ends: list[tuple[str, int]] = []
        self.store_results_end: int | None = None

    def finished_ir_initialization(self) -> None:
        self.ir_initialization_end = time.perf_counter_ns()

    def stage_finished(self, stage_name: str) -> None:
        self.lowering_stage_ends.append((stage_name, time.perf_counter_ns()))

    def end(self) -> knobs.CompileTimes:
        timestamp = time.perf_counter_ns()
        if self.ir_initialization_end is None:
            self.ir_initialization_end = timestamp
        else:
            self.store_results_end = timestamp

        def delta(start: int, end: int | None) -> int:
            if end is None:
                return 0
            return (end - start) // 1000

        lowering_stage_durations = []
        stage_start = self.ir_initialization_end
        for stage_name, stage_end in self.lowering_stage_ends:
            lowering_stage_durations.append((stage_name, delta(stage_start, stage_end)))
            stage_start = stage_end

        return knobs.CompileTimes(
            ir_initialization=delta(self.start, self.ir_initialization_end),
            lowering_stages=lowering_stage_durations,
            store_results=delta(stage_start, self.store_results_end),
        )


def _llvm_kernel_prototype(module: str, name: str) -> str:
    entry = re.escape(name)
    pattern = rf"(?m)^\s*define\s+([^\n]*\bspir_kernel\b[^\n]*?)@{entry}\s*\("
    match = re.search(pattern, module)
    if not match:
        raise ValueError("LLVM IR must retain the cached spir_kernel entry point")
    start = match.end()
    depth = 1
    for pos in range(start, len(module)):
        if module[pos] == "(":
            depth += 1
        elif module[pos] == ")":
            depth -= 1
            if depth == 0:
                return " ".join((match.group(1) + module[start:pos]).split())
    raise ValueError("Unterminated LLVM kernel signature")


def _validate_replay_zebin(data: bytes, name: str) -> None:
    import io
    from elftools.common.exceptions import ELFError
    from elftools.elf.elffile import ELFFile

    try:
        elf = ELFFile(io.BytesIO(data))
        if elf.header["e_type"] != "ET_REL" or elf.header["e_machine"] != "EM_INTEL205":
            raise ValueError("Replay Zebin must be an Intel GPU relocatable ELF")
        text = elf.get_section_by_name(f".text.{name}")
        info = elf.get_section_by_name(".ze_info")
        if text is None or not text.data_size or info is None or not info.data_size:
            raise ValueError(f"Replay Zebin must contain nonempty .text.{name} and .ze_info sections")
    except (ELFError, OSError) as exc:
        raise ValueError(f"Invalid replay Zebin: {exc}") from exc


def _replay_target_matches(cached: GPUTarget, target: GPUTarget, ext: str) -> bool:
    if cached == target:
        return True
    if (ext != "zebin" or cached.backend != "xpu" or target.backend != "xpu" or cached.warp_size != target.warp_size
            or not isinstance(cached.arch, dict) or not isinstance(target.arch, dict)):
        return False
    required = ("architecture", "device_id", "driver_version")
    return all(key in cached.arch and key in target.arch
               for key in required) and all(key in target.arch and target.arch[key] == value
                                            for key, value in cached.arch.items())


def _compile_cached_ir(path, target, options, env_vars, cache_metadata, *, launch_src=None):
    compilation_listener = knobs.compilation.listener
    if compilation_listener:
        timer = CompileTimer()
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("Cached IR replay requires a file path")
    if options:
        raise ValueError("Cached IR replay uses the original compilation options")
    if knobs.compilation.override:
        raise ValueError("Cached IR replay cannot be combined with TRITON_KERNEL_OVERRIDE")

    path = Path(path)
    ext = path.suffix[1:]
    supported = ("ttir", "ttgir", "glir", "llir", "ptx", "amdgcn", "spv", "cubin", "hsaco", "zebin")
    if ext not in supported:
        raise ValueError(f"Unsupported replay stage {path.suffix!r}; expected one of {', '.join(supported)}")
    data = path.read_bytes()
    metadata_path = Path(cache_metadata) if cache_metadata is not None else path.with_suffix(".json")
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    if metadata.get("ir_override"):
        raise ValueError("Cached IR replay cannot be combined with an ir_override compilation option")
    cached_target = GPUTarget(**metadata["target"])
    if target is None:
        target = driver.active.get_current_target()
    if not _replay_target_matches(cached_target, target, ext):
        raise ValueError("Replay target does not match the cached compilation target")
    backend = make_backend(target)
    context = ir.context()
    source_path = metadata_path.with_suffix(".source")
    if not source_path.is_file():
        raise FileNotFoundError(f"Cached source required for replay is missing: {source_path}")
    cached_source = IRSource(str(source_path), context, backend)
    source_bytes = source_path.read_bytes()
    if cached_source.name.lstrip("@") != metadata["name"]:
        raise ValueError("Cached source entry point does not match cached metadata")
    if launch_src is None:
        if any(not (ty.startswith("*") or re.fullmatch(r"[iuf][0-9]+|bf16", ty))
               for ty in cached_source.signature.values()):
            raise ValueError("Direct replay only supports scalar and pointer arguments from cached source")
        launch_src = cached_source
        if metadata_path.with_suffix(".glir").is_file():
            launch_src.language = Language.GLUON

    compile_options = backend.parse_options(metadata)
    stages = {}
    backend.add_stages(stages, compile_options, launch_src.language)
    native_replay = ext == "zebin" and target.backend == "xpu"
    if ext == "zebin" and not native_replay:
        raise ValueError("Zebin replay requires an Intel XPU target")
    if native_replay:
        _validate_replay_zebin(data, metadata["name"])
    elif ext not in stages:
        raise ValueError(f"Replay stage .{ext} is not available in the {target.backend} pipeline")
    original_llir = b""
    if ext == "llir" and target.backend == "xpu":
        original_llir = metadata_path.with_suffix(".llir").read_bytes()
        edited_text = data.decode("utf-8")
        original_text = original_llir.decode("utf-8")
        if _llvm_kernel_prototype(edited_text,
                                  metadata["name"]) != _llvm_kernel_prototype(original_text, metadata["name"]):
            raise ValueError("Edited LLVM IR kernel prototype differs from the cached LLVM IR")
        if len(re.findall(r"(?m)^\s*define\s+[^\n]*\bspir_kernel\b", edited_text)) != 1:
            raise ValueError("Edited LLVM IR must contain exactly one spir_kernel")
    env_vars = get_cache_invalidating_env_vars() if env_vars is None else env_vars
    key = hashlib.sha256()
    for item in (b"cached-ir-replay-v1", ext.encode(), data, metadata_bytes, source_bytes, original_llir,
                 backend.hash().encode(), compile_options.hash().encode(), triton_key().encode(),
                 json.dumps(env_vars, sort_keys=True).encode(), json.dumps(vars(target), sort_keys=True).encode()):
        key.update(len(item).to_bytes(8, "little"))
        key.update(item)
    if knobs.runtime.add_stages_inspection_hook is not None:
        inspection_key, _ = knobs.runtime.add_stages_inspection_hook()
        key.update(inspection_key.encode())
    hash = key.hexdigest()
    manager = get_cache_manager(hash)
    file_name = metadata_path.stem
    metadata_filename = f"{file_name}.json"
    group = manager.get_group(metadata_filename) or {}
    if not knobs.compilation.always_compile and metadata_filename in group:
        kernel = CompiledKernel(launch_src, group, hash)
        if compilation_listener:
            compilation_listener(src=launch_src, metadata=kernel.metadata._asdict(), metadata_group=group,
                                 times=timer.end(), cache_hit=True)
        return kernel

    metadata["hash"] = hash
    metadata["target"] = target
    metadata["cache_dir"] = manager.cache_dir
    metadata["triton_version"] = __version__
    metadata["replay_ir"] = {"stage": ext, "sha256": hashlib.sha256(data).hexdigest()}
    if native_replay:
        metadata["binary_ext"] = "zebin"
        metadata["generate_native_code"] = True
    source_filename = f"{file_name}.source"
    group[source_filename] = manager.put(source_bytes, source_filename)
    ir_filename = f"{file_name}.{ext}"
    ir_path = manager.put(data, ir_filename)
    group[ir_filename] = ir_path
    module = parse(ir_path, ext, context)
    if ext in ("ttir", "ttgir", "glir"):
        name = module.get_entry_func_name()
        signature = module.get_function_signature(module.get_function(name))
        if name != metadata["name"] or list(signature) != list(cached_source.signature.values()):
            raise ValueError("Edited IR entry point or argument signature differs from cached source")
    elif ext == "llir":
        llvm.verify_llvm_ir(ir_path)

    if compilation_listener:
        timer.finished_ir_initialization()
    expected_name = metadata["name"]
    remaining_stages = [] if native_replay else list(stages.items())[list(stages).index(ext) + 1:]
    for next_ext, compile_ir in remaining_stages:
        module = compile_ir(module, metadata)
        if metadata["name"] != expected_name:
            raise ValueError("Edited IR changed the cached kernel entry point")
        filename = f"{file_name}.{next_ext}"
        if not knobs.compilation.store_binary_only or next_ext in ("cubin", "hsaco", "zebin", "spv"):
            group[filename] = manager.put(module, filename)
        if compilation_listener:
            timer.stage_finished(next_ext)
    group[metadata_filename] = manager.put(json.dumps(metadata, default=vars), metadata_filename, binary=False)
    manager.put_group(metadata_filename, group)
    if compilation_listener:
        compilation_listener(src=launch_src, metadata=metadata, metadata_group=group, times=timer.end(),
                             cache_hit=False)
    return CompiledKernel(launch_src, group, hash)


def compile(src, target=None, options=None, _env_vars=None, *, cache_metadata=None):
    if cache_metadata is not None or (isinstance(src, (str, os.PathLike)) and Path(src).suffix in (".llir", ".zebin")):
        return _compile_cached_ir(src, target, options, _env_vars, cache_metadata)
    compilation_listener = knobs.compilation.listener
    if compilation_listener:
        timer = CompileTimer()

    if target is None:
        target = driver.active.get_current_target()
    assert isinstance(target, GPUTarget), "target must be of GPUTarget type"
    backend = make_backend(target)
    ir_source = not isinstance(src, ASTSource)
    # create backend
    if ir_source:
        assert isinstance(src, str), "source must be either AST or a filepath"
        context = ir.context()
        src = IRSource(src, context, backend)

    extra_options = src.parse_options()
    options = backend.parse_options(dict(options or dict(), **extra_options))
    # create cache manager
    env_vars = get_cache_invalidating_env_vars() if _env_vars is None else _env_vars
    key = get_cache_key(src, backend, options, env_vars=env_vars)
    if knobs.runtime.add_stages_inspection_hook is not None:
        inspect_stages_key, inspect_stages_hash = knobs.runtime.add_stages_inspection_hook()
        key += inspect_stages_key
    hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    fn_cache_manager = get_cache_manager(hash)
    # For dumping/overriding only hash the source as we want it to be independent of triton
    # core changes to make it easier to track kernels by hash.
    enable_override = knobs.compilation.override
    enable_ir_dump = knobs.compilation.dump_ir
    store_only_binary = knobs.compilation.store_binary_only
    fn_override_manager = get_override_manager(src.hash()) if enable_override else None
    fn_dump_manager = get_dump_manager(src.hash()) if enable_ir_dump else None
    # Pre-truncate the file name here to avoid hitting the 255 character limit on common platforms.
    # The final file name in the cache will have a format of f"{filename}.{ext}.tmp.pid_{pid}_{uuid}".
    # A PID string can be 5-character long. A UUID string has typically 36 characters. Let's truncate
    # the file name to 150 characters to be safe.
    file_name = src.name[:150]
    metadata_filename = f"{file_name}.json"
    metadata_group = fn_cache_manager.get_group(metadata_filename) or {}
    metadata_path = metadata_group.get(metadata_filename)
    always_compile = knobs.compilation.always_compile
    replay_stage = os.environ.get("TRITON_USE_CACHED_LLIR")
    replay_path = os.environ.get("TRITON_CACHED_IR_PATH")
    replay_kernel = os.environ.get("TRITON_CACHED_IR_KERNEL")
    replay_hash = os.environ.get("TRITON_CACHED_IR_HASH")
    if replay_path and not replay_kernel:
        raise ValueError("TRITON_CACHED_IR_PATH requires TRITON_CACHED_IR_KERNEL")
    if replay_path and not replay_hash:
        raise ValueError("TRITON_CACHED_IR_PATH requires TRITON_CACHED_IR_HASH to select a specialization")
    if ((replay_stage is not None or replay_path) and (not replay_kernel or replay_kernel == src.name.lstrip("@"))
            and (not replay_hash or replay_hash == hash)):
        if metadata_path is None:
            raise RuntimeError(f"No cached compilation for {src.name}; run it normally before replaying IR")
        if replay_path:
            path = Path(replay_path)
            if replay_stage and path.suffix != replay_stage:
                raise ValueError(f"Replay file {path} does not match stage {replay_stage}")
        else:
            if not replay_stage or not replay_stage.startswith("."):
                raise ValueError("TRITON_USE_CACHED_LLIR must be a stage extension such as .llir")
            matches = [Path(path) for name, path in metadata_group.items() if Path(name).suffix == replay_stage]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one cached {replay_stage} file for {src.name}, found {len(matches)}")
            path = matches[0]
        kernel = _compile_cached_ir(str(path), target, None, _env_vars, metadata_path, launch_src=src)
        print(f"Replaying {src.name} specialization {hash} from {path}", flush=True)
        return kernel
    if not always_compile and metadata_path is not None:
        # cache hit!
        res = CompiledKernel(src, metadata_group, hash)
        if compilation_listener:
            compilation_listener(
                src=src,
                metadata=res.metadata._asdict(),
                metadata_group=metadata_group,
                times=timer.end(),
                cache_hit=True,
            )
        return res

    # initialize metadata
    metadata = {
        "hash": hash,
        "target": target,
        **options.__dict__,
        **env_vars,
    }

    metadata["cache_dir"] = fn_cache_manager.cache_dir
    metadata["triton_version"] = __version__
    # run compilation pipeline  and populate metadata
    stages = dict()
    backend.add_stages(stages, options, src.language)
    first_stage = list(stages.keys()).index(src.ext)
    # when the source is an IR file, don't apply the passes related to this stage. This makes it easier to write IR level tests.
    if ir_source:
        first_stage += 1

    # For IRSource, we have already grabbed the context + called both
    # ir.load_dialects and backend.load_dialects.
    if not isinstance(src, IRSource):
        context = ir.context()
        ir.load_dialects(context)
        backend.load_dialects(context)

    codegen_fns = backend.get_codegen_implementation(options)
    module_map = backend.get_module_map()
    try:
        module = src.make_ir(target, options, codegen_fns, module_map, context)
    except Exception as e:
        filter_traceback(e)
        raise

    if ir_source:
        ir_filename = f"{file_name}.{src.ext}"
        metadata_group[ir_filename] = fn_cache_manager.put(module, ir_filename)
    else:
        ir_filename = f"{file_name}.source"
        metadata_group[ir_filename] = fn_cache_manager.put(module, ir_filename)

    use_ir_loc = knobs.compilation.use_ir_loc
    if ir_source and use_ir_loc:
        module.create_location_snapshot(src.path)
        print(f"Creating new locations for {src.path}")

    if compilation_listener:
        timer.finished_ir_initialization()
    for ext, compile_ir in list(stages.items())[first_stage:]:
        next_module = compile_ir(module, metadata)
        ir_filename = f"{file_name}.{ext}"
        if fn_override_manager is None:
            # Users can override kernels at scale by setting `ir_override` in autotune config
            # without TRITON_KERNEL_OVERRIDE
            if (ir_override := metadata.get("ir_override", None)) and ir_override.endswith(f".{ext}"):
                next_module = parse(ir_override, ext, context)
        elif full_name := fn_override_manager.get_file(ir_filename):
            print(f"\nOverriding kernel with file {full_name}")
            next_module = parse(full_name, ext, context)
        # If TRITON_STORE_BINARY_ONLY is 1, only store cubin/hsaco/json
        if (not store_only_binary) or (ext in ("cubin", "hsaco", "zebin", "json", "spv")):
            metadata_group[ir_filename] = fn_cache_manager.put(next_module, ir_filename)
        if fn_dump_manager is not None:
            fn_dump_manager.put(next_module, ir_filename)
            if ext == "cubin":
                sass = get_sass(next_module)
                fn_dump_manager.put(sass, file_name + ".sass")
        # use an env variable to parse ir from file
        if use_ir_loc == ext:
            ir_full_name = fn_cache_manager.get_file(ir_filename)
            next_module.create_location_snapshot(ir_full_name)
            print(f"Creating new locations for {ir_full_name}")
        module = next_module
        if compilation_listener:
            timer.stage_finished(ext)
    # write-back metadata
    metadata_group[metadata_filename] = fn_cache_manager.put(json.dumps(metadata, default=vars), metadata_filename,
                                                             binary=False)
    fn_cache_manager.put_group(metadata_filename, metadata_group)

    # notify any listener
    if compilation_listener:
        compilation_listener(src=src, metadata=metadata, metadata_group=metadata_group, times=timer.end(),
                             cache_hit=False)
    # return handle to compiled kernel
    return CompiledKernel(src, metadata_group, hash)


def make_backend(target: GPUTarget) -> BaseBackend:
    actives = [x.compiler for x in backends.values() if x.compiler.supports_target(target)]
    if len(actives) != 1:
        raise RuntimeError(
            f"{len(actives)} compatible backends for target ({target.backend}) ({actives}). There should only be one.")
    return actives[0](target)


class LazyDict:

    def __init__(self, data):
        self.data = data
        self.extras = []

    def get(self):
        for func, args in self.extras:
            self.data = self.data | func(*args)
        self.extras.clear()
        return self.data

    def add(self, func, args):
        self.extras.append((func, args))


class AsmDict(dict):

    def __missing__(self, key):

        if key == "sass":
            value = get_sass(self["cubin"])
        elif key == "spvdis":
            value = get_spvdis(self["spv"])
        else:
            raise KeyError("Unknown key: '%s'" % key)

        self[key] = value
        return value


def _raise_error(err, *args, **kwargs):
    raise copy.deepcopy(err)


class CompiledKernel:

    def __init__(self, src, metadata_group, hash):
        from collections import namedtuple
        metadata_path = next((Path(p) for c, p in metadata_group.items() if c.endswith(".json")))
        metadata = json.loads(metadata_path.read_text())
        # JSON serialization dumps the target as a dict. Restore it to a GPUTarget.
        target = metadata['target']
        metadata['target'] = GPUTarget(target['backend'], target['arch'], target['warp_size'])
        KernelMetadata = namedtuple('KernelMetadata', sorted(list(metadata.keys())))
        self.metadata = KernelMetadata(**metadata)
        backend = make_backend(self.metadata.target)
        self.packed_metadata = backend.pack_metadata(self.metadata)
        self.src = src
        self.hash = hash
        self.name = self.metadata.name
        # stores the text of each level of IR that was generated during compilation
        asm_files = [Path(p) for c, p in metadata_group.items() if not c.endswith(".json")]

        self.asm = AsmDict({file.suffix[1:]: read_file(file, file.suffix[1:]) for file in asm_files})
        binary_ext = metadata.get("binary_ext", backend.binary_ext)
        self.metadata_group = metadata_group
        self.kernel = self.asm[binary_ext]
        # binaries are lazily initialized
        # because it involves doing runtime things
        # (e.g., checking amount of shared memory on current device)
        self.module = None
        self._module_pid = None
        self.function = None
        self._run = None

    def __del__(self):

        # Forked children inherit module handles that are still owned by the
        # parent's GPU runtime and must not unload them.
        if self.module is not None and self._module_pid == os.getpid():
            if knobs.runtime.kernel_unload_hook is not None:
                knobs.runtime.kernel_unload_hook(self.module, self.function, self.name, self.metadata_group, self.hash)

            driver.active.utils.unload_module(self.module)
            self.module = None
            self._module_pid = None

    def _init_handles(self):
        if self.module is not None:
            return

        def raise_(err):
            # clone the exception object so that the one saved in the closure
            # of the partial function below doesn't get assigned a stack trace
            # after the subsequent raise. otherwise, the CompiledKernel instance
            # saved in the (global) kernel cache will keep references to all the
            # locals in the traceback via the exception instance in the closure.
            cloned_err = copy.deepcopy(err)
            self._run = functools.partial(_raise_error, cloned_err)
            raise err

        device = driver.active.get_current_device()
        # create launcher
        self._run = driver.active.launcher_cls(self.src, self.metadata)
        # Backends may reserve additional shared memory at launch time.
        shared = getattr(self._run, "shared", self.metadata.shared)
        # not enough shared memory to run the kernel
        max_shared = max_shared_mem(device)
        if shared > max_shared:
            raise_(OutOfResources(shared, max_shared, "shared memory"))
        if hasattr(self.metadata, "tmem_size") and self.metadata.tmem_size is not None:
            # Use blackwell max tmem size for now, this should be moved in device properties
            max_tmem_size = 512  # tmem size in number of columns
            if self.metadata.target.arch == 107:
                max_tmem_size = 576
            if self.metadata.tmem_size > max_tmem_size:
                raise_(OutOfResources(self.metadata.tmem_size, max_tmem_size, "tensor memory"))
        if knobs.runtime.kernel_load_start_hook is not None:
            knobs.runtime.kernel_load_start_hook(self.module, self.function, self.name, self.metadata_group, self.hash)
        # TODO: n_regs, n_spills should be metadata generated when calling `ptxas`
        # `build_flags`/`generate_native_code`/`max_grf_mode` are Intel/XPU-specific metadata fields.
        # Backends that don't define them (e.g. NVIDIA/CUDA) use the plain load_binary signature.
        if hasattr(self.metadata, "build_flags"):
            max_grf_mode = getattr(self.metadata, "max_grf_mode", None)
            # Metadata without max_grf_mode implies a "cri" target retries at 512 GRFs.
            legacy_arch = getattr(self.metadata.target, "arch", None)
            if max_grf_mode is None and isinstance(legacy_arch, dict) and legacy_arch.get("arch") == "cri":
                max_grf_mode = "512"
            self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = driver.active.utils.load_binary(
                self.name, self.kernel, shared, self.metadata.build_flags, not self.metadata.generate_native_code,
                device, max_grf_mode, getattr(self.metadata, "cooperation_forwarding", None))
            # PyTorch could use the updated build flags in load binary.
            if hasattr(driver.active.utils, "get_last_selected_build_flags"):
                new_build_flags = driver.active.utils.get_last_selected_build_flags()
                if new_build_flags != self.metadata.build_flags:
                    self.metadata = self.metadata._replace(build_flags=new_build_flags)
                    # self.packed_metadata is what actually gets launched (see
                    # __getitem__) and dumped for repro tooling (e.g.
                    # TritonKernelRunner) -- keep it in sync so both reflect the
                    # GRF mode load_binary actually settled on. `backend.pack_metadata`
                    # is a no-op for XPU, so just rebind the reference.
                    self.packed_metadata = self.metadata
        else:
            self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = driver.active.utils.load_binary(
                self.name, self.kernel, shared, device)
        self._module_pid = os.getpid()
        warp_size = self.metadata.warp_size
        if self.metadata.num_warps * warp_size > self.n_max_threads:
            raise_(OutOfResources(self.metadata.num_warps * warp_size, self.n_max_threads, "threads"))
        if knobs.runtime.kernel_load_end_hook is not None:
            knobs.runtime.kernel_load_end_hook(self.module, self.function, self.name, self.metadata_group, self.hash)

    @property
    def run(self):
        if self._run is None:
            self._init_handles()
        return self._run

    def launch_metadata(self, grid, stream, *args):
        if knobs.runtime.launch_enter_hook is None:
            return None
        self._init_handles()
        ret = LazyDict({"name": self.name, "function": self.function, "stream": stream})
        if not isinstance(self.src, ASTSource) or self.src.fn.launch_metadata is None:
            return ret
        arg_dict = {name: arg for name, arg in zip(self.src.fn.arg_names, args)}
        ret.add(self.src.fn.launch_metadata, (grid, self.metadata, arg_dict))
        return ret

    def __getitem__(self, grid):
        self._init_handles()

        def runner(*args, stream=None):
            if stream is None:
                device = driver.active.get_current_device()
                stream = driver.active.get_current_stream(device)
            launch_metadata = self.launch_metadata(grid, stream, *args)
            self.run(grid[0], grid[1], grid[2], stream, self.function, self.packed_metadata, launch_metadata,
                     knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *args)

        return runner
