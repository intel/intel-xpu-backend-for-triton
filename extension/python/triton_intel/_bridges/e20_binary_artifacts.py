"""Bridge for opening E20: binary artifacts other than `binary_ext`, and derived asm keys.

Tracking: intel/intel-xpu-backend-for-triton#8263 (not yet filed upstream).
Retire: when `BaseBackend` has `binary_exts` (the opening), `install()` does nothing.

Why. With native code (`generate_native_code`, which PyTorch Inductor requests on Linux by
default) the Intel backend produces two binaries, `.spv` and `.zebin`, and the kernel is the zebin.
Core's `CompiledKernel.__init__` reads every artifact except `backend.binary_ext` as text, so the
zebin fails with UnicodeDecodeError, and always loads `asm[binary_ext]`. `asm["spvdis"]` (the
SPIR-V disassembly, which the fork derives in core's `AsmDict`) does not exist either.

How. `CompiledKernel.__init__` is wrapped; for Intel kernels `asm` becomes an `AsmDict` subclass that
derives `spvdis`, and with native code the binary artifacts besides SPIR-V are kept out of core's text
reader and added as bytes afterwards, and the kernel becomes `asm[metadata.binary_ext]`.
That subclass stores nothing but the dict entries, so `CompiledKernel.asm` stays picklable (PyTorch
Inductor pickles it to its compile workers).

`TRITON_KERNEL_OVERRIDE`: core's `parse` reads only cubin/hsaco overrides as bytes and returns nothing
for `.spv`/`.zebin`; `compile` looks `parse` up in its module, so the bridge wraps it. Guarded on its own,
by asking core's `parse` for a `.spv` file: the opening as drafted (upstream/patches/apply_E20.py) does not
change `parse`.

Not covered: `TRITON_STORE_BINARY_ONLY=1` makes `compile` store only `cubin`/`hsaco`/`json` (a tuple
inside `compile`), so the SPIR-V is never written; the bridge turns the resulting KeyError into an
error that says so. Needs the opening (`binary_exts` used there too).
"""
from __future__ import annotations

import functools
from pathlib import Path

_BINARY_EXTS = ("zebin", )  # besides the backend's binary_ext ("spv")
_installed = False


@functools.lru_cache()
def _spvdis(spv: bytes) -> str:
    """SPIR-V disassembly, as the fork's triton.tools.disasm.get_spvdis."""
    import os
    import subprocess
    import tempfile
    from triton import knobs
    fd, path = tempfile.mkstemp()
    try:
        with open(fd, "wb") as f:
            f.write(spv)
        return subprocess.check_output([knobs.intel.spirv_dis.path, path], text=True)
    finally:
        os.remove(path)


def _core_has_opening() -> bool:
    from triton.backends.compiler import BaseBackend
    return hasattr(BaseBackend, "binary_exts")


def _core_parses_spv(core_compiler) -> bool:
    import os
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".spv")
    try:
        os.write(fd, b"\x03\x02\x23\x07")
        os.close(fd)
        return isinstance(core_compiler.parse(path, "spv", None), bytes)
    finally:
        os.unlink(path)


def _install_parse(core_compiler) -> bool:
    if _core_parses_spv(core_compiler):
        return False
    original_parse = core_compiler.parse

    @functools.wraps(original_parse)
    def parse(full_name, ext, context):
        if ext == "spv" or ext in _BINARY_EXTS:
            return Path(full_name).read_bytes()
        return original_parse(full_name, ext, context)

    core_compiler.parse = parse
    return True


def install() -> str:
    global _installed
    if _installed:
        return "installed"
    from triton.compiler import compiler as core_compiler
    parse_bridged = _install_parse(core_compiler)
    if _core_has_opening():
        _installed = parse_bridged
        return "bridge (override only)" if parse_bridged else "core"

    class IntelAsmDict(core_compiler.AsmDict):

        def __missing__(self, key):
            if key == "spvdis":
                value = _spvdis(self["spv"])
                self[key] = value
                return value
            return super().__missing__(key)

    IntelAsmDict.__module__ = __name__
    IntelAsmDict.__qualname__ = "IntelAsmDict"
    globals()["IntelAsmDict"] = IntelAsmDict
    original_init = core_compiler.CompiledKernel.__init__

    @functools.wraps(original_init)
    def __init__(self, src, metadata_group, hash):
        # only the Intel backend produces .zebin, so a group with one is an Intel kernel
        binary = {c: p for c, p in metadata_group.items() if Path(c).suffix[1:] in _BINARY_EXTS}
        if not binary:
            try:
                original_init(self, src, metadata_group, hash)
            except KeyError as e:
                from triton import knobs
                if knobs.compilation.store_binary_only and not any(c.endswith(".spv") for c in metadata_group):
                    raise RuntimeError("triton_intel: TRITON_STORE_BINARY_ONLY=1 is not supported with this Triton "
                                       "core: it does not store the XPU kernel's .spv (intel/intel-xpu-backend-for-"
                                       "triton#8263)") from e
                raise
            if self.metadata.target.backend == "xpu":
                self.asm = IntelAsmDict(self.asm)
            return
        original_init(self, src, {c: p for c, p in metadata_group.items() if c not in binary}, hash)
        self.metadata_group = metadata_group
        asm = IntelAsmDict(self.asm)
        for p in binary.values():
            asm[Path(p).suffix[1:]] = Path(p).read_bytes()
        self.asm = asm
        self.kernel = asm[getattr(self.metadata, "binary_ext", "spv")]

    __init__._triton_intel_e20 = True
    core_compiler.CompiledKernel.__init__ = __init__
    _installed = True
    return "bridge"
