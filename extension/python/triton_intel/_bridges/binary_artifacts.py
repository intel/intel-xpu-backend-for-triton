"""Bridge for binary artifacts other than `binary_ext`, and derived asm keys (#8263, #8533).

Tracking: intel/intel-xpu-backend-for-triton#8263 (not yet filed upstream).
Retire: when `BaseBackend` has `binary_exts` (the opening), `install()` skips `CompiledKernel` and
`AsmDict` wrapping; the `parse` fallback stays (it only acts where core's `parse` returns None).

Why. With native code (`generate_native_code`, which PyTorch Inductor requests on Linux by
default) the Intel backend produces two binaries, `.spv` and `.zebin`, and the kernel is the zebin.
Core's `CompiledKernel.__init__` reads every artifact except `backend.binary_ext` as text, so the
zebin fails with UnicodeDecodeError, and always loads `asm[binary_ext]`. `asm["spvdis"]` (the
SPIR-V disassembly, which the fork derives in core's `AsmDict`) does not exist either.

How. `AsmDict.__missing__` is wrapped so `asm["spvdis"]` derives from `asm["spv"]` without changing
`AsmDict`'s type (so `CompiledKernel.asm` stays picklable for Inductor compile workers).
`CompiledKernel.__init__` is wrapped so binary artifacts besides SPIR-V stay out of core's text
reader, are added as bytes afterwards, and `self.kernel` becomes `asm[metadata.binary_ext]`.
`triton.compiler.compiler.parse` is wrapped to read `.spv`/`.zebin` overrides as bytes where core's
`parse` returns `None`.

Not covered: `TRITON_STORE_BINARY_ONLY=1` makes `compile` store only `cubin`/`hsaco`/`json` (a tuple
inside `compile`), so the SPIR-V is never written; the bridge turns the resulting KeyError into an
error that says so. Needs the opening (`binary_exts` used there too).
"""
from __future__ import annotations

import functools
from pathlib import Path

_BINARY_EXTS = ("zebin", )  # besides the backend's binary_ext ("spv")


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
        return subprocess.check_output([knobs.intel.spirv_dis.path, path], encoding="utf-8", errors="replace")
    finally:
        os.remove(path)


def _core_has_opening() -> bool:
    from triton.backends.compiler import BaseBackend
    return hasattr(BaseBackend, "binary_exts")


def _install_parse(core_compiler) -> None:
    original_parse = core_compiler.parse

    @functools.wraps(original_parse)
    def parse(full_name, ext, context):
        res = original_parse(full_name, ext, context)
        if res is None and (ext == "spv" or ext in _BINARY_EXTS):
            return Path(full_name).read_bytes()
        return res

    core_compiler.parse = parse


def install() -> str:
    from triton.compiler import compiler as core_compiler
    _install_parse(core_compiler)
    if _core_has_opening():
        return "bridge (override only)"

    original_missing = core_compiler.AsmDict.__missing__

    @functools.wraps(original_missing)
    def __missing__(self, key):
        if key == "spvdis" and "spv" in self:
            value = _spvdis(self["spv"])
            self[key] = value
            return value
        return original_missing(self, key)

    core_compiler.AsmDict.__missing__ = __missing__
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
            return
        original_init(self, src, {c: p for c, p in metadata_group.items() if c not in binary}, hash)
        self.metadata_group = metadata_group
        for p in binary.values():
            self.asm[Path(p).suffix[1:]] = Path(p).read_bytes()
        self.kernel = self.asm[getattr(self.metadata, "binary_ext", "spv")]

    __init__._triton_intel_e20 = True
    core_compiler.CompiledKernel.__init__ = __init__
    return "bridge"
