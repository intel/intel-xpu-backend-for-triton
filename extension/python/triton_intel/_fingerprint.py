"""A cheap identity of a shared library build, for the check that core's libtriton is the one this package
was built against (`triton_intel._core_mismatch`).

Hashing libtriton (about 500 MB) costs about a second on every `import triton`. On ELF we read the
GNU build ID note in microseconds; on other formats (including Windows PE) we hash the file size plus
its first and last MiB.

Also a script: `python _fingerprint.py <library>` prints the identity (used by the build).
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys


def _elf_build_id(f) -> str | None:
    ident = f.read(16)
    if ident[:4] != b"\x7fELF":
        return None
    is64, little = ident[4] == 2, ident[5] == 1
    e = "<" if little else ">"
    if is64:
        f.seek(0x20)
        phoff, = struct.unpack(e + "Q", f.read(8))
        f.seek(0x36)
        phentsize, phnum = struct.unpack(e + "HH", f.read(4))
    else:
        f.seek(0x1C)
        phoff, = struct.unpack(e + "I", f.read(4))
        f.seek(0x2A)
        phentsize, phnum = struct.unpack(e + "HH", f.read(4))
    for i in range(phnum):
        f.seek(phoff + i * phentsize)
        if is64:
            p_type, _flags, p_offset, _va, _pa, p_filesz = struct.unpack(e + "IIQQQQ", f.read(40))
        else:
            p_type, p_offset, _va, _pa, p_filesz = struct.unpack(e + "IIIII", f.read(20))
        if p_type != 4:  # PT_NOTE
            continue
        f.seek(p_offset)
        data = f.read(p_filesz)
        pos = 0
        while pos + 12 <= len(data):
            namesz, descsz, ntype = struct.unpack(e + "III", data[pos:pos + 12])
            name = data[pos + 12:pos + 12 + namesz]
            desc_start = pos + 12 + ((namesz + 3) & ~3)
            desc = data[desc_start:desc_start + descsz]
            if ntype == 3 and name.rstrip(b"\0") == b"GNU":  # NT_GNU_BUILD_ID
                return "elf-build-id:" + desc.hex()
            pos = desc_start + ((descsz + 3) & ~3)
    return None


def identity(path: str) -> str:
    with open(path, "rb") as f:
        found = _elf_build_id(f)
        if found:
            return found
        size = os.fstat(f.fileno()).st_size
        h = hashlib.sha256()
        f.seek(0)
        h.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        h.update(f.read(1 << 20))
        return f"size-head-tail:{size}-{h.hexdigest()}"


if __name__ == "__main__":
    print(identity(sys.argv[1]))
