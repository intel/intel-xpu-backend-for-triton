"""
Dedicated helper subprocess for `spirv_probes` JIT probing. Invoked as
`python -I _spirv_probe_worker.py <probe library> <device_id> [<DLL directory>...]` with one record per probe on
stdin: a length-prefixed SPIR-V module, then its length-prefixed UTF-8 build flags (each a little-endian `uint32`
byte length, then the bytes).

It prints `SPIRV_PROBE_READY` once the probe library is loaded and Level Zero initialization has run (so a
crash there is a setup failure, not a probe's verdict), then `SPIRV_PROBE_RESULT:<index>:<True|False|None>`
for each module, flushed so finished results survive a later crash, and exits 0.

Deliberately stdlib-only and run as a plain script rather than `-m
triton.backends.intel...`: importing the `triton` package costs ~100 ms, which
dominated the probe. The parent has already built the probe library
(`spirv_probes.c`) and passes its path, so all that is needed here is `ctypes`.
"""

import ctypes
import os
import struct
import sys

# Keep in sync with `spirv_probes.py` (this script can't import it).
PROBE_READY_MARKER = 'SPIRV_PROBE_READY'
PROBE_RESULT_MARKER = 'SPIRV_PROBE_RESULT:'


def read_probes(data: bytes):
    """Yield the `(SPIR-V module, build flags)` of each record in `data`; raise ValueError on a truncated one."""
    pos = 0

    def read_field():
        nonlocal pos
        if pos + 4 > len(data):
            raise ValueError('truncated probe record')
        (length, ) = struct.unpack_from('<I', data, pos)
        field = data[pos + 4:pos + 4 + length]
        pos += 4 + length
        if len(field) != length:
            raise ValueError('truncated probe record')
        return field

    while pos < len(data):
        yield read_field(), read_field()


def main() -> None:
    library_path, device_id = sys.argv[1], int(sys.argv[2])
    for dll_dir in sys.argv[3:]:  # Windows only: where the SYCL runtime lives, as the parent registered it
        try:
            os.add_dll_directory(dll_dir)
        except OSError:
            pass
    lib = ctypes.PyDLL(library_path)
    lib.probe_spirv_module.restype = ctypes.py_object
    lib.probe_spirv_module.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p)
    lib.init_probe_devices.restype = None
    lib.init_probe_devices()
    print(PROBE_READY_MARKER, flush=True)

    try:
        for idx, (probe_spirv, build_flags) in enumerate(read_probes(sys.stdin.buffer.read())):
            try:
                result = lib.probe_spirv_module(device_id, probe_spirv, len(probe_spirv), build_flags)
            except Exception:
                result = None
            print(f'{PROBE_RESULT_MARKER}{idx}:{result}', flush=True)
    except ValueError:
        sys.exit(2)  # Truncated input.


if __name__ == "__main__":
    main()
