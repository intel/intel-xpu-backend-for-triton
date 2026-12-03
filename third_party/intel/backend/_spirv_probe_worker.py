"""
Dedicated helper subprocess for `spirv_probes` JIT probing. Invoked as
`python -I _spirv_probe_worker.py <probe library> <device_id> [<DLL directory>...]` with
length-prefixed SPIR-V modules (a little-endian `uint32` byte length, then the module) on stdin.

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


def main() -> None:
    library_path, device_id = sys.argv[1], int(sys.argv[2])
    for dll_dir in sys.argv[3:]:  # Windows only: where the SYCL runtime lives, as the parent registered it
        try:
            os.add_dll_directory(dll_dir)
        except OSError:
            pass
    lib = ctypes.PyDLL(library_path)
    lib.probe_spirv_module.restype = ctypes.py_object
    lib.probe_spirv_module.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t)
    lib.init_probe_devices.restype = None
    lib.init_probe_devices()
    print(PROBE_READY_MARKER, flush=True)

    data, pos, idx = sys.stdin.buffer.read(), 0, 0
    while pos < len(data):
        (length, ) = struct.unpack_from('<I', data, pos)
        probe_spirv = data[pos + 4:pos + 4 + length]
        pos += 4 + length
        if len(probe_spirv) != length:
            sys.exit(2)  # Truncated input.
        try:
            result = lib.probe_spirv_module(device_id, probe_spirv, len(probe_spirv))
        except Exception:
            result = None
        print(f'{PROBE_RESULT_MARKER}{idx}:{result}', flush=True)
        idx += 1


if __name__ == "__main__":
    main()
