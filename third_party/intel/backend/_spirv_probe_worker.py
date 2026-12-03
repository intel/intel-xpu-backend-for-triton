"""
Dedicated helper subprocess for `spirv_probes.has_spirv_capability`. Invoked
as `python -m <backend package>._spirv_probe_worker <device_id>` with
the probe SPIR-V on stdin; prints a `PROBE_RESULT_MARKER`-prefixed
`True`/`False`/`None` line and exits 0.
"""

import os
import sys
from pathlib import Path

import triton  # noqa: F401 -- out of tree, importing .driver before core is a circular import
from .driver import compile_module_from_src
from .spirv_probes import PROBE_RESULT_MARKER


def _get_probe_checker():
    dirname = os.path.dirname(os.path.realpath(__file__))
    src = Path(os.path.join(dirname, "spirv_probes.c")).read_text(encoding="utf-8")
    return compile_module_from_src(src=src, name="spirv_probes_impl")


def main() -> None:
    device_id = int(sys.argv[1])
    probe_spirv = sys.stdin.buffer.read()
    try:
        result = _get_probe_checker().probe_spirv_module(device_id, probe_spirv)
    except Exception:
        result = None
    print(f'{PROBE_RESULT_MARKER}{result}')


if __name__ == "__main__":
    main()
