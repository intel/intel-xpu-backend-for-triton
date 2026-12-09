# Import triton first so backend discovery finishes before `knobs` installs `triton.knobs.intel`
# (out of tree this package lives outside `triton.*`, e.g. `python -m <pkg>._spirv_probe_worker`).
import triton  # noqa: F401
from . import knobs as _knobs  # noqa: F401
