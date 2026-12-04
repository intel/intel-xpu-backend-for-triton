"""
Lightweight utility for querying device extensions without initializing the full driver.
This allows checking device capabilities during compilation without requiring
a full PyTorch/SYCL runtime initialization.
"""

from .driver import compile_module_from_src

import functools
import os
import warnings
from pathlib import Path
from triton import knobs


@functools.lru_cache(maxsize=1)
def _get_extension_checker():
    """
    Lazily compile and load the extension checker module.
    This is a lightweight C module that can query device extensions
    without requiring full driver initialization.
    """
    dirname = os.path.dirname(os.path.realpath(__file__))
    src = Path(os.path.join(dirname, "extension_utils.c")).read_text(encoding="utf-8")
    return compile_module_from_src(src=src, name="extension_utils_impl")


@functools.lru_cache(maxsize=1)
def get_device_extensions_from_env():
    """
    Get device extensions from environment variable.
    Returns None if not set.
    """
    if knobs.intel.device_extensions:
        return set(knobs.intel.device_extensions.split(" "))
    return None


def has_device_extension(device_id: int, extension_name: str) -> bool:
    """
    Check if a device supports a specific OpenCL extension.

    First checks the TRITON_INTEL_DEVICE_EXTENSIONS environment variable.
    If not set, queries the device directly using a lightweight C utility.

    Args:
        device_id: Device ID to query (from sycl::ext::intel::info::device::device_id)
        extension_name: Name of the extension (e.g., 'cl_intel_subgroup_2d_block_io')

    Returns:
        True/False if the extension is supported/not supported, or
        None if the specific GPU instance is not found.
    """
    # Try environment variable first (fastest path)
    env_extensions = get_device_extensions_from_env()
    if env_extensions is not None:
        return extension_name in env_extensions

    # Fall back to querying the device
    # This requires minimal SYCL initialization (no PyTorch dependency)
    extension_checker = _get_extension_checker()
    return extension_checker.check_extension(device_id, extension_name.encode())


def query_device_extensions(device_id: int):
    """
    Query all relevant device extensions.

    All GPUs with the same device_id have the same extensions,
    so we query the first available GPU device.

    Args:
        device_id: Device ID from sycl::ext::intel::info::device::device_id

    Returns:
        Dictionary with extension capabilities
    """
    extensions = {
        "has_subgroup_matrix_multiply_accumulate":
        has_device_extension(device_id, "cl_intel_subgroup_matrix_multiply_accumulate"),
        "has_subgroup_matrix_multiply_accumulate_tensor_float32":
        has_device_extension(device_id, "cl_intel_subgroup_matrix_multiply_accumulate_tensor_float32"),
        "has_2d_block_io":
        has_device_extension(device_id, "cl_intel_subgroup_2d_block_io"),
        "has_bfloat16_conversion":
        has_device_extension(device_id, "cl_intel_bfloat16_conversions"),
    }
    return {extension: supported for extension, supported in extensions.items() if supported is not None}


@functools.lru_cache
def query_device_facts(device_id: int | None) -> dict:
    """
    Query the target keys only the device can tell: the extension keys of `query_device_extensions` and
    `core_clock_rate`. The driver and `XPUBackend.parse_target` both call this, so every entry point that builds an
    xpu target (driver, Inductor, user `GPUTarget`, AOT, cache reload) sees the same facts.

    The core clock is left out when no visible GPU has `device_id` or the query fails, so a value the caller passed
    stays; an extension is left out when no visible GPU has `device_id`, and False when the query fails.

    Args:
        device_id: Device ID from sycl::ext::intel::info::device::device_id, or None (no device to query).

    Returns:
        Dictionary with the facts that could be determined.
    """
    if device_id is None:
        # TRITON_INTEL_DEVICE_EXTENSIONS answers the extension keys without a device.
        return query_device_extensions(device_id) if get_device_extensions_from_env() is not None else {}
    facts = query_device_extensions(device_id)
    try:
        mhz = _get_extension_checker().get_max_clock_frequency(device_id)
    except (RuntimeError, AssertionError, ImportError, OSError):
        # The checker could not be built or loaded, e.g. an offline compile with TRITON_INTEL_DEVICE_EXTENSIONS.
        mhz = None
    if mhz is None:
        warnings.warn(
            f"cannot query the core clock of device_id {device_id} (no visible GPU has it, or the query failed); "
            "the target keeps the core_clock_rate it was given (0 if none)", stacklevel=2)
    else:
        # kHz, the unit of driver.c's `sm_clock_rate` (coreClockRate MHz x 1000).
        facts["core_clock_rate"] = mhz * 1000
    return facts


def get_device_id(device_idx: int) -> int:
    """
    Get the Intel device ID for a device at the given index.

    Args:
        device_idx: Index of the device in the device list (0-based)

    Returns:
        Device ID from sycl::ext::intel::info::device::device_id

    Raises:
        RuntimeError: If device_idx is out of range
    """
    extension_checker = _get_extension_checker()
    return extension_checker.get_device_id(device_idx)
