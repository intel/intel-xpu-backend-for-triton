from triton._internal_testing import xpu_properties


def supports_sg_block_io(warp_size):
    """Whether IGC accepts sub-group block reads and writes at `warp_size`: always below SIMD32, else only with 64-byte GRF registers."""
    return warp_size < 32 or xpu_properties()["grf_register_size"] == 64
