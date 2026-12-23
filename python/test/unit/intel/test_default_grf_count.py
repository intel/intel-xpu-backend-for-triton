"""Unit test for the GRF count a 'default' or 'auto' kernel's register-pressure budget assumes,
`properties['default_grf_count']`.

https://github.com/intel/intel-xpu-backend-for-triton/issues/9232

The count is the largest one in IGC's (GRF count, threads per EU) table with as many threads per EU as 128 GRF.
It reaches `RegisterPressureAnalysis` as the `ttig.default_grf_count` module attribute. Needs no device.
"""
import pytest

from triton.backends.intel.compiler import GRF_THREADS_PER_EU, default_grf_count_for


# CRI keeps 8 threads per EU up to 192 GRF; every other target loses threads past 128 GRF. An arch the table does
# not list (including an unknown one) gets the 128/256 table of the pre-Xe3 platforms.
@pytest.mark.parametrize("device_arch, expected", [
    ("cri", 192),
    ("ptl_h", 128),
    ("ptl_u", 128),
    ("nvl_s", 128),
    ("nvl_u", 128),
    ("nvl_p", 128),
    ("bmg", 128),
    ("lnl", 128),
    ("pvc", 128),
    ("dg2", 128),
    ("mtl", 128),
    ("arl_h", 128),
    ("arl_s", 128),
    ("unknown", 128),
    (None, 128),
])
def test_default_grf_count_for(device_arch, expected):
    assert default_grf_count_for(device_arch) == expected


@pytest.mark.parametrize("device_arch", sorted(GRF_THREADS_PER_EU))
def test_table_has_128_and_grows_in_count(device_arch):
    counts = [count for count, _ in GRF_THREADS_PER_EU[device_arch]]
    assert 128 in counts
    assert counts == sorted(counts)
