"""IntelDPASLayout to IR and back through the backend's C++ module, which both builds of the backend share."""
import pytest

from triton._C.libtriton import gluon_ir, ir
from triton._internal_testing import is_xpu
from triton.experimental.gluon.language import BlockedLayout, DotOperandLayout, SliceLayout
from triton.experimental.gluon.language.intel import IntelDPASLayout
from triton.experimental.gluon.language.intel._layouts import _intel, layout_from_ir


@pytest.mark.skipif(not is_xpu(), reason="needs the Intel backend")
def test_dpas_layout_round_trip():
    context = ir.context()
    ir.load_dialects(context)
    _intel().load_dialects(context)
    builder = gluon_ir.GluonOpBuilder(context)
    dpas = IntelDPASLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=2, warps_per_cta=[4, 1],
                           rep_cluster=[1, 1], threads_per_warp=16)
    for layout in (dpas, SliceLayout(0, dpas), DotOperandLayout(1, dpas, 2)):
        assert layout_from_ir(layout._to_ir(builder)) == layout
    assert layout_from_ir(BlockedLayout([1], [16], [4], [0])._to_ir(builder)) is None
