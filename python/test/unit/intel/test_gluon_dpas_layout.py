"""IntelDPASLayout to IR and back through the backend's C++ module, which both builds of the backend share."""
import pytest

from triton._C.libtriton import gluon_ir, ir
from triton.experimental.gluon.language import BlockedLayout, DotOperandLayout, SliceLayout
from triton.experimental.gluon.language.intel import IntelDPASLayout
from triton.experimental.gluon.language.intel._layouts import _intel, layout_from_ir

try:
    # Through the backend registry, so the test runs whether the backend is inside triton or a package of its own.
    intel = _intel()
except KeyError:
    intel = None

pytestmark = pytest.mark.skipif(intel is None, reason="needs the Intel backend's C++ module")


def _builder():
    context = ir.context()
    ir.load_dialects(context)
    intel.load_dialects(context)
    return context, gluon_ir.GluonOpBuilder(context)


def _dpas():
    return IntelDPASLayout(repeatCount=8, systolic_depth=8, execution_size=16, ops_per_chan=2, warps_per_cta=[4, 1],
                           rep_cluster=[1, 1], threads_per_warp=16)


def test_dpas_layout_round_trip():
    context, builder = _builder()
    dpas = _dpas()
    for layout in (dpas, SliceLayout(0, dpas), DotOperandLayout(1, dpas, 2)):
        assert layout_from_ir(layout._to_ir(builder)) == layout
    assert layout_from_ir(BlockedLayout([1], [16], [4], [0])._to_ir(builder)) is None


def test_dpas_layout_from_tensor():
    context, builder = _builder()
    dpas = _dpas()
    module = builder.create_module()
    fn = builder.get_or_insert_function(module, "f", builder.get_function_ty([], []), "public", False)
    module.push_back(fn)
    builder.set_insertion_point_to_start(fn.add_entry_block())
    tensor = builder.create_poison(builder.get_distributed_ty(builder.get_float_ty(), [8, 16], dpas._to_ir(builder)))
    assert layout_from_ir(tensor) == dpas
    assert layout_from_ir(builder.create_poison(builder.get_float_ty())) is None
