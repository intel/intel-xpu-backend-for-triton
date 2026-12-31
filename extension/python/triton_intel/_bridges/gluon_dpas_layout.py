"""gluon_dpas_layout bridge (opening #8384): Intel DPAS layout conversion for Gluon.

Core's layoutToGluon does not know the backend's DPAS layout (#8384). Use core's layout-converter
registry when present; otherwise wrap GluonOpBuilder.get_gluon_layout_from_tensor.
"""
from __future__ import annotations


def install() -> str:
    from triton._C.libtriton import gluon_ir
    from triton.experimental.gluon.language.intel._layouts import layout_from_ir
    if hasattr(gluon_ir, "register_layout_converter"):
        gluon_ir.register_layout_converter(layout_from_ir)
        return "core"
    builder = gluon_ir.GluonOpBuilder
    original = builder.get_gluon_layout_from_tensor
    if getattr(original, "_triton_intel", False):
        return "bridge"

    def get_gluon_layout_from_tensor(self, handle):
        layout = layout_from_ir(handle)
        return original(self, handle) if layout is None else layout

    get_gluon_layout_from_tensor._triton_intel = True
    builder.get_gluon_layout_from_tensor = get_gluon_layout_from_tensor
    return "bridge"
