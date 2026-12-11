// nanobind entry point of the out-of-tree Intel XPU backend.
//
// The fork builds init_triton_intel() (third_party/intel/triton_xpu.cc) into
// libtriton as the `intel` submodule; out of tree the same function populates
// this module instead, which the backend imports as its C++ module.
#include <nanobind/nanobind.h>

void init_triton_intel(nanobind::module_ &m);

NB_MODULE(_C_intel, m) { init_triton_intel(m); }
