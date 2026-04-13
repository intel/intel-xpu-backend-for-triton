// Minimal stub when LLD is not available: defines init_triton_amd so the main
// libtriton.so links. The AMD backend is registered but not functional.
// (nanobind: matches DECLARE_BACKEND in python/src/main.cc on current Triton.)
#include <nanobind/nanobind.h>

namespace py = nanobind;

void init_triton_amd(py::module_ &m) {
  m.doc() = "AMD Triton backend (stub; LLD not available, full backend disabled)";
}
