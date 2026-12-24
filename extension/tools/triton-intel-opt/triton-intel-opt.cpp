// The backend's lit-test driver: the fork's triton-opt (bin/triton-opt.cpp) on
// core + this package.
#include "RegisterIntelDialects.h"

#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registerIntelDialects(registry);
  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "Triton (Intel GPU) optimizer driver\n", registry));
}
