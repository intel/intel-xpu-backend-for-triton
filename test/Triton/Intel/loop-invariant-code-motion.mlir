// RUN: triton-opt --split-input-file %S/../loop-invariant-code-motion.mlir \
// RUN:   -triton-intel-licm | FileCheck %S/../loop-invariant-code-motion.mlir
