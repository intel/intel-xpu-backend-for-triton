//===- TritonGENDialect.h - MLIR TritonGEN dialect --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the TritonGEN dialect in MLIR, containing Intel GEN
// operations.
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_DIALECT_TRITONGENDIALECT_H
#define TRITON_DIALECT_TRITONGENDIALECT_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h.inc"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENOpsEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "intel/include/Dialect/TritonGEN/IR/TritonGENOpsAttrDefs.h.inc"

#define GET_OP_CLASSES
#include "intel/include/Dialect/TritonGEN/IR/TritonGENOps.h.inc"

#include "intel/include/Dialect/TritonGEN/IR/TritonGENMemorySpace.h"

namespace mlir::triton::TritonGEN {

struct L2Cache : public SideEffects::Resource::Base<L2Cache> {
  StringRef getName() const final { return "<L2Cache>"; }
};

/// Return the largest v_blocks of a non-transposed `triton_gen.2Dblockload`
/// (a transposed one reads 1 block) whose block rows are `tileWidth` elements
/// of `elemSizeInBits` bits: a row of all blocks holds at most 64 bytes, and a
/// load reads at most 4 blocks, 2 blocks of 32-bit elements, and 1 block of
/// 64-bit elements. Return 0 if one block row is over 64 bytes.
unsigned getMax2DBlockLoadVBlocks(unsigned elemSizeInBits, unsigned tileWidth);

} // namespace mlir::triton::TritonGEN
#endif // TRITON_DIALECT_TRITONGENDIALECT_H
