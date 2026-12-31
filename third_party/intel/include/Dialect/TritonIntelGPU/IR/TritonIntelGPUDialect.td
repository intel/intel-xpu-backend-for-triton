#ifndef TRITON_INTEL_GPU_DIALECT
#define TRITON_INTEL_GPU_DIALECT

include "mlir/IR/OpBase.td"

def TritonIntelGPU_Dialect : Dialect {
  let name = "ttig";

  let cppNamespace = "::mlir::triton::gpu::intel";

  // Preserve the existing attr-dict syntax for inherent attributes.
  let useStrictPropertiesInAssemblyFormat = 0;

  let description = [{
    Triton Intel GPU Dialect.
  }];

  let dependentDialects = [
    "triton::TritonDialect",
    "triton::gpu::TritonGPUDialect",
    "mlir::gpu::GPUDialect",
    "mlir::triton::TritonGEN::TritonGENDialect",
  ];

  let extraClassDeclaration = [{
    /// Get the name of the attribute used to indicate the minimum subgroup
    /// size supported by the target device.
    static constexpr llvm::StringRef getMinSGSizeAttrName() {
      return "ttig.min_sg_size";
    }

    /// Get the name of the attribute used to indicate whether the native 16bit
    /// atomic operations are available.
    static constexpr llvm::StringRef getSupport16BitAtomicsAttrName() {
      return "ttig.support_16bit_atomics";
    }

    /// Get the name of the attribute used to indicate whether the sigmoid
    /// operation is available.
    static constexpr llvm::StringRef getSupportSigmoidAttrName() {
      return "ttig.support_sigmoid";
    }

    /// Get the name of the attribute used to indicate whether subgroup 2D block
    /// operations (e.g., 2D block read/write) are available.
    static constexpr llvm::StringRef getSupport2DBlockIOAttrName() {
      return "ttig.support_2d_block_io";
    }

    /// Get the name of the attribute used to indicate whether bfloat16
    /// arithmetic is available.
    static constexpr llvm::StringRef getSupportBFloat16ArithmeticAttrName() {
      return "ttig.support_bfloat16_arithmetic";
    }

    /// Get the name of the attribute used to indicate whether bfloat16
    /// conversion is available.
    static constexpr llvm::StringRef getSupportBFloat16ConversionAttrName() {
      return "ttig.support_bfloat16_conversion";
    }

    /// Get the name of the attribute used to indicate whether predicated io
    /// is available.
    static constexpr llvm::StringRef getSupportPredicatedIOAttrName() {
      return "ttig.support_predicated_io";
    }

    /// Get the name of the attribute used to indicate whether the
    /// SPV_INTEL_subgroup_bitcast_shuffle extension is available.
    static constexpr llvm::StringRef getSupportSubgroupBitcastShuffleAttrName() {
      return "ttig.support_subgroup_bitcast_shuffle";
    }

    /// Get the name of the attribute used to indicate whether the DPAS
    /// operation is available.
    static constexpr llvm::StringRef getSupportDPASAttrName() {
      return "ttig.support_subgroup_matrix_multiply_accumulate";
    }

    /// Get the name of the attribute used to indicate whether the DPAS
    /// operation supports BF8/HF8.
    static constexpr llvm::StringRef getSupportDPASWithBF8AttrName() {
      return "ttig.support_subgroup_matrix_multiply_accumulate_bf8";
    }

    /// Get the name of the attribute used to indicate whether the Block Scale DPAS
    /// operation is available.
    static constexpr llvm::StringRef getSupportBlockScaleDPASAttrName() {
      return "ttig.support_subgroup_scaled_matrix_multiply_accumulate";
    }

    /// Get the name of the attribute used to indicate whether the Block Scale DPAS
    /// operation supports FP4 (E2M1) operands.
    static constexpr llvm::StringRef getSupportBlockScaleDPASWithFP4AttrName() {
      return "ttig.support_subgroup_scaled_matrix_multiply_accumulate_fp4";
    }

    /// Get the name of the attribute used to indicate whether the F4 conversion
    /// operation is available.
    static constexpr llvm::StringRef getSupportF4ConversionAttrName() {
      return "ttig.support_f4_conversion";
    }

    /// Get the name of the attribute used to indicate whether the
    /// H/BF8 to/from HF conversion instruction is available.
    static constexpr llvm::StringRef getSupportF8ConversionAttrName() {
      return "ttig.support_f8_conversion";
    }

    /// Get the name of the attribute used to convey information required for lowering
    /// memory operations (e.g. load, prefetches) to 2D block HW instructions.
    static constexpr llvm::StringRef getBlockIOAttrName() {
      return "ttig.block_io";
    }

    /// Get the name of the attribute used to convey the stride (in elements)
    /// for 2D block IO on stores reshaped from 1D tensor-of-pointers.
    static constexpr llvm::StringRef getBlockIOStrideAttrName() {
      return "ttig.block_io_stride";
    }

    /// Get the name of the attribute used to indicate that a load relaid out
    /// for 2D block IO is a layout anchor for RemoveLayoutConversions.
    static constexpr llvm::StringRef getBlockIOAnchorAttrName() {
      return "ttig.block_io_anchor";
    }

    /// Get the name of the attribute of a dot operand load whose rows are
    /// contiguous but whose constant pitch is below what a 2D block load
    /// takes, where MaterializeBlockPointer found the gather fastest issued in
    /// the dot's layout (operand A; operand B of a dot without DPAS in a
    /// kernel that can run with 512 GRFs): the load stays a gather, is no
    /// layout anchor for RemoveLayoutConversions, and the loop pipeliner
    /// stages it as it does a block IO load, so that its pointer advances
    /// ahead of the gather; the `ttig.prefetch` this creates lowers to
    /// nothing (#9184).
    static constexpr llvm::StringRef getNarrowPitchDotOperandAttrName() {
      return "ttig.narrow_pitch_dot_operand";
    }

    /// Get the name of the attribute holding the dim whose runtime stride is
    /// the pitch of a `ttig.block_io` load that LowerTo2DBlockLoad need not
    /// check: MaterializeBlockPointer checked it before the loop nest the load
    /// is in (and versioned the nest on the check), or proved it valid at
    /// compile time (`tl.multiple_of` and `tl.assume`, or the launch facts on
    /// the kernel arguments of a pitch variant: `ttig.launch_min`,
    /// `ttig.launch_max`, `ttig.launch_multiple_of`).
    static constexpr llvm::StringRef getBlockIOCheckedPitchDimAttrName() {
      return "ttig.block_io_checked_pitch_dim";
    }

    /// Get the name of the module attribute listing the kernel arguments
    /// used as the runtime pitch of a block IO load, with what each must
    /// satisfy for the pitch to be valid: flat (argument number, min, max,
    /// multiple) entries, in elements. MaterializeBlockPointer sets it for
    /// the launcher, which checks the arguments of each launch against it.
    static constexpr llvm::StringRef getRuntimePitchArgsAttrName() {
      return "ttig.runtime_pitch_args";
    }

    /// Get the names of the kernel argument attributes with which the
    /// launcher states what it checked on an integer argument before the
    /// launch: its value is at least `ttig.launch_min`, at most
    /// `ttig.launch_max` and a multiple of `ttig.launch_multiple_of`.
    static constexpr llvm::StringRef getLaunchMinAttrName() {
      return "ttig.launch_min";
    }
    static constexpr llvm::StringRef getLaunchMaxAttrName() {
      return "ttig.launch_max";
    }
    static constexpr llvm::StringRef getLaunchMultipleOfAttrName() {
      return "ttig.launch_multiple_of";
    }

    /// Get the name of the attribute marking a `ttig.2d_block_load_from_ptr`
    /// (or prefetch) whose `base_height` is a runtime row-limit bound, not a
    /// fixed per-message tile height (see ttgi::matchRowLimitMask).
    static constexpr llvm::StringRef getBlockIORuntimeRowLimitAttrName() {
      return "ttig.block_io_runtime_row_limit";
    }

    /// Get the name of the attribute marking a `ttig.2d_block_load_from_ptr`
    /// whose `base_width` is a runtime column bound relative to the tensor's
    /// first column, not the per-message tile width (see
    /// ttgi::matchBoundaryCheckMask).
    static constexpr llvm::StringRef getBlockIORuntimeColLimitAttrName() {
      return "ttig.block_io_runtime_col_limit";
    }

    /// Get the name of the attribute used to specify the target architecture. This
    /// attribute matches architecture in a target triple used for the resulting LLVM
    /// IR module.
    static constexpr llvm::StringRef getTargetArchAttrName() {
      return "ttig.target_arch";
    }

    /// Get the name of the attribute used to indicate whether is driver is LTS.
    /// Please use this attribute with caution, this is intended for temporary use.
    static constexpr llvm::StringRef getIsLTSAttrName() {
      return "ttig.is_lts";
    }

    /// Get the name of the attribute that makes 2D block I/O lower through the
    /// GenISA interface instead of the SPIR-V builtins (set for IGC < 2.38).
    static constexpr llvm::StringRef getUseGenISA2DBlockIOAttrName() {
      return "ttig.use_genisa_2d_block_io";
    }

    /// Get the name of the attribute that lowers integer FMA dots to explicit
    /// dp4a instructions (set for IGC < 2.42, issue #7854).
    static constexpr llvm::StringRef getUseDp4aIntegerFMAAttrName() {
      return "ttig.use_dp4a_integer_fma";
    }

    /// Name of the module attribute that lets narrow 2D block-store rows be
    /// written back through L1. Set where the driver's default L1 store policy
    /// is write-bypass (BMG) unless TRITON_INTEL_DISABLE_STORE_L1_WRITE_BACK
    /// is set.
    static constexpr llvm::StringRef getStoreL1WriteBackAttrName() {
      return "ttig.store_l1_write_back";
    }

    /// Get the name of the attribute that lets bf16 -> f32 lower to `fpext`
    /// instead of the conversion builtin (set for IGC >= 2.43).
    static constexpr llvm::StringRef getUseBF16FPExtAttrName() {
      return "ttig.use_bf16_fpext";
    }

    /// Get the name of the attribute holding the core clock rate in kHz, used
    /// to convert cycles to nanoseconds.
    static constexpr llvm::StringRef getCoreClockRateAttrName() {
      return "ttig.core_clock_rate_khz";
    }

    /// Get the name of the attribute used to indicate whether prefetching 256
    /// bytes is supported.
    static constexpr llvm::StringRef getSupportPrefetch256BAttrName() {
      return "ttig.support_prefetch_256b";
    }

    /// Get the name of the attribute used to indicate whether 256-bit
    /// per-thread elementwise load/store vectorization is supported.
    static constexpr llvm::StringRef getSupport256bLoadStoreAttrName() {
      return "ttig.support_256b_load_store";
    }

    /// Get the name of the attribute used to indicate whether fast-math
    /// approximations are allowed (set when TRITON_INTEL_FAST_MATH=1).
    static constexpr llvm::StringRef getFastMathAttrName() {
      return "ttig.fast_math";
    }

    /// Get the name of the attribute that marks a `tt.fp_to_fp` whose
    /// fp8e4m3 -> fp16 upcast must keep its rebias multiply apart from the
    /// multiplies of its result under fast math (set by
    /// tritonintelgpu-mark-fast-math-reassoc-barriers).
    static constexpr llvm::StringRef getFastMathReassocBarrierAttrName() {
      return "ttig.fast_math_reassoc_barrier";
    }

    /// Get the name of the attribute used to indicate whether rounded divide
    /// and sqrt operations are available.
    static constexpr llvm::StringRef getSupportRoundedDivideSqrtAttrName() {
      return "ttig.support_rounded_divide_sqrt";
    }

    /// Get the name of the attribute used to indicate that the
    /// -cl-fp32-correctly-rounded-divide-sqrt build flag will be applied,
    /// i.e. the kernel runs on an LTS driver and contains only precise
    /// div/sqrt ops (no regular arith::DivFOp or math::SqrtOp).
    static constexpr llvm::StringRef getUseClRoundedDivideSqrtAttrName() {
      return "ttig.use_cl_rounded_divide_sqrt";
    }

    /// FIXME: Remove once IGC can split large 2D block loads.
    /// Get the name of the attribute used to indicate that a load operation
    /// should use 'one matrix per load'.
    static constexpr llvm::StringRef getOneMatrixPerLoadAttrName() {
      return "ttig.one_matrix_per_load";
    }

    /// Get the name of the module attribute that makes a non-transposed 2D
    /// block load of a DPAS B operand load one DPAS K step of rows at a time
    /// (set by the `dot_b_load_one_k_step` kernel option).
    static constexpr llvm::StringRef getDotBLoadOneKStepAttrName() {
      return "ttig.dot_b_load_one_k_step";
    }

    /// Get the name of the attribute used to record chained dot
    /// classification for warp-tiling decisions.
    static constexpr llvm::StringRef getChainedDotKindAttrName() {
      return "ttig.chained_dot_kind";
    }

    /// Get the name of the attribute AccelerateMatmul uses to mark the
    /// tt.dot_scaled ops it lowers as emulated bf16/fp16 x mxfp4 dots, so that
    /// whether to transpose them and whether to emulate them is decided once.
    static constexpr llvm::StringRef getEmulatedMixedFp4AttrName() {
      return "ttig.emulated_mixed_fp4";
    }

    /// Get the name of the attribute used to propagate the padding option
    /// from MakeTensorDescOp to descriptor load/store operations.
    static constexpr llvm::StringRef getDescPaddingAttrName() {
      return "ttig.desc_padding";
    }

    /// Get the name of the attribute holding the largest GRF mode ("128",
    /// "256" or "512") the backend's automatic escalation paths target for
    /// the device, i.e. the register-mode ceiling `AccelerateMatmul` assumes
    /// for a "default" or "auto" kernel when sizing DPAS layouts. Mirrors the
    /// same per-target policy compiler.py's `GRF_MODES` table holds
    /// (only "cri" gets 512-register mode; every other target caps at
    /// 256). Absent when unknown (e.g. a hand-written test module, or a
    /// `-triton-annotate-module` invocation that didn't set `max-grf-mode`).
    static constexpr llvm::StringRef getMaxGRFModeAttrName() {
      return "ttig.max_grf_mode";
    }

    /// Get the name of the attribute holding the width in bytes of one GRF
    /// register on the device (32 or 64): the unit RegisterPressureAnalysis
    /// multiplies a GRF mode's register count by to get its byte budget, and
    /// what supportsSubGroupBlockIO reads to allow SIMD32 sub-group block IO.
    /// Mirrors the backend's `properties['grf_register_size']`. Absent when
    /// unknown (e.g. a hand-written test module, or a
    /// `-triton-annotate-module` invocation that didn't set
    /// `grf-register-size`).
    static constexpr llvm::StringRef getGRFRegisterSizeAttrName() {
      return "ttig.grf_register_size";
    }

    /// Get the name of the attribute holding the GRF count the register
    /// pressure budget of a "default" or "auto" kernel assumes: the largest
    /// count with as many hardware threads per EU as 128 GRF (192 on CRI, 128
    /// elsewhere). Absent when unknown (e.g. a hand-written test module), in which case
    /// 128 applies.
    static constexpr llvm::StringRef getDefaultGRFCountAttrName() {
      return "ttig.default_grf_count";
    }

    /// Get the name of the attribute conveying the HW base-address alignment
    /// requirement (in bytes) for 2D block IO operations. MaterializeBlockPointer
    /// guarantees a 4-byte aligned base, so when this value is <= 4 the base
    /// address is already known to satisfy the HW requirement and the downstream
    /// alignment compensation is skipped; otherwise (e.g. the 64-byte requirement
    /// on BMG) the base address is compensated.
    static constexpr llvm::StringRef get2DBlockIOBaseAlignmentAttrName() {
      return "ttig.2d_block_io_base_alignment";
    }

    /// Surface-pitch alignment in bytes: 4 on Xe3p, 16 on older targets.
    static constexpr llvm::StringRef get2DBlockIOPitchAlignmentAttrName() {
      return "ttig.2d_block_io_pitch_alignment";
    }
  }];

  let useDefaultAttributePrinterParser = 1;
}

#endif
