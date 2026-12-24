#include "ir.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/Timing.h"
#include "passes.h"

#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Operator.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"

#include "intel/include/Dialect/Triton/Transforms/Passes.h"
#include "intel/include/Dialect/TritonGEN/IR/TritonGENDialect.h"
#include "intel/include/Dialect/TritonIntelGPU/IR/Dialect.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Utility.h"
#include "intel/include/Target/LLVMIR/Dialect/TritonGEN/TritonGENToLLVMIRTranslation.h"
#include "intel/include/Target/LLVMIR/PostProcess.h"
#include "intel/include/TritonAnnotateModule/Passes.h"
#include "intel/include/TritonGENToLLVM/Passes.h"
#include "intel/include/TritonIntelGPUToLLVM/Passes.h"
#include "intel/include/Utils/GetEnv.h"
#include "intel/lib/Target/LLVMIR/LLVMPasses.h"
#include "intel/lib/TritonIntelGPUTransforms/Pipeliner/PrefetchCostModel.h"

#include "intel/include/Target/SPIRV/SPIRVTranslation.h"
#include "triton/Tools/LLVMOptions.h"
#include "triton/Tools/Sys/GetEnv.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <chrono>

namespace py = nanobind;

namespace llvm {
struct BreakStructPhiNodesPass
    : OptionalPassInfoMixin<BreakStructPhiNodesPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
  static StringRef name() { return "BreakStructPhiNodesPass"; }
};
} // namespace llvm

using namespace mlir::triton;
using ret = py::rv_policy;

static uint32_t findKernels(llvm::Module &M,
                            std::set<llvm::Function *> &functions) {
  assert(functions.empty() && "Expecting an empty set");
  uint32_t numKernels = 0;
  for (llvm::Function &function : M.functions())
    if (function.getCallingConv() == llvm::CallingConv::SPIR_KERNEL) {
      functions.insert(&function);
      ++numKernels;
    }
  return numKernels;
}

void init_triton_intel_passes_ttir(py::module_ &&m) {
  ADD_PASS_OPTION_WRAPPER_1("add_rewrite_tensor_descriptor_to_pointer",
                            intel::createTritonRewriteTensorDescriptorToPointer,
                            int32_t);
  ADD_PASS_WRAPPER_0("add_remove_masks", intel::createTritonIntelRemoveMasks);
  ADD_PASS_WRAPPER_0("add_stride_versioning",
                     intel::createTritonIntelStrideVersioning);
  ADD_PASS_WRAPPER_0("add_descriptor_versioning",
                     intel::createTritonIntelDescriptorVersioning);
  ADD_PASS_WRAPPER_0("add_fuse_reshape", intel::createTritonIntelFuseReshape);
  ADD_PASS_WRAPPER_0("add_optimize_load_masks",
                     intel::createTritonIntelOptimizeLoadMasks);
  ADD_PASS_WRAPPER_0("add_simplify_signed_arithmetic",
                     intel::createTritonIntelSimplifySignedArithmetic);
  ADD_PASS_WRAPPER_0("add_fold_true_cmpi",
                     intel::createTritonIntelGPUFoldTrueCmpI);
  ADD_PASS_WRAPPER_0("add_triton_licm",
                     intel::createTritonIntelLoopInvariantCodeMotion);
  ADD_FUNC_PASS_WRAPPER_0("add_prepare_if_combining",
                          intel::createTritonIntelGPUPrepareIfCombining);
  ADD_PASS_OPTION_WRAPPER_1("add_reassociate_dot_scale",
                            intel::createTritonIntelReassociateDotScale, bool);
}

void init_triton_intel_passes_ttgpuir(py::module_ &&m) {
  ADD_PASS_OPTION_WRAPPER_1(
      "add_to_llvmir", gpu::intel::createConvertTritonIntelGPUToLLVM, bool);
  ADD_PASS_WRAPPER_0("add_gen_to_llvm", createConvertTritonGENToLLVM);
  ADD_PASS_OPTION_WRAPPER_2("add_accelerate_matmul",
                            gpu::intel::createTritonIntelGPUAccelerateMatmul,
                            std::string, bool);
  ADD_PASS_WRAPPER_0("add_fold_fp_to_fp",
                     gpu::intel::createTritonIntelGPUFoldFpToFp);
  ADD_PASS_WRAPPER_0(
      "add_mark_fast_math_reassoc_barriers",
      gpu::intel::createTritonIntelGPUMarkFastMathReassocBarriers);
  ADD_PASS_OPTION_WRAPPER_2(
      "add_stage_large_fma_dots_via_slm",
      gpu::intel::createTritonIntelGPUStageLargeFMADotsViaSLM, unsigned, bool);
  ADD_PASS_WRAPPER_0("add_rewrite_stack_ptr",
                     gpu::intel::createTritonIntelGPURewriteStackPtr);
  m.def("add_pipeline",
        [](mlir::PassManager &pm, int numStages, bool useBarrier,
           bool tileBarrier, std::string deviceArch, unsigned coreClockKhz,
           unsigned memClockMhz) {
          pm.addPass(gpu::intel::createTritonIntelGPUPipeline(
              {numStages, useBarrier, tileBarrier, deviceArch, coreClockKhz,
               memClockMhz}));
        });
  ADD_PASS_WRAPPER_0("add_allocate_shared_memory",
                     gpu::intel::createIntelAllocateSharedMemory);
  ADD_PASS_WRAPPER_0("add_remove_layout_conversions",
                     gpu::intel::createTritonIntelGPURemoveLayoutConversions);
  ADD_PASS_OPTION_WRAPPER_2(
      "add_hoist_layout_conversions",
      gpu::intel::createTritonIntelGPUHoistLayoutConversions, std::string,
      bool);

  py::class_<gpu::intel::TritonAnnotateModuleOptions>(m,
                                                      "AnnotateModuleOptions")
      .def(py::init<>())
      .def_rw("min_sg_size",
              &gpu::intel::TritonAnnotateModuleOptions::minSGSize)
      .def_rw("support_subgroup_matrix_multiply_accumulate_bf8",
              &gpu::intel::TritonAnnotateModuleOptions::supportDPASWithBF8)
      .def_rw("support_16bit_atomics",
              &gpu::intel::TritonAnnotateModuleOptions::support16BitAtomics)
      .def_rw("support_sigmoid",
              &gpu::intel::TritonAnnotateModuleOptions::supportSigmoid)
      .def_rw("support_2d_block_io",
              &gpu::intel::TritonAnnotateModuleOptions::support2DBlockIO)
      .def_rw(
          "support_bfloat16_arithmetic",
          &gpu::intel::TritonAnnotateModuleOptions::supportBfloat16Arithmetic)
      .def_rw("support_bfloat16_conversion",
              &gpu::intel::TritonAnnotateModuleOptions::supportBF16Conversion)
      .def_rw("support_predicated_io",
              &gpu::intel::TritonAnnotateModuleOptions::supportPredicatedIO)
      .def_rw("support_subgroup_bitcast_shuffle",
              &gpu::intel::TritonAnnotateModuleOptions::
                  supportSubgroupBitcastShuffle)
      .def_rw("support_subgroup_matrix_multiply_accumulate",
              &gpu::intel::TritonAnnotateModuleOptions::supportDPAS)
      .def_rw("support_subgroup_scaled_matrix_multiply_accumulate",
              &gpu::intel::TritonAnnotateModuleOptions::supportBlockScaleDPAS)
      .def_rw("support_subgroup_scaled_matrix_multiply_accumulate_fp4",
              &gpu::intel::TritonAnnotateModuleOptions::
                  supportBlockScaleDPASWithFP4)
      .def_rw("support_f4_conversion",
              &gpu::intel::TritonAnnotateModuleOptions::supportF4Conversion)
      .def_rw("support_f8_conversion",
              &gpu::intel::TritonAnnotateModuleOptions::supportF8Conversion)
      .def_rw("support_256b_prefetch",
              &gpu::intel::TritonAnnotateModuleOptions::supportPrefetch256Bytes)
      .def_rw("support_256b_load_store",
              &gpu::intel::TritonAnnotateModuleOptions::support256bLoadStore)
      .def_rw(
          "support_rounded_divide_sqrt",
          &gpu::intel::TritonAnnotateModuleOptions::supportRoundedDivideSqrt)
      .def_rw("use_cl_rounded_divide_sqrt",
              &gpu::intel::TritonAnnotateModuleOptions::useClRoundedDivideSqrt)
      .def_rw("threads_per_warp",
              &gpu::intel::TritonAnnotateModuleOptions::threadsPerWarp)
      .def_rw("target_arch",
              &gpu::intel::TritonAnnotateModuleOptions::targetArch)
      .def_rw("is_lts", &gpu::intel::TritonAnnotateModuleOptions::isLTS)
      .def_rw("store_l1_write_back",
              &gpu::intel::TritonAnnotateModuleOptions::storeL1WriteBack)
      .def_rw("is_fast_math",
              &gpu::intel::TritonAnnotateModuleOptions::isFastMath)
      .def_rw("sub_32_dpas",
              &gpu::intel::TritonAnnotateModuleOptions::sub32DPAS)
      .def_rw("block_io_base_alignment",
              &gpu::intel::TritonAnnotateModuleOptions::blockIOBaseAlignment)
      .def_rw("block_io_pitch_alignment",
              &gpu::intel::TritonAnnotateModuleOptions::blockIOPitchAlignment)
      .def_rw("max_grf_mode",
              &gpu::intel::TritonAnnotateModuleOptions::maxGRFMode)
      .def_rw("grf_register_size",
              &gpu::intel::TritonAnnotateModuleOptions::grfRegisterSize)
      .def_rw("default_grf_count",
              &gpu::intel::TritonAnnotateModuleOptions::defaultGRFCount);
  ADD_PASS_OPTION_WRAPPER_1("add_triton_annotate_module",
                            gpu::intel::createTritonAnnotateModule,
                            gpu::intel::TritonAnnotateModuleOptions);

  ADD_PASS_WRAPPER_0("add_reduce_data_duplication",
                     gpu::intel::createTritonIntelGPUReduceDataDuplication);
  ADD_PASS_OPTION_WRAPPER_1(
      "add_canonicalize_pointers",
      gpu::intel::createTritonIntelGPUCanonicalizePointers, bool);
  ADD_PASS_OPTION_WRAPPER_1(
      "add_materialize_block_pointer",
      gpu::intel::createTritonIntelGPUMaterializeBlockPointer, bool);
  ADD_PASS_WRAPPER_0("add_tail_unaligned_width_loads",
                     gpu::intel::createTritonIntelGPUTailUnalignedWidthLoads);
  ADD_PASS_WRAPPER_0("add_optimize_reduction_locality",
                     gpu::intel::createTritonIntelGPUOptimizeReductionLocality);
  ADD_PASS_WRAPPER_0("add_lower_to_2d_block_load",
                     gpu::intel::createTritonIntelGPULowerTo2DBlockLoad);
  ADD_PASS_OPTION_WRAPPER_2(
      "add_reduce_variable_liveness",
      gpu::intel::createTritonIntelGPUReduceVariableLiveness, std::string,
      bool);
  ADD_PASS_WRAPPER_0("add_loop_distribute",
                     gpu::intel::createTritonIntelGPULoopDistribute);
  ADD_PASS_WRAPPER_0("add_code_sinking",
                     gpu::intel::createTritonIntelGPUCodeSinking);
  ADD_PASS_WRAPPER_0("add_annotate_cache_control",
                     gpu::intel::createTritonIntelGPUAnnotateCacheControl);
  ADD_PASS_WRAPPER_0("add_widen_load_store_encoding",
                     gpu::intel::createTritonIntelGPUWidenLoadStoreEncoding);
  ADD_PASS_WRAPPER_0(
      "add_share_descriptor_vector_width",
      gpu::intel::createTritonIntelGPUShareDescriptorVectorWidth);
  ADD_PASS_WRAPPER_0(
      "add_rewrite_tensor_descriptor_gather_scatter",
      gpu::intel::createTritonIntelGPURewriteDescriptorGatherScatter);
}

void init_triton_intel_passes_arith(py::module_ &&m) {
  m.def("add_arith_emulate_unsupported_floats",
        [](mlir::PassManager &pm,
           const std::vector<std::string> &sourceTypeStrs,
           const std::string &targetTypeStr) {
          pm.addPass(mlir::arith::createArithEmulateUnsupportedFloats(
              {llvm::SmallVector<std::string>{sourceTypeStrs.begin(),
                                              sourceTypeStrs.end()},
               targetTypeStr}));
        });
}

namespace {
// A Gluon layout as a nested tuple the Gluon `intel` module turns into its
// Python classes (`layout_from_desc`), or None when no DPAS layout is involved.
py::object describeGluonLayout(mlir::Attribute attr) {
  namespace ttg = mlir::triton::gpu;
  auto vec = [](llvm::ArrayRef<unsigned> a) {
    return std::vector<unsigned>(a.begin(), a.end());
  };
  if (auto dpas = mlir::dyn_cast<ttg::intel::DpasEncodingAttr>(attr))
    return py::make_tuple("dpas", dpas.getRepeatCount(),
                          dpas.getSystolicDepth(), dpas.getExecutionSize(),
                          dpas.getOpsPerChannel(), vec(dpas.getWarpsPerCTA()),
                          vec(dpas.getRepCluster()), dpas.getThreadsPerWarp());
  if (auto slice = mlir::dyn_cast<ttg::SliceEncodingAttr>(attr)) {
    py::object parent = describeGluonLayout(slice.getParent());
    return parent.is_none() ? parent
                            : py::make_tuple("slice", slice.getDim(), parent);
  }
  if (auto dot = mlir::dyn_cast<ttg::DotOperandEncodingAttr>(attr)) {
    py::object parent = describeGluonLayout(dot.getParent());
    return parent.is_none() ? parent
                            : py::make_tuple("dotop", dot.getOpIdx(),
                                             dot.getKWidth(), parent);
  }
  return py::none();
}
} // namespace

void init_triton_intel(py::module_ &m) {
  // Gluon: the DPAS layout from its parameters (IntelDPASLayout._to_ir), and
  // back (describeGluonLayout). The builder is taken as its TritonOpBuilder
  // base.
  m.def("get_dpas_layout",
        [](TritonOpBuilder &self, unsigned repeatCount, unsigned systolicDepth,
           unsigned executionSize, unsigned opsPerChannel,
           std::vector<unsigned> &warpsPerCTA,
           std::vector<unsigned> &repCluster,
           unsigned threadsPerWarp) -> mlir::Attribute {
          return mlir::triton::gpu::intel::DpasEncodingAttr::get(
              self.getContext(), repeatCount, systolicDepth, executionSize,
              opsPerChannel, warpsPerCTA, repCluster, threadsPerWarp);
        });
  m.def("describe_gluon_layout", &describeGluonLayout);
  m.def("describe_gluon_layout", [](mlir::Value tensor) -> py::object {
    auto ty = mlir::dyn_cast<mlir::RankedTensorType>(tensor.getType());
    return ty && ty.getEncoding() ? describeGluonLayout(ty.getEncoding())
                                  : py::none();
  });

  // The backend's cache-invalidating environment variables that are set, with
  // exact values (preserving "1" vs "true" and "" vs unset) for cache keys and
  // warmup propagation.
  m.def("get_cache_invalidating_env_vars",
        []() -> std::map<std::string, std::string> {
          std::map<std::string, std::string> ret;
          for (const auto &envVar : intel_env::CACHE_INVALIDATING_ENV_VARS) {
            if (auto val = intel_env::getRawEnv(envVar))
              ret[envVar] = std::move(*val);
          }
          return ret;
        });

  auto passes = m.def_submodule("passes");
  init_triton_intel_passes_ttir(passes.def_submodule("ttir"));
  init_triton_intel_passes_ttgpuir(passes.def_submodule("ttgpuir"));
  init_triton_intel_passes_arith(passes.def_submodule("arith"));

  m.def("enable_pm_timing", [](mlir::PassManager &pm, py::callable cb) {
    struct CallBackStrategy : mlir::OutputStrategy {
      py::callable cb;

      CallBackStrategy(py::callable cb)
          : OutputStrategy(llvm::errs()), cb(cb) {}

      void printHeader(const mlir::TimeRecord &total) override {}

      void printFooter() override {}

      void printTime(const mlir::TimeRecord &time,
                     const mlir::TimeRecord &total) override {}

      void printListEntry(llvm::StringRef name, const mlir::TimeRecord &time,
                          const mlir::TimeRecord &total,
                          bool lastEntry = false) override {
        cb(std::string(name), time.wall, 0);
      }

      void printTreeEntry(unsigned indent, llvm::StringRef name,
                          const mlir::TimeRecord &time,
                          const mlir::TimeRecord &total) override {
        cb(std::string(name), time.wall, 1);
      }

      void printTreeEntryEnd(unsigned indent, bool lastEntry = false) override {
        cb(std::string(""), 0., 2);
      }
    };

    auto tm = std::make_unique<mlir::DefaultTimingManager>();
    tm->setOutput(std::make_unique<CallBackStrategy>(cb));
    tm->setEnabled(true);
    pm.enableTiming(std::move(tm));
  });

  m.def(
      "optimize_module",
      [](llvm::Module *mod, const llvm::OptimizationLevel &opt,
         std::optional<py::callable> pyCb = std::nullopt) {
        if (mlir::triton::tools::getBoolEnv("DISABLE_LLVM_OPT"))
          return;

        py::gil_scoped_release gil_release;

        using namespace llvm;

        // LLVM command line options are process-wide globals that codegen
        // reads as it goes, so they may only be overridden through the
        // registry lock (see triton/Tools/LLVMOptions.h). The scope must
        // outlive the pipeline run below.
        std::vector<mlir::triton::tools::ScopedLLVMOptions::Setting> settings;

        // DISABLE_LLVM_OPT may hold a list of flags to disable individual
        // optimizations instead of a boolean.
        auto flagList = mlir::triton::tools::getStrEnv("DISABLE_LLVM_OPT");
        SmallVector<StringRef> flags;
        StringRef(flagList).split(flags, ',', /*MaxSplit=*/-1,
                                  /*KeepEmpty=*/false);
        for (StringRef flag : flags)
          settings.emplace_back(flag.str(), "true");
        if (mlir::triton::tools::getBoolEnv("LLVM_IR_ENABLE_DUMP"))
          settings.emplace_back("print-after-all", "true");
        mlir::triton::tools::ScopedLLVMOptions optionScope(settings);

        LoopAnalysisManager lam;
        FunctionAnalysisManager fam;
        CGSCCAnalysisManager cgam;
        ModuleAnalysisManager mam;

        PassInstrumentationCallbacks *instrCbPtr = nullptr;
        PassInstrumentationCallbacks passInstrCb;
        StandardInstrumentations standardInstr(mod->getContext(),
                                               /*DebugLogging*/ true);
        llvm::DenseMap<llvm::StringRef,
                       std::chrono::high_resolution_clock::time_point>
            passStartTimes;

        if (mlir::triton::tools::getBoolEnv("LLVM_IR_ENABLE_DUMP")) {
          standardInstr.registerCallbacks(passInstrCb, &mam);
          instrCbPtr = &passInstrCb;
        } else if (pyCb) {
          instrCbPtr = &passInstrCb;
          passInstrCb.registerBeforeNonSkippedPassCallback(
              [&passStartTimes](llvm::StringRef id, llvm::IRUnitRef) {
                passStartTimes[id] = std::chrono::high_resolution_clock::now();
              });
          passInstrCb.registerAfterPassCallback(
              [&passStartTimes, &pyCb](llvm::StringRef id, llvm::IRUnitRef,
                                       const llvm::PreservedAnalyses &) {
                auto start = passStartTimes.find(id);
                if (start != passStartTimes.end()) {
                  auto end = std::chrono::high_resolution_clock::now();
                  auto time =
                      std::chrono::duration_cast<std::chrono::duration<float>>(
                          end - start->second)
                          .count();
                  passStartTimes.erase(start);
                  py::gil_scoped_acquire gil_acquire;
                  pyCb->operator()(id.str(), time, 0);
                }
              });
        }

        PipelineTuningOptions tuningOptions;
        tuningOptions.LoopUnrolling = true;
        tuningOptions.LoopInterleaving = true;
        tuningOptions.LoopVectorization = true;
        // SLPVectorizer causes test_core.py::test_dot_mulbroadcasted to fail.
        // It vectorizes @llvm.fmuladd.f32 with @llvm.fmuladd.v32f32. We can
        // consider to reenable SLP vectorization when the failure is
        // investigated.
        tuningOptions.SLPVectorization = false;

        PassBuilder pb(nullptr /*targetMachine*/, tuningOptions, std::nullopt,
                       instrCbPtr);

        std::string pluginFile =
            mlir::triton::tools::getStrEnv("LLVM_PASS_PLUGIN_PATH");

        if (!pluginFile.empty()) {
          // TODO: Add some logging here that we inserted a pass into the LLVM
          // pass pipeline
          auto passPlugin = llvm::PassPlugin::load(pluginFile);
          if (!passPlugin) {
            llvm::Error Err = passPlugin.takeError();
            std::string ErrMsg =
                "Pass Plugin Error: " + llvm::toString(std::move(Err));
            throw std::runtime_error(ErrMsg);
          }
          passPlugin->registerPassBuilderCallbacks(pb);
        }

        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);

        ModulePassManager mpm;
        pb.registerVectorizerStartEPCallback(
            [&](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
              // Triton generates large structure of scalars which may pessimise
              // optimizations, we run a pass to break up phi of struct to make
              // sure all the struct are removed for the following passes.
              fpm.addPass(BreakStructPhiNodesPass());
              fpm.addPass(InstCombinePass());
            });
        // The Triton masked load pattern can generate instances where the
        // mask value causes undefined behavior in sdiv/srem instructions.
        // The language allows this UB as the result of those arithmetic
        // instructions is never used, and control flow to avoid
        // computation of these instructions would negatively affect
        // performance. But, LLVM SimplifyCFG aggressively marks code
        // paths with undefined behavior as dead. This can result in
        // removal of the mask path and incorrect results from legal
        // Triton kernels due to masked elements being used in
        // computation. Run a pass that guards every integer div/rem
        // whose divisor is not provably non-zero with
        // select(freeze(divisor) == 0, 1, freeze(divisor)), whatever
        // produced the divisor (a masked-load phi, a vector lane of one,
        // a predicated load), so LLVM cannot exploit the division-by-zero
        // UB here or in IGC's pipeline later.
        //
        // This must run before any optimization pass (especially
        // SimplifyCFG), which exploits the UB before a guard exists.
        {
          llvm::FunctionPassManager fpm;
          fpm.addPass(GuardMaskedDivRemPass());
          // Remove dynamic indexing of `<N x ptr>` vectors before SPIR-V.
          fpm.addPass(ScalarizePtrVectorsPass());
          mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
        }
        mpm.addPass(pb.buildPerModuleDefaultPipeline(opt));
        mpm.run(*mod, mam);
      },
      py::arg("mod"), py::arg("opt"), (py::arg("cb").none() = py::none()));

  // load dialects
  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<TritonGEN::TritonGENDialect,
                    gpu::intel::TritonIntelGPUDialect>();
    mlir::registerTritonGENDialectTranslation(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  m.def("get_threads_per_warp", [](mlir::ModuleOp &mod) -> py::object {
    auto ret = mlir::triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    return py::int_(ret);
  });

  // The kernel arguments used as a runtime block IO pitch, as
  // MaterializeBlockPointer recorded them: (argument, min, max, multiple).
  m.def("get_runtime_pitch_args", [](mlir::ModuleOp &mod) -> py::list {
    py::list ret;
    auto attr = mod->getAttrOfType<mlir::DenseI64ArrayAttr>(
        gpu::intel::TritonIntelGPUDialect::getRuntimePitchArgsAttrName());
    if (!attr)
      return ret;
    llvm::ArrayRef<int64_t> entries = attr.asArrayRef();
    for (size_t i = 0; i + 3 < entries.size(); i += 4)
      ret.append(py::make_tuple(entries[i], entries[i + 1], entries[i + 2],
                                entries[i + 3]));
    return ret;
  });

  m.def("has_precise_divide_sqrt", [](mlir::ModuleOp &mod) -> bool {
    using namespace mlir;
    WalkResult result = mod.walk([&](Operation *op) {
      if (isa<mlir::triton::PreciseDivFOp, mlir::triton::PreciseSqrtOp>(op))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return result.wasInterrupted();
  });

  // Also clears the attribute, so a stale one is never kept.
  m.def("set_use_genisa_2d_block_io", [](mlir::ModuleOp &mod, bool useGenISA) {
    using namespace mlir::triton::gpu::intel;
    constexpr llvm::StringRef name =
        TritonIntelGPUDialect::getUseGenISA2DBlockIOAttrName();
    if (!useGenISA)
      mod->removeAttr(name);
    else if (!mod->hasAttr(name))
      mod->setAttr(name, mlir::Builder(mod.getContext()).getUnitAttr());
  });

  // Mirrors TRITON_INTEL_FAST_MATH, which set_fast_math applies to every
  // input, on the module: Gluon and `.ttgir` inputs bypass annotate_module.
  m.def("set_fast_math_attr", [](mlir::ModuleOp &mod, bool fastMath) {
    using namespace mlir::triton::gpu::intel;
    constexpr llvm::StringRef name =
        TritonIntelGPUDialect::getFastMathAttrName();
    if (!fastMath)
      mod->removeAttr(name);
    else if (!mod->hasAttr(name))
      mod->setAttr(name, mlir::Builder(mod.getContext()).getUnitAttr());
  });

  // Also clears the attribute, so a stale one is never kept.
  m.def("set_use_bf16_fpext", [](mlir::ModuleOp &mod, bool useFPExt) {
    using namespace mlir::triton::gpu::intel;
    constexpr llvm::StringRef name =
        TritonIntelGPUDialect::getUseBF16FPExtAttrName();
    if (!useFPExt)
      mod->removeAttr(name);
    else if (!mod->hasAttr(name))
      mod->setAttr(name, mlir::Builder(mod.getContext()).getUnitAttr());
  });

  // Mirrors the `dot_b_load_one_k_step` option, so it also reaches Gluon and
  // `.ttgir` inputs. Also clears the attribute, so a stale one is never kept.
  m.def("set_dot_b_load_one_k_step", [](mlir::ModuleOp &mod, bool enable) {
    using namespace mlir::triton::gpu::intel;
    constexpr llvm::StringRef name =
        TritonIntelGPUDialect::getDotBLoadOneKStepAttrName();
    if (!enable)
      mod->removeAttr(name);
    else if (!mod->hasAttr(name))
      mod->setAttr(name, mlir::Builder(mod.getContext()).getUnitAttr());
  });

  // Overwrites: an `.ttgir` saved on one device must not keep that device's
  // size.
  m.def("set_grf_register_size", [](mlir::ModuleOp &mod, int size) {
    using namespace mlir::triton::gpu::intel;
    mod->setAttr(TritonIntelGPUDialect::getGRFRegisterSizeAttrName(),
                 mlir::Builder(mod.getContext()).getI32IntegerAttr(size));
  });

  m.def("set_is_lts", [](mlir::ModuleOp &mod) {
    using namespace mlir::triton::gpu::intel;
    if (!mod->hasAttr(TritonIntelGPUDialect::getIsLTSAttrName())) {
      mlir::Builder builder(mod.getContext());
      mod->setAttr(TritonIntelGPUDialect::getIsLTSAttrName(),
                   builder.getUnitAttr());
    }
  });

  m.def("set_core_clock_rate", [](mlir::ModuleOp &mod, unsigned clockRate) {
    using namespace mlir::triton::gpu::intel;
    if (clockRate &&
        !mod->hasAttr(TritonIntelGPUDialect::getCoreClockRateAttrName())) {
      mlir::Builder builder(mod.getContext());
      mod->setAttr(TritonIntelGPUDialect::getCoreClockRateAttrName(),
                   builder.getI32IntegerAttr(clockRate));
    }
  });

  // Whether the pipeliner's prefetch cost model has constants for this device
  // and these facts, i.e. whether `prefetch_cost_model=True` can drop a
  // prefetch. Same arguments and units as `add_pipeline`.
  m.def("prefetch_cost_model_calibrated",
        [](const std::string &deviceArch, unsigned coreClockKhz,
           unsigned memClockMhz) {
          namespace pc = mlir::triton::gpu::intel::prefetchcost;
          return pc::getDevice(deviceArch, {.coreClockHz = coreClockKhz * 1e3,
                                            .memClockHz = memClockMhz * 1e6})
              .has_value();
        });

  // Set fast-math flags on floating-point instructions.
  // The fastMath parameter is resolved by the Python layer from
  // TRITON_INTEL_FAST_MATH and TORCHINDUCTOR_USE_FAST_MATH env vars.
  // https://github.com/intel/intel-xpu-backend-for-triton/issues/3862
  // Instructions with triton_gen.keep_fp_math metadata get the flags of the
  // default math even under fast math: their results rely on them not being
  // reassociated with the instructions around them.
  static constexpr llvm::StringRef keepFPMathName =
      mlir::triton::TritonGEN::TritonGENDialect::getKeepFPMathAttrName();
  // Fast math leaves out `ninf`: kernels use -inf on purpose (an online
  // softmax starts its running max at -inf and masks scores with -inf), and
  // under `ninf` an instruction with an infinite operand is poison, so LLVM
  // deletes the masking selects and the first softmax update.
  m.def("set_fast_math",
        [](llvm::Module *mod, bool enableFpFusion, bool fastMath) {
          using namespace llvm;
          unsigned keepFPMath = mod->getContext().getMDKindID(keepFPMathName);
          for (Function &func : *mod) {
            for (Instruction &inst : instructions(func)) {
              bool keep = inst.getMetadata(keepFPMath);
              if (keep)
                inst.setMetadata(keepFPMath, nullptr);
              if (auto *op = dyn_cast<FPMathOperator>(&inst)) {
                FastMathFlags FMF;
                if (fastMath && !keep) {
                  FMF.setFast(true);
                  FMF.setNoInfs(false);
                } else if (enableFpFusion) {
                  if (op->getOpcode() == Instruction::FAdd ||
                      op->getOpcode() == Instruction::FSub ||
                      op->getOpcode() == Instruction::FMul)
                    FMF.setAllowContract(true);
                }
                inst.setFastMathFlags(FMF);
                // setFastMathFlags only adds flags: also clear a `ninf` set by
                // a lowering (the fast sin/cos intrinsics are emitted `fast`).
                if (fastMath && !keep)
                  inst.setHasNoInfs(false);
              }
            }
          }
        });

  m.def("set_spv_target_triple", [](llvm::Module *mod) {
    std::string triple = "spir64-unknown-unknown";
    std::string layout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:"
                         "256-v256:256-v512:512-v1024:1024-n8:16:32:64";
    mod->setTargetTriple(llvm::Triple(triple));
    mod->setDataLayout(layout);
  });

  m.def("post_process_llir",
        [](llvm::Module *mod) { intel::postProcessLLVMIR(*mod); });

  // Requests the GRF mode through SPV_INTEL_maximum_registers: the SPIR-V
  // translator turns `!MaximumRegisters` kernel metadata into a
  // MaximumRegistersINTEL (register count) or NamedMaximumRegistersINTEL
  // (`AutoINTEL`) execution mode.
  m.def("set_maximum_registers", [](llvm::Module *mod,
                                    const std::string &grfMode) {
    using namespace llvm;
    LLVMContext &ctx = mod->getContext();
    Metadata *maxRegisters;
    unsigned numRegisters;
    if (grfMode == "auto")
      maxRegisters = MDString::get(ctx, "AutoINTEL");
    else if (!StringRef(grfMode).getAsInteger(10, numRegisters))
      maxRegisters = ConstantAsMetadata::get(
          ConstantInt::get(Type::getInt32Ty(ctx), numRegisters));
    else
      throw std::invalid_argument("Unknown grf_mode: " + grfMode);

    std::set<Function *> kernels;
    findKernels(*mod, kernels);
    for (Function *kernel : kernels)
      kernel->setMetadata("MaximumRegisters", MDNode::get(ctx, maxRegisters));
  });

  m.def(
      "translate_to_spirv",
      [](const std::string &llvmIR, bool isLTS,
         const std::map<std::string, bool> &probedExtensions)
          -> std::tuple<py::object, std::string> {
        std::string name;
        std::string spirvBitcode;
        {
          py::gil_scoped_release allow_threads;
          // create LLVM module from C++
          llvm::LLVMContext context;
          std::unique_ptr<llvm::MemoryBuffer> buffer =
              llvm::MemoryBuffer::getMemBuffer(llvmIR.c_str());
          llvm::SMDiagnostic error;
          std::unique_ptr<llvm::Module> module =
              llvm::parseIR(buffer->getMemBufferRef(), error, context);
          if (!module) {
            llvm::report_fatal_error(
                "failed to parse IR: " + error.getMessage() +
                "lineno: " + std::to_string(error.getLineNo()));
          }
          // Get name of kernel in the module
          std::set<llvm::Function *> kernels;
          const uint32_t numKernels = findKernels(*module, kernels);
          assert(numKernels == 1 && "Expecting a single SPIR kernel");
          name = (*kernels.begin())->getName().str();
          spirvBitcode =
              triton::translateLLVMIRToSPIRV(*module, isLTS, probedExtensions);
        }
        return std::make_tuple(
            py::bytes(spirvBitcode.data(), spirvBitcode.size()), name);
      },
      py::arg("llvmIR"), py::arg("isLTS"), py::arg("probedExtensions"),
      ret::take_ownership);

  m.def(
      "calculate_warps_per_tile",
      [](unsigned capRepeatCount, unsigned capExecutionSize,
         const std::vector<int64_t> &shape,
         unsigned numWarps) -> std::vector<unsigned> {
        auto result = gpu::intel::calculateWarpsPerTile(
            capRepeatCount, capExecutionSize, shape, numWarps);
        return std::vector<unsigned>(result.begin(), result.end());
      },
      py::arg("capRepeatCount"), py::arg("capExecutionSize"), py::arg("shape"),
      py::arg("numWarps"));

  m.def(
      "calculate_rep_cluster",
      [](const gpu::intel::DpasEncodingAttr::DPASCapability &dpasCap,
         unsigned opsPerChan, const std::vector<int64_t> &retShape,
         unsigned threadsPerWarp, unsigned a_bitwidth, bool is_FP8,
         const std::vector<int64_t> &a_shape,
         const std::vector<int64_t> &b_shape,
         const std::vector<unsigned> &warpsPerTile) -> std::vector<unsigned> {
        auto result = gpu::intel::calculateRepCluster(
            dpasCap, opsPerChan, retShape, threadsPerWarp, a_bitwidth, is_FP8,
            {a_shape}, {b_shape}, {warpsPerTile});
        return std::vector<unsigned>(result.begin(), result.end());
      },
      py::arg("dpasCap"), py::arg("ops_per_chan"), py::arg("ret_shape"),
      py::arg("threads_per_warp"), py::arg("a_bitwidth"), py::arg("is_fp8"),
      py::arg("a_shape"), py::arg("b_shape"), py::arg("warps_per_tile"));
}
