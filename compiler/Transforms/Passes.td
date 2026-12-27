// Copyright 2026 Google LLC
// Modifications Copyright 2026 CoreIntuition
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

include "mlir/Pass/PassBase.td"

#ifndef IREE_COREINTNPU_PASSES
#define IREE_COREINTNPU_PASSES

def CoreIntNPUMaterializeDeviceTopology : Pass<"coreintnpu-materialize-device-topology", "mlir::ModuleOp"> {
  let summary = "Materializes the CoreIntNPU device topology on the module";

  let description = [{
    Configures stream.topology and stream.affinity.default on the module when
    targeting both a host device and a CoreIntNPU device.
  }];

  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUMaterializeDeviceTopologyPass()
  }];
}

def CoreIntNPUAffinityAnnotation : Pass<"coreintnpu-affinity-annotation", "mlir::ModuleOp"> {
  let summary = "Assigns dispatches to CoreIntNPU or the host";

  let description = [{
    Places supported dispatches on CoreIntNPU or the host using a roofline
    latency model, and unsupported ones on the host.
  }];

  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUAffinityAnnotationPass()
  }];

  let options = [
    Option<"rooflineSpeedupThreshold", "roofline-speedup-threshold", "double",
           /*default=*/"1.0",
           "Minimum estimated speedup (CPU latency / NPU latency) required to "
           "place a dispatch on CoreIntNPU; 0 places all supported dispatches "
           "(default: 1.0).">,
    Option<"peCount", "pe-count", "int",
           /*default=*/"0",
           "Number of CoreIntNPU Zvt FP32 MAC PEs; 0 derives from VLEN "
           "(64 for <=128b, 256 for >=256b) (default: 0).">,
    Option<"clockGHz", "clock-ghz", "double",
           /*default=*/"0.8",
           "CoreIntNPU clock frequency in GHz (default: 0.8).">,
    Option<"axiBytesPerCycle", "axi-bytes-per-cycle", "int",
           /*default=*/"0",
           "CoreIntNPU m_axi peak bandwidth in bytes/cycle; 0 derives "
           "VLEN / 8 (16 for 128b, 32 for 256b) (default: 0).">,
  ];
}

def CoreIntNPUDumpAffinityExecutionProfile : Pass<"coreintnpu-dump-affinity-execution-profile", "mlir::ModuleOp"> {
  let summary = "Dumps execution profile statistics grouped by affinity";

  let description = [{
    Walks the stream operations and dumps execution profile statistics (dispatches, data sizes, work estimates) grouped by affinity.
  }];

  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUDumpAffinityExecutionProfilePass()
  }];

  let options = [
    Option<"outputFormat", "output-format", "::mlir::coreintnpu_compiler::DumpOutputFormat",
           /*default=*/"::mlir::coreintnpu_compiler::DumpOutputFormat::Pretty",
           "Format of the output statistics.",
           [{::llvm::cl::values(
             clEnumValN(::mlir::coreintnpu_compiler::DumpOutputFormat::Pretty, "pretty", "Human-readable pretty printed output."),
             clEnumValN(::mlir::coreintnpu_compiler::DumpOutputFormat::Verbose, "verbose", "Pretty printed output with additional IR."),
             clEnumValN(::mlir::coreintnpu_compiler::DumpOutputFormat::CSV, "csv", "Comma separated values."),
             clEnumValN(::mlir::coreintnpu_compiler::DumpOutputFormat::JSON, "json", "JSON format.")
           )}]>,
    Option<"outputFile", "output-file", "std::string",
           /*default=*/"\"\"",
           "File path to write to; or `` for stderr or `-` for stdout.">
  ];
}

def CoreIntNPUTileSizeSelectionDTCM : InterfacePass<"coreintnpu-tile-size-selection-dtcm", "mlir::FunctionOpInterface"> {
  let summary = "Selects DTCM-, workgroup-, and vector-level tile sizes for CoreIntNPU operations";
  let description = [{
    This pass determines the optimal DTCM-, workgroup-, and vector-level tile
    sizes for CoreIntNPU. It runs after LLVMCPUSelectLoweringStrategyPass and
    refines the lowering config of the root op: it refines the Zvt and RVV
    vector tile sizes and CPU lowering pipeline, sets the cache_parallel and
    cache_reduction tile sizes, sets the distribution tile sizes to
    cache_parallel, and synchronizes non-root reduction configs.
    It uses a footprint estimation model to iteratively shrink the tile sizes
    until the estimated DTCM footprint of one tile fits within the DTCM tile
    budget, using the refined vector tile sizes as alignment constraints and
    preferring exact divisors of the loop ranges. The footprint is the sum of
    the DTCM buffers of the root op and of the ops fused with it (input slices,
    output staging buffers, an accumulator for a split reduction, and the
    scratch tiles of the Zvt asm). The budget is the DTCM size minus the stack
    and the reserve, rounded down to 4 KB.
    For Zvt matrix contractions and convolutions it sets M/N vector tiles of
    up to 64 and vector reduction tiles of 1, and enables loop peeling;
    otherwise it refines RVV vector tile sizes using structural LinalgOp
    interfaces (preserving IREE's strategy sizes for 2D reuse contractions,
    bare spatial convolutions, NCHW convolutions/poolings that only IREE
    decomposes, and prime/unaligned reduction ranges). For RVV contractions
    with reuse across both M and N, it sets promote_operands; the reduction
    loops of Zvt and unpromoted ops are not split: they stream one step at a
    time.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUTileSizeSelectionDTCMPass()
  }];
  let options = [
    Option<"dtcmSizeKb", "dtcm-size-kb", "int",
           /*default=*/"32",
           "Size of the DTCM in KB.">,
    Option<"stackSizeKb", "stack-size-kb", "int",
           /*default=*/"4",
           "Size of the stack in DTCM, in KB.">,
    Option<"dtcmReserveKb", "dtcm-reserve-kb", "int",
           /*default=*/"4",
           "DTCM space in KB to keep free for static data.">,
    Option<"buffersPerOperand", "buffers-per-operand", "int",
           /*default=*/"1",
           "Number of DTCM buffers for each input slice (2 for double "
           "buffering).">
  ];
}

def CoreIntNPUPromoteOperands : InterfacePass<"coreintnpu-promote-operands", "mlir::FunctionOpInterface"> {
  let summary = "Copies the tiles of the operands of a root op to DTCM";
  let description = [{
    Runs after the cache-level tiling, on a root op whose lowering config has
    a `promote_operands` entry (set by CoreIntNPUTileSizeSelectionDTCM). In the
    workgroup tile (DTCM tile), it copies each binding tile that the root op
    and the ops fused with it read into a DTCM tensor, with a
    `bufferization.materialize_in_destination` op. The root op accumulates in
    DTCM if the tile splits K or if its result is stored, and each stored
    result goes through an output staging buffer in DTCM: the store op copies
    it to memory when it bufferizes. After bufferization,
    CoreIntNPULowerDTCMCopies lowers the copies.

    First, the pass clones into the tile loop the elementwise producers (e.g.
    dequantizations) that IREE left out of it, because no tiled loop indexes
    their result. Thus their binding inputs get DTCM copies like the inputs of
    the producers that IREE fuses (the footprint model of
    CoreIntNPUTileSizeSelectionDTCM counts them too).

    The DTCM buffers are static `bufferization.alloc_tensor` ops in
    `#iree_codegen.workgroup_local`, with the upper bounds of the tile sizes,
    at the start of the workgroup loop body (or of the function if there is
    no workgroup loop). Each tile with dynamic sizes uses a slice of its
    buffer. Thus loop peeling does not clone the buffers, and the buffers
    become `memref.alloc` ops in the entry block of the function.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUPromoteOperandsPass()
  }];
  let dependentDialects = [
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::tensor::TensorDialect",
  ];
}

def CoreIntNPULowerDTCMCopies : InterfacePass<"coreintnpu-lower-dtcm-copies", "mlir::FunctionOpInterface"> {
  let summary = "Lowers the copies between memory and DTCM to vector loads and stores";
  let description = [{
    Runs after bufferization and the vector lowering (in the pre-LLVM hook of
    the CoreIntNPU target). It lowers each copy (a `memref.copy`, or a linalg
    copy on memrefs) whose source or target is in DTCM
    (`#iree_codegen.workgroup_local`) and whose rows are contiguous to loops
    of vector loads and stores along the rows. The last vector of a row has a
    mask if the length of the rows is not a multiple of the vector size.
    These copies are the tile copies of CoreIntNPUPromoteOperands; without this
    pass, the pre-LLVM hook makes a copy of fewer than 1024 elements one
    vector (GenericVectorizationPass), and IREE lowers the other copies to
    scalar loops.
    TODO(DMA): lower the copies to DMA transfers here, and keep the vector
    loops as the fallback.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPULowerDTCMCopiesPass()
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::vector::VectorDialect",
  ];
}

def CoreIntNPULimitLoopUnrolling : Pass<"coreintnpu-limit-loop-unrolling", "mlir::func::FuncOp"> {
  let summary = "Limit loop unrolling by annotating loops";
  let description = [{
    This pass limits unrolling with llvm.loop_annotation to disable further unrolling in LLVM.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPULimitLoopUnrollingPass()
  }];
  let options = [
    Option<"maxLoopUnrolling", "max-loop-unrolling", "int", /*default=*/"32",
           "Maximum unroll factor allowed for any loop (default: 32). LLVM unrolling can be too aggressive, which leads to ITCM overflow. Setting this to 1 effectively disables unrolling.">
  ];
}

def CoreIntNPUOptimizeVectorLoops : Pass<"coreintnpu-optimize-vector-loops", "mlir::func::FuncOp"> {
  let summary = "Restructure vectorized loops";
  let description = [{
    Accumulates loop-carried vector.reduction <add> sums in vectors, unrolls
    and unroll-and-jams small vectorized loops within the vector register
    budget, and interchanges 2-D broadcast nests.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUOptimizeVectorLoopsPass()
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::vector::VectorDialect"
  ];
  let options = [
    Option<"maxLoopUnrolling", "max-loop-unrolling", "int", /*default=*/"32",
           "Maximum unroll factor allowed for any loop in each unrolling step (default: 32).">,
    Option<"numVectorRegisters", "num-vector-registers", "int", /*default=*/"32",
           "Number of vector registers (default: 32).">,
    Option<"fastMath", "fast-math", "bool", /*default=*/"true",
           "Without the reassoc flag, also accumulate float sums of products of values widened from <= 16-bit types in vectors, which reorders the sum (default: true).">
  ];
}

def CoreIntNPUApproximateMath : Pass<"coreintnpu-approximate-math", "mlir::func::FuncOp"> {
  let summary = "Replace math ops with fast approximations";
  let description = [{
    Replaces f32, f16 and bf16 math.tanh, math.exp and math.erf, and the
    expansion of chlo.erfc that StableHLO emits, with approximations that are
    cheaper than the polynomial approximations from MLIR: a clamped [7/6]
    rational function for tanh, a range-reduced degree-6 polynomial for exp
    and Abramowitz & Stegun 7.1.28 for erf. They have no selects or table
    lookups. Inputs are clamped, so NaN inputs do not produce NaN results.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUApproximateMathPass()
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::math::MathDialect"
  ];
}

def CoreIntNPURestoreConvInputChannel : InterfacePass<"coreintnpu-restore-conv-input-channel", "mlir::FunctionOpInterface"> {
  let summary = "Restore the unit input channel of convolutions";
  let description = [{
    IREE's unit dim folding also drops the unit input channel of a
    convolution with a single-channel input, e.g. the first convolution of an
    audio or grayscale image model. The result has an output channel but no
    input channel, which IREE's convolution handling does not expect, so it
    is not decomposed and vectorized like other convolutions. This pass
    restores the unit input channel of channel-last convolutions, to run
    before InsertBatchDimForBatchlessConv.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPURestoreConvInputChannelPass()
  }];
  let dependentDialects = ["::mlir::tensor::TensorDialect"];
}

def CoreIntNPUPromoteBF16Accumulator : Pass<"coreintnpu-promote-bf16-accumulator"> {
  let summary = "Promote BF16 contraction, convolution, and reduction accumulators to FP32";
  let description = [{
    Rewrites BF16 contractions, convolutions, and sum/product reductions to
    accumulate into an FP32 init and truncate once after the reduction.
    Scheduled in global preprocessing so host and device agree.
    Host-only modules keep dynamic shapes in BF16.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUPromoteBF16AccumulatorPass()
  }];
}

def CoreIntNPUFoldIdentityBroadcast : Pass<"coreintnpu-fold-identity-broadcast"> {
  let summary = "Fold identity scf.if dynamic-broadcast branches";
  let description = [{
    Folds TosaToLinalg's rank >= 3 `scf.if (dim == 1)` dynamic-broadcast
    guards when the `then` branch broadcasts a dimension of size `dim` to an
    output `tensor.empty` of the same dynamic size `dim` (making the branch
    an identity copy). Scheduled in global preprocessing, before
    GlobalOptimization and DispatchCreation; host-only modules are skipped.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUFoldIdentityBroadcastPass()
  }];
}

def CoreIntNPUMatrixCodegen : InterfacePass<"coreintnpu-matrix-codegen", "mlir::FunctionOpInterface"> {
  let summary = "Lowers vector.contract to Zvt matrix inline assembly";
  let description = [{
    Lowers FP32, BF16, INT16 and INT8 vector.contract ops with a 16x16,
    16x32, 32x16, 32x32, 16x64, 64x16 or partial (M < 16, N in {8, 12})
    accumulator (and the scf.for K loop that yields them, when
    fusable) to Zvt inline assembly holding the accumulators in
    mt0..mt12, and +zvfbfwma BF16 vecmat K loops (VLEN 128) to
    vfwmaccbf16.vf. Other contractions in the function get MLIR's generic
    contract lowering.
  }];
  let constructor = "::mlir::coreintnpu_compiler::createCoreIntNPUMatrixCodegenPass()";
  let dependentDialects = [
    "::mlir::arith::ArithDialect", "::mlir::LLVM::LLVMDialect",
    "::mlir::memref::MemRefDialect", "::mlir::vector::VectorDialect",
    "::mlir::iree_compiler::IREE::Codegen::IREECodegenDialect"
  ];
}

def CoreIntNPUClampBufferAlignment : Pass<"coreintnpu-clamp-buffer-alignment", "mlir::ModuleOp"> {
  let summary = "Clamps buffer and constant global alignment to CoreIntNPU's 16-byte beat/ABI alignment";
  let description = [{
    Temporary CoreIntNPU-pipeline pass that clamps any explicit byte alignment
    greater than `kBufferAlignmentBytes` (16 bytes) on `memref.alloc`,
    `memref.alloca`, and `constant` `memref.global` / `llvm.mlir.global`
    (`LLVM::GlobalOp`) operations down to 16 bytes, matching current
    `VLEN = 128` CoreIntNPU 128-bit (16-byte) `Sram_Nx128` DTCM/ITCM beats and
    RISC-V `S128` ABI stack alignment. Skips buffers/globals whose type
    contains a `VectorType`, non-`constant` `memref.global` / `llvm.mlir.global`
    ops, and `memref.alloc` / `memref.alloca` ops with a direct
    `vector.type_cast` user (relying on CoreIntNPU's
    `splitVectorTransfersTo != "vector-transfers"`, `enableFullUnroll()`,
    `useVectorAlignment = false`, and `MemRefToLLVM` copying `memref.global`
    alignment only onto `llvm.mlir.global` instead of transitive view/symbol
    or `llvm.func` pointer walks). Scheduled at the start of
    `beforeLowerToLLVMHook` and on `modulePassManager` after
    `buildLLVMCPUCodegenPassPipeline` (skipping `LLVM::LLVMFuncOp` bodies via
    pre-order walk on the post-LLVM run).
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUClampBufferAlignmentPass()
  }];
}

def CoreIntNPUPromoteStackToDTCM : InterfacePass<"coreintnpu-promote-stack-to-dtcm", "mlir::FunctionOpInterface"> {
  let summary = "Promotes overflowing static stack allocas to DTCM workgroup local memory";
  let description = [{
    When a CoreIntNPU dispatch's cumulative static `memref.alloca` footprint
    exceeds `max_stack_allocation_size` (for example, a 1000-class Softmax
    intermediate `memref<1000xi32>` = 4,000 B under the default 4 KiB stack /
    3,072 B allocation limit), folds memref alias ops and promotes the largest
    safe entry-block static `memref.alloca` buffers into
    `#iree_codegen.workgroup_local` `memref.alloc` buffers as long as the total
    DTCM workgroup-local allocation remains within the DTCM tile budget.
    Dispatches whose stack allocations already fit are left unchanged.
  }];
  let constructor = [{
    ::mlir::coreintnpu_compiler::createCoreIntNPUPromoteStackToDTCMPass()
  }];
  let options = [
    Option<"dtcmSizeKb", "dtcm-size-kb", "int",
           /*default=*/"32",
           "Size of the DTCM in KB.">,
    Option<"stackSizeKb", "stack-size-kb", "int",
           /*default=*/"4",
           "Size of the stack in DTCM, in KB.">,
    Option<"dtcmReserveKb", "dtcm-reserve-kb", "int",
           /*default=*/"4",
           "DTCM space in KB to keep free for static data.">
  ];
  let dependentDialects = [
    "::mlir::memref::MemRefDialect",
    "::mlir::iree_compiler::IREE::Codegen::IREECodegenDialect"
  ];
}

#endif // IREE_COREINTNPU_PASSES

