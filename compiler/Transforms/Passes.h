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

#ifndef COMPILER_TRANSFORMS_PASSES_H_
#define COMPILER_TRANSFORMS_PASSES_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace mlir::coreintnpu_compiler {

enum class DumpOutputFormat {
  None = 0,
  Pretty = 1,
  Verbose = 2,
  CSV = 3,
  JSON = 4,
};

// Registers all CoreIntNPU passes.
void registerCoreIntNPUPasses();

#define GEN_PASS_DECL
#include "compiler/Transforms/Passes.h.inc"

std::unique_ptr<OperationPass<ModuleOp>>
createCoreIntNPUMaterializeDeviceTopologyPass();

std::unique_ptr<OperationPass<ModuleOp>> createCoreIntNPUAffinityAnnotationPass();
std::unique_ptr<OperationPass<ModuleOp>> createCoreIntNPUAffinityAnnotationPass(
    CoreIntNPUAffinityAnnotationOptions options);

std::unique_ptr<OperationPass<ModuleOp>>
createCoreIntNPUDumpAffinityExecutionProfilePass();
std::unique_ptr<OperationPass<ModuleOp>>
createCoreIntNPUDumpAffinityExecutionProfilePass(
    CoreIntNPUDumpAffinityExecutionProfileOptions options);

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUTileSizeSelectionDTCMPass();
std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUTileSizeSelectionDTCMPass(
    CoreIntNPUTileSizeSelectionDTCMOptions options);

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUPromoteOperandsPass();

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPULowerDTCMCopiesPass();

std::unique_ptr<Pass> createCoreIntNPULimitLoopUnrollingPass();
std::unique_ptr<Pass> createCoreIntNPULimitLoopUnrollingPass(
    CoreIntNPULimitLoopUnrollingOptions options);
std::unique_ptr<Pass> createCoreIntNPULimitLoopUnrollingPass(
    int maxLoopUnrolling);

std::unique_ptr<Pass> createCoreIntNPUOptimizeVectorLoopsPass();
std::unique_ptr<Pass> createCoreIntNPUOptimizeVectorLoopsPass(
    CoreIntNPUOptimizeVectorLoopsOptions options);

std::unique_ptr<Pass> createCoreIntNPUApproximateMathPass();

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPURestoreConvInputChannelPass();

std::unique_ptr<Pass> createCoreIntNPUPromoteBF16AccumulatorPass();

std::unique_ptr<Pass> createCoreIntNPUFoldIdentityBroadcastPass();

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUMatrixCodegenPass();

std::unique_ptr<OperationPass<ModuleOp>>
createCoreIntNPUClampBufferAlignmentPass();

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUPromoteStackToDTCMPass();
std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUPromoteStackToDTCMPass(
    CoreIntNPUPromoteStackToDTCMOptions options);

}  // namespace mlir::coreintnpu_compiler

#endif  // COMPILER_TRANSFORMS_PASSES_H_
