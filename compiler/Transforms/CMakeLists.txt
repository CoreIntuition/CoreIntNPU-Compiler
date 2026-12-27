# Copyright 2026 Google LLC
# Modifications Copyright 2026 CoreIntuition
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

iree_tablegen_library(
  NAME
    PassesIncGen
  TD_FILE
    "Passes.td"
  OUTS
    --gen-pass-decls compiler/Transforms/Passes.h.inc
)

iree_cc_library(
  NAME
    Transforms
  HDRS
    "CoreIntNPUTileSizeSelectionFootprint.h"
    "CoreIntNPUTileSizeSelectionRVV.h"
    "CoreIntNPUTileSizeSelectionUtils.h"
    "DeviceUtils.h"
    "Passes.h"
  TEXTUAL_HDRS
    "compiler/Transforms/Passes.h.inc"
  SRCS
    "CoreIntNPUAffinityAnnotation.cpp"
    "CoreIntNPUApproximateMath.cpp"
    "CoreIntNPUClampBufferAlignment.cpp"
    "CoreIntNPUDumpAffinityExecutionProfile.cpp"
    "CoreIntNPUFoldIdentityBroadcast.cpp"
    "CoreIntNPULimitLoopUnrolling.cpp"
    "CoreIntNPULowerDTCMCopies.cpp"
    "CoreIntNPUMaterializeDeviceTopology.cpp"
    "CoreIntNPUMatrixCodegen.cpp"
    "CoreIntNPUOptimizeVectorLoops.cpp"
    "CoreIntNPUPromoteBF16Accumulator.cpp"
    "CoreIntNPUPromoteOperands.cpp"
    "CoreIntNPUPromoteStackToDTCM.cpp"
    "CoreIntNPURestoreConvInputChannel.cpp"
    "CoreIntNPUTileSizeSelectionDTCM.cpp"
    "CoreIntNPUTileSizeSelectionFootprint.cpp"
    "CoreIntNPUTileSizeSelectionRVV.cpp"
    "CoreIntNPUTileSizeSelectionUtils.cpp"
    "DeviceUtils.cpp"
    "Passes.cpp"
  INCLUDES
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
  DEPS
    ::PassesIncGen
    coreintnpu_compiler::Target::Utils
    iree::compiler::Codegen::Dialect::CPU::IR::IREECPUDialect
    iree::compiler::Codegen::Dialect::Codegen::IR::IREECodegenDialect
    iree::compiler::Codegen::Utils
    iree::compiler::Dialect::Flow::IR
    iree::compiler::Dialect::HAL::Analysis
    iree::compiler::Dialect::HAL::IR
    iree::compiler::Dialect::LinalgExt::IR
    iree::compiler::Dialect::Stream::IR
    iree::compiler::Dialect::TensorExt::IR
    iree::compiler::Dialect::Util::IR
    LLVMSupport
    MLIRAffineDialect
    MLIRArithDialect
    MLIRArithUtils
    MLIRBufferizationDialect
    MLIRCastInterfaces
    MLIRDestinationStyleOpInterface
    MLIRFuncDialect
    MLIRFunctionInterfaces
    MLIRIR
    MLIRLLVMDialect
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRLinalgUtils
    MLIRMathDialect
    MLIRMemRefDialect
    MLIRMemRefTransforms
    MLIRPass
    MLIRSCFDialect
    MLIRSCFTransforms
    MLIRSideEffectInterfaces
    MLIRTensorDialect
    MLIRTilingInterface
    MLIRTosaDialect
    MLIRTransformUtils
    MLIRValueBoundsOpInterface
    MLIRVectorDialect
    MLIRVectorTransforms
    MLIRViewLikeInterface
  PUBLIC
)
