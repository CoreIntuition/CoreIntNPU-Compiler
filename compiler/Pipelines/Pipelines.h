#pragma once

#include "mlir/Pass/PassManager.h"

namespace mlir::coreintnpu_compiler {

void buildTOSAInputConversionPassPipeline(OpPassManager &passManager);

void registerTOSAConversionPasses();

}  // namespace mlir::coreintnpu_compiler
