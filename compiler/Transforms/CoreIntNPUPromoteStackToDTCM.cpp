// Copyright 2026 CoreIntuition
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

#include "compiler/Target/Utils.h"
#include "compiler/Transforms/CoreIntNPUTileSizeSelectionUtils.h"
#include "compiler/Transforms/Passes.h"

// IREE:
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"

// MLIR:
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

// LLVM:
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

// Standard library:
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>

namespace mlir::coreintnpu_compiler {

#define GEN_PASS_DEF_COREINTNPUPROMOTESTACKTODTCM
#include "compiler/Transforms/Passes.h.inc"

namespace {

constexpr int64_t kMinWorkgroupLocalAlignment = 16;

// Computes the static byte footprint of a memref allocation, matching
// LLVMCPUCheckIRBeforeLLVMConversionPass when `roundToAlignment` is true.
std::optional<int64_t> computeStaticAllocationBytes(
    MemRefType memrefType, std::optional<uint64_t> alignment,
    bool roundToAlignment) {
  if (!memrefType.hasStaticShape()) return std::nullopt;
  FailureOr<int64_t> staticSizeBits = iree_compiler::getStaticShapeSizeInBits(
      memrefType, [](Type elementType) -> int64_t {
        return iree_compiler::IREE::Util::getTypeBitWidth(elementType);
      });
  if (failed(staticSizeBits) || *staticSizeBits < 0) return std::nullopt;
  int64_t sizeBits = *staticSizeBits;
  if (roundToAlignment && alignment && *alignment > 0) {
    int64_t alignBits = static_cast<int64_t>(*alignment) * 8;
    int64_t alignedUnits = llvm::divideCeil(sizeBits, alignBits);
    if (llvm::MulOverflow(alignedUnits, alignBits, sizeBits)) {
      return std::nullopt;
    }
  }
  return llvm::divideCeil(sizeBits, 8);
}

// Returns true if every user of `allocaOp` is a direct memory access operation
// that accepts `#iree_codegen.workgroup_local` and produces no memref result
// (satisfying LLVMCPUAssignWorkgroupLocalMemoryPass invariants).
bool hasOnlySafeDirectMemoryUsers(memref::AllocaOp allocaOp) {
  Value memref = allocaOp.getMemref();
  for (Operation *user : memref.getUsers()) {
    if (!isa<memref::LoadOp, memref::StoreOp, vector::LoadOp, vector::StoreOp,
             vector::TransferReadOp, vector::TransferWriteOp,
             vector::MaskedLoadOp, vector::MaskedStoreOp>(user)) {
      return false;
    }
    if (llvm::any_of(user->getResultTypes(),
                     [](Type t) { return isa<BaseMemRefType>(t); })) {
      return false;
    }
  }
  return true;
}

bool isWorkgroupLocalMemRef(Type type) {
  auto memrefType = dyn_cast<MemRefType>(type);
  return memrefType &&
         isa_and_nonnull<iree_compiler::IREE::Codegen::WorkgroupLocalMemoryAttr>(
             memrefType.getMemorySpace());
}

int64_t resolveMaxStackBytes(mlir::FunctionOpInterface funcOp,
                             int64_t stackSizeKb) {
  if (auto targetAttr =
          iree_compiler::IREE::HAL::ExecutableTargetAttr::lookup(funcOp)) {
    if (auto attr = targetAttr.getConfiguration().getAs<IntegerAttr>(
            "max_stack_allocation_size")) {
      return attr.getInt();
    }
  }
  return std::max<int64_t>(0, (stackSizeKb - 1) * 1024);
}

struct CoreIntNPUPromoteStackToDTCMPass final
    : impl::CoreIntNPUPromoteStackToDTCMBase<CoreIntNPUPromoteStackToDTCMPass> {
  using CoreIntNPUPromoteStackToDTCMBase::CoreIntNPUPromoteStackToDTCMBase;

  void runOnOperation() override {
    mlir::FunctionOpInterface funcOp = getOperation();
    if (funcOp.getFunctionBody().empty()) return;

    auto targetAttr =
        iree_compiler::IREE::HAL::ExecutableTargetAttr::lookup(funcOp);
    if (!targetAttr || targetAttr.getBackend().getValue() != "coreintnpu") {
      return;
    }

    const int64_t maxStackBytes = resolveMaxStackBytes(funcOp, stackSizeKb);
    const int64_t dtcmBudgetBytes =
        getDTCMTileBudgetBytes(dtcmSizeKb, stackSizeKb, dtcmReserveKb);
    if (dtcmBudgetBytes <= 0) return;

    // Measure current cumulative static stack allocations. Fast-path no-op
    // when the function already fits within the stack allocation limit.
    Block &entryBlock = funcOp.getFunctionBody().front();
    int64_t totalStackBytes = 0;
    bool hasAnyEntryAlloca = false;
    funcOp.walk([&](memref::AllocaOp allocaOp) {
      if (allocaOp->getBlock() == &entryBlock) hasAnyEntryAlloca = true;
      auto bytes = computeStaticAllocationBytes(
          allocaOp.getType(), allocaOp.getAlignment(),
          /*roundToAlignment=*/true);
      if (bytes) {
        if (llvm::AddOverflow(totalStackBytes, *bytes, totalStackBytes)) {
          totalStackBytes = std::numeric_limits<int64_t>::max();
        }
      }
    });
    if (!hasAnyEntryAlloca || totalStackBytes <= maxStackBytes) return;

    // Workgroup local memory assignment requires an unset dispatch_config.
    iree_compiler::IREE::Codegen::DispatchConfigOp configOp =
        iree_compiler::getDispatchConfigOp(funcOp);
    if (!configOp || configOp.getWorkgroupLocalMemoryAttr()) return;

    // Fold memref alias ops (e.g. memref.expand_shape / subview) into loads
    // and stores so promoted allocas have only direct memory-access users.
    {
      RewritePatternSet patterns(&getContext());
      memref::populateFoldMemRefAliasOpPatterns(patterns);
      GreedyRewriteConfig config;
      config.setUseTopDownTraversal(true);
      (void)applyPatternsGreedily(funcOp, std::move(patterns), config);
    }

    struct Candidate {
      memref::AllocaOp op;
      int64_t stackBytes;
      int64_t rawBytes;
      int64_t alignment;
    };
    SmallVector<Candidate> candidates;
    for (Operation &op : entryBlock) {
      auto allocaOp = dyn_cast<memref::AllocaOp>(&op);
      if (!allocaOp) continue;
      MemRefType memrefType = allocaOp.getType();
      if (!memrefType.hasStaticShape() || memrefType.getMemorySpace() ||
          !memrefType.getLayout().isIdentity() ||
          !allocaOp.getDynamicSizes().empty()) {
        continue;
      }
      if (!hasOnlySafeDirectMemoryUsers(allocaOp)) continue;

      auto stackBytes = computeStaticAllocationBytes(
          memrefType, allocaOp.getAlignment(), /*roundToAlignment=*/true);
      auto rawBytes = computeStaticAllocationBytes(
          memrefType, allocaOp.getAlignment(), /*roundToAlignment=*/false);
      if (!stackBytes || !rawBytes || *rawBytes <= 0) continue;

      int64_t align = std::max<int64_t>(
          static_cast<int64_t>(
              allocaOp.getAlignment().value_or(kBufferAlignmentBytes)),
          kMinWorkgroupLocalAlignment);
      candidates.push_back({allocaOp, *stackBytes, *rawBytes, align});
    }

    // Promote largest overflowing stack buffers first until under stack limit.
    llvm::stable_sort(candidates, [](const Candidate &a, const Candidate &b) {
      return a.stackBytes > b.stackBytes;
    });

    Attribute workgroupLocalSpace =
        iree_compiler::IREE::Codegen::WorkgroupLocalMemoryAttr::get(
            &getContext());

    // The assignment pass lays out buffers in IR order. A promotion may
    // increase the padding of an existing buffer later in the entry block.
    auto fitsInDtcm = [&](const Candidate &cand) {
      int64_t offset = 0;
      for (Operation &op : entryBlock) {
        int64_t size = cand.rawBytes;
        int64_t alignment = cand.alignment;
        if (&op != cand.op) {
          auto alloc = dyn_cast<memref::AllocOp>(op);
          if (!alloc || !isWorkgroupLocalMemRef(alloc.getType())) continue;
          auto bytes = computeStaticAllocationBytes(
              alloc.getType(), alloc.getAlignment(), /*roundToAlignment=*/false);
          if (!bytes) return false;
          size = *bytes;
          alignment = std::max<int64_t>(alloc.getAlignment().value_or(0),
                                        kMinWorkgroupLocalAlignment);
        }
        uint64_t aligned = llvm::alignTo(offset, alignment);
        if (aligned > static_cast<uint64_t>(dtcmBudgetBytes) ||
            size > dtcmBudgetBytes - static_cast<int64_t>(aligned))
          return false;
        offset = static_cast<int64_t>(aligned) + size;
      }
      return true;
    };

    for (Candidate &cand : candidates) {
      if (totalStackBytes <= maxStackBytes) break;
      if (!fitsInDtcm(cand)) continue;

      MemRefType oldType = cand.op.getType();
      MemRefType newType =
          MemRefType::get(oldType.getShape(), oldType.getElementType(),
                          AffineMap(), workgroupLocalSpace);
      OpBuilder builder(cand.op);
      auto allocOp = memref::AllocOp::create(
          builder, cand.op.getLoc(), newType, ValueRange{},
          builder.getI64IntegerAttr(cand.alignment));
      cand.op.replaceAllUsesWith(allocOp.getMemref());
      cand.op.erase();

      totalStackBytes -= cand.stackBytes;
    }
  }
};

}  // namespace

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUPromoteStackToDTCMPass() {
  return std::make_unique<CoreIntNPUPromoteStackToDTCMPass>();
}

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUPromoteStackToDTCMPass(
    CoreIntNPUPromoteStackToDTCMOptions options) {
  return std::make_unique<CoreIntNPUPromoteStackToDTCMPass>(std::move(options));
}

}  // namespace mlir::coreintnpu_compiler
