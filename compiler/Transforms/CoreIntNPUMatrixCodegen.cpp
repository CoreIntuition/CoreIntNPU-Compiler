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

#include "compiler/Target/Utils.h"
#include "compiler/Transforms/CoreIntNPUTileSizeSelectionUtils.h"
#include "compiler/Transforms/Passes.h"

// IREE:
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"

// MLIR:
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

// LLVM:
#include "llvm/Support/FormatVariadic.h"

// Standard library:
#include <functional>

//===----------------------------------------------------------------------===//
// CoreIntNPU Matrix Codegen Pass
//
// Lowers vector.contract to Zvt matrix instructions (msetmtype, vtzero,
// vtmms.tvv / vtfmm.tvv / vtfmm.alt.tvv, vtmv).
//
// Supports FP32/BF16->FP32 and INT16/INT8->INT32 in 16x16, 16x32, 32x16,
// 32x32, 16x64, 64x16 and partial tile shapes. A contraction yielded by an
// scf.for reduction (constant bounds, step 1, k the row or innermost index of
// A and B, no memory writes in the body) replaces the whole loop with one
// inline-asm K loop holding the accumulators in mt0..mt12, also inside
// enclosing reduction loops (seeded before and drained after them); otherwise
// each iteration runs its own multiply block. +zvfbfwma BF16 vecmat K loops are
// lowered to vfwmaccbf16.vf.
//
// The tiles start from vtzero for a zero `acc`, or are seeded row by row
// (vle32.v + vtmv.t.v) when `acc` is a row-major tile load; any other `acc`
// is left to the generic lowering.
//===----------------------------------------------------------------------===//

namespace mlir::coreintnpu_compiler {

#define GEN_PASS_DEF_COREINTNPUMATRIXCODEGEN
#include "compiler/Transforms/Passes.h.inc"

namespace {

// A memref and the indices of a tile's first element.
struct TileAddr {
  Value base;
  SmallVector<Value> indices;
  int64_t rowStep = 1;
  int rowDim = -2;
  explicit operator bool() const { return base != nullptr; }
};

// Resolved per-channel Q31 requantization parameters for VLEN=256 Zvt drain.
struct PerChannelRequantParams {
  TileAddr bias;   // Optional per-channel i32 bias
  TileAddr mul;    // Per-channel i32 Q31 multiplier
  TileAddr shift;  // Per-channel i8 or i32 TOSA shift (31 + right_shift)
  int32_t outputZp = 0;
  int32_t clampMin = -128;
  int32_t clampMax = 127;
};

// If `elems` are extracted from one vector at the flattened positions 0, step,
// 2 * step, ..., returns the vector and the step (1 for a single element).
std::pair<Value, int64_t> getStridedExtractSource(ValueRange elems) {
  auto ex0 = elems.front().getDefiningOp<vector::ExtractOp>();
  if (!ex0 || ex0.getSourceVectorType().isScalable()) return {};
  SmallVector<int64_t> basis =
      computeStrides(ex0.getSource().getType().getShape());
  int64_t step = 1;
  for (auto [i, e] : llvm::enumerate(elems)) {
    auto ex = e.getDefiningOp<vector::ExtractOp>();
    if (!ex || ex.getSource() != ex0.getSource() || ex.hasDynamicPosition() ||
        ex.getStaticPosition().size() != basis.size())
      return {};
    int64_t pos = linearize(ex.getStaticPosition(), basis);
    if (i == 1) step = pos;
    if (pos != static_cast<int64_t>(i) * step) return {};
  }
  return {ex0.getSource(), step};
}

// Peels widening casts and shape/broadcast wrappers to find the underlying
// source vector. Keep the producers that this function reads through in sync
// with isZvtReadableInputs in CoreIntNPUTileSizeSelectionUtils.cpp, which the
// DTCM tile-size selection uses.
Value traceToSourceValue(Value val) {
  while (Operation* def = val.getDefiningOp()) {
    if (auto fe = dyn_cast<vector::FromElementsOp>(def)) {
      // In-order extracts from position 0 stand for their source vector.
      auto [src, step] = getStridedExtractSource(fe.getElements());
      if (!src || step != 1 ||
          cast<VectorType>(src.getType()).getNumElements() <= 1)
        break;
      val = src;
      continue;
    }
    // Only a zero-offset, unit-stride slice starts where its source starts.
    if (auto slice = dyn_cast<vector::ExtractStridedSliceOp>(def)) {
      if (slice.hasNonUnitStrides() ||
          !llvm::all_of(slice.getOffsets(), isZeroInteger))
        break;
    } else if (auto bc = dyn_cast<vector::BroadcastOp>(def)) {
      // Reject broadcasts that replicate elements rather than adding unit dims.
      auto srcVt = dyn_cast<VectorType>(bc.getSourceType());
      if ((srcVt ? srcVt.getNumElements() : 1) !=
          bc.getResultVectorType().getNumElements())
        break;
    } else if (!isa<arith::ExtFOp, arith::ExtSIOp, vector::ShapeCastOp>(def)) {
      break;
    }
    val = def->getOperand(0);
  }
  return val;
}

// Drops widening ext and shape_cast ops, as the asm reads the narrow input
// elements.
Value stripExt(Value v) {
  while (isa_and_nonnull<arith::ExtFOp, arith::ExtSIOp, vector::ShapeCastOp>(
      v.getDefiningOp()))
    v = v.getDefiningOp()->getOperand(0);
  return v;
}

// Returns true if the inputs and the accumulator of `op` have Zvt element
// types, looking through widening extensions. Keep in sync with
// isZvtReadableInputs in CoreIntNPUTileSizeSelectionUtils.cpp.
bool hasZvtElementTypes(vector::ContractionOp op) {
  return isZvtElementTypes(
      getElementTypeOrSelf(traceToSourceValue(op.getLhs())),
      getElementTypeOrSelf(traceToSourceValue(op.getRhs())),
      getElementTypeOrSelf(op.getAccType()));
}

// The extra wide pair drains directly into the result. Shapes that may
// require scratch must also be handled by the DTCM footprint model.
bool isSupportedMatrixContraction(vector::ContractionOp op, bool& swap,
                                  int64_t vlen) {
  auto accTy = dyn_cast<VectorType>(op.getAccType());
  if (!accTy || (accTy.getRank() != 1 && accTy.getRank() != 2) ||
      accTy.isScalable())
    return false;
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  bool rank1 = accTy.getRank() == 1;
  unsigned nDim = maps[2].getDimPosition(rank1 ? 0 : 1);
  unsigned mDim = rank1 ? nDim : maps[2].getDimPosition(0);
  swap = !rank1 && maps[1].isFunctionOfDim(mDim);
  if (swap) std::swap(maps[0], maps[1]);
  Value lhs = swap ? op.getRhs() : op.getLhs();
  Value rhs = swap ? op.getLhs() : op.getRhs();
  int64_t m = rank1 ? 1 : accTy.getDimSize(0), n = accTy.getShape().back();
  bool widePair = vlen == 256 && (m == 32 || m == 64) && n == 64 && !swap;
  if ((!widePair && !isZvtAccumulatorShape(m, n, rank1, swap)) ||
      cast<VectorType>(lhs.getType()).getNumElements() != m ||
      cast<VectorType>(rhs.getType()).getNumElements() != n)
    return false;
  auto iters = op.getIteratorTypes().getValue();
  return op.getKind() == vector::CombiningKind::ADD &&
         vector::isParallelIterator(iters[mDim]) &&
         vector::isParallelIterator(iters[nDim]) &&
         maps[0].isFunctionOfDim(mDim) != rank1 &&
         maps[1].isFunctionOfDim(nDim);
}

void createInlineAsm(OpBuilder& b, Location loc, StringRef asmStr,
                     StringRef constraints, ValueRange operands) {
  LLVM::InlineAsmOp::create(
      b, loc, TypeRange{}, operands, b.getStringAttr(asmStr),
      b.getStringAttr(constraints), /*has_side_effects=*/b.getUnitAttr(),
      /*is_align_stack=*/nullptr, /*tail_call_kind=*/nullptr,
      /*convergent=*/nullptr, /*asm_dialect=*/nullptr,
      /*operand_attrs=*/nullptr);
}

// Returns the byte address of `addr` and its row stride in bytes.
// The innermost stride must be 1.
std::array<Value, 2> extractPtrAndStride(OpBuilder& b, Location loc,
                                         const TileAddr& addr) {
  auto s = memref::ExtractStridedMetadataOp::create(b, loc, addr.base);
  auto strides = s.getStrides();
  Value base =
      memref::ExtractAlignedPointerAsIndexOp::create(b, loc, s.getBaseBuffer());
  int64_t elBytes = getElementTypeOrSelf(addr.base).getIntOrFloatBitWidth() / 8;
  Value bytes = arith::ConstantIndexOp::create(b, loc, elBytes);
  Value off = arith::AddIOp::create(b, loc, s.getOffset(), addr.indices.back());
  for (auto [idx, stride] : llvm::zip(llvm::drop_end(addr.indices), strides))
    off = arith::AddIOp::create(b, loc, off,
                                arith::MulIOp::create(b, loc, idx, stride));
  Value rowStride =
      arith::ConstantIndexOp::create(b, loc, elBytes * addr.rowStep);
  if (strides.size() >= 2) {
    int rd = addr.rowDim < 0 ? static_cast<int>(strides.size()) + addr.rowDim
                             : addr.rowDim;
    rowStride = arith::MulIOp::create(b, loc, strides[rd], rowStride);
  }
  Value ptr = arith::AddIOp::create(b, loc, base,
                                    arith::MulIOp::create(b, loc, off, bytes));
  return {arith::IndexCastOp::create(b, loc, b.getI32Type(), ptr),
          arith::IndexCastOp::create(b, loc, b.getI32Type(), rowStride)};
}

// A clobber names one register, so list each LMUL4 group in full.
constexpr const char* kClobbers =
    "~{t0},~{t1},~{t2},~{t3},~{t4},~{t5},~{t6},~{v0},~{v1},~{v2},~{v3},"
    "~{v4},~{v5},~{v6},~{v7},~{v8},~{v9},~{v10},~{v11},~{v12},~{v13},"
    "~{v14},~{v15},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},"
    "~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{memory}";

// msetmtype operands (decode: third_party/coreintnpu .../design/RvvFrontEnd.sv).
// mtype (rs1): tm = bits[23:10], tk = bits[7:5], mtwiden = bits[1:0]. The tile edge
// is VLEN/8; mtwiden is 3 for i8 (TWIDEN=4), 2 for bf16/i16 and 1 for f32.
// vtype (rs2): SEW = bits[5:3], LMUL = bits[2:0], altfmt = bit 8. altfmt makes
// the *second* operand signed INT8 / INT16 / BF16; the opcode does so for the
// first (vtmms, vtfmm.alt). FP32 leaves it clear. vtype is 256 (SEW8, LMUL1,
// altfmt) for i8, 265 (SEW16, LMUL2, altfmt) for bf16/i16 and 18 (SEW32, LMUL4)
// for f32.
// Programs mtype/vtype, then TN (msetmtype zeroes vl). Emitted per block, as
// LLVM may insert a vset* between blocks, which clears mtype and vtype.altfmt.
// Clobbers t5 and t6. A null `elTy` selects the 32-bit accumulator config.
std::string emitTileConfigAsm(Type elTy = {}, int64_t tk = 1, int64_t tn = 16,
                              int64_t edge = 16) {
  unsigned bits = elTy ? elTy.getIntOrFloatBitWidth() : 32;
  int w = bits == 8 ? 3 : (bits == 16 ? 2 : 1);
  return llvm::formatv(
      "li t5, {0}\n\tli t6, {1}\n\tmsetmtype t5, t6\n\tli t6, {2}\n\t"
      "msettn zero, t6\n\t",
      (edge << 10) | (tk << 5) | w, w == 3 ? 256 : (w == 2 ? 265 : 18), tn);
}

// Drain four rows at a time. Add the bias in i32 before narrowing to
// preserve wrapping addi at INT32_MAX. VXRM=RDN implements arithmetic shift;
// saturating twice gives exactly the signed i8 clamp. Restore VXRM/VXSAT.
std::string emitRequantizedRows(int64_t tilesM, int64_t tilesN, StringRef ptr,
                                StringRef stride) {
  std::string code = "csrrwi t2, vcsr, 4\n\t";
  auto emit = [&](const char* f, auto... args) {
    code += llvm::formatv(f, args...).str();
  };
  for (int m = 0; m < tilesM; ++m) {
    for (int n = 0; n < tilesN; ++n) {
      int tile = m * tilesN + n;
      emit("lui t0, {0}\n\taddi t4, {1}, {2}\n\t", tile << 17, ptr, n * 32);
      if (m) emit("slli t3, {0}, 5\n\tadd t4, t4, t3\n\t", stride);
      code += "li t1, 8\n\t2:\n\t";
      code += emitTileConfigAsm({}, 1, 32, 32);
      for (int i = 0; i < 4; ++i)
        emit("vtmv.v.t v{0}, t0\n\taddi t0, t0, 1\n\t", i * 4);
      for (int i = 0; i < 4; ++i) emit("vadd.vi v{0}, v{0}, 2\n\t", i * 4);
      code += "vsetvli zero, zero, e16, m2, ta, ma\n\t";
      for (int i = 0; i < 4; ++i)
        emit("vnclip.wi v{0}, v{1}, 2\n\t", 16 + i * 2, i * 4);
      code += "vsetvli zero, zero, e8, m1, ta, ma\n\t";
      for (int i = 0; i < 4; ++i)
        emit(
            "vnclip.wi v{0}, v{1}, 0\n\tvse8.v v{0}, (t4)\n\t"
            "add t4, t4, {2}\n\t",
            i, 16 + i * 2, stride);
      code += "addi t1, t1, -1\n\tbnez t1, 2b\n\t";
    }
  }
  return code + "csrw vcsr, t2\n\t";
}

// Drain accumulator tiles with fused per-channel TFLite/TOSA DOUBLE_ROUND Q31
// requantization:
//   sum    = acc + bias[c]                       (optional bias)
// For shifts >= 31:
//   y      = vsmul(sum, mul[c])                  (vxrm=0, ties up)
//   y'     = (r[c] != 0 && y < 0) ? sat(y-1) : y (ties away from zero for r>0)
//   scaled = vssra(y', r[c])                     (r[c] = tosa_shift[c] - 31)
//   out    = clamp(wrap_i32(scaled + zy), clampMin, clampMax) as i8
// Loads per-channel vectors once per column tile (n) and drains two rows per
// iteration (16 iterations per 32x32 tile). Preserves vcsr across the drain.
std::string emitPerChannelRequantizedRows(
    int64_t tilesM, int64_t tilesN, StringRef ptr, StringRef stride,
    StringRef mulPtr, StringRef shiftPtr, StringRef biasPtr,
    bool shiftIsI8, int32_t outputZp, int32_t clampMin, int32_t clampMax) {
  std::string code = "csrrw t2, vcsr, zero\n\t";
  auto emit = [&](const char* f, auto... args) {
    code += llvm::formatv(f, args...).str();
  };
  for (int n = 0; n < tilesN; ++n) {
    // Load per-channel shift[n*32..n*32+31] into v12..v15 (e32, m4),
    // subtract 31 and remember which lanes require a full product.
    emit("li t3, 32\n\t");
    if (shiftIsI8) {
      code += "vsetvli zero, t3, e8, m1, ta, ma\n\t";
      if (n == 0)
        emit("vle8.v v28, ({0})\n\t", shiftPtr);
      else
        emit("addi t3, {0}, {1}\n\tvle8.v v28, (t3)\n\t", shiftPtr, n * 32);
      code += "vsetvli zero, zero, e32, m4, ta, ma\n\tvzext.vf4 v12, v28\n\t";
    } else {
      code += "vsetvli zero, t3, e32, m4, ta, ma\n\t";
      if (n == 0)
        emit("vle32.v v12, ({0})\n\t", shiftPtr);
      else
        emit("addi t3, {0}, {1}\n\tvle32.v v12, (t3)\n\t", shiftPtr, n * 128);
      code += "li t3, 255\n\tvand.vx v12, v12, t3\n\t";
    }
    code += "li t3, 31\n\tvsub.vx v12, v12, t3\n\tvmslt.vx v1, v12, zero\n\t";
    // Load per-channel Q31 multiplier into v8..v11.
    if (n == 0)
      emit("vle32.v v8, ({0})\n\t", mulPtr);
    else
      emit("addi t3, {0}, {1}\n\tvle32.v v8, (t3)\n\t", mulPtr, n * 128);
    // Load optional per-channel i32 bias into v4..v7.
    if (!biasPtr.empty()) {
      if (n == 0)
        emit("vle32.v v4, ({0})\n\t", biasPtr);
      else
        emit("addi t3, {0}, {1}\n\tvle32.v v4, (t3)\n\t", biasPtr, n * 128);
    }
    for (int m = 0; m < tilesM; ++m) {
      int tile = m * tilesN + n;
      emit("lui t0, {0}\n\taddi t4, {1}, {2}\n\t", tile << 17, ptr, n * 32);
      if (m) emit("slli t3, {0}, 5\n\tadd t4, t4, t3\n\t", stride);
      code += "li t1, 16\n\t2:\n\t";
      code += emitTileConfigAsm({}, 1, 32, 32);
      code +=
          "vtmv.v.t v16, t0\n\taddi t0, t0, 1\n\t"
          "vtmv.v.t v20, t0\n\taddi t0, t0, 1\n\t"
          "vsetvli zero, zero, e32, m4, ta, mu\n\t";
      if (!biasPtr.empty())
        code += "vadd.vv v16, v16, v4\n\tvadd.vv v20, v20, v4\n\t";
      // For s < 31, rounding to Q31 first would discard significant bits.
      // Reconstruct the low 32 bits of round(product / 2^s) from the signed
      // high and unsigned low words. RVV uses the bottom five shift bits:
      // r-1 = s-32 and -(r-1) = 32-s. Add to propagate rounding carries.
      code += "vcpop.m t3, v1\n\tbeqz t3, 3f\n\t"
              "vmv1r.v v0, v1\n\tvadd.vi v12, v12, -1\n\t";
      for (int row : {16, 20}) {
        emit("vmulh.vv v24, v{0}, v8\n\tvmul.vv v28, v{0}, v8\n\t"
             "vssrl.vv v28, v28, v12\n\tvrsub.vi v12, v12, 0\n\t"
             "vsll.vv v24, v24, v12\n\tvrsub.vi v12, v12, 0\n\t"
             "vadd.vv v{0}, v24, v28, v0.t\n\t", row);
      }
      code +=
          "vadd.vi v12, v12, 1\n\t3:\n\t"
          "vmnot.m v0, v1\n\t"
          "vsmul.vv v16, v16, v8, v0.t\n\tvsmul.vv v20, v20, v8, v0.t\n\t"
          "vmsgt.vi v0, v12, 0\n\t"
          "vsra.vi v24, v16, 31\n\tvsra.vi v28, v20, 31\n\t"
          "vsadd.vv v16, v16, v24, v0.t\n\tvsadd.vv v20, v20, v28, v0.t\n\t"
          "vmnot.m v0, v1\n\t"
          "vssra.vv v16, v16, v12, v0.t\n\tvssra.vv v20, v20, v12, v0.t\n\t";
      if (outputZp != 0)
        emit("li t3, {0}\n\tvadd.vx v16, v16, t3\n\tvadd.vx v20, v20, t3\n\t",
             outputZp);
      code +=
          "vsetvli zero, zero, e16, m2, ta, ma\n\t"
          "vnclip.wi v24, v16, 0\n\tvnclip.wi v26, v20, 0\n\t"
          "vsetvli zero, zero, e8, m1, ta, ma\n\t"
          "vnclip.wi v28, v24, 0\n\tvnclip.wi v29, v26, 0\n\t";
      if (clampMin > -128)
        emit("li t3, {0}\n\tvmax.vx v28, v28, t3\n\tvmax.vx v29, v29, t3\n\t",
             clampMin);
      if (clampMax < 127)
        emit("li t3, {0}\n\tvmin.vx v28, v28, t3\n\tvmin.vx v29, v29, t3\n\t",
             clampMax);
      emit(
          "vse8.v v28, (t4)\n\tadd t4, t4, {0}\n\t"
          "vse8.v v29, (t4)\n\tadd t4, t4, {0}\n\t"
          "addi t1, t1, -1\n\tbnez t1, 2b\n\t",
          stride);
    }
  }
  return code + "csrw vcsr, t2\n\t";
}

// Two adjacent 32-column tiles form one 256-byte row of i32. Read
// corresponding halves into consecutive register groups for one store.
std::string emitWideRows(int64_t tilesM, StringRef ptr) {
  std::string code = emitTileConfigAsm({}, 1, 32, 32);
  code += llvm::formatv("mv t4, {0}\n\t", ptr);
  for (int m = 0; m < tilesM; ++m) {
    code += llvm::formatv("lui t0, {0}\n\tlui t1, {1}\n\tli t2, 8\n\t2:\n\t",
                          m << 18, (m << 18) + (1 << 17));
    for (int i = 0; i < 4; ++i)
      code += llvm::formatv(
          "vtmv.v.t v{0}, t0\n\tvtmv.v.t v{1}, t1\n\t"
          "addi t0, t0, 1\n\taddi t1, t1, 1\n\t"
          "vs8r.v v{0}, (t4)\n\taddi t4, t4, 256\n\t",
          i * 8, i * 8 + 4);
    code += "addi t2, t2, -1\n\tbnez t2, 2b\n\t";
  }
  return code;
}

// Prove contiguity from the actual buffer layout, including subviews.
// A 64-column vector tile by itself says nothing about the row pitch.
bool hasDense64Rows(const TileAddr& addr) {
  if (!addr || addr.rowStep != 1) return false;
  auto ty = cast<MemRefType>(addr.base.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(ty.getStridesAndOffset(strides, offset)) &&
         strides.size() >= 2 && strides.end()[-2] == 64 && strides.back() == 1;
}

// Drains accumulator tiles mt0..mt12 to memory via vtmv.v.t + vse32.v (for a
// bf16 `outElTy`, vfncvtbf16.f.f.w + vse16.v, 4 rows at a time) or, with a null
// `outElTy`, seeds them from memory via vle32.v + vtmv.t.v.
// `ptrReg`/`strideReg` name the asm operands holding the pointer and stride.
// Clobbers t0-t6 and v0-v31.
std::string emitTileRowsAsm(int64_t numTilesM, int64_t numTilesN,
                            StringRef ptrReg, StringRef strideReg, Type outElTy,
                            int64_t rowsM, int64_t colsN, int64_t edge = 16) {
  if (edge == 32 && outElTy && outElTy.isInteger(8))
    return emitRequantizedRows(numTilesM, numTilesN, ptrReg, strideReg);
  bool isBF16 = outElTy && outElTy.isBF16();
  int64_t tn = std::min(colsN, edge);
  std::string asmStr = (isBF16 ? llvm::formatv("li t1, {0}\n\t", tn).str()
                               : emitTileConfigAsm({}, 1, tn, edge)) +
                       llvm::formatv("mv t5, {0}\n\t", strideReg).str();
  const char* lui[] = {"li t0, 0\n\t", "lui t0, 0x20000\n\t",
                       "lui t0, 0x40000\n\t", "lui t0, 0x60000\n\t"};
  std::string move;
  if (isBF16) {
    // Move 4 rows under the f32 config (TK=1), then narrow them under the bf16
    // one.
    move =
        "li t2, 16417\n\tli t3, 18\n\tmsetmtype t2, t3\n\tmsettn zero, t1\n\t";
    for (int r : {8, 16, 20, 24})
      move += llvm::formatv("vtmv.v.t v{0}, t0\n\taddi t0, t0, 1\n\t", r);
    move +=
        "li t2, 16418\n\tli t3, 265\n\tmsetmtype t2, t3\n\tmsettn zero, t1\n\t";
    for (int r : {8, 16, 20, 24})
      move += llvm::formatv(
          "vfncvtbf16.f.f.w v12, v{0}\n\tvse16.v v12, (t4)\n\t"
          "add t4, t4, t5\n\t",
          r);
  } else {
    move = std::string(!outElTy ? "vle32.v v0, (t4)\n\tvtmv.t.v t0, v0\n\t"
                                : "vtmv.v.t v0, t0\n\tvse32.v v0, (t4)\n\t") +
           "add t4, t4, t5\n\taddi t0, t0, 1\n\t";
  }
  int64_t rows = std::min(rowsM, edge);
  int64_t iters = isBF16 ? rows / 4 : rows;
  int64_t unroll = !isBF16 && iters % 4 == 0 ? 4 : 1;
  std::string body;
  for (int64_t u = 0; u < unroll; ++u) body += move;
  for (int64_t m = 0; m < numTilesM; ++m) {
    for (int64_t n = 0; n < numTilesN; ++n) {
      int64_t t = m * numTilesN + n;
      if (!m || numTilesN > 1)
        asmStr += m ? llvm::formatv("slli t4, t5, {1}\n\tadd t4, {0}, t4\n\t",
                                    ptrReg, edge == 32 ? 5 : 4)
                          .str()
                    : llvm::formatv("mv t4, {0}\n\t", ptrReg).str();
      if (n)
        asmStr +=
            llvm::formatv("addi t4, t4, {0}\n\t", n * edge * (isBF16 ? 2 : 4));
      if (iters == unroll)
        asmStr += llvm::formatv("{0}{1}", lui[t], body);
      else
        asmStr += llvm::formatv(
            "{0}li t6, {1}\n\t{2}:\n\t{3}addi t6, t6, -1\n\tbnez t6, {2}b\n\t",
            lui[t], iters / unroll, t + 2, body);
    }
  }
  return asmStr;
}

// Clears the tiles (vtfmm/vtmms accumulate in place) under the 32-bit
// accumulator config. Clobbers t5 and t6.
std::string emitTileZeroAsm(int64_t numTilesM, int64_t numTilesN,
                            int64_t edge = 16) {
  std::string asmStr = emitTileConfigAsm({}, 1, edge, edge);
  for (int64_t t = 0; t < numTilesM * numTilesN; ++t)
    asmStr += llvm::formatv("vtzero mt{0}\n\t", t * 4);
  return asmStr;
}

// Returns the base register of Zvt operand slot `slot`. Zvt operand bases
// are LMUL-aligned (LMUL = inBytes) and in the first 8 / KMAX registers of
// their 8-register group (KMAX = 4 / inBytes), so slot pairs share a group.
int64_t getZvtOperandBase(int64_t slot, int64_t inBytes) {
  return 8 * (slot / 2) + (slot % 2) * inBytes;
}

// Each dense group fills eight registers per input. Alternate between
// (v24, v8) and (v16, v0) to load the next pair while the current four
// products issue. Peel the last pair so we never read beyond K.
std::string emitDenseQuad(Type inputElTy, int64_t groups) {
  assert(groups >= 2 && groups % 2 == 0);
  int64_t bits = inputElTy.getIntOrFloatBitWidth();
  int64_t width = bits / 8;
  std::string code;
  auto load = [&](int reg, int ptr) {
    code += llvm::formatv("vl8re{0}.v v{1}, (t{2})\n\taddi t{2}, t{2}, 256\n\t",
                          bits, reg, ptr);
  };
  auto product = [&](int bank, bool next) {
    int a = 24 - 8 * bank, b = 8 - 8 * bank;
    for (int tile = 0; tile < 4; ++tile) {
      code += llvm::formatv("{0} mt{1}, v{2}, v{3}\n\t",
                            getZvtMatmulMnemonic(inputElTy), 4 * tile,
                            a + (tile / 2) * width, b + (tile % 2) * width);
      if (next && tile == 0) load(16 + 8 * bank, 0);
      if (next && tile == 2) load(8 * bank, 2);
    }
  };
  load(24, 0);
  load(8, 2);
  if (groups > 2) {
    code += llvm::formatv("li t6, {0}\n\t1:\n\t", groups / 2 - 1);
    product(0, true);
    product(1, true);
    code += "addi t6, t6, -1\n\tbnez t6, 1b\n\t";
  }
  product(0, true);
  product(1, false);
  return code;
}

// Each segment load supplies two K groups of 32 rows. Consume the
// upper rows first to keep the lower load off their dependency path.
// The next upper panel may replace v16..v23 after its last field move.
std::string emitRowQuad(Type inputElTy, int64_t pairs) {
  int64_t bits = inputElTy.getIntOrFloatBitWidth();
  int64_t width = bits / 8;
  int64_t tk = 4 / width;
  std::string code;
  auto loadA = [&](int half) {
    int ptr = half ? 5 : 0;
    code += llvm::formatv(
        "vlsseg{0}e{1}.v v{2}, (t{3}), t1\n\t"
        "addi t{3}, t{3}, 8\n\t",
        2 * tk, bits, 16 + 8 * half, ptr);
  };
  auto loadB = [&]() {
    code += llvm::formatv("vl8re{0}.v v8, (t2)\n\taddi t2, t2, 256\n\t", bits);
  };
  auto fields = [&](int half, int group) {
    for (int k = 0; k < tk; ++k)
      code += llvm::formatv("vmv{0}r.v v{1}, v{2}\n\t", width,
                            (2 * k + 1 - half) * width,
                            16 + 8 * half + 4 * group + k * width);
  };
  auto multiply = [&](int half) {
    for (int n = 0; n < 2; ++n)
      code += llvm::formatv("{0} mt{1}, v{2}, v{3}\n\t",
                            getZvtMatmulMnemonic(inputElTy), 8 * half + 4 * n,
                            half ? 0 : width, 8 + n * width);
  };
  auto pair = [&](bool next) {
    loadB();
    fields(0, 0);
    multiply(0);
    loadA(1);
    fields(1, 0);
    multiply(1);
    loadB();
    fields(0, 1);
    fields(1, 1);
    multiply(0);
    if (next) loadA(0);
    multiply(1);
  };
  loadA(0);
  if (pairs > 1) {
    code += llvm::formatv("li t6, {0}\n\t1:\n\t", pairs - 1);
    pair(true);
    code += "addi t6, t6, -1\n\tbnez t6, 1b\n\t";
  }
  pair(false);
  return code;
}

// `contigA`: k indexes the rows of A, so each K step loads a contiguous row;
// otherwise a strided column. B is analogous (`contigB`).
void emitInlineFusedGEMM(OpBuilder& b, Location loc, const TileAddr& lhs,
                         const TileAddr& rhs, const TileAddr& dst,
                         const TileAddr& init, int64_t numTilesM,
                         int64_t numTilesN, int64_t numKSteps, Type inputElTy,
                         bool contigA, bool contigB, int64_t rowsM,
                         int64_t colsN, int64_t tk, bool configSet,
                         int64_t edge,
                         const PerChannelRequantParams* perChannel = nullptr) {
  int64_t inBytes = inputElTy.getIntOrFloatBitWidth() / 8;
  int64_t step = numKSteps >= 32 && numKSteps % (8 * tk) == 0   ? 8 * tk
                 : numKSteps >= 16 && numKSteps % (4 * tk) == 0 ? 4 * tk
                 : numKSteps <= 4 * tk                          ? numKSteps
                                                                : tk;
  SmallVector<Value> operands;
  for (const TileAddr& a : {lhs, rhs, dst, init})
    if (a) llvm::append_range(operands, extractPtrAndStride(b, loc, a));
  std::string constraints = std::string("{a0},{a1},{a2},{a3},") +
                            (dst ? "{a4},{a5}," : "") +
                            (init ? "{a6},{a7}," : "");
  std::string mulReg, shiftReg, biasReg;
  bool usePerChannel = edge == 32 && perChannel && dst &&
                       getElementTypeOrSelf(dst.base).isInteger(8);
  if (usePerChannel) {
    auto addPtr = [&](const TileAddr& addr) -> std::string {
      unsigned idx = operands.size();
      operands.push_back(extractPtrAndStride(b, loc, addr)[0]);
      constraints += "r,";
      return "$" + std::to_string(idx);
    };
    mulReg = addPtr(perChannel->mul);
    shiftReg = addPtr(perChannel->shift);
    if (perChannel->bias) biasReg = addPtr(perChannel->bias);
  }
  constraints += kClobbers;
  // The tile init and narrow config precede the pointer setup: they use t0 and
  // t4-t6 as scratch, which the K loop then holds.
  std::string asmStr;
  if (dst)
    asmStr = init ? emitTileRowsAsm(numTilesM, numTilesN, "$6", "$7", {}, rowsM,
                                    colsN, edge)
                  : emitTileZeroAsm(numTilesM, numTilesN, edge);
  if (!configSet && (!dst || !inputElTy.isF32() || (init && colsN < edge)))
    asmStr += emitTileConfigAsm(inputElTy, tk, edge, edge);
  asmStr += "mv t0, $0\n\tmv t1, $1\n\tmv t2, $2\n\tmv t3, $3\n\t";

  // A: pointer t0 (second M tile t5), stride t1. B: t2 (second N tile t4), t3.
  // A 4-tile strip walks its second-tile register and, if strided, keeps the
  // 16-row step in the other one.
  struct Opnd {
    bool contig;
    int64_t tiles;
    const char* p[3];
    int64_t slots[4];
    const char* s;
  } ab[] = {{contigA,
             numTilesM,
             {"t0", "t5", "t4"},
             {contigA && numTilesM > 1 ? 6 : 1,
              contigA && numTilesM > 1 ? 7 : 6, 4, 5},
             "t1"},
            {contigB, numTilesN, {"t2", "t4", "t5"}, {2, 3, 4, 5}, "t3"}};
  // Keep the two A operands in alternating registers of v0..v7.
  // v8..v15 hold both B groups, leaving v16..v31 for segment loads.
  if (edge == 32 && !contigA && numTilesM == 2) ab[0].slots[1] = 0;
  auto vReg = [&](int64_t s, int64_t kk) {
    return getZvtOperandBase(s, inBytes) + kk * (8 / tk);
  };
  auto tStep = [&](const Opnd& o) {
    return o.contig && tk == 4 / inBytes && o.tiles > 1 ? 2 : 1;
  };
  auto fmt = [&](const char* f, auto&&... args) {
    asmStr += llvm::formatv(f, args...).str();
  };
  for (Opnd& o : ab)
    if (edge == 32 && o.tiles == 2 && !o.contig)
      fmt("slli t5, t1, 5\n\tadd t5, t0, t5\n\t");
    else if (o.tiles == 2 && tStep(o) == 1)
      fmt(o.contig ? "addi {0}, {1}, {2}\n\t"
                   : "slli {0}, {2}, 4\n\tadd {0}, {1}, {0}\n\t",
          o.p[1], o.p[0], o.contig ? std::to_string(16 * inBytes) : o.s);
    else if (o.tiles > 2 && !o.contig)
      fmt("slli {0}, {1}, 4\n\t", o.p[2], o.s);
  // A partial tile's operand loads still take a full row, so mask them to the
  // rowsM (A) or colsN (B) valid ones to stay within the operand. With both
  // partial, the masks wait in v0-v7 registers clear of slot 1's A operand
  // (v1/v3/v5/v7 for i8, v2-v3/v6-v7 for bf16/i16, v4-v7 for f32) and are
  // copied to v0 before each operand's loads.
  bool masked[2] = {rowsM < edge, colsN < edge};
  int64_t maskReg[2] = {masked[0] && masked[1] ? (inBytes == 1 ? 2 : 1) : 0,
                        masked[0] && masked[1] ? (inBytes == 4 ? 2 : 4) : 0};
  if (masked[0] || masked[1]) fmt("vid.v v8\n\t");
  for (int i = 0; i < 2; ++i)
    if (masked[i])
      fmt("li t6, {0}\n\tvmsltu.vx v{1}, v8, t6\n\t", i ? colsN : rowsM,
          maskReg[i]);
  // On a full VLEN=256 tile each row of A contributes four bytes per
  // multiply. Fetch two adjacent K groups with one strided segment load
  // (8 x i8 or 4 x bf16). The fields occupy v16..v31, disjoint from both
  // operands. Keep the original masks and loads for tails and other layouts.
  bool pairRows = edge == 32 && !contigA && contigB && numTilesM <= 2 &&
                  numTilesN <= 2 && !masked[0] && !masked[1] &&
                  tk * inBytes == 4 && numKSteps % (2 * tk) == 0;
  // A full contiguous group for two tiles always fills eight registers.
  // Keep the per-K-step load path for wider or dynamic row pitches.
  bool grouped[] = {edge == 32 && contigA && numTilesM == 2 &&
                        tk * inBytes == 4 && hasDense64Rows(lhs),
                    edge == 32 && contigB && numTilesN == 2 &&
                        tk * inBytes == 4 && hasDense64Rows(rhs)};
  if (grouped[0] && grouped[1]) {
    asmStr += emitDenseQuad(inputElTy, numKSteps / tk);
  } else if (pairRows && numTilesM == 2 && grouped[1]) {
    asmStr += emitRowQuad(inputElTy, numKSteps / (2 * tk));
  } else {
    if (pairRows && step == tk) step = 2 * tk;
    if (numKSteps > step) fmt("li t6, {0}\n\t1:\n\t", numKSteps / step);
    for (int64_t s = 0; s < step; ++s) {
      int64_t kk = s % tk;
      for (auto [i, o] : llvm::enumerate(ab)) {
        if (grouped[i]) {
          if (kk == 0)
            fmt("vl8re{0}.v v{1}, ({2})\n\t", inBytes * 8, vReg(o.slots[0], 0),
                o.p[0]);
          continue;
        }
        if (pairRows && i == 0) {
          if (s % (2 * tk) == 0)
            for (int64_t t = 0; t < o.tiles; ++t)
              fmt("vlsseg{0}e{1}.v v{2}, ({3}), t1\n\t", 2 * tk, inBytes * 8,
                  16 + t * 8, o.p[t]);
          for (int64_t t = 0; t < o.tiles; ++t)
            fmt("vmv{0}r.v v{1}, v{2}\n\t", inBytes, vReg(o.slots[t], kk),
                16 + t * 8 + (s % (2 * tk)) * inBytes);
          continue;
        }
        if (masked[0] && masked[1]) fmt("vmv1r.v v0, v{0}\n\t", maskReg[i]);
        for (int64_t t = 0; t < o.tiles; t += tStep(o)) {
          if (o.tiles > 2 && t > 0)
            fmt("add{0} {1}, {2}, {3}\n\t", o.contig ? "i" : "", o.p[1],
                o.contig || t == 1 ? o.p[0] : o.p[1],
                o.contig ? std::to_string(16 * inBytes * t) : o.p[2]);
          fmt("vl{0}e{1}.v v{2}, ({3}){4}{5}\n\t",
              tStep(o) == 2 ? std::to_string(2 * inBytes) + "r"
                            : (o.contig ? "" : "s"),
              inBytes * 8, vReg(o.slots[t], kk), o.p[std::min<int64_t>(t, 1)],
              o.contig ? "" : std::string(", ") + o.s,
              masked[i] ? ", v0.t" : "");
        }
      }
      if (kk + 1 == tk)
        for (int64_t m = 0; m < numTilesM; ++m)
          for (int64_t n = 0; n < numTilesN; ++n)
            fmt("{0} mt{1}, v{2}, v{3}\n\t", getZvtMatmulMnemonic(inputElTy),
                (m * numTilesN + n) * 4, vReg(ab[0].slots[m], 0),
                vReg(ab[1].slots[n], 0));
      if (s + 1 < numKSteps)
        for (auto [i, o] : llvm::enumerate(ab)) {
          if (grouped[i]) {
            if (kk + 1 == tk) fmt("addi {0}, {0}, 256\n\t", o.p[0]);
            continue;
          }
          if (pairRows && !o.contig) {
            if ((s + 1) % (2 * tk) == 0)
              for (int64_t t = 0; t < o.tiles; ++t)
                fmt("addi {0}, {0}, 8\n\t", o.p[t]);
            continue;
          }
          for (int64_t t = 0; t < (o.tiles == 2 && tStep(o) == 1 ? 2 : 1); ++t)
            fmt("add{0} {1}, {1}, {2}\n\t", o.contig ? "" : "i", o.p[t],
                o.contig ? o.s : std::to_string(inBytes));
        }
    }
    if (numKSteps > step) asmStr += "addi t6, t6, -1\n\tbnez t6, 1b\n\t";
  }
  if (usePerChannel)
    asmStr += emitPerChannelRequantizedRows(
        numTilesM, numTilesN, "$4", "$5", mulReg, shiftReg, biasReg,
        getElementTypeOrSelf(perChannel->shift.base).isInteger(8),
        perChannel->outputZp, perChannel->clampMin, perChannel->clampMax);
  else if (edge == 32 && numTilesN == 2 && hasDense64Rows(dst) &&
           getElementTypeOrSelf(dst.base).getIntOrFloatBitWidth() == 32)
    asmStr += emitWideRows(numTilesM, "$4");
  else if (dst)
    asmStr += emitTileRowsAsm(numTilesM, numTilesN, "$4", "$5",
                              getElementTypeOrSelf(dst.base), rowsM, colsN,
                              edge);
  createInlineAsm(b, loc, asmStr, constraints, operands);
}

// Emits the unfused per-iteration Zvt inline-asm multiply block for |op| (with
// operands pinned to Zvt vector register slot bases) and replaces |op| with a
// zero vector placeholder for the post-loop accumulator drain.
void lowerContractionToAsm(OpBuilder& b, vector::ContractionOp op,
                           int64_t numTilesM, int64_t numTilesN, Type inputElTy,
                           bool zeroTiles) {
  Location loc = op.getLoc();
  b.setInsertionPoint(op);
  SmallVector<Value> operands;
  std::string constraints;
  Value zero =
      LLVM::ConstantOp::create(b, loc, b.getI64Type(), b.getI64IntegerAttr(0));
  int64_t slot = 0;
  for (auto [v, tiles] : {std::pair{stripExt(op.getLhs()), numTilesM},
                          std::pair{stripExt(op.getRhs()), numTilesN}}) {
    auto ty = cast<VectorType>(v.getType());
    Type elTy = ty.getElementType();
    int64_t inBytes = elTy.getIntOrFloatBitWidth() / 8;
    auto matTy = VectorType::get({ty.getNumElements() / 16, 16}, elTy);
    // One 16-element row (LMUL = inBytes at VLEN 128), pinned to the operand
    // slot bases.
    VectorType scTy = VectorType::get({8}, elTy, {true});
    for (int64_t t = 0; t < tiles; ++t, ++slot) {
      Value flat = vector::ExtractOp::create(
          b, loc, vector::ShapeCastOp::create(b, loc, matTy, v), t);
      operands.push_back(
          LLVM::CallIntrinsicOp::create(
              b, loc, scTy, b.getStringAttr("llvm.vector.insert"),
              ValueRange{LLVM::PoisonOp::create(b, loc, scTy), flat, zero})
              .getResult(0));
      constraints +=
          llvm::formatv("{{v{0}},", getZvtOperandBase(slot, inBytes)).str();
    }
  }
  constraints += "~{t5},~{t6}";
  // Program the config unless the vtzero block left the right (f32) one.
  std::string asmStr = zeroTiles ? emitTileZeroAsm(numTilesM, numTilesN) : "";
  if (!zeroTiles || !inputElTy.isF32()) asmStr += emitTileConfigAsm(inputElTy);
  for (int64_t m = 0; m < numTilesM; ++m)
    for (int64_t n = 0; n < numTilesN; ++n)
      asmStr += llvm::formatv("{0} mt{1}, ${2}, ${3}\n\t",
                              getZvtMatmulMnemonic(inputElTy),
                              (m * numTilesN + n) * 4, m, numTilesM + n);
  createInlineAsm(b, loc, asmStr, constraints, operands);
  // The drain asm writes the result from the tiles; zero is a placeholder.
  op.replaceAllUsesWith(
      arith::ConstantOp::create(b, loc, b.getZeroAttr(op.getType()))
          .getResult());
  op.erase();
}

// Returns the address of a row-major access: rank >= minRank with unit
// innermost stride, else null. A subview that drops a trailing unit dim (e.g.
// a 1-channel conv image) is addressed in its source, as an N x 1 tile.
TileAddr getRowMajorAddr(Value base, ValueRange indices, size_t minRank = 2) {
  auto ty = dyn_cast<MemRefType>(base.getType());
  if (!ty || indices.size() < minRank || !ty.isLastDimUnitStride()) return {};
  SmallVector<Value> idx(indices);
  if (auto sv = base.getDefiningOp<memref::SubViewOp>()) {
    MemRefType srcTy = sv.getSourceType();
    llvm::SmallBitVector dropped = sv.getDroppedDims();
    if (srcTy.getShape().back() == 1 && dropped.count() == 1 &&
        dropped.test(srcTy.getRank() - 1) && sv.hasZeroOffset() &&
        sv.hasUnitStride()) {
      // Index the dropped dim with an entry-block 0, which dominates all uses.
      Block& entry =
          sv->getParentOfType<FunctionOpInterface>().getFunctionBody().front();
      auto consts = entry.getOps<arith::ConstantIndexOp>();
      auto it = llvm::find_if(consts, [](auto c) { return c.value() == 0; });
      OpBuilder b = OpBuilder::atBlockBegin(&entry);
      Value zero = it != consts.end()
                       ? Value(*it)
                       : arith::ConstantIndexOp::create(b, sv.getLoc(), 0);
      base = sv.getSource();
      ty = srcTy;
      idx.push_back(zero);
    }
  }
  SmallVector<int64_t> strides;
  int64_t offset;
  if (succeeded(ty.getStridesAndOffset(strides, offset)) && idx.size() >= 3 &&
      strides.end()[-2] > 0 && strides.end()[-3] == strides.end()[-2] &&
      isConstantIntValue(idx.end()[-2], 0))
    std::swap(idx.end()[-2], idx.end()[-3]);
  return {base, std::move(idx)};
}

// A transfer the asm can replace: unmasked, row-major and, if `inBounds`, in
// bounds.
TileAddr getTransferAddr(Operation* op, bool inBounds = true,
                         size_t minRank = 2) {
  auto xfer = dyn_cast_or_null<VectorTransferOpInterface>(op);
  if (!xfer || xfer.getMask() || (inBounds && xfer.hasOutOfBoundsDim()) ||
      !xfer.getPermutationMap().isMinorIdentity())
    return {};
  return getRowMajorAddr(xfer.getBase(), xfer.getIndices(), minRank);
}

// Returns `v1 - v0` if it is a known constant.
std::optional<int64_t> getIndexDiff(Value v1, Value v0) {
  if (v1 == v0) return 0;
  if (auto c0 = getConstantIntValue(v0), c1 = getConstantIntValue(v1); c0 && c1)
    return *c1 - *c0;
  if (Operation *d1 = v1.getDefiningOp(), *d0 = v0.getDefiningOp();
      d1 && d0 && d1->getName() == d0->getName() && d1->getNumResults() == 1 &&
      isMemoryEffectFree(d1) && d1->getAttrs() == d0->getAttrs() &&
      llvm::equal(d1->getOperands(), d0->getOperands(),
                  [](Value x, Value y) { return getIndexDiff(x, y) == 0; }))
    return 0;
  if (auto add = v1.getDefiningOp<arith::AddIOp>())
    for (int i : {0, 1}) {
      if (getIndexDiff(add->getOperand(i), v0) == 0)
        return getConstantIntValue(add->getOperand(1 - i));
      if (auto a0 = v0.getDefiningOp<arith::AddIOp>();
          a0 && getIndexDiff(add->getOperand(i), a0->getOperand(i)) == 0)
        return getIndexDiff(add->getOperand(1 - i), a0->getOperand(1 - i));
    }
  return std::nullopt;
}

// True if `a` addresses row `r` of the tile at `a0`.
bool isTileRow(const TileAddr& a, const TileAddr& a0, int64_t r,
               int rowDim = -2) {
  auto eq = [](Value x, Value y) { return getIndexDiff(x, y) == 0; };
  ArrayRef<Value> idx = a.indices, idx0 = a0.indices;
  if (a.base != a0.base || idx.size() < 2 || idx.size() != idx0.size())
    return false;
  int rd = rowDim < 0 ? static_cast<int>(idx.size()) + rowDim : rowDim;
  if (rd < 0 || rd >= static_cast<int>(idx.size()) - 1) return false;
  if (!eq(idx.back(), idx0.back())) return false;
  for (int d = 0; d < static_cast<int>(idx.size()) - 1; ++d) {
    if (d == rd) {
      if (getIndexDiff(idx[d], idx0[d]) != r) return false;
    } else if (!eq(idx[d], idx0[d])) {
      return false;
    }
  }
  return true;
}

// Returns the address of a row-major tile load, or null.
TileAddr getLoadAddr(Value v, bool trace = false, size_t minRank = 2) {
  if (trace) v = traceToSourceValue(v);
  if (auto fe = v.getDefiningOp<vector::FromElementsOp>()) {
    ValueRange elems = fe.getElements();
    // Elements of an N x 1 column tile (see getRowMajorAddr) extracted at a
    // constant step (e.g. strided 1-channel conv) are rows at that step.
    VectorType feTy = fe.getType();
    if (auto [src, step] = getStridedExtractSource(elems);
        src && step > 0 && feTy.getRank() > 0 &&
        feTy.getNumElements() == feTy.getDimSize(0)) {
      TileAddr a = getLoadAddr(src, /*trace=*/false, minRank);
      if (a && cast<MemRefType>(a.base.getType()).getShape().back() == 1) {
        a.rowStep *= step;
        return a;
      }
    }
    auto te0 = elems.front().getDefiningOp<vector::ToElementsOp>();
    size_t cols = te0 ? te0.getNumResults() : 1, rows = elems.size() / cols;
    TileAddr row0;
    for (size_t r = 0; r < rows; ++r) {
      Value e = elems[r * cols];
      TileAddr a;
      if (auto mld = e.getDefiningOp<memref::LoadOp>(); mld && !te0)
        a = getRowMajorAddr(mld.getMemRef(), mld.getIndices(), minRank);
      else if (auto ex = e.getDefiningOp<vector::ExtractOp>();
               ex && !te0 && ex.getSource().getType().getNumElements() == 1)
        a = getLoadAddr(ex.getSource(), trace, minRank);
      else if (auto te = e.getDefiningOp<vector::ToElementsOp>();
               te && elems.slice(r * cols, cols) == ValueRange(te.getResults()))
        a = getLoadAddr(te.getSource(), trace, minRank);
      if (r == 0)
        row0 = a;
      else if (r == 1 && !te0 && a.indices.size() >= 2)
        row0.rowStep = getIndexDiff(a.indices.end()[-2], row0.indices.end()[-2])
                           .value_or(0);
      if (row0.rowStep <= 0 || !isTileRow(a, row0, r * row0.rowStep)) return {};
    }
    return row0;
  }
  if (auto ld = v.getDefiningOp<vector::LoadOp>())
    return getRowMajorAddr(ld.getBase(), ld.getIndices(), minRank);
  return getTransferAddr(v.getDefiningOp(), !trace, minRank);
}

// When `a`'s row and column dims both have unit stride (e.g. 1-channel conv)
// and its column index is 0, splits a row index `iv + x` into row `iv` and
// column `x` (if `rowStep == 1`), else into row `x` and column `iv`.
void splitKIndex(TileAddr& a, Value iv) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (a.indices.size() < 2 || !isConstantIntValue(a.indices.back(), 0) ||
      failed(cast<MemRefType>(a.base.getType())
                 .getStridesAndOffset(strides, offset)) ||
      strides.end()[-2] != 1 || strides.back() != 1)
    return;
  Value &row = a.indices.end()[-2], &col = a.indices.back();
  Value rest = row == iv ? col : Value();
  if (auto add = row.getDefiningOp<arith::AddIOp>())
    rest = add.getLhs() == iv ? add.getRhs()
                              : (add.getRhs() == iv ? add.getLhs() : rest);
  if (!rest) return;
  row = a.rowStep == 1 ? iv : rest;
  col = a.rowStep == 1 ? rest : iv;
}

// Returns 0 if `iv` is the innermost index of a row-major access, 1 if it is
// the row index, else -1.
int64_t getKPos(const TileAddr& a, Value iv) {
  if (llvm::count(a.indices, iv) != 1) return -1;
  return a.indices.back() == iv
             ? 0
             : (a.rowStep == 1 && a.indices.end()[-2] == iv ? 1 : -1);
}

// Returns the tile whose writeback of `res` the drain replaces, and the ops to
// erase: either a lone store or transfer_write, or row extracts stored to one
// tile, optionally after a bf16 truncf (`allowTrunc`) or, with `transposedOut`,
// a [1, 0] transpose. The drain writes all rows and goes right after the loop,
// so the writes it replaces must be in `block`.
// Traces a 1D vector `v` back through extract / insert_strided_slice / shuffle
// / extract_strided_slice ops within `block` to flattened coordinates of 2D
// `src2D` (shape `m x n`). Returns empty on mismatch.
SmallVector<int64_t> trace1DFrom2D(
    Value v, Value src2D, int64_t m, int64_t n, Block* block,
    DenseMap<Value, SmallVector<int64_t>>& elemMap,
    SmallVectorImpl<Operation*>* tracedOps = nullptr) {
  if (auto it = elemMap.find(v); it != elemMap.end()) return it->second;
  auto vTy = dyn_cast<VectorType>(v.getType());
  Operation* def = v.getDefiningOp();
  if (!vTy || vTy.getRank() != 1 || !def) return {};
  SmallVector<int64_t> elems(vTy.getNumElements(), -1);
  if (def->getNumOperands() == 0) return elemMap[v] = std::move(elems);
  if (def->getBlock() != block) return {};
  if (auto ext = dyn_cast<vector::ExtractOp>(def);
      ext && ext.getSource() == src2D && !ext.hasDynamicPosition() &&
      ext.getStaticPosition().size() == 1) {
    int64_t r = ext.getStaticPosition()[0];
    if (r < 0 || r >= m) return {};
    for (int64_t j = 0; j < n; ++j) elems[j] = r * n + j;
  } else if (auto ins = dyn_cast<vector::InsertStridedSliceOp>(def);
             ins && !ins.hasNonUnitStrides()) {
    auto src = trace1DFrom2D(ins.getValueToStore(), src2D, m, n, block, elemMap,
                             tracedOps);
    auto dst =
        trace1DFrom2D(ins.getDest(), src2D, m, n, block, elemMap, tracedOps);
    if (src.empty() || dst.empty()) return {};
    elems = std::move(dst);
    llvm::copy(
        src, elems.begin() + cast<IntegerAttr>(ins.getOffsets()[0]).getInt());
  } else if (auto shuf = dyn_cast<vector::ShuffleOp>(def)) {
    auto v1 =
        trace1DFrom2D(shuf.getV1(), src2D, m, n, block, elemMap, tracedOps);
    auto v2 =
        trace1DFrom2D(shuf.getV2(), src2D, m, n, block, elemMap, tracedOps);
    if (v1.empty() || v2.empty()) return {};
    ArrayRef<int64_t> mask = shuf.getMask();
    for (int64_t i = 0, s1 = v1.size(); i < static_cast<int64_t>(mask.size());
         ++i)
      elems[i] =
          mask[i] < 0 ? -1 : (mask[i] < s1 ? v1[mask[i]] : v2[mask[i] - s1]);
  } else if (auto sl = dyn_cast<vector::ExtractStridedSliceOp>(def);
             sl && !sl.hasNonUnitStrides()) {
    auto src =
        trace1DFrom2D(sl.getSource(), src2D, m, n, block, elemMap, tracedOps);
    if (src.empty()) return {};
    int64_t off = cast<IntegerAttr>(sl.getOffsets()[0]).getInt();
    elems.assign(src.begin() + off, src.begin() + off + elems.size());
  } else {
    return {};
  }
  if (tracedOps) tracedOps->push_back(def);
  return elemMap[v] = std::move(elems);
}

// Finds the unique 2D source of a 1D shuffle/extract tree in `block`.
Value find2DSourceInBlock(Value v, Block* block) {
  SmallVector<Value> wl = {v};
  DenseSet<Value> seen;
  Value found;
  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    if (!seen.insert(cur).second) continue;
    Operation* def = cur.getDefiningOp();
    if (!def || def->getBlock() != block || def->getNumOperands() == 0)
      continue;
    if (auto ext = dyn_cast<vector::ExtractOp>(def)) {
      if (ext.getSourceVectorType().getRank() != 2) return {};
      if (found && found != ext.getSource()) return {};
      found = ext.getSource();
    } else if (auto ins = dyn_cast<vector::InsertStridedSliceOp>(def)) {
      wl.push_back(ins.getValueToStore());
      wl.push_back(ins.getDest());
    } else if (auto shuf = dyn_cast<vector::ShuffleOp>(def)) {
      wl.push_back(shuf.getV1());
      wl.push_back(shuf.getV2());
    } else if (auto sl = dyn_cast<vector::ExtractStridedSliceOp>(def)) {
      wl.push_back(sl.getSource());
    } else {
      return {};
    }
  }
  return found;
}

struct MatchedTileStore {
  TileAddr addr;
  bool transposed = false;
};

std::pair<SmallVector<MatchedTileStore>, SmallVector<Operation*>>
matchTileStores(Value res, Block* block, bool allowTrunc, bool allowTranspose,
                const DenseSet<Operation*>* skipOps = nullptr) {
  SmallVector<Operation*> toErase, worklist;
  auto inBlock = [&](Operation* op) { return op->getBlock() == block; };
  if (auto trunc = dyn_cast_or_null<arith::TruncFOp>(
          allowTrunc && res.hasOneUse() ? *res.user_begin() : nullptr);
      trunc && !trunc.getRoundingmode() &&
      getElementTypeOrSelf(trunc.getType()).isBF16()) {
    toErase.push_back(trunc);
    res = trunc.getResult();
  }
  for (Operation* u : res.getUsers()) {
    if (skipOps && skipOps->contains(u)) continue;
    if (!allowTranspose || !OpTrait::hasElementwiseMappableTraits(u))
      worklist.push_back(u);
  }
  auto vecTy = cast<VectorType>(res.getType());
  int64_t m = vecTy.getDimSize(0),
          n = vecTy.getRank() > 1 ? vecTy.getDimSize(1) : 0;
  Type elTy = vecTy.getElementType();
  unsigned elBits = elTy.isIntOrFloat() ? elTy.getIntOrFloatBitWidth() : 0;
  bool canTranspose =
      allowTranspose && (elBits == 8 || elBits == 16 || elBits == 32);
  bool outerTr = false;
  if (auto tr = dyn_cast_or_null<vector::TransposeOp>(
          canTranspose && worklist.size() == 1 ? worklist[0] : nullptr);
      tr && tr.getPermutation() == ArrayRef<int64_t>{1, 0}) {
    toErase.push_back(tr);
    res = tr.getResult();
    outerTr = true;
    std::swap(m, n);
    worklist.assign(res.user_begin(), res.user_end());
  }
  if (worklist.size() == 1) {
    auto st = dyn_cast<vector::StoreOp>(worklist[0]);
    if (TileAddr c = st && !n
                         ? getRowMajorAddr(st.getBase(), st.getIndices(), 1)
                         : getTransferAddr(worklist[0])) {
      toErase.push_back(worklist[0]);
      if (llvm::all_of(toErase, inBlock))
        return {{{std::move(c), outerTr}}, std::move(toErase)};
      return {};
    }
  }
  if (!n) return {};

  DenseMap<Value, SmallVector<int64_t>> elemMap;
  auto getElems = [&](Value v) {
    return trace1DFrom2D(v, res, m, n, block, elemMap, &toErase);
  };

  DenseSet<Operation*> visited;
  SmallVector<vector::StoreOp> stores;
  while (!worklist.empty()) {
    Operation* u = worklist.pop_back_val();
    if (!visited.insert(u).second) continue;
    if (auto st = dyn_cast<vector::StoreOp>(u)) {
      if (!inBlock(st)) return {};
      stores.push_back(st);
      continue;
    }
    if (u->getNumResults() != 1 || getElems(u->getResult(0)).empty() ||
        u->use_empty())
      return {};
    for (Operation* next : u->getUsers()) {
      if (skipOps && skipOps->contains(next)) continue;
      worklist.push_back(next);
    }
  }
  if (stores.empty()) return {};

  auto matchRow = [&](ArrayRef<int64_t> elems, bool tr) -> int64_t {
    int64_t cols = tr ? m : n;
    if ((int64_t)elems.size() != cols || elems[0] < 0) return -1;
    int64_t r = tr ? (elems[0] % n) : (elems[0] / n);
    for (int64_t j = 0; j < cols; ++j)
      if (elems[j] != (tr ? j * n + r : r * n + j)) return -1;
    return r;
  };

  struct StoreGroup {
    Value base;
    bool isTr;
    SmallVector<TileAddr> rows;
  };
  SmallVector<StoreGroup> groups;
  for (vector::StoreOp st : stores) {
    auto elems = getElems(st.getValueToStore());
    int64_t r = matchRow(elems, false);
    bool isTr = false;
    if (r < 0) {
      if (!canTranspose) return {};
      r = matchRow(elems, true);
      if (r < 0) return {};
      isTr = true;
    }
    TileAddr a = getRowMajorAddr(st.getBase(), st.getIndices());
    if (!a) return {};
    StoreGroup* grp = nullptr;
    for (StoreGroup& g : groups) {
      if (g.base == st.getBase() && g.isTr == isTr) {
        grp = &g;
        break;
      }
    }
    if (!grp) {
      groups.push_back({st.getBase(), isTr, SmallVector<TileAddr>(isTr ? n : m)});
      grp = &groups.back();
    }
    if (grp->rows[r]) return {};
    toErase.push_back(st);
    grp->rows[r] = std::move(a);
  }

  SmallVector<MatchedTileStore> results;
  for (StoreGroup& grp : groups) {
    int rowDim = -2;
    if (grp.rows.size() >= 2 && grp.rows[0] && grp.rows[1] &&
        !isTileRow(grp.rows[1], grp.rows[0], 1, -2)) {
      int foundDim = -1;
      for (int d = 0; d + 1 < static_cast<int>(grp.rows[0].indices.size()); ++d) {
        if (isTileRow(grp.rows[1], grp.rows[0], 1, d)) {
          foundDim = d;
          break;
        }
      }
      if (foundDim < 0) return {};
      rowDim = foundDim;
    }
    grp.rows[0].rowDim = rowDim;
    for (size_t r = 0; r < grp.rows.size(); ++r)
      if (!isTileRow(grp.rows[r], grp.rows[0], r, rowDim)) return {};
    results.push_back({std::move(grp.rows[0]), grp.isTr != outerTr});
  }
  llvm::sort(toErase,
             [](Operation* a, Operation* b) { return a->isBeforeInBlock(b); });
  return {std::move(results), std::move(toErase)};
}

std::pair<TileAddr, SmallVector<Operation*>> matchTileStore(
    Value res, Block* block, bool allowTrunc, bool* transposedOut = nullptr) {
  auto [matched, toErase] =
      matchTileStores(res, block, allowTrunc, transposedOut != nullptr);
  if (matched.size() != 1) return {};
  if (transposedOut) *transposedOut = matched[0].transposed;
  return {std::move(matched[0].addr), std::move(toErase)};
}

bool hasContraction(Operation* op) {
  return op->walk([](vector::ContractionOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
}

bool onlyReads(Operation& op) {
  return isMemoryEffectFree(&op) || hasSingleEffect<MemoryEffects::Read>(&op);
}

// Describes a 2D row-wise LUT gather (`extract -> [shuffle] -> gather ->
// to_elements -> from_elements`) recognized inside `tryEmitConsumerRowLoop`.
struct RowGather2D {
  Value src2D;
  Value base;
  SmallVector<Value> baseIndices;
  SplatElementsAttr maskSplat;
  SplatElementsAttr passSplat;
  bool isTransposed = false;
  SmallVector<Operation*> internalOps;
};

// Describes a 2D vector transpose (`extract -> insert_strided_slice -> shuffle
// -> extract_strided_slice -> to_elements -> from_elements` or
// `vector.transpose [1, 0]`) recognized inside `tryEmitConsumerRowLoop`.
struct Transpose2D {
  Value src2D;
  SmallVector<Operation*> internalOps;
};

// Rolls the same-block elementwise/LUT/transpose consumers of `root`'s result,
// up to the tile stores that end them, into an scf.for over the rows of
// `scratch`, which the drain fills; a [1, 0]-transposed store is staged in a
// DTCM scratch tile and copied out with strided RVV loads. Changes nothing if
// a consumer does not qualify.
void tryEmitConsumerRowLoop(OpBuilder& b, Location loc, Operation* root,
                            Operation* firstAfterRoot, const TileAddr& scratch,
                            int64_t edge) {
  Value rootRes = root->getResult(0);
  Block* block = root->getBlock();
  auto accTy = cast<VectorType>(rootRes.getType());
  int64_t m = accTy.getDimSize(0), n = accTy.getDimSize(1);

  // Pre-scan same-block `vector.from_elements` and `vector.transpose` ops for
  // 2D LUT gathers (e.g. INT8 SiLU/Sigmoid tables) and 2D transposes so the
  // consumer BFS can walk cleanly across them.
  DenseMap<Operation*, RowGather2D> rowGathers;
  DenseMap<Operation*, Transpose2D> transposes;
  DenseMap<Value, SmallVector<Operation*>> virtualConsumers;
  DenseSet<Operation*> consumedByVirtual;

  auto matchRowOrder = [](ArrayRef<int64_t> elems, int64_t sm, int64_t sn,
                          int64_t r, bool tr) -> bool {
    int64_t cols = tr ? sm : sn;
    if (static_cast<int64_t>(elems.size()) != cols) return false;
    for (int64_t j = 0; j < cols; ++j)
      if (elems[j] != (tr ? j * sn + r : r * sn + j)) return false;
    return true;
  };

  for (Operation* op = firstAfterRoot; op && op != block->getTerminator();
       op = op->getNextNode()) {
    if (auto tr = dyn_cast<vector::TransposeOp>(op);
        tr && tr.getPermutation() == ArrayRef<int64_t>{1, 0}) {
      auto sTy = tr.getSourceVectorType();
      if (sTy.getRank() == 2 &&
          ((sTy.getDimSize(0) == m && sTy.getDimSize(1) == n) ||
           (sTy.getDimSize(0) == n && sTy.getDimSize(1) == m))) {
        transposes[op] = Transpose2D{tr.getVector(), {}};
        virtualConsumers[tr.getVector()].push_back(op);
      }
      continue;
    }
    auto fe = dyn_cast<vector::FromElementsOp>(op);
    if (!fe) continue;
    VectorType feTy = fe.getType();
    if (feTy.getRank() != 2) continue;
    int64_t outM = feTy.getDimSize(0), outN = feTy.getDimSize(1);
    if (!((outM == m && outN == n) || (outM == n && outN == m))) continue;
    ValueRange elems = fe.getElements();
    if (static_cast<int64_t>(elems.size()) != outM * outN) continue;

    SmallVector<Value> rowVecs;
    SmallVector<Operation*> internalOps;
    rowVecs.reserve(outM);
    bool validRows = true;
    for (int64_t r = 0; r < outM; ++r) {
      auto te = elems[r * outN].getDefiningOp<vector::ToElementsOp>();
      if (!te || te->getBlock() != block ||
          static_cast<int64_t>(te.getNumResults()) != outN ||
          elems.slice(r * outN, outN) != ValueRange(te.getResults())) {
        validRows = false;
        break;
      }
      rowVecs.push_back(te.getSource());
      internalOps.push_back(te);
    }
    if (!validRows) continue;

    // Case A: 2D row-wise LUT gather (`extract -> [shuffle] -> gather -> ...`).
    if (auto g0 = rowVecs[0].getDefiningOp<vector::GatherOp>()) {
      SplatElementsAttr maskSplat, passSplat;
      if (matchPattern(g0.getMask(), m_Constant(&maskSplat)) &&
          matchPattern(g0.getPassThru(), m_Constant(&passSplat))) {
        Value src2D = find2DSourceInBlock(g0.getIndices(), block);
        auto srcTy = dyn_cast_or_null<VectorType>(src2D ? src2D.getType() : Type{});
        if (srcTy && srcTy.getRank() == 2) {
          int64_t sm = srcTy.getDimSize(0), sn = srcTy.getDimSize(1);
          // Check untransposed first when square (`m == n`), then transposed.
          auto tryMatchGather = [&](bool tr) -> bool {
            if (tr ? (outM != sn || outN != sm) : (outM != sm || outN != sn))
              return false;
            DenseMap<Value, SmallVector<int64_t>> em;
            SmallVector<Operation*> gOps = internalOps;
            for (int64_t r = 0; r < outM; ++r) {
              auto gr = rowVecs[r].getDefiningOp<vector::GatherOp>();
              if (!gr || gr->getBlock() != block ||
                  gr.getBase() != g0.getBase() ||
                  gr.getOffsets() != g0.getOffsets() ||
                  gr.getMask() != g0.getMask() ||
                  gr.getPassThru() != g0.getPassThru())
                return false;
              gOps.push_back(gr);
              auto coords =
                  trace1DFrom2D(gr.getIndices(), src2D, sm, sn, block, em, &gOps);
              if (!matchRowOrder(coords, sm, sn, r, tr)) return false;
            }
            for (Operation* io : gOps) consumedByVirtual.insert(io);
            rowGathers[op] = RowGather2D{
                src2D,
                g0.getBase(),
                SmallVector<Value>(g0.getOffsets().begin(),
                                   g0.getOffsets().end()),
                maskSplat,
                passSplat,
                tr,
                std::move(gOps),
            };
            virtualConsumers[src2D].push_back(op);
            return true;
          };
          if (tryMatchGather(false) || tryMatchGather(true)) continue;
        }
      }
    }

    // Case B: 2D vector transpose (`extract -> insert -> shuffle -> slice -> ...`).
    if (Value src2D = find2DSourceInBlock(rowVecs[0], block)) {
      auto srcTy = dyn_cast<VectorType>(src2D.getType());
      if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == outN &&
          srcTy.getDimSize(1) == outM &&
          srcTy.getElementType() == feTy.getElementType()) {
        int64_t sm = srcTy.getDimSize(0), sn = srcTy.getDimSize(1);
        DenseMap<Value, SmallVector<int64_t>> em;
        SmallVector<Operation*> tOps = internalOps;
        bool ok = true;
        for (int64_t r = 0; r < outM; ++r) {
          auto coords =
              trace1DFrom2D(rowVecs[r], src2D, sm, sn, block, em, &tOps);
          if (!matchRowOrder(coords, sm, sn, r, /*tr=*/true)) {
            ok = false;
            break;
          }
        }
        if (ok) {
          for (Operation* io : tOps) consumedByVirtual.insert(io);
          transposes[op] = Transpose2D{src2D, std::move(tOps)};
          virtualConsumers[src2D].push_back(op);
        }
      }
    }
  }

  struct Sink {
    Value val;
    TileAddr dst;
    bool transposed = false;
  };
  SmallVector<Operation*> worklist = {root}, storeOps;
  DenseSet<Operation*> visited;
  DenseSet<Value> logicalTransposed;
  SmallVector<Sink> sinks;
  while (!worklist.empty()) {
    Operation* op = worklist.pop_back_val();
    if (op != root && !visited.insert(op).second) continue;
    bool isRG = rowGathers.count(op);
    bool isTR = transposes.count(op);
    if (op != root &&
        (op->getBlock() != block || op->getNumResults() != 1 ||
         (!isRG && !isTR && !OpTrait::hasElementwiseMappableTraits(op))))
      return;
    Value res = op->getResult(0);
    bool resIsTr = false;
    if (isTR) {
      resIsTr = !logicalTransposed.contains(transposes[op].src2D);
    } else if (isRG) {
      resIsTr = logicalTransposed.contains(rowGathers[op].src2D) ^
                rowGathers[op].isTransposed;
    } else if (op != root) {
      for (Value opnd : op->getOperands())
        if (logicalTransposed.contains(opnd)) resIsTr = true;
    }
    if (resIsTr) logicalTransposed.insert(res);

    auto [matched, toErase] =
        matchTileStores(res, block, false, true, &consumedByVirtual);
    bool hasMatch = false;
    for (MatchedTileStore& ms : matched) {
      bool effectiveTr = ms.transposed ^ resIsTr;
      // toErase covers every match, including an ordinary root store
      // paired with a transpose. Keep the single direct-store fast path.
      if (op != root || effectiveTr || matched.size() > 1) {
        sinks.push_back({res, std::move(ms.addr), effectiveTr});
        hasMatch = true;
      }
    }
    if (hasMatch) llvm::append_range(storeOps, toErase);
    auto vcIt = virtualConsumers.find(res);
    if (vcIt != virtualConsumers.end()) {
      for (Operation* vc : vcIt->second) {
        if (hasMatch && llvm::is_contained(toErase, vc)) continue;
        worklist.push_back(vc);
      }
    }
    for (Operation* u : res.getUsers()) {
      if (consumedByVirtual.contains(u)) continue;
      if (hasMatch && llvm::is_contained(toErase, u)) continue;
      if (!hasMatch || OpTrait::hasElementwiseMappableTraits(u))
        worklist.push_back(u);
    }
  }
  if (sinks.empty()) return;
  Type accElTy = accTy.getElementType();
  unsigned accElBits =
      accElTy.isIntOrFloat() ? accElTy.getIntOrFloatBitWidth() : 0;
  int transposedSinkIdx = -1;
  Type trOutElTy;
  unsigned trOutElBits = 0;
  for (size_t i = 0; i < sinks.size(); ++i) {
    if (!sinks[i].transposed) continue;
    if (transposedSinkIdx >= 0) return;  // At most one transposed sink in scratch.
    transposedSinkIdx = static_cast<int>(i);
    trOutElTy = getElementTypeOrSelf(sinks[i].val);
    trOutElBits =
        trOutElTy.isIntOrFloat() ? trOutElTy.getIntOrFloatBitWidth() : 0;
    bool canStageInScratch =
        trOutElTy == accElTy ||
        (trOutElTy.isSignlessInteger() && accElTy.isSignlessInteger() &&
         (trOutElBits == 8 || trOutElBits == 16) && trOutElBits < accElBits);
    if (!canStageInScratch) return;
  }
  bool hasTransposedSink = transposedSinkIdx >= 0;
  llvm::sort(storeOps,
             [](Operation* a, Operation* b) { return a->isBeforeInBlock(b); });

  Operation* insertPt = storeOps.back();
  // Sinking a store past an intervening read can change its result even
  // when the read uses a different (potentially aliasing) memref.
  bool seenStore = false;
  for (Operation* it = firstAfterRoot; it != insertPt; it = it->getNextNode()) {
    if (hasContraction(it)) return;
    if (llvm::is_contained(storeOps, it)) {
      seenStore |= !isMemoryEffectFree(it);
    } else if (seenStore ? !isMemoryEffectFree(it) : !onlyReads(*it)) {
      return;
    }
  }

  OpBuilder::InsertionGuard g(b);
  b.setInsertionPoint(insertPt);
  auto cIdx = [&](int64_t v) {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  auto disableUnroll = [&](scf::ForOp loop) {
    MLIRContext* ctx = b.getContext();
    auto unrollAttr = LLVM::LoopUnrollAttr::get(
        ctx, BoolAttr::get(ctx, true), nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr);
    auto loopAnn = LLVM::LoopAnnotationAttr::get(
        ctx, nullptr, nullptr, nullptr, unrollAttr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, {});
    loop->setAttr("loop_annotation", loopAnn);
  };
  Value c0 = cIdx(0);
  int64_t colTile = hasTransposedSink
                        ? n
                        : std::min<int64_t>(n, visited.size() > 36 ? 16 : 32);
  bool useColLoop = colTile < n && visited.size() > 36;
  SmallVector<scf::ForOp, 2> rowLoops;
  for (int64_t colOff = 0; colOff < (useColLoop ? colTile : n);
       colOff += colTile) {
    Value cOff = colOff == 0 ? c0 : cIdx(colOff);
    auto rowLoop = scf::ForOp::create(b, loc, c0, cIdx(m), cIdx(1));
    disableUnroll(rowLoop);
    rowLoops.push_back(rowLoop);
    b.setInsertionPointToStart(rowLoop.getBody());
    Value r = rowLoop.getInductionVar();
    if (useColLoop) {
      auto colLoop = scf::ForOp::create(b, loc, c0, cIdx(n), cIdx(colTile));
      disableUnroll(colLoop);
      b.setInsertionPointToStart(colLoop.getBody());
      cOff = colLoop.getInductionVar();
    }
    auto rowIndices = [&](const TileAddr& a) {
      SmallVector<Value> idx = a.indices;
      int rd = a.rowDim < 0 ? static_cast<int>(idx.size()) + a.rowDim : a.rowDim;
      idx[rd] = arith::AddIOp::create(b, loc, idx[rd], r);
      if (useColLoop || colOff != 0)
        idx.back() = arith::AddIOp::create(b, loc, idx.back(), cOff);
      return idx;
    };
    DenseMap<std::pair<Value, int>, Value> rowMap;
    rowMap[{rootRes, 0}] = vector::LoadOp::create(
        b, loc, VectorType::get({colTile}, accTy.getElementType()),
        scratch.base, ValueRange{r, cOff});
    std::function<Value(Value, bool)> sliceRow = [&](Value v,
                                                     bool vIsTr) -> Value {
      if (auto it = rowMap.find({v, vIsTr ? 1 : 0}); it != rowMap.end())
        return it->second;
      auto vecTy = dyn_cast<VectorType>(v.getType());
      if (!vecTy || vecTy.getRank() != 2) return {};
      int64_t expectedM = vIsTr ? n : m;
      int64_t expectedN = vIsTr ? m : n;
      if (vecTy.getDimSize(0) != expectedM || vecTy.getDimSize(1) != expectedN)
        return {};
      auto rowTy = VectorType::get({colTile}, vecTy.getElementType());
      Value res;
      Operation* def = v.getDefiningOp();
      auto tr = dyn_cast_or_null<vector::TransposeOp>(def);
      auto bcast = dyn_cast_or_null<vector::BroadcastOp>(
          tr && tr.getPermutation() == ArrayRef<int64_t>{1, 0}
              ? tr.getVector().getDefiningOp()
              : def);
      SplatElementsAttr splat;
      if (def && transposes.count(def)) {
        res = sliceRow(transposes[def].src2D, !vIsTr);
      } else if (def && rowGathers.count(def)) {
        RowGather2D& rg = rowGathers[def];
        Value rowIdx = sliceRow(rg.src2D, vIsTr ^ rg.isTransposed);
        if (!rowIdx) return {};
        auto maskTy = VectorType::get({colTile}, b.getI1Type());
        Value rowMask = arith::ConstantOp::create(
            b, loc, rg.maskSplat.resizeSplat(maskTy));
        Value rowPass = arith::ConstantOp::create(
            b, loc, rg.passSplat.resizeSplat(rowTy));
        res = vector::GatherOp::create(b, loc, rowTy, rg.base, rg.baseIndices,
                                       rowIdx, rowMask, rowPass);
      } else if (matchPattern(v, m_Constant(&splat))) {
        res = arith::ConstantOp::create(b, loc, splat.resizeSplat(rowTy));
      } else if (bcast) {
        auto srcVec = dyn_cast<VectorType>(bcast.getSourceType());
        Value src = bcast.getSource();
        if (!srcVec ||
            (srcVec.getRank() <= 1 && srcVec.getNumElements() == 1)) {
          res = vector::BroadcastOp::create(b, loc, rowTy, src);
        } else if ((!tr && !vIsTr &&
                    srcVec.getShape() == ArrayRef<int64_t>{n}) ||
                   (vIsTr &&
                    srcVec.getShape() ==
                        (tr ? ArrayRef<int64_t>{n} : ArrayRef<int64_t>{n, 1}))) {
          if (srcVec.getRank() == 2) {
            if (auto sc = src.getDefiningOp<vector::ShapeCastOp>())
              src = sc.getSource();
          }
          if (TileAddr a = getLoadAddr(src, false, 1)) {
            SmallVector<Value> idx = a.indices;
            if (useColLoop || colOff != 0)
              idx.back() = arith::AddIOp::create(b, loc, idx.back(), cOff);
            res = vector::LoadOp::create(b, loc, rowTy, a.base, idx);
          } else if (colTile == n) {
            res = src;
          } else if (!useColLoop) {
            res = vector::ExtractStridedSliceOp::create(b, loc, src, colOff,
                                                        colTile, 1);
          }
        } else if (!vIsTr &&
                   srcVec.getShape() ==
                       (tr ? ArrayRef<int64_t>{m} : ArrayRef<int64_t>{m, 1})) {
          res = vector::BroadcastOp::create(
              b, loc, rowTy, vector::ExtractOp::create(b, loc, src, r));
        }
      } else if (TileAddr a = getLoadAddr(v);
                 !vIsTr && a && a.base != scratch.base &&
                 def->getBlock() == block &&
                 !def->isBeforeInBlock(firstAfterRoot) &&
                 llvm::all_of(sinks, [&](const Sink& s) {
                   return a.base != s.dst.base || a.indices == s.dst.indices;
                 })) {
        res = vector::LoadOp::create(b, loc, rowTy, a.base, rowIndices(a));
      } else if (def && def->getBlock() == block && def->getNumResults() == 1 &&
                 OpTrait::hasElementwiseMappableTraits(def)) {
        IRMapping mapping;
        for (Value opnd : def->getOperands()) {
          Value s = sliceRow(opnd, vIsTr);
          if (!s) return {};
          mapping.map(opnd, s);
        }
        res = b.clone(*def, mapping)->getResult(0);
        res.setType(rowTy);
      }
      return res ? (rowMap[{v, vIsTr ? 1 : 0}] = res) : Value{};
    };
    for (const Sink& sink : sinks) {
      Value rowOut = sliceRow(sink.val, logicalTransposed.contains(sink.val));
      if (!rowOut) {
        for (scf::ForOp rl : rowLoops) rl.erase();
        return;
      }
      Value toStore = rowOut;
      if (sink.transposed && getElementTypeOrSelf(rowOut) != accElTy) {
        toStore = arith::ExtUIOp::create(
            b, loc, VectorType::get({colTile}, accElTy), rowOut);
      }
      vector::StoreOp::create(
          b, loc, toStore, sink.transposed ? scratch.base : sink.dst.base,
          sink.transposed ? ValueRange{r, cOff}
                          : ValueRange(rowIndices(sink.dst)));
    }
    for (Operation& op :
         llvm::make_early_inc_range(rowLoop.getBody()->without_terminator()))
      if (onlyReads(op) && llvm::all_of(op.getOperands(), [&](Value v) {
            return !rowLoop.getRegion().isAncestor(v.getParentRegion());
          }))
        op.moveBefore(rowLoop);
    b.setInsertionPointAfter(rowLoop);
  }
  if (hasTransposedSink) {
    const Sink& trSink = sinks[transposedSinkIdx];
    auto [sPtr, sStride] = extractPtrAndStride(b, loc, scratch);
    auto [cPtr, cStride] = extractPtrAndStride(b, loc, trSink.dst);
    int64_t outElBytes = trOutElBits / 8;
    int64_t scratchElBytes = accElBits / 8;
    std::string asmStr;
    for (int64_t mt = 0, rowOff = 0; rowOff < m; ++mt, rowOff += edge) {
      int64_t chunk = std::min<int64_t>(edge, m - rowOff);
      asmStr += emitTileConfigAsm(trOutElTy, /*tk=*/1, chunk, edge);
      if (rowOff == 0) {
        asmStr += "mv t0, $0\n\tmv t2, $2\n\t";
      } else {
        asmStr += llvm::formatv(
                      "li t0, {0}\n\tmul t0, t0, $1\n\tadd t0, $0, t0\n\t"
                      "addi t2, $2, {1}\n\t",
                      rowOff, rowOff * outElBytes)
                      .str();
      }
      asmStr += llvm::formatv(
                    "li t6, {0}\n\t{1}:\n\tvlse{2}.v v0, (t0), $1\n\t"
                    "vse{2}.v v0, (t2)\n\taddi t0, t0, {3}\n\tadd t2, t2, $3\n\t"
                    "addi t6, t6, -1\n\tbnez t6, {1}b\n\t",
                    n, mt + 2, trOutElBits, scratchElBytes)
                    .str();
    }
    createInlineAsm(b, loc, asmStr, std::string("r,r,r,r,") + kClobbers,
                    {sPtr, sStride, cPtr, cStride});
    if (sinks.size() == 1 && trSink.val == rootRes) rowLoops.back().erase();
  }
  for (Operation* op : llvm::reverse(storeOps)) op->erase();
}

struct CoreIntNPUMatrixCodegenPass
    : public impl::CoreIntNPUMatrixCodegenBase<CoreIntNPUMatrixCodegenPass> {
  void runOnOperation() override {
    auto funcOp = getOperation();
    if (!hasZvtTargetFeature(funcOp)) return;

    IRRewriter builder(&getContext());
    // The scratch tiles are in DTCM. The DTCM footprint model counts them
    // (estimateZvtScratchBytes in CoreIntNPUTileSizeSelectionFootprint.cpp) and
    // CoreIntNPUClampBufferAlignment also clamps DTCM allocations to
    // kBufferAlignmentBytes: keep them in sync.
    DenseMap<Type, TileAddr> scratchTiles;
    auto getScratchTile = [&](VectorType ty) {
      int64_t m = ty.getRank() == 1 ? 16 : llvm::alignTo(ty.getDimSize(0), 16);
      auto keyTy = VectorType::get({m, ty.getDimSize(ty.getRank() - 1)},
                                   ty.getElementType());
      TileAddr& tile = scratchTiles[keyTy];
      if (tile) return tile;
      Location loc = funcOp.getLoc();
      OpBuilder b = OpBuilder::atBlockBegin(&funcOp.getFunctionBody().front());
      Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
      auto memTy = MemRefType::get(
          keyTy.getShape(), keyTy.getElementType(), MemRefLayoutAttrInterface{},
          iree_compiler::IREE::Codegen::WorkgroupLocalMemoryAttr::get(
              &getContext()));
      return tile = {memref::AllocOp::create(
                         b, loc, memTy, ValueRange{},
                         b.getI64IntegerAttr(kBufferAlignmentBytes)),
                     {c0, c0}};
    };

    // Moves the op defining `v`, if in or after `target`, before it, operands
    // first; returns false if the op is `target` or has memory effects.
    std::function<bool(Value, Operation*)> hoist =
        [&](Value v, Operation* target) -> bool {
      if (auto arg = dyn_cast<BlockArgument>(v))
        return !target->isAncestor(arg.getOwner()->getParentOp());
      Operation* op = v.getDefiningOp();
      if (op == target) return false;
      if (!target->isProperAncestor(op) &&
          (op->getBlock() != target->getBlock() || op->isBeforeInBlock(target)))
        return true;
      if (!isMemoryEffectFree(op) ||
          !llvm::all_of(op->getOperands(),
                        [&](Value u) { return hoist(u, target); }))
        return false;
      op->moveBefore(target);
      return true;
    };
    auto hoistAddr = [&](const TileAddr& t, Operation* target) {
      return !t ||
             (hoist(t.base, target) && llvm::all_of(t.indices, [&](Value idx) {
                return hoist(idx, target);
              }));
    };

    bool anyZvtLowered = false;
    Operation* firstMissedOp = nullptr;
    StringRef firstMissedReason;
    auto recordMissed = [&](Operation* op, StringRef reason) {
      if (!firstMissedOp) {
        firstMissedOp = op;
        firstMissedReason = reason;
      }
    };

    // Reassemble per-row outer products emitted by strided 1D convolution
    // vectorization (M scalar-broadcast FMAs/muls inserted into a 2D
    // accumulator) into a single 2D vector.contract.
    funcOp.walk([&](scf::ForOp forOp) {
      if (forOp.getNumResults() != 1 || !forOp.getOps<scf::ForOp>().empty())
        return;
      Value iterArg = forOp.getRegionIterArgs()[0];
      auto accTy = dyn_cast<VectorType>(iterArg.getType());
      if (!accTy || accTy.getRank() != 2 || accTy.isScalable()) return;
      int64_t m = accTy.getDimSize(0), n = accTy.getDimSize(1);
      if (m < 3) return;
      auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      Value cur = yield.getOperand(0), rhs;
      SmallVector<Value> lhsScalars(m);
      auto getScalarSrc = [](Value v) -> Value {
        auto bc = stripExt(v).getDefiningOp<vector::BroadcastOp>();
        return bc && !isa<VectorType>(bc.getSourceType())
                   ? stripExt(bc.getSource())
                   : Value{};
      };
      for (int64_t r = m - 1; r >= 0; --r) {
        auto ins = cur.getDefiningOp<vector::InsertStridedSliceOp>();
        if (!ins || ins.hasNonUnitStrides() ||
            cast<IntegerAttr>(ins.getOffsets()[0]).getInt() != r ||
            cast<IntegerAttr>(ins.getOffsets()[1]).getInt() != 0)
          return;
        Value upd = ins.getValueToStore(), accRow, opA, opB;
        if (auto fma = upd.getDefiningOp<vector::FMAOp>()) {
          accRow = fma.getAcc();
          opA = fma.getLhs();
          opB = fma.getRhs();
        } else if (Operation* d = upd.getDefiningOp();
                   isa_and_nonnull<arith::AddFOp, arith::AddIOp>(d)) {
          int i = d->getOperand(0).getDefiningOp<vector::ExtractOp>() ? 1 : 0;
          Operation* mul = d->getOperand(i).getDefiningOp();
          if (!isa_and_nonnull<arith::MulFOp, arith::MulIOp>(mul)) return;
          accRow = d->getOperand(1 - i);
          opA = mul->getOperand(0);
          opB = mul->getOperand(1);
        } else {
          return;
        }
        auto ex = accRow.getDefiningOp<vector::ExtractOp>();
        if (!ex || ex.getSource() != iterArg ||
            ex.getStaticPosition() != ArrayRef<int64_t>{r})
          return;
        Value s = getScalarSrc(opB), rhsCur = opA;
        if (!s) {
          s = getScalarSrc(opA);
          rhsCur = opB;
        }
        if (!s || (r + 1 < m && (rhsCur != rhs ||
                                 s.getType() != lhsScalars[r + 1].getType())))
          return;
        rhs = rhsCur;
        lhsScalars[r] = s;
        cur = ins.getDest();
      }
      if (cur != iterArg) return;
      Location loc = yield.getLoc();
      builder.setInsertionPoint(yield);
      Type lhsElTy = lhsScalars[0].getType();
      Type rhsElTy = getElementTypeOrSelf(rhs.getType());
      Value lhs = vector::FromElementsOp::create(
          builder, loc, VectorType::get({m, 1}, lhsElTy), lhsScalars);
      if (!getLoadAddr(lhs)) {
        lhs.getDefiningOp()->erase();
        if (isZvtElementTypes(lhsElTy,
                              getElementTypeOrSelf(traceToSourceValue(rhs)),
                              accTy.getElementType())) {
          recordMissed(
              forOp,
              "the strided 1D convolution input is not a row-major tile load");
        }
        return;
      }
      if (lhsElTy != rhsElTy) {
        auto wideTy = VectorType::get({m, 1}, rhsElTy);
        lhs = isa<FloatType>(rhsElTy)
                  ? Value(arith::ExtFOp::create(builder, loc, wideTy, lhs,
                                                arith::FastMathFlagsAttr{}))
                  : Value(arith::ExtSIOp::create(builder, loc, wideTy, lhs));
      }
      Value rhs2D = vector::ShapeCastOp::create(
          builder, loc, VectorType::get({1, n}, rhsElTy), rhs);
      AffineExpr d0, d1, d2;
      bindDims(&getContext(), d0, d1, d2);
      AffineExpr m0[] = {d0, d2}, m1[] = {d2, d1}, m2[] = {d0, d1};
      yield.setOperand(0, vector::ContractionOp::create(
                              builder, loc, lhs, rhs2D, iterArg,
                              ArrayRef<ArrayRef<AffineExpr>>{m0, m1, m2},
                              {vector::IteratorType::parallel,
                               vector::IteratorType::parallel,
                               vector::IteratorType::reduction}));
      (void)runRegionDCE(builder, forOp.getRegion());
    });

    SmallVector<vector::ContractionOp> contracts;
    funcOp.walk([&](vector::ContractionOp op) { contracts.push_back(op); });
    const int64_t vlen = getVlenFromTargetFeatures(funcOp).value_or(128);
    for (vector::ContractionOp contractOp : contracts) {
      // Contractions of non-Zvt element types are never lowered to Zvt.
      if (!hasZvtElementTypes(contractOp)) continue;
      bool swap = false;
      if (!isSupportedMatrixContraction(contractOp, swap, vlen)) {
        recordMissed(contractOp, "unsupported contraction shape or layout");
        continue;
      }
      if (!contractOp->hasOneUse()) {
        recordMissed(contractOp, "the contraction result has several uses");
        continue;
      }
      SmallVector<scf::ForOp> loopChain;
      Operation* root = contractOp;
      Value acc = contractOp.getAcc();
      // Each loop must carry only this accumulator, read only by the
      // contraction; enclosing loops may only read memory and hold no other
      // contraction.
      while (root->hasOneUse()) {
        auto yield = dyn_cast<scf::YieldOp>(*root->user_begin());
        auto p =
            yield ? dyn_cast<scf::ForOp>(yield->getParentOp()) : scf::ForOp{};
        if (!p || p.getNumResults() != 1 || acc != p.getRegionIterArgs()[0] ||
            !acc.hasOneUse() ||
            (!loopChain.empty() &&
             !llvm::all_of(
                 p.getBody()->without_terminator(), [&](Operation& o) {
                   return &o == root || (onlyReads(o) && !hasContraction(&o));
                 })))
          break;
        loopChain.push_back(p);
        root = p;
        acc = p.getInitArgs()[0];
      }
      scf::ForOp forOp = loopChain.empty() ? scf::ForOp{} : loopChain.front();
      TileAddr init = getLoadAddr(acc);
      if (root->use_empty() ||
          (root->hasOneUse() && isa<scf::YieldOp>(*root->user_begin())) ||
          !(init || matchPattern(acc, m_Zero()) ||
            matchPattern(acc, m_AnyZeroFloat()))) {
        recordMissed(contractOp,
                     "the accumulator is neither zero nor a row-major tile "
                     "load of a supported loop");
        continue;
      }
      if (swap) {
        SmallVector<AffineMap> maps = contractOp.getIndexingMapsArray();
        Value lhs = contractOp.getLhs();
        contractOp.getLhsMutable().assign(contractOp.getRhs());
        contractOp.getRhsMutable().assign(lhs);
        std::swap(maps[0], maps[1]);
        contractOp.setIndexingMapsAttr(builder.getAffineMapArrayAttr(maps));
      }
      auto accTy = cast<VectorType>(contractOp.getType());
      int64_t rowsM = accTy.getRank() == 1 ? 1 : accTy.getDimSize(0);
      int64_t colsN = accTy.getDimSize(accTy.getRank() - 1);
      auto [c, opsToErase] = matchTileStore(
          root->getResult(0), root->getBlock(),
          hasCoreIntNPUTargetFeature(funcOp, "+zvfbfmin") && rowsM % 4 == 0);

      bool requant = false;
      std::optional<PerChannelRequantParams> perChannelRequant;
      if (!c && vlen == 256 && loopChain.size() == 1 && rowsM % 32 == 0 &&
          colsN % 32 == 0 && accTy.getElementType().isInteger(32)) {
        Value start = root->getResult(0);
        if (ZvtRequantInfo info = matchZvtRequantize(start)) {
          auto matchPerChannelParam = [&](Value v, bool allowTruncI32ToI8,
                                          TileAddr& addr,
                                          Operation*& loadOp) -> bool {
            bool strippedTrunc = false;
            if (allowTruncI32ToI8) {
              if (auto tr = v.getDefiningOp<arith::TruncIOp>()) {
                if (!getElementTypeOrSelf(tr.getIn()).isInteger(32))
                  return false;
                v = tr.getIn();
                strippedTrunc = true;
              }
            }
            auto bc = v.getDefiningOp<vector::BroadcastOp>();
            if (!bc) return false;
            Value src = bc.getSource();
            auto srcTy = dyn_cast<VectorType>(src.getType());
            if (!srcTy || srcTy.isScalable() ||
                srcTy.getShape().back() != colsN ||
                srcTy.getNumElements() != colsN)
              return false;
            while (auto sc = src.getDefiningOp<vector::ShapeCastOp>()) {
              auto innerTy = cast<VectorType>(sc.getSource().getType());
              if (innerTy.isScalable() || innerTy.getShape().back() != colsN ||
                  innerTy.getNumElements() != colsN)
                break;
              src = sc.getSource();
            }
            if (allowTruncI32ToI8 && !strippedTrunc) {
              if (auto tr = src.getDefiningOp<arith::TruncIOp>()) {
                if (!getElementTypeOrSelf(tr.getIn()).isInteger(32))
                  return false;
                src = tr.getIn();
              }
            }
            Operation* loadDef = src.getDefiningOp();
            if (!isa_and_nonnull<vector::LoadOp, vector::TransferReadOp>(
                    loadDef))
              return false;
            TileAddr a = getLoadAddr(src, /*trace=*/false, /*minRank=*/1);
            if (!a) return false;
            Type memElTy = getElementTypeOrSelf(a.base);
            if (allowTruncI32ToI8) {
              if (!memElTy.isInteger(8) && !memElTy.isInteger(32)) return false;
            } else if (!memElTy.isInteger(32)) {
              return false;
            }
            addr = std::move(a);
            loadOp = loadDef;
            return true;
          };

          SmallVector<Operation*, 3> paramLoadOps;
          PerChannelRequantParams pcParams;
          bool paramsOk = true;
          if (info.kind == ZvtRequantKind::PerChannelQ31) {
            Operation *mulLoad = nullptr, *shiftLoad = nullptr,
                      *biasLoad = nullptr;
            paramsOk =
                matchPerChannelParam(info.mul, /*allowTruncI32ToI8=*/false,
                                     pcParams.mul, mulLoad) &&
                matchPerChannelParam(info.shift, /*allowTruncI32ToI8=*/true,
                                     pcParams.shift, shiftLoad) &&
                (!info.bias ||
                 matchPerChannelParam(info.bias, /*allowTruncI32ToI8=*/false,
                                      pcParams.bias, biasLoad));
            if (paramsOk) {
              pcParams.outputZp = info.outputZp;
              pcParams.clampMin = info.clampMin;
              pcParams.clampMax = info.clampMax;
              paramLoadOps.push_back(mulLoad);
              paramLoadOps.push_back(shiftLoad);
              if (biasLoad) paramLoadOps.push_back(biasLoad);
            }
          }
          if (paramsOk) {
            std::tie(c, opsToErase) =
                matchTileStore(info.result, root->getBlock(), false);
            if (c) {
              auto stripMemRefViews = [](Value v) {
                while (Operation* def = v.getDefiningOp()) {
                  if (auto view = dyn_cast<ViewLikeOpInterface>(def)) {
                    v = view.getViewSource();
                    continue;
                  }
                  if (isa<CastOpInterface>(def) &&
                      def->getNumOperands() == 1) {
                    v = def->getOperand(0);
                    continue;
                  }
                  break;
                }
                return v;
              };
              auto mayAliasBuffers = [&](Value a, Value b) -> bool {
                Value rootA = stripMemRefViews(a);
                Value rootB = stripMemRefViews(b);
                if (rootA == rootB) return true;
                if (auto subA =
                        rootA.getDefiningOp<
                            iree_compiler::IREE::HAL::InterfaceBindingSubspanOp>(),
                    subB =
                        rootB.getDefiningOp<
                            iree_compiler::IREE::HAL::InterfaceBindingSubspanOp>();
                    subA && subB && subA.getBinding() == subB.getBinding() &&
                    subA.getLayout() == subB.getLayout())
                  return true;
                return false;
              };
              bool noAlias =
                  info.kind != ZvtRequantKind::PerChannelQ31 ||
                  (!mayAliasBuffers(pcParams.mul.base, c.base) &&
                   !mayAliasBuffers(pcParams.shift.base, c.base) &&
                   (!pcParams.bias ||
                    !mayAliasBuffers(pcParams.bias.base, c.base)));
              SmallVector<Operation*> chain;
              bool chainInBlock = true;
              for (Value v = start; v != info.result;) {
                Operation* next = *v.user_begin();
                if (next->getBlock() != root->getBlock()) {
                  chainInBlock = false;
                  break;
                }
                chain.push_back(next);
                v = next->getResult(0);
              }
              // The fused drain moves the stores to the loop and re-reads the
              // per-channel parameter buffers at the loop. Verify:
              // 1. No intervening reads, writes, or unknown effects between
              //    `root` and `opsToErase.back()` (except the matched
              //    parameter loads, spine ops, and stores).
              // 2. For any parameter load preceding `root` (in the same block
              //    or hoisted into an ancestor block), no writes or unknown
              //    effects can execute between that load and `root` (including
              //    across enclosing loop backedges).
              Operation* lastStore = opsToErase.back();
              auto isWriteFreeFromLoadToRoot = [&](Operation* loadOp) -> bool {
                Block* loadBlock = loadOp->getBlock();
                Operation* cur = root;
                while (cur) {
                  Block* curBlock = cur->getBlock();
                  if (!curBlock) return false;
                  if (curBlock == loadBlock) {
                    if (!loadOp->isBeforeInBlock(cur)) return true;
                    for (Operation* it = loadOp->getNextNode(); it != cur;
                         it = it->getNextNode())
                      if (!onlyReads(*it)) return false;
                    return true;
                  }
                  Operation* parent = curBlock->getParentOp();
                  if (!parent || isa<FunctionOpInterface>(parent) ||
                      !curBlock->getParent()->hasOneBlock() ||
                      !(parent->getNumRegions() == 1 ||
                        isa<scf::IfOp>(parent)))
                    return false;
                  for (Operation& it : *curBlock) {
                    if (&it == cur) break;
                    if (!onlyReads(it)) return false;
                  }
                  Operation* afterStart = (cur == root)
                                              ? lastStore->getNextNode()
                                              : cur->getNextNode();
                  for (Operation* it = afterStart; it; it = it->getNextNode())
                    if (!onlyReads(*it)) return false;
                  cur = parent;
                }
                return false;
              };
              bool safe = noAlias && chainInBlock;
              if (safe) {
                for (Operation* it = root->getNextNode();
                     it != opsToErase.back(); it = it->getNextNode())
                  if (!isMemoryEffectFree(it) &&
                      !llvm::is_contained(opsToErase, it) &&
                      !llvm::is_contained(chain, it) &&
                      !llvm::is_contained(paramLoadOps, it)) {
                    safe = false;
                    break;
                  }
              }
              if (safe) {
                for (Operation* loadOp : paramLoadOps)
                  if (!isWriteFreeFromLoadToRoot(loadOp)) {
                    safe = false;
                    break;
                  }
              }
              if (!safe) {
                recordMissed(contractOp, "cannot hoist requantized stores");
                continue;
              }
              opsToErase.insert(opsToErase.begin(), chain.begin(), chain.end());
              requant = true;
              if (info.kind == ZvtRequantKind::PerChannelQ31)
                perChannelRequant = std::move(pcParams);
            }
          }
        }
      }
      const int64_t edge = vlen / 8;
      int64_t numTilesM = llvm::divideCeil(rowsM, edge);
      int64_t numTilesN = llvm::divideCeil(colsN, edge);
      Type inputElTy =
          getElementTypeOrSelf(traceToSourceValue(contractOp.getLhs()));
      Location loc = contractOp.getLoc();

      TileAddr lhs = getLoadAddr(contractOp.getLhs(), /*trace=*/true),
               rhs = getLoadAddr(contractOp.getRhs(), /*trace=*/true);
      int64_t kA = -1, kB = -1, kTripCount = 0;
      bool fuse = false;
      if (forOp) {
        // C and any fused per-channel parameter addresses are hoisted before
        // the loop.
        if (!hoistAddr(c, root) ||
            (perChannelRequant &&
             (!hoistAddr(perChannelRequant->mul, root) ||
              !hoistAddr(perChannelRequant->shift, root) ||
              !hoistAddr(perChannelRequant->bias, root)))) {
          recordMissed(contractOp,
                       "the result tile address depends on the K loop");
          continue;
        }
        Value iv = forOp.getInductionVar();
        splitKIndex(lhs, iv);
        splitKIndex(rhs, iv);
        kA = getKPos(lhs, iv);
        kB = getKPos(rhs, iv);
        // The asm K loop starts at the lower bound and advances k by one per
        // step.
        auto lb = getConstantIntValue(forOp.getLowerBound()),
             ub = getConstantIntValue(forOp.getUpperBound());
        if (lb && ub && isConstantIntValue(forOp.getStep(), 1))
          kTripCount = *ub - *lb;
        // Fusion erases the loop body, so its ops must be read-only.
        fuse = kA >= 0 && kB >= 0 && kTripCount > 0 &&
               llvm::all_of(forOp.getBody()->without_terminator(), onlyReads);
        if (fuse) {
          for (TileAddr* t : {&lhs, &rhs})
            llvm::replace(t->indices, iv, forOp.getLowerBound());
          fuse = hoistAddr(lhs, forOp) && hoistAddr(rhs, forOp);
        }
      }
      // Wide pairs and quads share inputs only with full K groups and a
      // contiguous B row. All other wide strips need different offsets.
      bool widePair = (rowsM == 32 || rowsM == 64) && colsN == 64 && kB == 1 &&
                      kTripCount % 8 == 0;
      bool singleTile = numTilesM == 1 && numTilesN == 1;
      bool supportedWideLoop =
          loopChain.size() == 1 ||
          (singleTile &&
           (!c || getElementTypeOrSelf(c.base) == accTy.getElementType()));
      if (vlen != 128 &&
          !(vlen == 256 && fuse && supportedWideLoop &&
            ((c && (singleTile || widePair) &&
              (requant ||
               getElementTypeOrSelf(c.base) == accTy.getElementType())) ||
             (!c && singleTile)) &&
            ((inputElTy.isBF16() &&
              hasCoreIntNPUTargetFeature(funcOp, "+zvtbf16fmm")) ||
             (inputElTy.isInteger(8) &&
              hasCoreIntNPUTargetFeature(funcOp, "+zvti8i32mm"))))) {
        recordMissed(contractOp, "unsupported wide Zvt tile layout");
        continue;
      }
      // The unfused asm takes full tiles of readable operand values as
      // inputElTy.
      if (!fuse &&
          (!lhs || !rhs || rowsM % 16 != 0 || colsN % 16 != 0 ||
           getElementTypeOrSelf(stripExt(contractOp.getLhs())) != inputElTy ||
           getElementTypeOrSelf(stripExt(contractOp.getRhs())) != inputElTy)) {
        recordMissed(contractOp,
                     "partial or converted tiles need a fused K loop");
        continue;
      }

      TileAddr dst = c ? c : getScratchTile(accTy);
      Operation* firstAfterRoot = root->getNextNode();
      int64_t inBytes = inputElTy.getIntOrFloatBitWidth() / 8;
      int64_t tk = (kA != 1 || rowsM % edge == 0) &&
                           (kB != 1 || colsN % edge == 0) &&
                           kTripCount % (4 / inBytes) == 0
                       ? 4 / inBytes
                       : 1;
      bool hoistConfig =
          fuse && loopChain.size() > 1 &&
          llvm::all_of(llvm::drop_begin(loopChain), [&](scf::ForOp p) {
            return llvm::all_of(
                p.getBody()->without_terminator(), [&](Operation& o) {
                  return llvm::is_contained(loopChain, &o) ||
                         (o.getNumRegions() == 0 &&
                          llvm::none_of(o.getOperandTypes(),
                                        llvm::IsaPred<VectorType>) &&
                          llvm::none_of(o.getResultTypes(),
                                        llvm::IsaPred<VectorType>));
                });
          });
      if (fuse) {
        builder.setInsertionPoint(forOp);
        bool multi = loopChain.size() > 1;
        emitInlineFusedGEMM(
            builder, loc, lhs, rhs, multi ? TileAddr{} : dst,
            multi ? TileAddr{} : init, numTilesM, numTilesN, kTripCount,
            inputElTy, kA == 1, kB == 1, rowsM, colsN, tk, hoistConfig, edge,
            (!multi && perChannelRequant) ? &*perChannelRequant : nullptr);
      }
      if (!fuse || loopChain.size() > 1) {
        std::string inputConfig =
            hoistConfig && (!inputElTy.isF32() || (init && colsN < edge))
                ? emitTileConfigAsm(inputElTy, tk, edge, edge)
                : "";
        // Seeds (null `elTy`) or drains the tiles at `addr`.
        auto emitTileRows = [&](const TileAddr& addr, Type elTy) {
          createInlineAsm(builder, loc,
                          emitTileRowsAsm(numTilesM, numTilesN, "$0", "$1",
                                          elTy, rowsM, colsN, edge) +
                              (elTy ? "" : inputConfig),
                          std::string("{a0},{a1},") + kClobbers,
                          extractPtrAndStride(builder, loc, addr));
        };
        // Seed the tiles, or zero them before a K loop, in a separate block;
        // otherwise the multiply block zeroes them.
        if (forOp || init) {
          builder.setInsertionPoint(root);
          if (init)
            emitTileRows(init, {});
          else
            createInlineAsm(
                builder, loc,
                emitTileZeroAsm(numTilesM, numTilesN, edge) + inputConfig,
                "~{t5},~{t6}", {});
        }
        builder.setInsertionPoint(forOp || !c ? firstAfterRoot
                                              : opsToErase.back());
        emitTileRows(dst, getElementTypeOrSelf(dst.base));
      }
      if (!c) {
        if (accTy.getRank() == 2)
          tryEmitConsumerRowLoop(builder, loc, root, firstAfterRoot, dst, edge);
        Value pad = arith::ConstantOp::create(
            builder, loc, builder.getZeroAttr(accTy.getElementType()));
        root->getResult(0).replaceAllUsesWith(vector::TransferReadOp::create(
            builder, loc, accTy, dst.base, dst.indices, pad,
            SmallVector<bool>(accTy.getRank(), true)));
      }
      for (Operation* op : llvm::reverse(opsToErase)) op->erase();
      if (fuse) {
        forOp.getResult(0).replaceAllUsesWith(forOp.getInitArgs()[0]);
        forOp.erase();
      } else {
        lowerContractionToAsm(builder, contractOp, numTilesM, numTilesN,
                              inputElTy, /*zeroTiles=*/!forOp && !init);
      }
      anyZvtLowered = true;
    }
    if (!anyZvtLowered && firstMissedOp) {
      remarkZvtMissed(firstMissedOp, "matrix-codegen", firstMissedReason);
    }
    (void)runRegionDCE(builder, funcOp->getRegions());

    // Lower the contractions we did not take with OuterProduct: 0006 makes
    // LLVMCPUVirtualVectorLowering skip them and ConvertToLLVM would use Dot.
    if (hasContraction(funcOp)) {
      RewritePatternSet patterns(&getContext());
      vector::populateVectorToVectorCanonicalizationPatterns(patterns);
      vector::populateVectorContractLoweringPatterns(
          patterns, vector::VectorContractLowering::OuterProduct);
      if (failed(applyPatternsGreedily(funcOp, std::move(patterns))))
        return signalPassFailure();
    }
    // The vfwmaccbf16.vf asm below assumes VLEN = 128; keep in sync with
    // unrollAccumulatingInnerLoops (CoreIntNPUOptimizeVectorLoops).
    if (!hasCoreIntNPUTargetFeature(funcOp, "+zvfbfwma") ||
        getVlenFromTargetFeatures(funcOp).value_or(128) != 128)
      return;

    // Lower BF16 vecmat K loops (x[k] times row k of w into one or two
    // zero-initialized vector<32xf32> accumulators, an even trip count) to
    // vfwmaccbf16.vf, two K steps per iteration.

    auto v32f32 = VectorType::get({32}, builder.getF32Type());
    auto v32bf16 = VectorType::get({32}, builder.getBF16Type());
    funcOp.walk([&](scf::ForOp forOp) {
      int64_t n = forOp.getNumResults();
      auto lb = getConstantIntValue(forOp.getLowerBound()),
           ub = getConstantIntValue(forOp.getUpperBound());
      if ((n != 1 && n != 2) || !lb || !ub || (*ub - *lb) < 2 ||
          (*ub - *lb) % 2 != 0 || !isConstantIntValue(forOp.getStep(), 1) ||
          !forOp.getOps<scf::ForOp>().empty() ||
          !llvm::all_of(forOp.getBody()->without_terminator(), onlyReads) ||
          !llvm::all_of(forOp.getInitArgs(), [&](Value v) {
            return v.getType() == v32f32 && matchPattern(v, m_AnyZeroFloat());
          }))
        return;
      Value iv = forOp.getInductionVar();
      TileAddr xAddr, wAddr0;
      for (int64_t t = 0; t < n; ++t) {
        auto fma = forOp.getYieldedValues()[t].getDefiningOp<vector::FMAOp>();
        if (!fma || fma.getAcc() != forOp.getRegionIterArgs()[t]) return;
        auto getX = [&](Value v) -> TileAddr {
          v = stripExt(v);
          if (auto bc = v.getDefiningOp<vector::BroadcastOp>())
            v = bc.getSource();
          v = traceToSourceValue(v);
          if (auto vt = dyn_cast<VectorType>(v.getType());
              vt && vt.getNumElements() != 1)
            return {};
          if (auto ex = v.getDefiningOp<vector::ExtractOp>();
              ex && llvm::all_of(ex.getStaticPosition(),
                                 [](int64_t i) { return i == 0; }))
            v = traceToSourceValue(ex.getSource());
          if (auto mld = v.getDefiningOp<memref::LoadOp>())
            return getRowMajorAddr(mld.getMemRef(), mld.getIndices(), 1);
          return getLoadAddr(v, true, 1);
        };
        Value l = fma.getLhs(), r = fma.getRhs();
        if (!getX(l) || !getLoadAddr(r, true)) std::swap(l, r);
        TileAddr x = getX(l), w = getLoadAddr(r, true);
        if (!x || !w || stripExt(r).getType() != v32bf16 ||
            !getElementTypeOrSelf(x.base).isBF16() || getKPos(x, iv) != 0 ||
            !getElementTypeOrSelf(w.base).isBF16() || getKPos(w, iv) != 1 ||
            (t > 0 &&
             (x.base != xAddr.base || x.indices != xAddr.indices ||
              w.base != wAddr0.base ||
              ArrayRef(w.indices).drop_back() !=
                  ArrayRef(wAddr0.indices).drop_back() ||
              getIndexDiff(w.indices.back(), wAddr0.indices.back()) != 32)))
          return;
        if (t == 0) std::tie(xAddr, wAddr0) = std::tie(x, w);
      }
      llvm::replace(xAddr.indices, iv, forOp.getLowerBound());
      llvm::replace(wAddr0.indices, iv, forOp.getLowerBound());
      if (!hoistAddr(xAddr, forOp) || !hoistAddr(wAddr0, forOp)) return;
      TileAddr scratch =
          getScratchTile(VectorType::get({n, 32}, builder.getF32Type()));
      Location loc = forOp.getLoc();
      builder.setInsertionPoint(forOp);
      Value xPtr = extractPtrAndStride(builder, loc, xAddr)[0];
      auto [wPtr, wStride] = extractPtrAndStride(builder, loc, wAddr0);
      Value dstPtr = extractPtrAndStride(builder, loc, scratch)[0];
      int64_t k = *ub - *lb, step = k % 8 == 0 ? 8 : (k % 4 == 0 ? 4 : 2);
      std::string asmStr = llvm::formatv(
          "li t4, 32\n\tvsetvli zero, t4, e32, m8, ta, ma\n\tvmv.v.i v16, 0\n\t"
          "{1}vsetvli zero, t4, e16, m4, ta, ma\n\tmv t2, $0\n\tmv t0, $1\n\t"
          "mv t1, $2\n\tli t6, {0}\n\t1:\n\t",
          k / step, n == 2 ? "vmv.v.i v24, 0\n\t" : "");
      for (int64_t s = 0; s < step; s += 2)
        asmStr += llvm::formatv(
            "flh fa0, {0}(t2)\n\t{2} v0, (t0)\n\tadd t0, t0, t1\n\t"
            "flh fa1, {1}(t2)\n\t{2} v8, (t0)\n\tadd t0, t0, t1\n\t"
            "vfwmaccbf16.vf v16, fa0, v0\n\t{3}"
            "vfwmaccbf16.vf v16, fa1, v8\n\t{4}",
            2 * s, 2 * s + 2, n == 2 ? "vl8re16.v" : "vle16.v",
            n == 2 ? "vfwmaccbf16.vf v24, fa0, v4\n\t" : "",
            n == 2 ? "vfwmaccbf16.vf v24, fa1, v12\n\t" : "");
      asmStr += llvm::formatv(
          "addi t2, t2, {0}\n\taddi t6, t6, -1\n\tbnez t6, 1b\n\t"
          "vsetvli zero, t4, e32, m8, ta, ma\n\tvse32.v v16, ($3)\n\t{1}",
          2 * step, n == 2 ? "addi t0, $3, 128\n\tvse32.v v24, (t0)\n\t" : "");
      createInlineAsm(
          builder, loc, asmStr,
          std::string("{a0},{a1},{a2},{a3},~{f10},~{f11},") + kClobbers,
          {xPtr, wPtr, wStride, dstPtr});
      Value c0 = scratch.indices[0];
      for (int64_t t = 0; t < n; ++t)
        forOp.getResult(t).replaceAllUsesWith(vector::LoadOp::create(
            builder, loc, v32f32, scratch.base,
            ValueRange{arith::ConstantIndexOp::create(builder, loc, t), c0}));
      forOp.erase();
    });
    (void)runRegionDCE(builder, funcOp->getRegions());
  }
};

}  // namespace

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createCoreIntNPUMatrixCodegenPass() {
  return std::make_unique<CoreIntNPUMatrixCodegenPass>();
}

}  // namespace mlir::coreintnpu_compiler
