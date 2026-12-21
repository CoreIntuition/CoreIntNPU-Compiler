// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: cat %t.dir/*.s | FileCheck %s
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=OPS

// A full 32x32 result occupies one wide tile. Check TM (32 << 10),
// TN (32), and the absence of the old 2x2 register strip.
// CHECK: zvtbase0p5
// CHECK-SAME: zvtbf16fmm0p5
// CHECK-SAME: zvti8i32mm0p5
// CHECK: lui t5, 8
// CHECK: li t6, 32
// CHECK: msettn zero, t6
// CHECK: vtzero mt0
// CHECK-NOT: vtzero mt4
// CHECK: vtmv.v.t
// OPS-DAG: vtmms.tvv mt0
// OPS-DAG: vtfmm.alt.tvv mt0

func.func @gemm_i8(%a: tensor<32x64xi8>, %b: tensor<64x32xi8>) -> tensor<32x32xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<32x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<32x32xi32>) -> tensor<32x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xi8>, tensor<64x32xi8>) outs(%f : tensor<32x32xi32>) -> tensor<32x32xi32>
  return %mm : tensor<32x32xi32>
}
func.func @gemm_bf16(%a: tensor<32x64xbf16>, %b: tensor<64x32xbf16>) -> tensor<32x32xf32> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<32x32xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<32x32xf32>) -> tensor<32x32xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xbf16>, tensor<64x32xbf16>) outs(%f : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %mm : tensor<32x32xf32>
}

// The 64x16 strip must split into two 32x16 accumulators. The vector
// fallback overflows ITCM for this K.
// OPS-DAG: vtmms.tvv mt0
func.func @gemm_strip(%a: tensor<64x256xi8>, %b: tensor<256x16xi8>) -> tensor<64x16xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x16xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x16xi32>) -> tensor<64x16xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x256xi8>, tensor<256x16xi8>) outs(%f : tensor<64x16xi32>) -> tensor<64x16xi32>
  return %mm : tensor<64x16xi32>
}
