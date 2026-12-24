// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: cat %t.dir/*.s | FileCheck %s
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=OPS
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=PAIRS
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=ODD
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=REUSE
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=QUAD
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=STREAM
// RUN: cat %t.dir/*.s | FileCheck %s --check-prefix=PACKED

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
// Stage two K groups per strided load. The second group starts at v20.
// OPS-DAG: vlsseg8e8.v v16, (t0), t1
// OPS-DAG: vmv1r.v v1, v20
// OPS-DAG: vmv1r.v v7, v23
// OPS-DAG: vlsseg4e16.v v16, (t0), t1
// OPS-DAG: vmv2r.v v2, v20
// OPS-DAG: vmv2r.v v6, v22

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

// A non-unrolled multiple of eight must advance by a complete pair.
// PAIRS-LABEL: matmul_32x32x24_i8xi8xi32:
// PAIRS: li t6, 3
// PAIRS: vlsseg8e8.v v16, (t0), t1
// PAIRS: vtmms.tvv mt0
// PAIRS-NOT: vlsseg
// PAIRS: vtmms.tvv mt0
// PAIRS-NEXT: addi t0, t0, 8
// PAIRS: bnez t6
func.func @gemm_k24(%a: tensor<32x24xi8>, %b: tensor<24x32xi8>) -> tensor<32x32xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<32x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<32x32xi32>) -> tensor<32x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x24xi8>, tensor<24x32xi8>) outs(%f : tensor<32x32xi32>) -> tensor<32x32xi32>
  return %mm : tensor<32x32xi32>
}

// Three TK=4 groups cannot be paired without reading beyond the last row.
// ODD-LABEL: matmul_32x32x12_i8xi8xi32:
// ODD-NOT: vlsseg
// ODD: vlse8.v v1, (t0), t1
// ODD-NOT: vlsseg
// ODD: vtmv.v.t
func.func @gemm_k12(%a: tensor<32x12xi8>, %b: tensor<12x32xi8>) -> tensor<32x32xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<32x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<32x32xi32>) -> tensor<32x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x12xi8>, tensor<12x32xi8>) outs(%f : tensor<32x32xi32>) -> tensor<32x32xi32>
  return %mm : tensor<32x32xi32>
}

// Share A between two adjacent N tiles. Each B load covers both tiles.
// REUSE-DAG: vl8r{{(e8)?}}.v v8, (t2)
// REUSE-DAG: vtmms.tvv mt4, v1, v9
// REUSE-DAG: vl8re16.v v8, (t2)
// REUSE-DAG: vtfmm.alt.tvv mt4, v2, v10
// REUSE-DAG: vs8r.v v0, (t4)
func.func @reuse_i8(%a: tensor<32x64xi8>, %b: tensor<64x64xi8>) -> tensor<32x64xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<32x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<32x64xi32>) -> tensor<32x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xi8>, tensor<64x64xi8>) outs(%f : tensor<32x64xi32>) -> tensor<32x64xi32>
  return %mm : tensor<32x64xi32>
}
func.func @reuse_bf16(%a: tensor<32x64xbf16>, %b: tensor<64x64xbf16>) -> tensor<32x64xf32> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<32x64xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<32x64xf32>) -> tensor<32x64xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xbf16>, tensor<64x64xbf16>) outs(%f : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %mm : tensor<32x64xf32>
}

// A and B are each loaded once for a full 2x2 block.
// QUAD-DAG: vtzero mt12
// QUAD-DAG: vlsseg8e8.v v24, (t5), t1
// QUAD-DAG: vtmms.tvv mt12, v0, v9
// QUAD-DAG: vtfmm.alt.tvv mt12, v0, v10
// QUAD-DAG: vs8r.v v24, (t4)
func.func @quad_i8(%a: tensor<64x64xi8>, %b: tensor<64x64xi8>) -> tensor<64x64xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  return %mm : tensor<64x64xi32>
}
func.func @quad_bf16(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>) -> tensor<64x64xf32> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<64x64xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<64x64xf32>) -> tensor<64x64xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xbf16>, tensor<64x64xbf16>) outs(%f : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %mm : tensor<64x64xf32>
}

// The last pair reads one more group, then drains without prefetch.
// PACKED: vl8r.v v24, (t0)
// PACKED: vl8r.v v8, (t2)
// PACKED: vtmms.tvv mt0, v24, v8
// PACKED-NEXT: vl8r.v v16, (t0)
// PACKED: vtmms.tvv mt8, v25, v8
// PACKED-NEXT: vl8r.v v0, (t2)
// PACKED: vtmms.tvv mt0, v16, v0
// PACKED-NOT: vl8r.v
// PACKED: vtmms.tvv mt12, v17, v1
func.func @packed_i8(%a: tensor<8x64xi8>, %b: tensor<8x64xi8>) -> tensor<64x64xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul indexing_maps = [affine_map<(m,n,k) -> (k,m)>, affine_map<(m,n,k) -> (k,n)>, affine_map<(m,n,k) -> (m,n)>] ins(%a, %b : tensor<8x64xi8>, tensor<8x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  return %mm : tensor<64x64xi32>
}

// For K=8 a single pair suffices. The upper products release v16..v23
// before the next A panel, and the final pair must not prefetch a third.
// STREAM-LABEL: .file "short_i8_dispatch_0"
// STREAM: vlsseg8e8.v v16, (t0), t1
// STREAM-NEXT: addi t0, t0, 8
// STREAM: vtmms.tvv mt4, v1, v9
// STREAM-NEXT: vlsseg8e8.v v24, (t5), t1
// STREAM: vtmms.tvv mt12, v0, v9
// STREAM-NOT: vlsseg8e8.v
// STREAM: vtmms.tvv mt12, v0, v9
// STREAM-NOT: vlsseg8e8.v
// STREAM: vs8r.v v0, (t4)
func.func @short_i8(%a: tensor<64x8xi8>, %b: tensor<8x64xi8>) -> tensor<64x64xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x8xi8>, tensor<8x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  return %mm : tensor<64x64xi32>
}
