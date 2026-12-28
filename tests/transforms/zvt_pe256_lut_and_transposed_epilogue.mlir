// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --coreintnpu-pe-count=256 \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: cat %t.dir/*.s | FileCheck %s

// Verify VLEN=256 Zvt rolls fused INT8 LUT (`vector.gather`) epilogues,
// narrowed transposed `i8` outputs, and dual (normal + transposed) sinks into
// non-unrolled row loops + strided RVV copy-out so they link inside 8 KiB ITCM.
// Functions are ordered alphabetically to match `cat %t.dir/*.s`.

// CHECK-LABEL: matmul_i8_16x32_lut_dual_sink
// CHECK: vtzero mt0
// CHECK: vtmms.tvv mt0
// CHECK: vlse8.v
// CHECK: vse8.v
func.func @matmul_i8_16x32_lut_dual_sink(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %lut: tensor<256xi8>) -> (tensor<16x32xi8>, tensor<32x16xi8>) {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<16x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<16x32xi32>) -> tensor<16x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%f : tensor<16x32xi32>) -> tensor<16x32xi32>
  %o1 = tensor.empty() : tensor<16x32xi8>
  %o2 = tensor.empty() : tensor<32x16xi8>
  %r1, %r2 = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(j,i)>],
      iterator_types = ["parallel","parallel"]}
      ins(%mm : tensor<16x32xi32>) outs(%o1, %o2 : tensor<16x32xi8>, tensor<32x16xi8>) {
    ^bb0(%v: i32, %u1: i8, %u2: i8):
    %c3 = arith.constant 3 : i32
    %sh = arith.shrsi %v, %c3 : i32
    %lo = arith.constant -128 : i32
    %hi = arith.constant 127 : i32
    %c1 = arith.maxsi %sh, %lo : i32
    %c2 = arith.minsi %c1, %hi : i32
    %q = arith.trunci %c2 : i32 to i8
    %idx0 = arith.index_cast %q : i8 to index
    %c128 = arith.constant 128 : index
    %idx = arith.addi %idx0, %c128 : index
    %sig = tensor.extract %lut[%idx] : tensor<256xi8>
    %qi = arith.extsi %q : i8 to i32
    %si = arith.extsi %sig : i8 to i32
    %p = arith.muli %qi, %si : i32
    %c7 = arith.constant 7 : i32
    %psh = arith.shrsi %p, %c7 : i32
    %pc1 = arith.maxsi %psh, %lo : i32
    %pc2 = arith.minsi %pc1, %hi : i32
    %out = arith.trunci %pc2 : i32 to i8
    linalg.yield %out, %out : i8, i8
  } -> (tensor<16x32xi8>, tensor<32x16xi8>)
  return %r1, %r2 : tensor<16x32xi8>, tensor<32x16xi8>
}

// CHECK-LABEL: matmul_i8_16x32_transposed_out
// CHECK: vtzero mt0
// CHECK: vtmms.tvv mt0
// CHECK: vlse8.v
// CHECK: vse8.v
func.func @matmul_i8_16x32_transposed_out(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %bias: tensor<32xi32>) -> tensor<32x16xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<16x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<16x32xi32>) -> tensor<16x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%f : tensor<16x32xi32>) -> tensor<16x32xi32>
  %o = tensor.empty() : tensor<32x16xi8>
  %tr = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(j)>, affine_map<(i,j)->(j,i)>],
      iterator_types = ["parallel","parallel"]}
      ins(%mm, %bias : tensor<16x32xi32>, tensor<32xi32>) outs(%o : tensor<32x16xi8>) {
    ^bb0(%v: i32, %bi: i32, %unused: i8):
    %sum = arith.addi %v, %bi : i32
    %c3 = arith.constant 3 : i32
    %sh = arith.shrsi %sum, %c3 : i32
    %lo = arith.constant -128 : i32
    %hi = arith.constant 127 : i32
    %c1 = arith.maxsi %sh, %lo : i32
    %c2 = arith.minsi %c1, %hi : i32
    %r = arith.trunci %c2 : i32 to i8
    linalg.yield %r : i8
  } -> tensor<32x16xi8>
  return %tr : tensor<32x16xi8>
}

// CHECK-LABEL: matmul_i8_32x32_lut_silu
// CHECK: vtzero mt0
// CHECK: vtmms.tvv mt0
func.func @matmul_i8_32x32_lut_silu(%a: tensor<32x64xi8>, %b: tensor<64x32xi8>, %bias: tensor<32xi32>, %lut: tensor<256xi8>) -> tensor<32x32xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<32x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<32x32xi32>) -> tensor<32x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xi8>, tensor<64x32xi8>) outs(%f : tensor<32x32xi32>) -> tensor<32x32xi32>
  %q = tensor.empty() : tensor<32x32xi8>
  %req = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(j)>, affine_map<(i,j)->(i,j)>],
      iterator_types = ["parallel","parallel"]}
      ins(%mm, %bias : tensor<32x32xi32>, tensor<32xi32>) outs(%q : tensor<32x32xi8>) {
    ^bb0(%v: i32, %bi: i32, %unused: i8):
    %sum = arith.addi %v, %bi : i32
    %c3 = arith.constant 3 : i32
    %sh = arith.shrsi %sum, %c3 : i32
    %lo = arith.constant -128 : i32
    %hi = arith.constant 127 : i32
    %c1 = arith.maxsi %sh, %lo : i32
    %c2 = arith.minsi %c1, %hi : i32
    %r = arith.trunci %c2 : i32 to i8
    linalg.yield %r : i8
  } -> tensor<32x32xi8>
  %o = tensor.empty() : tensor<32x32xi8>
  %silu = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
      iterator_types = ["parallel","parallel"]}
      ins(%req : tensor<32x32xi8>) outs(%o : tensor<32x32xi8>) {
    ^bb0(%x: i8, %unused: i8):
    %idx0 = arith.index_cast %x : i8 to index
    %c128 = arith.constant 128 : index
    %idx = arith.addi %idx0, %c128 : index
    %sig = tensor.extract %lut[%idx] : tensor<256xi8>
    %xi = arith.extsi %x : i8 to i32
    %si = arith.extsi %sig : i8 to i32
    %p = arith.muli %xi, %si : i32
    %c7 = arith.constant 7 : i32
    %sh = arith.shrsi %p, %c7 : i32
    %lo = arith.constant -128 : i32
    %hi = arith.constant 127 : i32
    %c1 = arith.maxsi %sh, %lo : i32
    %c2 = arith.minsi %c1, %hi : i32
    %r = arith.trunci %c2 : i32 to i8
    linalg.yield %r : i8
  } -> tensor<32x32xi8>
  return %silu : tensor<32x32xi8>
}
