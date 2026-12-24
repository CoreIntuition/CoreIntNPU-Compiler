// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: cat %t.dir/*.s | FileCheck %s

// Verify VLEN=256 single-tile Zvt lowers matmuls with fused epilogues (via DTCM
// scratch tile + consumer row loop) instead of falling back to unrolled RVV FMAs
// that overflow 8 KiB ITCM.

// CHECK-LABEL: matmul_bf16_32x32_sigmoid
// CHECK: vtzero mt0
// CHECK: vtfmm.alt.tvv mt0
func.func @matmul_bf16_32x32_sigmoid(%a: tensor<32x64xbf16>, %b: tensor<64x32xbf16>) -> tensor<32x32xbf16> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<32x32xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<32x32xf32>) -> tensor<32x32xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xbf16>, tensor<64x32xbf16>) outs(%f : tensor<32x32xf32>) -> tensor<32x32xf32>
  %o = tensor.empty() : tensor<32x32xbf16>
  %s = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
      iterator_types = ["parallel","parallel"]}
      ins(%mm : tensor<32x32xf32>) outs(%o : tensor<32x32xbf16>) {
    ^bb0(%v: f32, %unused: bf16):
    %neg = arith.negf %v : f32
    %ex = math.exp %neg : f32
    %one = arith.constant 1.0 : f32
    %den = arith.addf %one, %ex : f32
    %sig = arith.divf %one, %den : f32
    %b16 = arith.truncf %sig : f32 to bf16
    linalg.yield %b16 : bf16
  } -> tensor<32x32xbf16>
  return %s : tensor<32x32xbf16>
}

// CHECK-LABEL: matmul_i8_14x32_epilogue
// CHECK: vtzero mt0
// CHECK: vtmms.tvv mt0
func.func @matmul_i8_14x32_epilogue(%a: tensor<14x64xi8>, %b: tensor<64x32xi8>, %bias: tensor<32xi32>) -> tensor<14x32xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<14x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<14x32xi32>) -> tensor<14x32xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<14x64xi8>, tensor<64x32xi8>) outs(%f : tensor<14x32xi32>) -> tensor<14x32xi32>
  %o = tensor.empty() : tensor<14x32xi8>
  %q = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(j)>, affine_map<(i,j)->(i,j)>],
      iterator_types = ["parallel","parallel"]}
      ins(%mm, %bias : tensor<14x32xi32>, tensor<32xi32>) outs(%o : tensor<14x32xi8>) {
    ^bb0(%v: i32, %bi: i32, %unused: i8):
    %sum = arith.addi %v, %bi : i32
    %c3 = arith.constant 3 : i32
    %sh = arith.shrsi %sum, %c3 : i32
    %lo = arith.constant -128 : i32
    %hi = arith.constant 63 : i32
    %c1 = arith.maxsi %sh, %lo : i32
    %c2 = arith.minsi %c1, %hi : i32
    %r = arith.trunci %c2 : i32 to i8
    linalg.yield %r : i8
  } -> tensor<14x32xi8>
  return %q : tensor<14x32xi8>
}
