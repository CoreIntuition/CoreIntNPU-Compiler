// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: cat %t.dir/*.s | FileCheck %s

// Verify VLEN=256 multi-loop (3x3 convolution) single-tile Zvt lowering emits
// edge=32 Zvt config/zero/multiply/drain instead of falling back to unrolled
// RVV vector contractions that overflow 8 KiB ITCM.

// CHECK-LABEL: conv3x3_i8_w16_c32_epilogue
// CHECK: vtzero mt0
// CHECK: vtmms.tvv mt0
func.func @conv3x3_i8_w16_c32_epilogue(%in: tensor<1x18x18x32xi8>, %w: tensor<3x3x32x32xi8>, %bias: tensor<32xi32>) -> tensor<1x16x16x32xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<1x16x16x32xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<1x16x16x32xi32>) -> tensor<1x16x16x32xi32>
  %c = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%in, %w : tensor<1x18x18x32xi8>, tensor<3x3x32x32xi8>)
      outs(%f : tensor<1x16x16x32xi32>) -> tensor<1x16x16x32xi32>
  %o = tensor.empty() : tensor<1x16x16x32xi8>
  %q = linalg.generic {
      indexing_maps = [affine_map<(n,h,w,c)->(n,h,w,c)>, affine_map<(n,h,w,c)->(c)>, affine_map<(n,h,w,c)->(n,h,w,c)>],
      iterator_types = ["parallel","parallel","parallel","parallel"]}
      ins(%c, %bias : tensor<1x16x16x32xi32>, tensor<32xi32>) outs(%o : tensor<1x16x16x32xi8>) {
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
  } -> tensor<1x16x16x32xi8>
  return %q : tensor<1x16x16x32xi8>
}

// CHECK-LABEL: conv3x3_i8_w32_c16
// CHECK: vtzero mt0
// CHECK: vtmms.tvv mt0
func.func @conv3x3_i8_w32_c16(%in: tensor<1x34x34x16xi8>, %w: tensor<3x3x16x16xi8>) -> tensor<1x32x32x16xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<1x32x32x16xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<1x32x32x16xi32>) -> tensor<1x32x32x16xi32>
  %c = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%in, %w : tensor<1x34x34x16xi8>, tensor<3x3x16x16xi8>)
      outs(%f : tensor<1x32x32x16xi32>) -> tensor<1x32x32x16xi32>
  return %c : tensor<1x32x32x16xi32>
}
