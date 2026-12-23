// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: cat %t.dir/*.s | FileCheck %s
// RUN: sed 's/constant 127 :/constant 63 :/' %s > %t.mlir
// RUN: rm -rf %t.other
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.other %t.mlir -o /dev/null
// RUN: cat %t.other/*.s | FileCheck %s --check-prefix=OTHER

// CHECK: vtzero mt12
// CHECK: vtmms.tvv mt12
// CHECK: csrrwi t2, vcsr, 4
// CHECK: vadd.vi v0, v0, 2
// CHECK: vnclip.wi v16, v0, 2
// CHECK: vnclip.wi v0, v16, 0
// CHECK: vse8.v v0, (t4)
// CHECK: csrw vcsr, t2
// A different clamp must keep its original arithmetic.
// OTHER: .attribute
// OTHER-NOT: csrrwi t2, vcsr, 4

func.func @main(%a: tensor<64x64xi8>, %b: tensor<64x64xi8>) -> tensor<64x64xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  %o = tensor.empty() : tensor<64x64xi8>
  %q = linalg.generic {indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>], iterator_types = ["parallel","parallel"]}
      ins(%mm : tensor<64x64xi32>) outs(%o : tensor<64x64xi8>) {
    ^bb0(%v: i32, %unused: i8):
    %bias = arith.constant 2 : i32
    %min = arith.constant -128 : i32
    %max = arith.constant 127 : i32
    %plus = arith.addi %v, %bias : i32
    %r = arith.shrsi %plus, %bias : i32
    %lo = arith.maxsi %r, %min : i32
    %hi = arith.minsi %lo, %max : i32
    %i = arith.trunci %hi : i32 to i8
    linalg.yield %i : i8
  } -> tensor<64x64xi8>
  return %q : tensor<64x64xi8>
}
