// RUN: rm -rf %t.dir
// RUN: iree-compile --mlir-disable-threading --iree-hal-target-device=coreintnpu \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvtbase,+zvt16e,+zvt8e,+zvtbf16fmm,+zvti8i32mm \
// RUN:   --iree-hal-dump-executable-files-to=%t.dir %s -o /dev/null
// RUN: FileCheck %s --check-prefix=QUAD < %t.dir/module_matmul_64x64x64_full_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=PAIR < %t.dir/module_matmul_32x64x64_zy26_clamp_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=RELU6 < %t.dir/module_matmul_64x64x64_relu6_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=NOFUSE < %t.dir/module_matmul_64x64x64_nomatch_dispatch_0_embedded_elf_riscv_32.s

// QUAD: vtzero mt12
// QUAD: vtmms.tvv mt12
// QUAD: csrrw t2, vcsr, zero
// QUAD: vzext.vf4 v12, v28
// QUAD: vmslt.vx v1, v12, zero
// QUAD: vmulh.vv
// QUAD: vssrl.vv
// QUAD: vsmul.vv v16, v16, v8
// QUAD: vsadd.vv v16, v16, v24, v0.t
// QUAD: vssra.vv v16, v16, v12
// QUAD: vadd.vx v16, v16, t3
// QUAD: vnclip.wi v24, v16, 0
// QUAD: vnclip.wi v28, v24, 0
// QUAD-NOT: vmax.vx
// QUAD-NOT: vmin.vx
// QUAD: vse8.v v28, (t4)
// QUAD: csrw vcsr, t2

// PAIR: vtzero mt4
// PAIR: vtmms.tvv mt4
// PAIR: csrrw t2, vcsr, zero
// PAIR: vle32.v v12
// PAIR: li t3, 255
// PAIR: vand.vx v12, v12, t3
// PAIR: vmslt.vx v1, v12, zero
// PAIR: vmulh.vv
// PAIR: vssrl.vv
// PAIR: vsmul.vv v16, v16, v8
// PAIR: vsadd.vv v16, v16, v24, v0.t
// PAIR: vssra.vv v16, v16, v12
// PAIR: li t3, -26
// PAIR: vadd.vx v16, v16, t3
// PAIR: vnclip.wi v24, v16, 0
// PAIR: vnclip.wi v28, v24, 0
// PAIR: li t3, -26
// PAIR: vmax.vx v28, v28, t3
// PAIR: li t3, 63
// PAIR: vmin.vx v28, v28, t3
// PAIR: vse8.v v28, (t4)
// PAIR: csrw vcsr, t2

// RELU6: vtzero mt12
// RELU6: vtmms.tvv mt12
// RELU6: csrrw t2, vcsr, zero
// RELU6: vsmul.vv v16, v16, v8
// RELU6: vssra.vv v16, v16, v12
// RELU6: vnclip.wi v28, v24, 0
// RELU6-NOT: vmax.vx
// RELU6: li t3, 63
// RELU6: vmin.vx v28, v28, t3
// RELU6: vse8.v v28, (t4)
// RELU6: csrw vcsr, t2

// Non-matching pattern must not fuse into per-channel Q31 requantization.
// NOFUSE: .attribute
// NOFUSE-NOT: csrrw t2, vcsr, zero
// NOFUSE-NOT: vsmul.vv

func.func @matmul_64x64x64_full(
    %a: tensor<64x64xi8>, %b: tensor<64x64xi8>,
    %bias: tensor<64xi32>, %mul: tensor<64xi32>, %shift: tensor<64xi8>) -> tensor<64x64xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  %o = tensor.empty() : tensor<64x64xi8>
  %q = linalg.generic {
      indexing_maps = [
        affine_map<(i, j) -> (i, j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel"]
    }
    ins(%mm, %bias, %mul, %shift : tensor<64x64xi32>, tensor<64xi32>, tensor<64xi32>, tensor<64xi8>)
    outs(%o : tensor<64x64xi8>) {
  ^bb0(%acc: i32, %b_c: i32, %m_c: i32, %s_c: i8, %unused: i8):
    %zy = arith.constant -128 : i32
    %min = arith.constant -128 : i32
    %max = arith.constant 127 : i32
    %sum = arith.addi %acc, %b_c : i32
    %scaled = tosa.apply_scale %sum, %m_c, %s_c rounding_mode<DOUBLE_ROUND> : (i32, i32, i8) -> i32
    %shifted = arith.addi %scaled, %zy : i32
    %lo = arith.maxsi %shifted, %min : i32
    %hi = arith.minsi %lo, %max : i32
    %tr = arith.trunci %hi : i32 to i8
    linalg.yield %tr : i8
  } -> tensor<64x64xi8>
  return %q : tensor<64x64xi8>
}

func.func @matmul_32x64x64_zy26_clamp(
    %a: tensor<32x64xi8>, %b: tensor<64x64xi8>,
    %bias: tensor<64xi32>, %mul: tensor<64xi32>, %shift: tensor<64xi32>) -> tensor<32x64xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<32x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<32x64xi32>) -> tensor<32x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<32x64xi8>, tensor<64x64xi8>) outs(%f : tensor<32x64xi32>) -> tensor<32x64xi32>
  %o = tensor.empty() : tensor<32x64xi8>
  %q = linalg.generic {
      indexing_maps = [
        affine_map<(i, j) -> (i, j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel"]
    }
    ins(%mm, %bias, %mul, %shift : tensor<32x64xi32>, tensor<64xi32>, tensor<64xi32>, tensor<64xi32>)
    outs(%o : tensor<32x64xi8>) {
  ^bb0(%acc: i32, %b_c: i32, %m_c: i32, %s_c: i32, %unused: i8):
    %zy = arith.constant -26 : i32
    %min = arith.constant -26 : i32
    %max = arith.constant 63 : i32
    %sum = arith.addi %acc, %b_c : i32
    %s8 = arith.trunci %s_c : i32 to i8
    %scaled = tosa.apply_scale %sum, %m_c, %s8 rounding_mode<DOUBLE_ROUND> : (i32, i32, i8) -> i32
    %shifted = arith.addi %scaled, %zy : i32
    %lo = arith.maxsi %shifted, %min : i32
    %hi = arith.minsi %lo, %max : i32
    %tr = arith.trunci %hi : i32 to i8
    linalg.yield %tr : i8
  } -> tensor<32x64xi8>
  return %q : tensor<32x64xi8>
}

func.func @matmul_64x64x64_relu6(
    %a: tensor<64x64xi8>, %b: tensor<64x64xi8>,
    %bias: tensor<64xi32>, %mul: tensor<64xi32>, %shift: tensor<64xi8>) -> tensor<64x64xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  %o = tensor.empty() : tensor<64x64xi8>
  %q = linalg.generic {
      indexing_maps = [
        affine_map<(i, j) -> (i, j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel"]
    }
    ins(%mm, %bias, %mul, %shift : tensor<64x64xi32>, tensor<64xi32>, tensor<64xi32>, tensor<64xi8>)
    outs(%o : tensor<64x64xi8>) {
  ^bb0(%acc: i32, %b_c: i32, %m_c: i32, %s_c: i8, %unused: i8):
    %zy = arith.constant -128 : i32
    %min32 = arith.constant -128 : i32
    %max32 = arith.constant 127 : i32
    %min8 = arith.constant -128 : i8
    %max8 = arith.constant 63 : i8
    %sum = arith.addi %acc, %b_c : i32
    %scaled = tosa.apply_scale %sum, %m_c, %s_c rounding_mode<DOUBLE_ROUND> : (i32, i32, i8) -> i32
    %shifted = arith.addi %scaled, %zy : i32
    %lo32 = arith.maxsi %shifted, %min32 : i32
    %hi32 = arith.minsi %lo32, %max32 : i32
    %tr = arith.trunci %hi32 : i32 to i8
    %lo8 = arith.maxsi %tr, %min8 : i8
    %hi8 = arith.minsi %lo8, %max8 : i8
    linalg.yield %hi8 : i8
  } -> tensor<64x64xi8>
  return %q : tensor<64x64xi8>
}

func.func @matmul_64x64x64_nomatch(
    %a: tensor<64x64xi8>, %b: tensor<64x64xi8>,
    %bias: tensor<64xi32>) -> tensor<64x64xi8> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<64x64xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
  %o = tensor.empty() : tensor<64x64xi8>
  %q = linalg.generic {
      indexing_maps = [
        affine_map<(i, j) -> (i, j)>,
        affine_map<(i, j) -> (j)>,
        affine_map<(i, j) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel"]
    }
    ins(%mm, %bias : tensor<64x64xi32>, tensor<64xi32>)
    outs(%o : tensor<64x64xi8>) {
  ^bb0(%acc: i32, %b_c: i32, %unused: i8):
    %c2 = arith.constant 2 : i32
    %min = arith.constant -128 : i32
    %max = arith.constant 127 : i32
    %sum = arith.addi %acc, %b_c : i32
    %r = arith.shrsi %sum, %c2 : i32
    %lo = arith.maxsi %r, %min : i32
    %hi = arith.minsi %lo, %max : i32
    %tr = arith.trunci %hi : i32 to i8
    linalg.yield %tr : i8
  } -> tensor<64x64xi8>
  return %q : tensor<64x64xi8>
}
