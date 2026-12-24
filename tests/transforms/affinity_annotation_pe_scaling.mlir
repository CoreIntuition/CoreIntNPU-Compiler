// Legacy VLEN=128 (auto 64 PE, 0.8 GHz, 16 B/cyc) vs VLEN=256 (auto 256 PE,
// 0.8 GHz, 32 B/cyc, tileDim=32) vs explicit 512 PE / 1.0 GHz / 64 B/cyc.
//
// 1) Compute-bound Zvt matmul scaling (128x128x128 f32):
//    64 PE: ~12.55x, 256 PE: ~47.49x, 512 PE @ 1.0 GHz / 64 B/cyc: ~107.08x.
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-roofline-speedup-threshold=30 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-PE64-T30
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-roofline-speedup-threshold=30 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-PE256-T30
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-roofline-speedup-threshold=80 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-PE256-T80
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-pe-count=512 --coreintnpu-clock-ghz=1.0 \
// RUN:   --coreintnpu-axi-bytes-per-cycle=64 \
// RUN:   --coreintnpu-roofline-speedup-threshold=80 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-PE512-T80
//
// 2) Zvt tile utilization scaling (16x16x2048 f32, fixed 64 PE & 32 B/cyc):
//    VLEN=128 (tileDim=16, util=1.0): ~11.79x >= 6 -> NPU.
//    VLEN=256 (tileDim=32, util=0.25): ~3.14x < 6 -> Host.
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-pe-count=64 --coreintnpu-axi-bytes-per-cycle=32 \
// RUN:   --coreintnpu-roofline-speedup-threshold=6 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-TILE16
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-pe-count=64 --coreintnpu-axi-bytes-per-cycle=32 \
// RUN:   --coreintnpu-roofline-speedup-threshold=6 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-TILE32
//
// 3) Bandwidth-bound elementwise add scaling (128x128 f32):
//    16 B/cyc @ 0.8 GHz: ~3.04x, 32 B/cyc @ 0.8 GHz: ~5.80x,
//    64 B/cyc @ 1.0 GHz: ~12.69x.
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-roofline-speedup-threshold=5 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-BW-PE64
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-roofline-speedup-threshold=5 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-BW-PE256
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-roofline-speedup-threshold=10 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-BW-PE256-T10
// RUN: %iree_compile --compile-to=dispatch-creation \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-pe-count=512 --coreintnpu-clock-ghz=1.0 \
// RUN:   --coreintnpu-axi-bytes-per-cycle=64 \
// RUN:   --coreintnpu-roofline-speedup-threshold=10 %s \
// RUN:   | FileCheck %s --check-prefix=CHECK-BW-PE512-T10
//
// 4) Affinity profile dump verifies end-to-end 512 PE offload at threshold 80.
// RUN: %iree_compile --compile-to=stream \
// RUN:   --coreintnpu-target-cpu-features=+m,+f,+zbb,+zvl256b,+zve32f,+zfbfmin,+zvfbfmin,+zvfbfwma,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvti16i32mm,+zvtfp16fmm,+zvtbf16fmm,+zvtfmm \
// RUN:   --coreintnpu-pe-count=512 --coreintnpu-clock-ghz=1.0 \
// RUN:   --coreintnpu-axi-bytes-per-cycle=64 \
// RUN:   --coreintnpu-roofline-speedup-threshold=80 \
// RUN:   --coreintnpu-dump-affinity-profile-format=pretty %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-PROFILE-PE512
//
// 5) Standalone pass option validation via iree-opt.
// RUN: not iree-opt --pass-pipeline='builtin.module(coreintnpu-affinity-annotation{pe-count=-1})' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-PASS-ERR-PE
// RUN: not iree-opt --pass-pipeline='builtin.module(coreintnpu-affinity-annotation{clock-ghz=0})' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-PASS-ERR-CLK0
// RUN: not iree-opt --pass-pipeline='builtin.module(coreintnpu-affinity-annotation{clock-ghz=-1})' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-PASS-ERR-CLKN
// RUN: not iree-opt --pass-pipeline='builtin.module(coreintnpu-affinity-annotation{clock-ghz=inf})' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-PASS-ERR-CLKINF
// RUN: not iree-opt --pass-pipeline='builtin.module(coreintnpu-affinity-annotation{axi-bytes-per-cycle=-1})' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-PASS-ERR-AXI

// CHECK-PROFILE-PE512: Execution Profile by Affinity:
// CHECK-PROFILE-PE512: Affinity: coreintnpu
// CHECK-PROFILE-PE512: Dispatches: 1

// CHECK-PASS-ERR-PE: pe-count must not be negative
// CHECK-PASS-ERR-CLK0: clock-ghz must be a finite, positive value
// CHECK-PASS-ERR-CLKN: clock-ghz must be a finite, positive value
// CHECK-PASS-ERR-CLKINF: clock-ghz must be a finite, positive value
// CHECK-PASS-ERR-AXI: axi-bytes-per-cycle must not be negative

// CHECK-PE64-T30-LABEL: @matmul_128x128
// CHECK-PE256-T30-LABEL: @matmul_128x128
// CHECK-PE256-T80-LABEL: @matmul_128x128
// CHECK-PE512-T80-LABEL: @matmul_128x128
func.func @matmul_128x128(
    %arg0: tensor<128x128xf32>,
    %arg1: tensor<128x128xf32>,
    %arg2: tensor<128x128xf32>) -> tensor<128x128xf32> {
  // CHECK-PE64-T30: flow.dispatch.workgroups
  // CHECK-PE64-T30: stream.affinity = #hal.device.affinity<@__device_0>
  // CHECK-PE256-T30: flow.dispatch.workgroups
  // CHECK-PE256-T30: stream.affinity = #hal.device.affinity<@__device_1>
  // CHECK-PE256-T80: flow.dispatch.workgroups
  // CHECK-PE256-T80: stream.affinity = #hal.device.affinity<@__device_0>
  // CHECK-PE512-T80: flow.dispatch.workgroups
  // CHECK-PE512-T80: stream.affinity = #hal.device.affinity<@__device_1>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<128x128xf32>, tensor<128x128xf32>)
                     outs(%arg2 : tensor<128x128xf32>) -> tensor<128x128xf32>
  return %0 : tensor<128x128xf32>
}

// CHECK-TILE16-LABEL: @matmul_16x16_tile_util
// CHECK-TILE32-LABEL: @matmul_16x16_tile_util
func.func @matmul_16x16_tile_util(
    %arg0: tensor<16x2048xf32>,
    %arg1: tensor<2048x16xf32>,
    %arg2: tensor<16x16xf32>) -> tensor<16x16xf32> {
  // CHECK-TILE16: flow.dispatch.workgroups
  // CHECK-TILE16: stream.affinity = #hal.device.affinity<@__device_1>
  // CHECK-TILE32: flow.dispatch.workgroups
  // CHECK-TILE32: stream.affinity = #hal.device.affinity<@__device_0>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<16x2048xf32>, tensor<2048x16xf32>)
                     outs(%arg2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}

// CHECK-BW-PE64-LABEL: @elementwise_add_128x128
// CHECK-BW-PE256-LABEL: @elementwise_add_128x128
// CHECK-BW-PE256-T10-LABEL: @elementwise_add_128x128
// CHECK-BW-PE512-T10-LABEL: @elementwise_add_128x128
func.func @elementwise_add_128x128(
    %arg0: tensor<128x128xf32>,
    %arg1: tensor<128x128xf32>) -> tensor<128x128xf32> {
  // CHECK-BW-PE64: flow.dispatch.workgroups
  // CHECK-BW-PE64: stream.affinity = #hal.device.affinity<@__device_0>
  // CHECK-BW-PE256: flow.dispatch.workgroups
  // CHECK-BW-PE256: stream.affinity = #hal.device.affinity<@__device_1>
  // CHECK-BW-PE256-T10: flow.dispatch.workgroups
  // CHECK-BW-PE256-T10: stream.affinity = #hal.device.affinity<@__device_0>
  // CHECK-BW-PE512-T10: flow.dispatch.workgroups
  // CHECK-BW-PE512-T10: stream.affinity = #hal.device.affinity<@__device_1>
  %empty = tensor.empty() : tensor<128x128xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%arg0, %arg1 : tensor<128x128xf32>, tensor<128x128xf32>)
    outs(%empty : tensor<128x128xf32>) {
  ^bb0(%in1: f32, %in2: f32, %out: f32):
    %add = arith.addf %in1, %in2 : f32
    linalg.yield %add : f32
  } -> tensor<128x128xf32>
  return %0 : tensor<128x128xf32>
}
