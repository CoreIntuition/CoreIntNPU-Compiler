# Portable High-Memory MobileNetV1 FPGA Profiling Targets

- **Author(s)**: sflur
- **Component Doc(s)**: [profiling.md](../profiling.md)
- **Bug(s)**: None

---

## 1. Summary & Design

Existing `coreintnpu_example_test` targets compile host CPU code with
`--iree-llvmcpu-target-cpu=host` (risking `SIGILL` on older lab hosts), require
a Python runner, and omit `4 MiB` SRAM binding isolation and `.affinity.json`
capture.

This `BUILD`-only change documents `:<name>_mlir` (`:<name>.mlir`) as public
macro outputs in [tests/examples/defs.bzl](../../../tests/examples/defs.bzl) and
wires two `manual` forced-offload (`--coreintnpu-roofline-speedup-threshold=0`)
portable-CPU INT8 `MobileNetV1 0.25` builds in
[tools/profiling/BUILD.bazel](../../../tools/profiling/BUILD.bazel):

- `mobilenetv1_tflite_8k32k_forced` (`coreintnpu_tcm_highmem_8k_32k_ld`, `32 KiB`
  DTCM, `--iree-scheduling-optimize-bindings=false`).
- `mobilenetv1_tflite_highmem_forced` (`highmem = True`:
  `coreintnpu_tcm_highmem_ld`, `1024 KiB` DTCM,
  `--iree-scheduling-optimize-bindings=false`).

Both reuse `//tests/examples:mobilenetv1_tflite_test.mlir`, capture
`<w>.metrics.json` and `<w>.affinity.json`, verify exact INT8 splat outputs, and
bundle after `:latency_probe_i32_workload` in `manual`
`//tools/profiling:mobilenetv1_tflite_fpga_lab_tar`. Default-threshold variants
were omitted because forced offload (`threshold = 0`, 32/33 dispatches on
CoreIntNPU) is the apples-to-apples NPU baseline, and all 5 declared targets (+
private `_stage`) stay `manual` so LGPL-2.1 `@libftdi1`/`@libusb` never leak
into `//tests:ci` or release artifacts.

## 2. Verification

- [x] Build and analyze `//tools/profiling:mobilenetv1_tflite_fpga_lab_tar`, run
      `//tests/examples:example_test_analysis_tests`, and verify via
      `bazel query` that all new targets carry `manual` and zero enter
      `//tests:ci` or `//:output`.
- [x] Sync [profiling.md](../profiling.md) §2,
      [tools/profiling/README.md](../../../tools/profiling/README.md), and
      [INDEX.md](../INDEX.md).

## 3. Follow-Up Items (Buganizer `2161972`)

- [ ] **Pre-Tile Unpromoted Depthwise Channels Independent of DTCM Budget**
      (`Buganizer 2161972` | `P2` |
      `compiler/Transforms/CoreIntNPUTileSizeSelectionDTCM.cpp`): Today 2D
      channel-last depthwise convolutions pre-tile `wg_C` to `vec_C` (`32`) only
      when exceeding the DTCM budget. Under `1024 KiB` `highmem`, `C >= 64`
      depthwise layers leave `wg_C > vec_C` inside `(h, w)` loops, preventing
      LLVM LICM from hoisting per-channel requantization bindings and adding
      `+1.03 MiB` of DDR reads (`+238K` MPACT cycles) on forced `MobileNetV1
      0.25`. Evaluate unconditional `C` pre-tiling or outer-`C` loop ordering.
