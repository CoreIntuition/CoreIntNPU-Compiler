# CoreIntNPU-to-External-Accelerator Profile Comparison Tutorial

- **Author(s)**: sflur
- **Component Doc(s)**: [profiling.md](../profiling.md)
- **Bug(s)**: None

---

## 1. Summary & Design

This docs-only change adds a concise end-to-end guide in
[tools/profiling/profile_comparison_tutorial.md](../../../tools/profiling/profile_comparison_tutorial.md)
walking developers from `//tools/profiling:mobilenetv1_tflite_fpga_lab_tar` to a
side-by-side Markdown comparison against an external accelerator (such as Arm®
Ethos™-U55-256):

- **Step 1**: Build `mobilenetv1_tflite_fpga_lab_tar` (`latency_probe_i32`,
  `mobilenetv1_tflite_8k32k_forced`, `mobilenetv1_tflite_highmem_forced`), run
  FPGA `sram` and `ddr` passes with parameterized `FPGA_HOST` /
  `COREINTNPU_FPGA_SERIAL`, and collect MPACT DDR traffic.
- **Step 2**: Project `500 MHz` SRAM and DRAM profiles with
  `//tools/profiling:asic_latency`.
- **Step 3**: Pin 5-class `MobileNetV1 0.25` provenance
  (`export_mobilenetv1.py`), provide a validated `coreintnpu.profile.v1` JSON
  skeleton (delegating schema authority to `tools/profiling/profile.py`),
  document four exporter semantic alignment pitfalls with brief Arm® Ethos™
  Vela examples, validate and render comparisons via
  `//tools/profiling:profile`, and link `//metrics/tools:report` for dispatch
  drill-down.

The tutorial omits point-in-time FPGA output snapshots and duplicated reference
prose to avoid documentation rot; no internal hostnames, board serials,
external compiler code, or third-party benchmark numbers appear in the
repository.

## 2. Verification

- [x] Extract Step 3's JSON skeleton to `./agent-temp/skeleton.json`, verify
      `bazel run --config=dev //tools/profiling:profile --
      ./agent-temp/skeleton.json` exits `0`, and remove the scratch file.
- [x] Verify all relative Markdown links, parameterized placeholders, zero
      internal/proprietary leaks, and link the tutorial from
      [tools/profiling/README.md](../../../tools/profiling/README.md),
      [docs/design/profiling.md](../profiling.md), and
      [docs/design/INDEX.md](../INDEX.md).
- [x] Run `./scripts/format-code.sh`.

## 3. Follow-Up Items

None.
