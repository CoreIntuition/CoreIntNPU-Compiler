# CoreIntNPU Profiling Tools (`tools/profiling/`)

This directory holds offline CoreIntNPU hardware profiling utilities built on top
of the measurement primitives in [metrics/](../../metrics/README.md).
Dependencies go strictly one way (`tools/profiling/` -> `metrics/tools/`,
`tests/examples/`).

## Hardware Memory-Latency Probe (`latency_probe_i32`)

`latency_probe_i32.mlir` measures Nexus FPGA's hardware DDR4-versus-SRAM load
latency across all four integer RVV `LMUL` settings (`1, 2, 4, 8`) under
`8/32 KiB` high-memory TCM bounds. All `latency_probe_i32_*` targets are tagged
`manual`; build the standalone FPGA lab tarball, run the MPACT invariant check,
or bundle `//tools/profiling:latency_probe_i32_workload` inside a multi-workload
`coreintnpu_fpga_lab_tar`:

```shell
bazel build --config=dev //tools/profiling:latency_probe_i32_lab_tar
bazel test --config=dev //tools/profiling:latency_probe_i32_test
```

See [docs/design/profiling.md](../../docs/design/profiling.md) for the probe
design and calibration formulas.

## MobileNetV1 FPGA Lab Tarball (`mobilenetv1_tflite_fpga_lab_tar`)

The `manual` target `//tools/profiling:mobilenetv1_tflite_fpga_lab_tar` bundles
`:latency_probe_i32_workload` alongside portable forced-offload `8/32 KiB` and
`highmem` (`1024 KiB`) INT8 `MobileNetV1 0.25` workloads (reusing
`//tests/examples:mobilenetv1_tflite_test.mlir`):

```shell
bazel build --config=dev //tools/profiling:mobilenetv1_tflite_fpga_lab_tar
```

## Offline ASIC Clock Latency Estimator (`asic_latency.py`)

`tools/profiling/asic_latency.py` projects `run.sh` FPGA lab results into
validated `coreintnpu.profile.v1` JSON profiles for on-chip SRAM (`sram`) or
probe-calibrated external DRAM (`dram`, anchored on `latency_probe_i32` and
floored by MPACT external bandwidth). Auto-loaded `*.affinity.json` parity
assumes a straight-line, single-entrypoint workload; pass `--no-affinity` for
looped, branched, or multi-entrypoint workloads:

```shell
bazel run --config=dev //tools/profiling:asic_latency -- sram \
  --workload-dir results/<workload> --clock-mhz 500 \
  --output-profile coreintnpu_sram.json
bazel run --config=dev //tools/profiling:asic_latency -- dram \
  --workload-dir results/<workload> --probe-dir results/latency_probe_i32 \
  --clock-mhz 500 --dram-latency-ns 80 --dram-bw-gbps 6.4 \
  --output-profile coreintnpu_dram.json
```

## Profile Comparison (`coreintnpu.profile.v1`)

`tools/profiling/profile.py` defines canonical op-category and pure-geometry
shape bucketing (`gemm`, `depthwise_conv`, `matvec`, `multi_gemm`, `non_gemm`,
`unknown`), validates vendor-neutral `coreintnpu.profile.v1` JSON files, and
renders side-by-side Markdown comparison tables (`## Totals`,
`## By op category`, `## By shape bucket`, and deduplicated `## Caveats`, with
inline `ext_B` columns for DRAM presets that report bucket external bytes):

```shell
bazel run --config=dev //tools/profiling:profile -- \
  profile_a.json profile_b.json [--output comparison.md]
```

See the module docstring of [profile.py](profile.py) for the full
`coreintnpu.profile.v1` schema, canonical `(b, m, n, k)` shape rules, and
conservation invariants, and see
[profile_comparison_tutorial.md](profile_comparison_tutorial.md) for an
end-to-end walkthrough comparing CoreIntNPU against an external accelerator.
