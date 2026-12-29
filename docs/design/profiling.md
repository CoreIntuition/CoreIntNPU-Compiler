# CoreIntNPU Offline Profiling & Accelerator Comparison (`tools/profiling/`)

This document covers the offline profiling utilities in `tools/profiling/` that
consume compiler metrics bundles (`coreintnpu.metrics.v1`), affinity profiles, and
runtime dispatch traces (`coreintnpu.stats.v1`) produced by
[metrics.md](metrics.md) and cached model exports from
[benchmarks.md](benchmarks.md). Dependencies stay strictly one-way
(`tools/profiling/` -> `metrics/tools/`, `tests/examples/`).

---

## 1. Hardware Memory-Latency Probe (`latency_probe_i32`)

`tools/profiling/latency_probe_i32.mlir` is an offline pure-read probe that
measures Nexus FPGA's hardware DDR4-versus-SRAM load latency across all four
integer RVV `LMUL` settings (`1, 2, 4, 8`):

- **Four-`LMUL` Equal-Beat Design**: `@main` runs four independent `i32` column
  reductions (`linalg.reduce`, `dimensions = [0]`, signed splat `=-3`,
  `--equality_mode=exact`). Each dispatch reads `32 KiB` (`2,048` 16 B beats)
  across widths `2048x4` (`LMUL=1`), `1024x8` (`LMUL=2`), `512x16` (`LMUL=4`),
  and `256x32` (`LMUL=8`) into `16–128 B` outputs (`> 99.6%` external reads),
  streaming unpromoted from external memory without Zvt
  ([tiling_and_promotion.md](tiling_and_promotion.md)). Measuring all four
  `LMUL`s exposes Nexus RTL's bus-pipelining asymmetry: on-chip SRAM
  (`TlulToSram`) preserves 8 transaction IDs and pipelines up to `min(LMUL, 8)`
  beats per RVV load, whereas DDR4 (`TLUL2Axi` `axi2IdBits = 1` colliding with
  `coreintnpu_core`'s LSB `hostIndex = 0`) serializes to 1 in-flight request.
- **High-Memory `8/32 KiB` Compilation & Lab Packaging**: Compiled once via
  `manual` `coreintnpu_bytecode_module(name = "latency_probe_i32_module", ...)`
  using `//crt:coreintnpu_tcm_highmem_8k_32k_ld` and
  `--iree-scheduling-optimize-bindings=false`. Public `manual`
  `coreintnpu_workload` exposes `//tools/profiling:latency_probe_i32_workload` for
  reuse in multi-model FPGA lab tarballs on the identical bitstream clock, while
  `manual` `//tools/profiling:latency_probe_i32_lab_tar` packages it standalone.
- **Manual Invariant Gate (`latency_probe_i32_test`)**: A `manual` test that
  runs `:latency_probe_i32_module.vmfb` on MPACT with
  `--coreintnpu_staging_region=sram` and `--coreintnpu_stats_collect=inst,mem`,
  verifying exact outputs, `8/32 KiB` ELF bounds, unpromoted `heap_used`,
  `zvt.lowered == False`, `32 KiB` external reads, 4-`LMUL` `rvv.load` widths
  matching `tile_grid.vector`, and compiler `work`/`tile_grid.loops` parity for
  offline calibration (tagged `manual` so compiler tiling improvements do not
  fail presubmit on probe-specific codegen assumptions).
- **Offline Ratio Extraction**: Running `./run.sh --staging-region=sram` and
  `./run.sh --staging-region=ddr` on Nexus FPGA yields separate
  `stats_fpga_{sram,ddr}.jsonl` traces. For each `L` in `{1, 2, 4, 8}`,
  standard `report.py` output gives load latency ratio
  `R(L) = C_kernel_ddr(L) / C_kernel_sram(L)`, per-beat cycles
  `t_mem(L) = C_kernel(L) / 2048`, and overhead-cancelled DDR4 stall delta
  `(C_kernel_ddr(L) - C_kernel_sram(L)) / 2048`.

---

## 2. Portable High-Memory MobileNetV1 FPGA Profiling Targets

To profile INT8 `MobileNetV1 0.25` on zero-Python Nexus FPGA lab hosts without
disturbing `//tests:ci`, `tools/profiling/BUILD.bazel` wires two `manual`
forced-offload (`--coreintnpu-roofline-speedup-threshold=0`)
`coreintnpu_bytecode_module` + `coreintnpu_workload` pairs reusing public
`//tests/examples:mobilenetv1_tflite_test.mlir`. Both use portable `generic`
host codegen (`--iree-llvmcpu-target-cpu=generic`), disable binding
optimization for `4 MiB` SRAM fit, capture `<w>.metrics.json` and
`<w>.affinity.json`, and run with region-neutral exact splat flags
(`--device=local-sync`, `--device=coreintnpu`, `--input=1x224x224x3xi8=1`,
`--equality_mode=exact`, `--expected_output=1x5xi8=[-85 -69 -78 -89 -64]`):

| Workload Name (`:<w>_module` / `:<w>_workload`) | Configuration                                                               |
| :---------------------------------------------- | :-------------------------------------------------------------------------- |
| `mobilenetv1_tflite_8k32k_forced`               | `coreintnpu_tcm_highmem_8k_32k_ld`, default `32 KiB` DTCM (`highmem = False`) |
| `mobilenetv1_tflite_highmem_forced`             | `coreintnpu_tcm_highmem_ld`, `1024 KiB` DTCM (`highmem = True`)               |

- **Combined 3-Workload Lab Tarball (`mobilenetv1_tflite_fpga_lab_tar`)**: A
  `manual` `coreintnpu_fpga_lab_tar` bundles `:latency_probe_i32_workload` first
  (calibrating Nexus FPGA's DDR4-vs-SRAM latency ratio on the same bitstream and
  clock), followed by both MobileNetV1 workloads. Build `bazel build
  --config=dev //tools/profiling:mobilenetv1_tflite_fpga_lab_tar`, unpack, and
  collect `fpga/sram`, `fpga/ddr`, and `mpact/ddr` into one `--output-dir`.

---

## 3. Profile Schema & Comparison (`tools/profiling/profile.py`)

`tools/profiling/profile.py` (`//tools/profiling:profile_lib`,
`//tools/profiling:profile`, depending only on `//metrics/tools:report_lib` and
stdlib) provides canonical op/shape bucketing, `coreintnpu.profile.v1` schema
validation, and multi-profile Markdown comparison in one module:

- **Canonical Pure-Geometry Bucketing (`classify_dispatch`,
  `rollup_by_category`)**: Classifies each compiler metrics dispatch atomically
  from raw `work.gemms` into six categories (`gemm`, `depthwise_conv`,
  `matvec` oriented to `m = 1`, `multi_gemm` `"+"`-joined sorted shapes,
  `non_gemm`, and `unknown` when `"work"` is absent). Shape keys encode pure
  `(b, m, n, k)` geometry without dtypes or backend-specific tile sizes so
  external exporters join cleanly.
- **Universal Timed Schema (`validate_profile_doc`, `load_profiles`)**: The
  authoritative field specification lives in `tools/profiling/profile.py`'s
  module docstring. Validation enforces strict key allowlists, non-blank
  single-line `name`/`caveats` strings, finite numeric values (rejecting JSON
  `NaN`/`Infinity`, oversized ints, and non-finite `clock_mhz * 1000` or
  derived `latency_ms`), unique preset names across files, canonical bucket
  shapes, and exact conservation of `totals.macs` and `offload.npu_dispatches`
  whenever `buckets` is present. Bucket cycle and external-byte sums are
  intentionally unchecked against `totals` so pipelined/cascaded whole-model
  totals remain valid; on-chip SRAM presets omit per-bucket
  `external_{read,write}_bytes`.
- **Multi-Profile Markdown Comparison (`format_comparison`, `main`)**: Assigns
  sequential `P1..Pn` IDs in input order and renders `report.format_table`
  tables for `## Totals` (with conditional `slowdown` (`ms / min positive ms`;
  `n/a` for `0` ms) next to `ms` when at least two presets have positive
  latency, plus conditional `peak_sram_B`, `ext_B` `rd`/`wr`, and a
  differing-MACs note), `## By op category` (with non-additive bucket-cycle
  notes when all buckets in a non-empty list are timed and diverge from
  `totals.cycles`), `## By shape bucket` (bottleneck-ordered by peak latency
  within each category, untimed rows last), and deduplicated `## Caveats`. Both
  breakdown tables append inline combined `ext_B` (`rd + wr`) columns only for
  presets that report positive bucket external bytes. Verified by
  `//tools/profiling:profile_test`; see
  [tools/profiling/profile_comparison_tutorial.md](../../tools/profiling/profile_comparison_tutorial.md)
  for an end-to-end external-accelerator walkthrough.

---

## 4. Offline ASIC Clock Latency Estimator (`tools/profiling/asic_latency.py`)

`tools/profiling/asic_latency.py` (`//tools/profiling:asic_latency_lib`,
`//tools/profiling:asic_latency`, depending on `:profile_lib` and
`//metrics/tools:report_lib`) projects `run.sh` result directories into
validated `coreintnpu.profile.v1` JSON files via two explicit subcommands (`sram`
and `dram`) and a compact plain-text `stdout` summary:

- **Clock-Invariant On-Chip SRAM (`sram`)**: Reads compiler metrics bundles,
  optional `.affinity.json` (parsed via `load_affinity_profile`), and
  `stats_fpga_sram.jsonl`. Because on-chip SRAM scales proportionally with core
  clock, `C_sram` transfers verbatim (`latency_ms = C_sram / (f_asic * 1000)`),
  `totals.external_{read,write}_bytes` emit `0`, per-bucket external bytes and
  `totals.peak_sram_bytes` are omitted, and `work`-less dispatches route to
  `"unknown"` (`macs = 0`).
- **Probe-Calibrated External DRAM (`dram`)**: Adds `stats_fpga_ddr.jsonl`,
  `stats_mpact_ddr.jsonl`, and `--probe-dir` (`latency_probe_i32`).
  `calibrate_probe` extracts per-beat DDR4 stall deltas
  `delta_probe(L) = (C_ddr(L) - C_sram(L)) / N_beats` for `L in {1, 2, 4, 8}`,
  classifies Nexus DDR4 as `"serialized"` (`delta_probe(8) > delta_probe(1)`,
  anchoring at `L = 8`, `t_sram = (5 + 7) / 8 = 1.5` cyc/beat) or `"pipelined"`
  (`L = 1`, `t_sram = 5` cyc/beat), records monotonicity across `{1, 2, 4, 8}`
  (surfacing non-monotonic jitter via a `dram` caveat and `[non-monotonic]`
  `stdout` tag), and projects each dispatch as
  `C_ext = round(max(C_sram + N_exp * max(0, L_dram - t_sram), C_bw))` where
  `N_exp = max(0, C_ddr - C_sram) / delta_probe(L_anchor)`,
  `L_dram = dram_latency_ns * f_asic / 1000`, and
  `C_bw = (rd + wr) * f_asic / (1000 * dram_bw_gbps)`. Emits per-bucket
  `external_{read,write}_bytes`, exact MPACT core TCM peak (`peak_sram_bytes`),
  and sensitivity diagnostics (`bw_floor`, primary model, and `serialized_lmul1`
  under serialized DDR4) in `metadata.sensitivity`. Enforces cross-trace
  dispatch, `runs`, and per-invocation `instret.kernel` parity, zero stack
  overflow, swapped-trace guards, and `.affinity.json` parity (requiring
  straight-line single-entrypoint workloads and rejecting ambiguous `"Default"`
  or `"/"`-joined device keys; pass `--no-affinity` to skip `.affinity.json` on
  looped, branched, or multi-entrypoint workloads). Verified by
  `//tools/profiling:asic_latency_test`.

### Design Rationale

- **Why use a regime-aware probe anchor and omit `peak_sram_bytes` in `sram`
  mode (`asic_latency.py`)?** Scaling raw FPGA DDR4 cycles by `f_asic / f_fpga`
  bakes Nexus's ~`300 ns` FPGA MIG and async-FIFO CDC latency into ASIC clocks;
  anchoring on `latency_probe_i32` (`L = 8` when serialized, `L = 1` when
  pipelined) cancels FPGA overhead and exposes sensitivity bounds (`bw_floor`,
  `serialized_lmul1`) while reading raw `report.{load_bundles,read_stats}`
  directly so FPGA `sram` and `ddr` never collide under `"fpga"`. Omitting
  `peak_sram_bytes` in `sram` avoids misreporting core TCM (`<= 32 KiB`) as live
  occupancy in Nexus's `4 MiB` System SRAM.

---

## TODOs

None.
