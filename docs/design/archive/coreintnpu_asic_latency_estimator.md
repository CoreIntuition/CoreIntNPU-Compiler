# Offline CoreIntNPU ASIC Clock Latency Estimator

- **Author(s)**: sflur
- **Component Doc(s)**: [profiling.md](../profiling.md)
- **Bug(s)**: None

---

## 1. Summary & Motivation

FPGA lab tarballs capture compiler metrics bundles (`coreintnpu.metrics.v1`),
optional `.affinity.json` offload counts, Nexus FPGA SRAM and DDR4 kernel-cycle
traces (`coreintnpu.stats.v1`), a 4-`LMUL` hardware latency probe
(`latency_probe_i32`), and MPACT external byte traffic. `report.py` merges
traces by `backend.simulator` (colliding FPGA `sram` and `ddr` under `"fpga"`)
and discards raw `work.gemms` shapes needed by `profile.py`. Meanwhile, scaling
`30–50 MHz` FPGA DDR4 cycles directly by `f_asic / f_fpga` bakes Nexus's ~`300
ns` FPGA MIG and async-FIFO CDC latency into `500–800 MHz` ASIC clocks.

This change adds one pure-stdlib module
([tools/profiling/asic_latency.py](../../../tools/profiling/asic_latency.py))
whose `sram` and `dram` subcommands project one explicit `coreintnpu.profile.v1`
preset per run at a required `--clock-mhz` value, emitting validated JSON and a
compact plain-text summary on `stdout`.

- **Goals**:
  - Project clock-invariant on-chip SRAM latency directly from FPGA SRAM
    `cycles.kernel`, and project external DRAM latency from probe-calibrated
    stalls floored by MPACT external bandwidth.
  - Surface all four `LMUL` probe points (`1, 2, 4, 8`), Nexus DDR4
    serialization caveats, and sensitivity bounds (`bw_floor`, primary model,
    and `serialized_lmul1`) so modeling errors stay explicit.
  - Parse optional `.affinity.json` sidecars (`load_affinity_profile`), tolerate
    `work`-less dispatches in `"unknown"`, emit per-bucket external bytes only
    in `dram` mode (so `profile.py` renders inline `ext_B` cleanly), and fail
    closed (`exit 2`) on swapped or mismatched traces.
- **Non-Goals**:
  - Edits to `compiler/`, `crt/`, `runtime/`, `metrics/`,
    `tools/profiling/profile.py`, or `docs/design/benchmarks.md`.
  - Vendor-specific preset names, DRAM defaults, or host-fallback latency
    modeling.
  - Analytical 8-ID fixed-AXI de-serialization or per-dispatch
    `inst_mix.rvv.load` `LMUL` interpolation.

---

## 2. Proposed Change & Component Doc Delta

For a Nexus FPGA lab run of forced-offload `MobileNetV1 0.25` (`8/32 KiB` TCM)
collected alongside `latency_probe_i32`, `//tools/profiling:asic_latency --
sram` reads compiler bundles, optional `.affinity.json`, and
`stats_fpga_sram.jsonl` to emit a clock-invariant SRAM preset
(`totals.external_*_bytes = 0`, per-bucket external bytes and `peak_sram_bytes`
omitted). `//tools/profiling:asic_latency -- dram` adds `stats_fpga_ddr.jsonl`,
`stats_mpact_ddr.jsonl`, and `--probe-dir` to calibrate `delta_probe(1, 2, 4,
8)`, apply the MPACT bandwidth floor, and emit per-bucket
`external_{read,write}_bytes`, exact MPACT core TCM peak, and
`metadata.sensitivity`.

- **Probe Calibration & Projection ([profiling.md](../profiling.md) §4)**:
  Calibrates all four `LMUL` deltas from `latency_probe_i32`
  (`SRAM_LATENCY_CYCLES = 5`), selects `L = 8` (`serialized_lmul8`) when
  `delta_probe(8) > delta_probe(1)` or `L = 1` (`pipelined`) otherwise, flags
  non-monotonic `{1, 2, 4, 8}` deltas as a `dram` caveat and `stdout` tag, and
  applies the MPACT read+write bandwidth floor. Diagnostics report `bw_floor`
  and (in serialized mode) `serialized_lmul1`.
- **Affinity Parsing & Subcommand CLI ([profiling.md](../profiling.md) §4)**:
  Owns `load_affinity_profile` (grouping `"coreintnpu"` vs. `"host"`, rejecting
  ambiguous `"Default"`/`"/"`-joined keys) and checks `coreintnpu == sum(runs)`
  for straight-line single-entrypoint workloads (skippable via
  `--no-affinity`). Exposes `sram` and `dram` subcommands consuming `run.sh`
  directories directly and printing a compact plain-text summary.

| Invariant / Edge Case                   | Behavior / Guarantee                                                                      |
| :-------------------------------------- | :---------------------------------------------------------------------------------------- |
| Explicit `sram` / `dram` subcommands    | Require single `--clock-mhz` + `--workload-dir`; `dram` adds probe/DRAM flags (`exit 2`). |
| Swapped SRAM vs. DDR4 traces            | Require `C_ddr > C_sram > 0` on all 4 probe `LMUL`s and workload `sum(C_ddr)>=sum(sram)`. |
| Cross-trace & `.affinity.json` parity   | Exact dispatches, `runs >= 1`, per-run `instret`, zero overflow, `coreintnpu == sum(runs)`. |
| Single-dispatch `C_ddr < C_sram` jitter | Clamp `delta_c_fpga` to `0` and surface clamped dispatch count in `dram` caveats.         |
| `work`-less dispatches                  | Classify to `"unknown"` (`macs = 0`) preserving projected cycles and external bytes.      |
| `peak_sram_bytes` & bucket ext bytes    | `sram`: omit both (`totals` ext = `0`); `dram`: MPACT TCM peak + per-bucket ext bytes.    |

### Alternatives Considered

See [profiling.md](../profiling.md) §4 for rationale on the regime-aware probe
anchor, omitting `peak_sram_bytes` in `sram`, and reading
`report.{load_bundles,read_stats}` directly. Additional rejected options:

- **Direct `f_asic / f_fpga` scaling without probe calibration**: Bakes Nexus's
  ~`300 ns` FPGA MIG and CDC latency into `500–800 MHz` ASIC clocks (~`4×`
  overestimate vs. `80 ns` DRAM).
- **Pure bandwidth floor (`bw_floor`) as primary model**: Ignores measured FPGA
  DDR4 stalls and strided `vlse8.v` beat amplification (~`2–4×` optimistic), so
  `bw_floor` stays diagnostic.
- **Paired multi-clock emission (`--clock-mhz 500,800`)**: Forces DRAM sweeps to
  emit duplicate SRAM profiles and requires probe/DDR/MPACT files for SRAM-only
  runs.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`tools/profiling/asic_latency.py`,
      `tools/profiling/BUILD.bazel`)**: Implement `load_affinity_profile`,
      cross-trace parity checks, `calibrate_probe`, `project_sram`,
      `project_dram`, `format_summary`, and `sram` / `dram` CLI
      (`:asic_latency_lib`, `:asic_latency` depending on `:profile_lib` and
      `//metrics/tools:report_lib`).
- [x] **Step 2 (`tools/profiling/asic_latency_test.py`,
      `tools/profiling/BUILD.bazel`)**: Verify `load_affinity_profile`,
      serialized and pipelined calibration, SRAM invariance (with omitted bucket
      external bytes), DRAM projection (bandwidth floor, `L_dram < L_ddr`
      inversion, `work`-less `"unknown"`, `C_ddr < C_sram` clamp, TCM peak,
      inline `ext_B` integration with `profile.format_comparison`), trace parity
      and swapped-trace rejections, and `sram`/`dram` CLI (`exit 0`/`2`). Run
      `bazel test --config=dev //tools/profiling:ci`.
- [x] **Step 3 (`tools/profiling/README.md`,
      `docs/design/{profiling,INDEX}.md`)**: Document
      `//tools/profiling:asic_latency`, sync `profiling.md` §4 and `INDEX.md`,
      and run `./scripts/format-code.sh`.

---

## 4. Follow-Up Items (`profiling.md` TODOs / Buganizer `2161972`)

- [ ] **Widen Nexus FPGA DDR4 AXI ID Width (`axi2IdBits`)** (`Buganizer 2161972`
      | `P2` |
      `third_party/coreintnpu/hdl/chisel/src/soc/CoreIntNPUChiselSubsystem.scala`):
      Nexus FPGA wires Xilinx DDR4 MIG with 1-bit AXI IDs (`axi2IdBits = 1`),
      which collides with `coreintnpu_core`'s LSB `hostIndex = 0` in
      `TlulIdRemapper` and serializes DDR4 to 1 in-flight beat despite
      `CoreAxi`'s 8-TXID LSU. Track widening MIG and `ddr_mem_axi_p` to `>= 3`
      ID bits (or routing to the hardware/FPGA component).
