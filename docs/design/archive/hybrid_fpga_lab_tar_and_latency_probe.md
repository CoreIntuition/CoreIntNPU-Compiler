# Hybrid FPGA Lab Tarballs, Affinity Capture & Latency Probe

- **Author(s)**: sflur
- **Component Doc(s)**: [metrics.md](../metrics.md),
  [profiling.md](../profiling.md)
- **Bug(s)**: None *(see Non-Goals regarding b/540214592)*

---

## 1. Summary & Motivation

Previously, Nexus FPGA lab tarballs packaged only single-device CoreIntNPU
workloads, `_coreintnpu_workload` was private, and `coreintnpu_bytecode_module`
dropped compiler affinity profiles. In addition, `run.sh` executed only DDR4
staging into a single `stats_<sim>.jsonl` file, and the repository lacked an
offline probe to measure Nexus FPGA's DDR4-to-SRAM load latency ratio.

This change adds three building blocks across `build_tools/bazel/`, `metrics/`,
and `tools/profiling/` without touching `compiler/`, `metrics/compiler/`, or
`report.py`: optional affinity-profile JSON capture on
`coreintnpu_bytecode_module`, public `coreintnpu_workload` and hybrid-capable
`coreintnpu_fpga_lab_tar` / `run.sh` with `--staging-region={ddr|sram}`, and an
offline 4-`LMUL` pure-read latency probe under `8/32 KiB` high-memory TCM
bounds.

- **Goals**:
  - Capture compiler affinity JSON as a declared output of
    `coreintnpu_bytecode_module` alongside `.metrics.json`.
  - Package single-device and hybrid (`local-sync` + `coreintnpu`) workloads
    together in one zero-Python FPGA lab tarball with optional `.affinity.json`
    sidecars.
  - Select `ddr` (default) or `sram` staging in `run.sh`, canonicalize
    `hw -> fpga`, and write separate `stats_<sim>_<region>.jsonl` traces with
    trailing runner-owned flags.
  - Provide an offline `8/32 KiB` high-memory latency probe across
    `LMUL = 1, 2, 4, 8` with manual invariant verification under MPACT SRAM
    staging and a reusable FPGA lab tarball.
- **Non-Goals**:
  - Edits to `compiler/`, `metrics/compiler/`, `metrics/runtime/`, `report.py`,
    or `workload_report.py`.
  - Per-dispatch dynamic `LMUL` telemetry (MPACT `ddr.read_bytes /
    inst_mix.rvv.load` provides an offline proxy) or file-backed `run_data`
    staging (inline splats and exact checks suffice).
  - Multi-region `--staging-region=both` sweeps in `run.sh` (callers invoke
    `run.sh` once per region into the same `--output-dir`).
  - Unified dynamic TCM parameterization (b/540214592).

---

## 2. Proposed Change & Component Doc Delta

Packaging a hybrid `local-sync` + `coreintnpu` model alongside `latency_probe_i32`
in one `coreintnpu_fpga_lab_tar` works end-to-end without custom runner scripts:
`coreintnpu_bytecode_module` captures `.metrics.json` and `.affinity.json`, public
`coreintnpu_workload` exposes `<w>_workload` with explicit `--device=` flags, and
`coreintnpu_fpga_lab_tar` bundles static `bin/iree-run-module` (linking
`local-sync` and IREE's embedded ELF loader), `run.sh`, and each workload's
files. On the lab host, `./run.sh --staging-region=sram` and `./run.sh
--staging-region=ddr` into the same `--output-dir` emit separate
`stats_fpga_sram.jsonl` and `stats_fpga_ddr.jsonl` files alongside copied
`.metrics.json` and optional `.affinity.json` sidecars.

- **Affinity JSON Capture ([metrics.md](../metrics.md) §3.2)**: Optional
  `affinity_profile_name` on `coreintnpu_bytecode_module` adds a declared output
  and appends trailing JSON affinity-profile flags, writing directly to disk so
  it composes with `metrics_name`'s `stdout` redirection.
- **Public `coreintnpu_workload` & Hybrid Packaging ([metrics.md](../metrics.md)
  §3.2)**: Promoting `coreintnpu_workload` to public (with eager name validation,
  verbatim `run_module_flags`, and optional `affinity_profile` in `DefaultInfo`)
  lets standalone single-device and hybrid modules feed `coreintnpu_fpga_lab_tar`.
  `coreintnpu_workload_report` stays single-device while inheriting package
  visibility on `<name>_module` and placing `--simulator={simulator}` last in
  `runner_args`.
- **Staging Selection in `run.sh` ([metrics.md](../metrics.md) §3.2)**: Add
  `--staging-region={ddr|sram}` (default `ddr`, `exit 2` on invalid values),
  canonicalize `hw -> fpga`, write `stats_${SIMULATOR}_${STAGING_REGION}.jsonl`,
  copy optional `<w>.affinity.json`, and place runner-owned flags last.
- **4-`LMUL` Latency Probe ([profiling.md](../profiling.md) §1)**: Add
  `tools/profiling/latency_probe_i32.mlir` with four equal-beat (`32 KiB` /
  `2,048` beats) `i32` column reductions across `LMUL = 1, 2, 4, 8`. One
  `8/32 KiB` high-memory build feeds public `manual`
  `:latency_probe_i32_workload`, `manual` `:latency_probe_i32_lab_tar`, and
  `manual` `:latency_probe_i32_test`.

| Edge Case / Invariant                  | Behavior / Guarantee                                                                   |
| :------------------------------------- | :------------------------------------------------------------------------------------- |
| Workload embeds `--coreintnpu_staging_*` | `run.sh` places runner-owned flags last, so CLI `--staging-region` wins in lab.        |
| Invalid `--staging-region` in `run.sh` | Prints diagnostic to `stderr` and exits `2` with zero runner invocations.              |
| `--simulator=hw` in `run.sh`           | Canonicalized to `fpga` (`stats_fpga_<region>.jsonl`, matching `workload_report.py`).  |
| Mixed single-device + hybrid tarball   | Single `run.sh` handles both; `.affinity.json` is staged and copied only when present. |
| Probe compiler re-tiling / promotion   | `latency_probe_i32_test` fails on `ddr.read_bytes`, `heap_used`, `work`, or `rvv`.     |

### Alternatives Considered

- **Adding `host_device = False` to `coreintnpu_workload_report`**: Rejected
  because hybrid FPGA profiling workloads wire `coreintnpu_bytecode_module` +
  public `coreintnpu_workload` directly without `coreintnpu_metrics_gate` wrappers.
- **`--staging-region=both` or asymmetric `stats_<sim>.jsonl` for DDR**: A
  `both` mode adds nested Bash loops and partial-failure state, while asymmetric
  filenames force downstream scripts to special-case DDR.
- **Single-`LMUL` probe or checked-in MPACT `.baseline.json`**: `LMUL=8` alone
  mixes an 8× SRAM-vs-DDR4 bus-pipelining gap into the ratio, while a
  `.baseline.json` churns on unrelated CRT/cycle shifts without checking SRAM
  staging or `inst_mix.rvv.load`.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`build_tools/bazel/bytecode_module.bzl`,
      `metrics/tools/defs.bzl`)**: Add `affinity_profile_name` to
      `coreintnpu_bytecode_module`; promote `coreintnpu_workload` to public with
      eager name checks and optional `affinity_profile`; update
      `coreintnpu_workload_report` visibility and trailing `--simulator`; add
      `.affinity.json` staging, `hw -> fpga`, `--staging-region={ddr|sram}`,
      region-qualified stats files, and trailing runner flags to `run.sh`.
- [x] **Step 2 (`tools/profiling/latency_probe_i32.mlir`,
      `tools/profiling/latency_probe_i32_test.py`,
      `tools/profiling/BUILD.bazel`)**: Add the 4-dispatch `LMUL = 1..8` `i32`
      column-reduction probe compiled under `8/32 KiB` high-memory bounds with
      public `manual` `:latency_probe_i32_workload`, `manual`
      `:latency_probe_i32_lab_tar`, and `manual` `:latency_probe_i32_test`.
- [x] **Tests (`metrics/tests/tools/{BUILD.bazel,fpga_lab_tar_analysis_test.bzl,
      fpga_lab_tar_test.sh,hybrid_smoke.mlir,hybrid_smoke_affinity_test.py}`,
      `tools/profiling/latency_probe_i32_test.py`)**:
  - Replace `fake_coreintnpu_workload` with public `coreintnpu_workload` in
    `metrics/tests/tools/`, verify `.affinity.json` staging, invalid names,
    duplicate names, `--staging-region`, `hw -> fpga`, rerun isolation, and
    trailing runner-flag precedence.
  - Verify end-to-end hybrid `.affinity.json` and `.metrics.json` capture in
    `hybrid_smoke_affinity_test` and all 4-`LMUL` SRAM/compiler invariants
    (including `work.io.read_bytes` and `tile_grid.loops` calibration parity)
    in `latency_probe_i32_test`.
  - Run `bazel test --config=dev //metrics/tests/tools:ci
    //tools/profiling:latency_probe_i32_test`.
- [x] **Doc & Format Sync**: Update `metrics/README.md`, create
      `tools/profiling/README.md` and `docs/design/profiling.md`, sync
      `docs/design/{metrics,INDEX}.md`, and run `./scripts/format-code.sh`.

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- [x] **Migrate Affinity Offload Counts to `coreintnpu.metrics.v1`** *(moved to
  [metrics.md](../metrics.md) `## TODOs`)*: Record host-versus-CoreIntNPU
  placement/offload counts in `coreintnpu.metrics.v1` once placement passes settle
  and retire the separate `.affinity.json` plumbing in
  `build_tools/bazel/bytecode_module.bzl` and `metrics/tools/defs.bzl`.

File-backed `run_data` staging and per-`LMUL` dynamic RVV load telemetry remain
deferred until future lab workloads require them.
