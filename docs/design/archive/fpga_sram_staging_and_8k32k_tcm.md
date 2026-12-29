# High-Memory 8/32 KiB TCM Script & Runtime FPGA SRAM Staging

- **Author(s)**: sflur
- **Component Doc(s)**: [metrics.md](../metrics.md), [dma.md](../dma.md)
- **Bug(s)**: None *(see Non-Goals regarding b/540214592)*

---

## 1. Summary & Motivation

Nexus FPGA bitstreams use the high-memory SoC crossbar (`DTCM` at `0x00100000`,
core CSRs at `0x00200000`, `4 MiB` on-chip System SRAM at `0x20000000`, and
`2 GiB` DDR4 at `0x80000000`). Previously, the only high-memory linker script
set `1024 KiB` ITCM and `1024 KiB` DTCM, so hardware builds could not enforce
`8 KiB` ITCM / `32 KiB` DTCM budgets at link or load time.

In addition, the inline HAL runner hardcoded all tensor bindings into DDR4 with
an unconditional DDR DMA-trace write. Because the FPGA core runs at `30–50 MHz`
while DDR4 has fixed physical latency, scaling raw DDR4 cycles directly to
`500–800 MHz` ASIC clocks mixes core work with off-chip stalls. Running the
same dispatches in on-chip SRAM and DDR4 isolates the SRAM/DDR4 stall
differential so offline models can scale on-chip cycles and DRAM stalls
separately.

This change adds an `8 KiB`/`32 KiB` high-memory linker script for the FPGA
address map and a CLI staging-region selector (`--coreintnpu_staging_region`)
that stages each dispatch in either `1 GiB` DDR (default) or stateless `4 MiB`
on-chip System SRAM.

- **Goals**:
  - Enforce `8 KiB` ITCM and `32 KiB` DTCM bounds at link and ELF load time on
    high-memory Nexus FPGA bitstreams, MPACT, and Verilator.
  - Select DDR (default) or `4 MiB` on-chip SRAM binding staging via
    `--coreintnpu_staging_region={ddr|sram}`.
  - Fail closed before `dlopen` on unsupported backends (`verilator`, `spike`)
    and with zero device writes on any single dispatch exceeding `4 MiB`.
  - Keep SRAM staging stateless (zero host writes to DDR4, DDR `ro_cache`
    untouched) and keep Bazel, CMake, and release packages (`dist_tar` and
    compiler wheel) in sync.
- **Non-Goals**:
  - Changes to `compiler/`, `metrics/compiler/`, `metrics/runtime/`, or
    `third_party/`: this change stays strictly in `crt/`, `runtime/`, and
    packaging.
  - Unified dynamic TCM parameterization (b/540214592): tracked separately; a
    third template instantiation avoids `compiler/` edits.
  - Lab-tarball runner flags (`--staging-region`), hybrid multi-device tarballs,
    and latency probes: handled in `hybrid_fpga_lab_tar_and_latency_probe`.
  - Environment-variable fallback (`COREINTNPU_STAGING_REGION`) or per-device HAL
    URI params (`coreintnpu://?staging=sram`): CLI flags suffice for
    `iree-run-module` and `run.sh`, avoiding ambient-env leaks across tools.
  - SRAM read-only weight caching: single-inference FPGA profiling runs do not
    justify multi-phase cache eviction and overlap-compaction state.
  - `mem_traffic.sram` or staging tags in `coreintnpu.stats.v1`, and SRAM staging
    on Verilator or Spike (Verilator backs DDR only; Spike lacks an FPGA flow).

---

## 2. Proposed Change & Component Doc Delta

Consider a `MobileNetV1 0.25` dispatch compiled with
`--coreintnpu-dtcm-size-kb=32`, `--iree-scheduling-optimize-bindings=false` (so
bindings cover only active tensor ranges rather than packed slabs), and
`coreintnpu_tcm_highmem_8k_32k.ld`. Launching `iree-run-module --device=coreintnpu
--simulator=fpga --coreintnpu_staging_region=sram` parses the CLI flag,
canonicalizes `"hw"` to `"fpga"`, validates `(fpga, sram)` before `dlopen`ing
the FPGA library, and binds the factory by value into a dispatch trampoline
handed to the unchanged HAL driver.

At dispatch time, the inline runner validates that all bindings fit inside
`[0x20000000, 0x20400000)` before touching the board, failing closed with zero
writes if the dispatch exceeds `4 MiB`. It then loads the ELF (enforcing
`8/32 KiB` limits via ELF symbols), stages `.heap` metadata, skips DDR's
`0x80003000` DMA-trace zero write, uploads each binding once into SRAM, reports
`[0x20000000, 0x20400000)` as `run.ddr_{start,size}`, runs the core, and reads
back writeable outputs.

- **High-Memory `8/32 KiB` Script & Packaging (`crt/`, [dma.md](../dma.md) §2.2,
  [metrics.md](../metrics.md) §1.6)**: Add `coreintnpu_tcm_highmem_8k_32k.ld`
  (`ITCM = 8 KiB @ 0x0`, `DTCM = 32 KiB @ 0x00100000`, `CSR = 0x00200000`) to
  `crt/BUILD.bazel` (`crt_files`), `crt/CMakeLists.txt`, and the compiler
  wheel's `stage_package.outs`.
- **Staging Selector & Capability Gate (`driver_module.c`,
  [simulator_backend.h](../../../runtime/sim/simulator_backend.h),
  [metrics.md](../metrics.md) §1.1)**: Add CLI-only
  `--coreintnpu_staging_region={ddr|sram}` (default `"ddr"`) in `driver_module.c`
  alongside a single declarative simulator catalog (`mpact`, `fpga` / `"hw"`,
  `spike`, `verilator`) that gates unsupported `(verilator|spike, sram)` pairs
  before `dlopen`. Keep `simulator_backend.{h,c}` simulator-agnostic, returning
  the backend descriptor by value from
  `iree_hal_coreintnpu_simulator_backend_make` over the three reachable dispatch
  trampolines (`fresh_ddr`, `reused_ddr`, `reused_sram`).
- **Stateless `4 MiB` SRAM Staging
  ([simulator_inline.h](../../../runtime/sim/simulator_inline.h),
  [coreintnpu_run_hooks.h](../../../runtime/driver/coreintnpu_run_hooks.h),
  [metrics.md](../metrics.md) §1.1)**: Add
  `iree_hal_simulator_issue_dispatch_inline_in_region` (keeping
  `iree_hal_simulator_issue_dispatch_inline` as a DDR wrapper). DDR staging
  retains the existing `1 GiB` window and `ro_cache`; SRAM staging runs a
  pre-ELF bump-fit plan and post-heap sequential upload over `[0x20000000,
  0x20400000)`, skips the `0x80003000` trace reset, leaves `ro_cache` untouched,
  and reports `[0x20000000, 0x20400000)` via `run.ddr_{start,size}`.

| Edge Case / Invariant             | Behavior / Guarantee                                                                                 |
| :-------------------------------- | :--------------------------------------------------------------------------------------------------- |
| Unknown staging string            | `INVALID_ARGUMENT` pre-`dlopen` (`"ddr"` or `"sram"`, case-sensitive).                               |
| `verilator` or `spike` + `sram`   | `UNIMPLEMENTED` pre-`dlopen` (`UNAVAILABLE` first in static FPGA builds without `dlopen`).           |
| Single dispatch `> 4 MiB` in SRAM | `RESOURCE_EXHAUSTED` (`"SRAM region"`, hints `--iree-scheduling-optimize-bindings=false`); 0 writes. |
| `DDR <-> SRAM` on reused `sim`    | SRAM never reads or modifies DDR `ro_cache`; subsequent DDR dispatches keep cached entries.          |
| Guest DMA trace in SRAM           | Host skips `0x80003000` zero write; explicit DMA-trace tests require DDR staging.                    |
| SPI 16 B beat end rounding        | 64 B binding alignment keeps `SpiMaster::v2_write_data` end beats `<= 0x20400000`.                   |
| ELF `.extdata`/`.extbss` overlap  | `simulator_elf_loader.c` rejects non-TCM `PT_LOAD` segments; all `4 MiB` SRAM is free.               |

### Alternatives Considered

- **Stateful SRAM RO weight cache (two-phase Plan/Commit + eviction)**: Avoids
  re-uploading weights across multi-iteration FPGA runs, but adds ~400 LOC of
  overlap-compaction, invalidation-bitmap, and cache-rollback machinery plus
  ~1,200 LOC of tests for single-inference profiling runs where total upload is
  a few megabytes.
- **`COREINTNPU_STAGING_REGION` environment variable fallback**: Matches
  `COREINTNPU_SIMULATOR`, but forces every wrapper (`workload_report.py`,
  `run.sh`) and test harness to strip an extra ambient variable even though
  every caller invokes `iree-run-module` with explicit flags.
- **Per-device HAL URI params (`?staging=sram`)**: Suits multi-device Python
  hosts, but crosses `runtime/driver/`'s boundary and forces pure-Bash lab
  runners to rewrite `--device=` flags.
- **Report `{0, 0}` for `run.ddr_{start,size}` in SRAM**: Keeps JSON key `"ddr"`
  strictly physical, but mixes MPACT SRAM binding bytes into `other` alongside
  MMIO; reporting the active window matches SRAM emulating fast external DDR.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`crt/BUILD.bazel`, `crt/CMakeLists.txt`,
      `build_tools/bazel/python_packages/coreintnpu_compiler/BUILD.bazel`,
      `build_tools/bazel/BUILD.bazel`)**: Add `coreintnpu_tcm_highmem_8k_32k_ld` /
      `coreintnpu_tcm_highmem_8k_32k.ld` to `crt_files` and wheel
      `stage_package.outs`.
- [x] **Step 2 (`runtime/sim/simulator_inline.{h,c}`,
      `runtime/driver/coreintnpu_run_hooks.h`)**: Implement
      `iree_hal_simulator_issue_dispatch_inline_in_region` with stateless SRAM
      pre-ELF fit planning, post-heap upload, DDR-only DMA-trace reset,
      active-window `run.ddr_{start,size}`, and DDR `ro_cache` isolation.
- [x] **Step 3 (`runtime/sim/simulator_backend.{h,c}`,
      `runtime/driver/registration/driver_module.c`)**: Consolidate simulator
      metadata in `driver_module.c`, add CLI-only `--coreintnpu_staging_region`,
      gate unsupported pairs pre-`dlopen`, and keep `simulator_backend.{h,c}`
      simulator-agnostic over the three reachable trampolines.
- [x] **Tests (`tests/runtime/simulator_inline_test.cc`,
      `tests/runtime/BUILD.bazel`,
      `tests/runtime/staging_region_test.{mlir,py}`)**:
  - Verify SRAM `[0x20000000, 0x20400000)` placement, exact `4 MiB` fit,
    skipped `0x80003000` trace reset, active-window `run.ddr_{start,size}`,
    `> 4 MiB` zero-write `RESOURCE_EXHAUSTED` with hint, invalid enum rejection,
    DDR `ro_cache` isolation, and `8/32 KiB` high-memory ELF bounds in
    `simulator_inline_test.cc`.
  - Verify MPACT end-to-end SRAM/DDR execution, `8/32 KiB` TCM linking, and
    pre-`dlopen` rejection of invalid values and `(verilator|spike, sram)` in
    `staging_region_test.py`.
  - Run `bazel test --config=dev //tests/runtime:ci //tests/dma:ci
    //metrics/tests/runtime:ci` and build `//tools:iree-run-module-static`.
- [x] **Doc & Formatting Sync**: Document flags and MPACT SRAM caveats in
      `README.md`, sync `docs/design/{dma,metrics,INDEX}.md`, and run
      `./scripts/format-code.sh`.

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

None. Optional SRAM read-only weight caching and per-device HAL URI overrides
(`?staging=`) remain deferred unless future multi-iteration FPGA workloads show
a USB-SPI upload bottleneck.
