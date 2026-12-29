# Canonical Op/Shape Bucketing, `coreintnpu.profile.v1` Schema & Comparison

- **Author(s)**: sflur
- **Component Doc(s)**: [profiling.md](../profiling.md)
- **Bug(s)**: None

---

## 1. Summary & Motivation

Comparing CoreIntNPU against external NPUs requires a common per-operator
bucketing key and a neutral timed profile interchange format. CoreIntNPU's
internal `coreintnpu.report.v1` schema carries compiler tile grids, ELF regions,
and simulator instruction mixes that external tools do not emit, while external
profilers use backend-specific operator names and fusion schemes that do not
join directly against IREE dispatch names.

This change adds one pure-stdlib module
([tools/profiling/profile.py](../../../tools/profiling/profile.py)) defining
canonical pure-geometry op/shape bucketing, the `coreintnpu.profile.v1` JSON
schema and validator, and a multi-profile Markdown comparison renderer and CLI
(`//tools/profiling:profile`). Keeping validation and Markdown comparison in one
module gives users a single command (`//tools/profiling:profile -- a.json
b.json`) without extra Bazel targets or cross-module validation layers.

- **Goals**:
  - Classify compiler dispatches atomically from raw `work.gemms` into six
    canonical op categories and pure-geometry shape keys.
  - Define and validate `coreintnpu.profile.v1` (strict key allowlist, finite
    numerics, unique preset names, canonical shapes, and exact MAC /
    `npu_dispatches` conservation) with zero vendor-specific fields.
  - Render space-aligned Markdown comparison tables (`## Totals`,
    `## By op category`, `## By shape bucket`, `## Caveats`) via
    `report.format_table`, including inline combined `ext_B` (`rd + wr`) columns
    for DRAM presets that report positive bucket external bytes.
- **Non-Goals**:
  - CoreIntNPU ASIC clock latency projection and `.affinity.json` parsing: handled
    in `coreintnpu_asic_latency_estimator` (`asic_latency.py`).
  - External accelerator exporters or third-party dependencies: `profile.py`
    depends only on `report_lib` and Python stdlib.
  - Unrendered schema fields (`doc.workload`, `bucket.dtypes`) or per-bucket
    read/write split tables: `## Totals` displays `rd`/`wr`, while breakdown
    tables keep 2–3 profile comparisons compact via inline combined `ext_B`.

---

## 2. Proposed Change & Component Doc Delta

- **Canonical Bucketing & Rollup (`classify_dispatch`, `rollup_by_category`)**:
  Maps each compiler dispatch solely from `dispatch["work"]["gemms"]` to
  `gemm`, `depthwise_conv` (`b > 1, m > 1, n == 1`), `matvec` (oriented to
  `m = 1` so transposed forms join), `multi_gemm` (`"+"`-joined sorted canonical
  shapes), `non_gemm`, or `unknown` (missing `"work"`). `rollup_by_category`
  aggregates buckets in canonical category order, emitting optional `cycles` and
  `external_{read,write}_bytes` only when every bucket in the category reports
  them.
- **Universal Schema & Validator (`validate_profile_doc`, `load_profiles`)**:
  Authoritative keys live in `tools/profiling/profile.py`'s module docstring.
  Rejects blank or multiline `name`/`caveats` strings, non-finite JSON
  constants (`NaN`, `Infinity`), oversized ints (catching `OverflowError` on
  `math.isfinite`), non-finite `clock_mhz * 1000` or derived `latency_ms`,
  unknown keys, duplicate preset names across files, non-canonical shapes,
  duplicate `(category, shape)` buckets, and MAC/run conservation mismatches.
  Does not assert bucket cycle or byte sums against `totals` so
  cascaded/overlapped totals remain valid.
- **Comparison Renderer & CLI (`format_comparison`, `main`)**: Assigns `P1..Pn`
  IDs in input order and formats `## Totals` (with conditional `slowdown`
  (`ms / min positive ms`; `n/a` for `0` ms) next to `ms`, plus conditional
  `peak_sram_B`, `ext_B` `rd`/`wr`, and a differing-MACs note),
  `## By op category` (with non-additive bucket-cycle notes gated on non-empty
  timed buckets), `## By shape bucket` (bottleneck-sorted by peak latency per
  category, untimed rows last), and deduplicated `## Caveats`. Both breakdown
  tables append inline `ext_B` (`rd + wr`) columns only for presets with
  positive bucket external bytes, leaving SRAM presets compact. Also adds an
  empty-path guard in `report.resolve_cli_path`.

| Edge Case / Invariant                   | Behavior / Guarantee                                                                        |
| :-------------------------------------- | :------------------------------------------------------------------------------------------ |
| Totals-only preset (`buckets` omitted)  | Renders `n/a` in breakdown latency columns; breakdown omitted if no preset has buckets.     |
| Zero-offload preset (`buckets: []`)     | Valid; omits vacuous non-additive cycle warning even if `totals.cycles > 0`.                |
| SRAM preset (no bucket external bytes)  | Omitted from inline `ext_B` breakdown columns; `## Totals` omits `ext_B` if all 0.          |
| Partial external bytes on a DRAM bucket | Renders `n/a` (never treats an omitted read/write counter as `0`).                          |
| Differing `macs` on same shape/category | Split into distinct `(category, [shape,] macs)` rows; note emitted in `## Totals`.          |
| `< 2` positive-latency presets          | Omits `## Totals` `slowdown`; `0`-cycle presets alongside 2+ positive presets render `n/a`. |
| Invalid JSON, `NaN`, or huge int        | Raises `ValueError` (CLI prints `error:` to `stderr` and exits `2`).                        |

### Alternatives Considered

- **Split validator (`profile.py`) and renderer (`compare_profiles.py`) into
  two modules and binaries**: Doubles Bazel targets, CLI boilerplate, and test
  setup for a single validate-then-compare workflow; merging both into
  `profile.py` (with `deps = ["//metrics/tools:report_lib"]`) keeps the
  dependency DAG acyclic (`roofline` <- `report` <- `profile` <-
  `asic_latency`).
- **Keep `doc.workload` and `bucket.dtypes` in `coreintnpu.profile.v1`**:
  `workload` is never rendered (and `metadata` holds provenance); compiler
  `work.gemms[].dtype` records only the wider input type (dropping accumulator
  precision and absent on non-GEMMs), so dropping both avoids unverified schema
  weight.
- **Separate per-bucket read/write tables**: Doubles report length for 2–3
  profile comparisons; inline combined `ext_B` (`rd + wr`) columns keep latency
  and external traffic aligned side-by-side on each bottleneck row.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`metrics/tools/report.py`, `metrics/tools/baseline.py`,
      `metrics/tests/tools/{report_test.py,baseline_test.py}`)**: Reject empty
      paths inside `report.resolve_cli_path` (keeping `exit 2` handling intact
      in callers).
- [x] **Step 2 (`tools/profiling/profile.py`, `tools/profiling/BUILD.bazel`)**:
      Implement canonical bucketing, `coreintnpu.profile.v1` validation, Markdown
      comparison with inline `ext_B`, and CLI `//tools/profiling:profile`
      (`profile_lib` depending on `//metrics/tools:report_lib`).
- [x] **Tests (`tools/profiling/profile_test.py`,
      `tools/profiling/BUILD.bazel`, `tests/BUILD.bazel`)**: Wire
      `//tools/profiling:ci` into `//tests:ci`; cover all six op categories,
      `rollup_by_category`, schema rejections (unknown keys, blank/multiline
      `name`/`caveats`, `NaN`, `10**400`, non-finite `clock_mhz * 1000` /
      derived `latency_ms`, non-canonical shapes, conservation),
      `format_comparison` (totals, `slowdown`, inline `ext_B`, bottleneck
      ordering, non-additive notes including `buckets: []`, untimed/`n/a`,
      caveat deduplication), and CLI stdout/`--output`/`exit 2`.
      Run `bazel test --config=dev //tools/profiling:ci
      //metrics/tests/tools:report_test //metrics/tests/tools:baseline_test`.
- [x] **Doc & Format Sync**: Update `tools/profiling/README.md`,
      `metrics/README.md`, `docs/design/{profiling,INDEX}.md`, and run
      `./scripts/format-code.sh`.

---

## 4. Follow-Up Items (`profiling.md` TODOs / Buganizer `2161972`)

None.
