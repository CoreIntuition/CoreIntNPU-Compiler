# Comparing CoreIntNPU Against an External Accelerator

This guide compares a compiled CoreIntNPU workload (`MobileNetV1 0.25`, `224x224`,
INT8) against an external accelerator such as Arm® Ethos™-U55-256. This
repository supplies the CoreIntNPU hardware collection, ASIC-clock projection,
profile validation, and Markdown comparison tools; Step 3 defines the
`coreintnpu.profile.v1` interface for an external exporter, using Arm® Ethos™ Vela
for brief descriptive examples.

```mermaid
flowchart LR
  Tar["mobilenetv1_tflite_fpga_lab_tar + run.sh"] --> Res["results/ (FPGA SRAM/DDR4 + MPACT DDR)"]
  Res --> Asic["//tools/profiling:asic_latency (sram | dram)"]
  Asic --> CNPU["coreintnpu_*.profile.json"]
  Ext["External exporter (coreintnpu.profile.v1)"] --> Cmp["//tools/profiling:profile"]
  CNPU --> Cmp
  Cmp --> Out["comparison.md"]
```

## Step 1: Collect CoreIntNPU Traces

Build the zero-Python `MobileNetV1 0.25` FPGA lab tarball (bundling
`latency_probe_i32`, `mobilenetv1_tflite_8k32k_forced`, and
`mobilenetv1_tflite_highmem_forced`; see
[docs/design/profiling.md](../../docs/design/profiling.md) §2):

```shell
bazel build --config=dev //tools/profiling:mobilenetv1_tflite_fpga_lab_tar
```

Copy `bazel-bin/tools/profiling/mobilenetv1_tflite_fpga_lab_tar.tar.gz` to your
Nexus FPGA host (running a high-memory bitstream with `4 MiB` on-chip SRAM plus
DDR4), run `latency_probe_i32` first to confirm board health, and collect both
SRAM and DDR4 traces into one output directory (skip `ssh`/`rsync` if the board
attaches over local USB):

```shell
export FPGA_HOST="<user>@<fpga-host>"
export COREINTNPU_FPGA_SERIAL="<ftdi-serial>"

ssh "$FPGA_HOST" 'mkdir -p ~/mbv1_fpga_lab'
rsync -az bazel-bin/tools/profiling/mobilenetv1_tflite_fpga_lab_tar.tar.gz \
  "$FPGA_HOST:~/mbv1_fpga_lab/"

ssh "$FPGA_HOST" bash -s -- "$COREINTNPU_FPGA_SERIAL" <<'EOF'
  set -euo pipefail
  export COREINTNPU_FPGA_SERIAL="$1"
  cd ~/mbv1_fpga_lab
  tar -xzf mobilenetv1_tflite_fpga_lab_tar.tar.gz
  ./run.sh --staging-region=sram --output-dir=./results latency_probe_i32
  ./run.sh --staging-region=sram --output-dir=./results
  ./run.sh --staging-region=ddr  --output-dir=./results
EOF
```

Sync `results/` back to your workstation and run the MPACT DDR pass into the
same directory (retaining default `--collect=stack,inst,mem` for external byte
traffic and peak TCM stack usage):

```shell
OUT=/tmp/mobilenetv1_report
mkdir -p "$OUT/lab" "$OUT/results"
tar -xzf bazel-bin/tools/profiling/mobilenetv1_tflite_fpga_lab_tar.tar.gz \
  -C "$OUT/lab"
rsync -az "$FPGA_HOST:~/mbv1_fpga_lab/results/" "$OUT/results/"
"$OUT/lab/run.sh" --simulator=mpact --staging-region=ddr \
  --output-dir="$OUT/results"
```

## Step 2: Project CoreIntNPU ASIC-Clock Profiles

Run `//tools/profiling:asic_latency` with `sram` (clock-invariant FPGA SRAM
cycles) and `dram` (probe-calibrated external DRAM cycles floored by MPACT
bandwidth). Replace the illustrative `500 MHz` / `80 ns` / `6.4 GB/s`
LPDDR4-3200 assumptions with your target SoC spec:

```shell
OUT=/tmp/mobilenetv1_report

for v in 8k32k_forced highmem_forced; do
  bazel run --config=dev //tools/profiling:asic_latency -- sram \
    --workload-dir "$OUT/results/mobilenetv1_tflite_${v}" --clock-mhz 500 \
    --profile-name "coreintnpu_${v}_500mhz_sram" \
    --output-profile "$OUT/coreintnpu_${v}_500mhz_sram.profile.json"

  bazel run --config=dev //tools/profiling:asic_latency -- dram \
    --workload-dir "$OUT/results/mobilenetv1_tflite_${v}" \
    --probe-dir "$OUT/results/latency_probe_i32" \
    --clock-mhz 500 --dram-latency-ns 80 --dram-bw-gbps 6.4 \
    --profile-name "coreintnpu_${v}_500mhz_dram" \
    --output-profile "$OUT/coreintnpu_${v}_500mhz_dram.profile.json"
done
```

Check `dram` `stdout` (or `metadata.model` and `metadata.sensitivity` in each
`*_dram.profile.json`) for the detected FPGA probe regime (`pipelined` vs.
`serialized`) and diagnostic bounds (`bw_floor`, and `serialized_lmul1` when
DDR4 serializes).

## Step 3: Export an External Profile and Compare

Emit a `coreintnpu.profile.v1` JSON file from your external compiler or simulator.
The module docstring of [tools/profiling/profile.py](profile.py) is the
authoritative reference for all keys, canonical 6-category shape rules, and
`(b, m, n, k)` op-mapping formulas.

### Model Provenance

`//tools/profiling:mobilenetv1_tflite_fpga_lab_tar` compiles the pinned 5-class
dummy-weight flatbuffer (`mobilenet_v1_0.25_224_int8_dummy.tflite`) downloaded
by
[export script](../../examples/mobilenetv1-tflite-aot/export_mobilenetv1.py)
with dynamic batch `-1` on `serving_default_input_1:0` specialized to static
`[1, 224, 224, 3]`. Feed that exact batch-1 flatbuffer to your external tool; a
stock 1000- or 1001-class ImageNet model causes total MACs (`40,775,552`) and
the classifier head (`b1_m1_n5_k256`) to diverge.

### Minimal Validated Skeleton

```json
{
  "schema": "coreintnpu.profile.v1",
  "profiles": [
    {
      "name": "external_500mhz_sram",
      "clock_mhz": 500,
      "offload": {"npu_dispatches": 2, "host_dispatches": 0},
      "totals": {
        "macs": 2709504,
        "cycles": 65000,
        "peak_sram_bytes": 327680,
        "external_read_bytes": 0,
        "external_write_bytes": 0
      },
      "buckets": [
        {"category": "gemm", "shape": "b1_m12544_n8_k27", "runs": 1, "macs": 2709504, "cycles": 60000},
        {"category": "non_gemm", "shape": "non_gemm", "runs": 1, "macs": 0, "cycles": 5000}
      ],
      "caveats": ["Illustrative 2-op skeleton; replace with full model buckets."]
    }
  ]
}
```

### Exporter Semantic Alignment Pitfalls

- **Pre-optimization `(b, m, n, k)` geometry**: Backend optimizations can
  reshape layers (for example, Vela stride-folds MobileNetV1's first 3x3x3 conv
  into 2x3x6). Derive `(b, m, n, k)` from the pre-optimization `.tflite` op so
  buckets align 1-to-1 with CoreIntNPU (`b1_m12544_n8_k27`).
- **SRAM-resident vs. off-chip memory accounting**: Emit one preset per memory
  tier. For SRAM-resident presets, report total resident SRAM in
  `totals.peak_sram_bytes`, set `totals.external_{read,write}_bytes` to `0`, and
  omit per-bucket external bytes (in Vela `Sram_Only`, recombine SRAM-resident
  constants and arena into `peak_sram_bytes` and note the split in `caveats[]`).
  For off-chip presets, sum every off-chip transfer (activations, weights,
  scales, LUTs—e.g., Vela Flash + DRAM in `debug.xml`) into per-bucket and total
  `external_{read,write}_bytes`, and report only the on-chip staging arena in
  `totals.peak_sram_bytes`.
- **Fusion and host fallbacks**: Fold fused activations, biases, and
  requantization into their root compute op (in Vela, resolve each `debug.xml`
  row to its `group` root). Count CPU fallbacks in `offload.host_dispatches`
  (omit if unknown; never fake `0`) and exclude them from NPU buckets and
  `totals.macs`.
- **Algorithmic MACs and cascaded totals**: Emit algorithmic MACs so totals
  match CoreIntNPU (`40,775,552`), recording backend MAC deltas (such as Vela
  `nn_macs`) in `caveats[]`. Put true whole-model cycles (e.g., Vela
  `cycles_total`) in `totals.cycles`; the comparison tool preserves totals
  verbatim and notes when bucket sums diverge.

### Validate and Render the Comparison

Pass the CoreIntNPU and external profiles to `//tools/profiling:profile` in the
desired column order (`P1..Pn`). One command validates all inputs and renders
`## Totals`, `## By op category` and `## By shape bucket` (both with inline
`ext_B` columns for presets reporting positive bucket external bytes), and
deduplicated `## Caveats`:

```shell
OUT=/tmp/mobilenetv1_report

bazel run --config=dev //tools/profiling:profile -- \
  "$OUT/coreintnpu_8k32k_forced_500mhz_sram.profile.json" \
  "$OUT/coreintnpu_8k32k_forced_500mhz_dram.profile.json" \
  "$OUT/external.profile.json" \
  --output "$OUT/comparison.md"
```

To drill into tile grids, Zvt lowering, instruction mix, or DDR traffic for an
individual CoreIntNPU bottleneck dispatch, run `//metrics/tools:report` on
`stats_mpact_ddr.jsonl` (or on one `stats_fpga_{sram,ddr}.jsonl` file at a time
for hardware cycle counts):

```shell
bazel run --config=dev //metrics/tools:report -- \
  --compiler-metrics "$OUT/results/mobilenetv1_tflite_8k32k_forced/mobilenetv1_tflite_8k32k_forced.metrics.json" \
  --runtime-stats "$OUT/results/mobilenetv1_tflite_8k32k_forced/stats_mpact_ddr.jsonl"
```
