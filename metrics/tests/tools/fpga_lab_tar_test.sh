#!/usr/bin/env bash
# Copyright 2026 Google LLC
# Modifications Copyright 2026 CoreIntuition
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Integration tests for coreintnpu_fpga_lab_tar using an Apache-2.0 mock runner.
# Verifies tarball layout/modes, .affinity.json sidecar copy/omission, run.sh
# CLI options (--staging-region, hw->fpga canonicalization, runner-flag
# precedence), ambient env stripping, region-scoped rerun stats overwrite,
# subset filtering, and non-zero exits on invalid flags or runner failures.

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <lab-tarball.tar.gz>" >&2
  exit 2
fi

TARBALL="$1"
WORK_DIR="$(mktemp -d "${TEST_TMPDIR:-/tmp}/fpga_lab_tar_test.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

assert_eq() {
  local expected="$1"
  local actual="$2"
  local msg="$3"
  if [ "$expected" != "$actual" ]; then
    fail "$msg: expected '$expected', got '$actual'"
  fi
}

# 1. Verify archive file listing (mixed single-device alpha + hybrid beta)
#    and unpack permissions.
listing="$(tar -tzf "$TARBALL" | sed 's|^\./||' | grep -v '/$' | LC_ALL=C sort)"
expected_listing="$(printf '%s\n' \
  'bin/iree-run-module' \
  'run.sh' \
  'workloads/alpha/alpha.metrics.json' \
  'workloads/alpha/alpha_module.vmfb' \
  'workloads/beta/beta.affinity.json' \
  'workloads/beta/beta.metrics.json' \
  'workloads/beta/beta_module.vmfb')"
assert_eq "$expected_listing" "$listing" "archive listing"

EXTRACT_DIR="${WORK_DIR}/unpacked"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$TARBALL" -C "$EXTRACT_DIR"

[ -x "${EXTRACT_DIR}/bin/iree-run-module" ] || fail "bin/iree-run-module not executable"
[ -x "${EXTRACT_DIR}/run.sh" ] || fail "run.sh not executable"
[ ! -x "${EXTRACT_DIR}/workloads/alpha/alpha_module.vmfb" ] || fail "alpha_module.vmfb should not be executable"
[ ! -x "${EXTRACT_DIR}/workloads/alpha/alpha.metrics.json" ] || fail "alpha.metrics.json should not be executable"
[ ! -x "${EXTRACT_DIR}/workloads/beta/beta.affinity.json" ] || fail "beta.affinity.json should not be executable"

# 2. Verify --list outputs packaged workloads in order.
list_out="$("${EXTRACT_DIR}/run.sh" --list)"
assert_eq "$(printf 'alpha\nbeta')" "$list_out" "--list output"

# 3. Default (ddr) full run with poisoned ambient COREINTNPU_SIMULATOR /
#    COREINTNPU_STATS_* env and preserved COREINTNPU_FPGA_SERIAL. Beta embeds
#    --coreintnpu_staging_region=sram; trailing runner flags must win with ddr.
OUT_DIR="${WORK_DIR}/results"
LOG_FILE="${WORK_DIR}/invocations_ddr.log"
ddr_stdout="$(
  COREINTNPU_SIMULATOR=ambient_poison \
    COREINTNPU_STATS_FORMAT=pretty \
    COREINTNPU_STATS_FILE=/tmp/poison.jsonl \
    COREINTNPU_STATS_COLLECT=none \
    COREINTNPU_STATS_CUSTOM=poison \
    COREINTNPU_FPGA_SERIAL=NEXUS_42 \
    MOCK_INVOCATION_LOG="$LOG_FILE" \
    "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR"
)"

assert_eq "2" "$(wc -l <"$LOG_FILE" | tr -d ' ')" "full run invocation count"
grep -q "SERIAL=NEXUS_42 " "$LOG_FILE" || fail "COREINTNPU_FPGA_SERIAL not preserved"
grep -q -- "--function=main --device=coreintnpu --input=4x8xf32=1 --simulator=fpga --coreintnpu_staging_region=ddr --coreintnpu_stats_format=json" "$LOG_FILE" \
  || fail "missing trailing runner flags for alpha"
grep -q -- "--coreintnpu_stats_collect=stack,inst,mem\$" "$LOG_FILE" \
  || fail "missing default trailing --coreintnpu_stats_collect=stack,inst,mem"
grep -q -- "--function=infer --device=local-sync --device=coreintnpu --coreintnpu_staging_region=sram --flag-extra=1 --input=2x2xi8=3 --simulator=fpga --coreintnpu_staging_region=ddr --coreintnpu_stats_format=json" "$LOG_FILE" \
  || fail "runner flags must follow workload flags for beta"

for w in alpha beta; do
  cmp -s "${EXTRACT_DIR}/workloads/${w}/${w}.metrics.json" "${OUT_DIR}/${w}/${w}.metrics.json" \
    || fail "${w}.metrics.json not copied to results"
  assert_eq "1" "$(wc -l <"${OUT_DIR}/${w}/stats_fpga_ddr.jsonl" | tr -d ' ')" "${w} ddr stats line count"
  grep -q '"simulator":"fpga"' "${OUT_DIR}/${w}/stats_fpga_ddr.jsonl" \
    || fail "${w} ddr stats missing simulator=fpga"
  grep -q '"staging_region":"ddr"' "${OUT_DIR}/${w}/stats_fpga_ddr.jsonl" \
    || fail "${w} ddr stats missing staging_region=ddr"
  echo "$ddr_stdout" | grep -qF "bazel run --config=dev //metrics/tools:report -- --compiler-metrics ${OUT_DIR}/${w}/${w}.metrics.json --runtime-stats ${OUT_DIR}/${w}/stats_fpga_ddr.jsonl" \
    || fail "ddr stdout missing local report command for ${w}"
done
[ ! -e "${OUT_DIR}/alpha/alpha.affinity.json" ] || fail "alpha should not have an affinity sidecar"
cmp -s "${EXTRACT_DIR}/workloads/beta/beta.affinity.json" "${OUT_DIR}/beta/beta.affinity.json" \
  || fail "beta.affinity.json not copied to results"

# 4. --staging-region=sram into the same --output-dir writes separate
#    stats_fpga_sram.jsonl files without clobbering stats_fpga_ddr.jsonl.
SRAM_LOG="${WORK_DIR}/invocations_sram.log"
sram_stdout="$(
  MOCK_INVOCATION_LOG="$SRAM_LOG" \
    "${EXTRACT_DIR}/run.sh" --staging-region=sram --output-dir="$OUT_DIR"
)"
assert_eq "2" "$(wc -l <"$SRAM_LOG" | tr -d ' ')" "sram run invocation count"
for w in alpha beta; do
  assert_eq "1" "$(wc -l <"${OUT_DIR}/${w}/stats_fpga_sram.jsonl" | tr -d ' ')" "${w} sram stats line count"
  grep -q '"staging_region":"sram"' "${OUT_DIR}/${w}/stats_fpga_sram.jsonl" \
    || fail "${w} sram stats missing staging_region=sram"
  assert_eq "1" "$(wc -l <"${OUT_DIR}/${w}/stats_fpga_ddr.jsonl" | tr -d ' ')" "${w} ddr stats disturbed by sram run"
  echo "$sram_stdout" | grep -qF "bazel run --config=dev //metrics/tools:report -- --compiler-metrics ${OUT_DIR}/${w}/${w}.metrics.json --runtime-stats ${OUT_DIR}/${w}/stats_fpga_sram.jsonl" \
    || fail "sram stdout missing local report command for ${w}"
done

# 5. Region-scoped rerun overwrite and subset filter: inject stale lines into
#    both regions for alpha; rerunning ddr clears only stats_fpga_ddr.jsonl.
printf '{"schema":"coreintnpu.stats.v1","stale":true}\n' >>"${OUT_DIR}/alpha/stats_fpga_ddr.jsonl"
printf '{"schema":"coreintnpu.stats.v1","stale":true}\n' >>"${OUT_DIR}/alpha/stats_fpga_sram.jsonl"
RERUN_DDR_LOG="${WORK_DIR}/rerun_ddr.log"
MOCK_INVOCATION_LOG="$RERUN_DDR_LOG" \
  "${EXTRACT_DIR}/run.sh" --output-dir "$OUT_DIR" alpha >/dev/null

assert_eq "1" "$(wc -l <"$RERUN_DDR_LOG" | tr -d ' ')" "subset rerun invocation count"
grep -q "alpha_module.vmfb" "$RERUN_DDR_LOG" || fail "subset rerun did not run alpha"
if grep -q "beta_module.vmfb" "$RERUN_DDR_LOG"; then
  fail "subset rerun unexpectedly ran beta"
fi
assert_eq "1" "$(wc -l <"${OUT_DIR}/alpha/stats_fpga_ddr.jsonl" | tr -d ' ')" "ddr rerun did not overwrite stale stats"
if grep -q '"stale":true' "${OUT_DIR}/alpha/stats_fpga_ddr.jsonl"; then
  fail "stale ddr stats line survived rerun"
fi
assert_eq "2" "$(wc -l <"${OUT_DIR}/alpha/stats_fpga_sram.jsonl" | tr -d ' ')" "ddr rerun disturbed sram stats"

# 6. --simulator=hw canonicalizes to fpga (also exercises space-separated flag).
HW_OUT="${WORK_DIR}/hw_results"
HW_LOG="${WORK_DIR}/hw.log"
hw_stdout="$(
  MOCK_INVOCATION_LOG="$HW_LOG" \
    "${EXTRACT_DIR}/run.sh" --simulator=hw --staging-region sram --output-dir="$HW_OUT" alpha
)"
grep -q -- "--simulator=fpga --coreintnpu_staging_region=sram" "$HW_LOG" \
  || fail "--simulator=hw was not canonicalized to fpga"
[ -f "${HW_OUT}/alpha/stats_fpga_sram.jsonl" ] || fail "hw did not write stats_fpga_sram.jsonl"
[ ! -e "${HW_OUT}/alpha/stats_hw_sram.jsonl" ] || fail "hw unexpectedly wrote stats_hw_sram.jsonl"
echo "$hw_stdout" | grep -qF "stats_fpga_sram.jsonl" || fail "hw stdout report hint missing stats_fpga_sram.jsonl"

# 7. Simulator and collector overrides (--simulator=mpact --collect=stack).
MPACT_LOG="${WORK_DIR}/mpact.log"
MOCK_INVOCATION_LOG="$MPACT_LOG" \
  "${EXTRACT_DIR}/run.sh" --simulator=mpact --collect=stack --output-dir="$OUT_DIR" alpha >/dev/null
grep -q -- "--simulator=mpact --coreintnpu_staging_region=ddr" "$MPACT_LOG" || fail "--simulator=mpact not passed"
grep -q -- "--coreintnpu_stats_collect=stack\$" "$MPACT_LOG" || fail "--collect=stack not passed"
[ -f "${OUT_DIR}/alpha/stats_mpact_ddr.jsonl" ] || fail "stats_mpact_ddr.jsonl not created"

# 8. Negative: invalid or missing --staging-region exits 2 without invoking runner.
for bad_case in "bogus:--staging-region=bogus" "missing:--staging-region"; do
  label="${bad_case%%:*}"
  flag="${bad_case#*:}"
  bad_log="${WORK_DIR}/bad_region_${label}.log"
  stderr_file="${WORK_DIR}/bad_region_${label}.err"
  rc=0
  MOCK_INVOCATION_LOG="$bad_log" \
    "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR" "$flag" >/dev/null 2>"$stderr_file" || rc=$?
  assert_eq "2" "$rc" "exit code for invalid --staging-region ($label)"
  [ -s "$stderr_file" ] || fail "missing stderr diagnostic for invalid --staging-region ($label)"
  [ ! -f "$bad_log" ] || fail "runner should not execute for invalid --staging-region ($label)"
done

# 9. Negative: bad workload filter exits non-zero without invoking runner.
BAD_FILTER_LOG="${WORK_DIR}/bad_filter.log"
if MOCK_INVOCATION_LOG="$BAD_FILTER_LOG" \
  "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR" nonexistent >/dev/null 2>&1; then
  fail "unknown workload filter unexpectedly succeeded"
fi
[ ! -f "$BAD_FILTER_LOG" ] || fail "runner should not execute on unknown filter"

# 10. Negative: unknown CLI option exits non-zero.
if "${EXTRACT_DIR}/run.sh" --unknown-flag >/dev/null 2>&1; then
  fail "unknown CLI option unexpectedly succeeded"
fi

# 11. Negative: first-workload failure still runs remaining workloads and
#     propagates non-zero exit status.
FAIL_LOG="${WORK_DIR}/fail.log"
if MOCK_INVOCATION_LOG="$FAIL_LOG" MOCK_FAIL_MODULE="alpha_module.vmfb" \
  "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR" >/dev/null 2>&1; then
  fail "runner failure unexpectedly exited 0"
fi
grep -q "alpha_module.vmfb" "$FAIL_LOG" || fail "alpha did not execute before failing"
grep -q "beta_module.vmfb" "$FAIL_LOG" || fail "beta did not run after alpha failed"

echo "All fpga_lab_tar_test cases passed"
