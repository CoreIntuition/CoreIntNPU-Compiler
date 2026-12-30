# Copyright 2026 CoreIntuition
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

if(NOT IREE_BUILD_TESTS)
  return()
endif()

function(_add_metrics_py_test name script)
  set(_TEST_NAME "metrics/tests/tools/${name}")
  add_test(
    NAME "${_TEST_NAME}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/${script}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  )
  set_tests_properties("${_TEST_NAME}" PROPERTIES
    LABELS "ci;metrics/tests/tools"
    ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}"
    TIMEOUT 60
  )
endfunction()

_add_metrics_py_test(roofline_test roofline_test.py)
_add_metrics_py_test(report_test report_test.py)
_add_metrics_py_test(baseline_test baseline_test.py)
_add_metrics_py_test(fpga_lab_tar_validation_test fpga_lab_tar_validation_test.py)

# Apache-2.0 mock runner and synthetic workloads for CI lab-tarball verification
set(_MOCK_DIR "${CMAKE_CURRENT_BINARY_DIR}/mock_fpga_lab")
file(MAKE_DIRECTORY "${_MOCK_DIR}")

set(_MOCK_RUNNER "${_MOCK_DIR}/mock_fpga_runner.sh")
file(WRITE "${_MOCK_RUNNER}" [=[#!/usr/bin/env bash
set -euo pipefail

# Fail if run.sh leaked ambient COREINTNPU_SIMULATOR or COREINTNPU_STATS_* vars.
leaked="$(env | grep -E '^(COREINTNPU_SIMULATOR|COREINTNPU_STATS_)=' || true)"
if [ -n "$leaked" ]; then
  echo "mock_runner: leaked ambient env: $leaked" >&2
  exit 99
fi

module=""
sim=""
staging_region=""
stats_file=""
for arg in "$@"; do
  case "$arg" in
    --module=*) module="${arg#*=}" ;;
    --simulator=*) sim="${arg#*=}" ;;
    --coreintnpu_staging_region=*) staging_region="${arg#*=}" ;;
    --coreintnpu_stats_file=*) stats_file="${arg#*=}" ;;
  esac
done

if [ -n "${MOCK_INVOCATION_LOG:-}" ]; then
  printf 'SERIAL=%s ARGS=%s\n' "${COREINTNPU_FPGA_SERIAL:-}" "$*" >> "$MOCK_INVOCATION_LOG"
fi

if [ ! -f "$module" ]; then
  echo "mock_runner: missing module: $module" >&2
  exit 3
fi

if [ -n "${MOCK_FAIL_MODULE:-}" ] && [ "$(basename "$module")" = "$MOCK_FAIL_MODULE" ]; then
  echo "mock_runner: simulated failure for $(basename "$module")" >&2
  exit 1
fi

if [ -n "$stats_file" ]; then
  # Append (matching stats_writer.c fopen("a")) so rerun cleanup is verified.
  printf '{"schema":"coreintnpu.stats.v1","backend":{"simulator":"%s"},"staging_region":"%s","module":"%s"}\n' \
    "$sim" "$staging_region" "$(basename "$module")" >> "$stats_file"
fi
]=])
file(CHMOD "${_MOCK_RUNNER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

set(_ALPHA_VMFB "${_MOCK_DIR}/alpha_module.vmfb")
set(_ALPHA_METRICS "${_MOCK_DIR}/alpha.metrics.json")
file(WRITE "${_ALPHA_VMFB}" "FAKE_VMFB:alpha\n")
file(WRITE "${_ALPHA_METRICS}" "{\"schema\":\"coreintnpu.metrics.v1\",\"executable\":\"alpha\"}\n")

set(_BETA_VMFB "${_MOCK_DIR}/beta_module.vmfb")
set(_BETA_METRICS "${_MOCK_DIR}/beta.metrics.json")
set(_BETA_AFFINITY "${_MOCK_DIR}/beta.affinity.json")
file(WRITE "${_BETA_VMFB}" "FAKE_VMFB:beta\n")
file(WRITE "${_BETA_METRICS}" "{\"schema\":\"coreintnpu.metrics.v1\",\"executable\":\"beta\"}\n")
file(WRITE "${_BETA_AFFINITY}" "{\"affinities\":{\"local\":{\"dispatch-count\":1},\"coreintnpu\":{\"dispatch-count\":1}}}\n")

set(_WORKLOADS_JSON "${_MOCK_DIR}/workloads.json")
file(WRITE "${_WORKLOADS_JSON}" "[
  {
    \"name\": \"alpha\",
    \"module\": \"${_ALPHA_VMFB}\",
    \"compiler_metrics\": \"${_ALPHA_METRICS}\",
    \"function\": \"main\",
    \"inputs\": [\"4x8xf32=1\"],
    \"run_module_flags\": [\"--device=coreintnpu\"]
  },
  {
    \"name\": \"beta\",
    \"module\": \"${_BETA_VMFB}\",
    \"compiler_metrics\": \"${_BETA_METRICS}\",
    \"affinity_profile\": \"${_BETA_AFFINITY}\",
    \"function\": \"infer\",
    \"inputs\": [\"2x2xi8=3\"],
    \"run_module_flags\": [\"--device=local-sync\", \"--device=coreintnpu\", \"--coreintnpu_staging_region=sram\", \"--flag-extra=1\"]
  }
]
")

set(_MOCK_TAR "${CMAKE_CURRENT_BINARY_DIR}/mock_fpga_lab_tar.tar.gz")
add_custom_command(
  OUTPUT "${_MOCK_TAR}"
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/metrics/tools/make_fpga_lab_tar.py"
    --output "${_MOCK_TAR}"
    --run-module "${_MOCK_RUNNER}"
    --workloads-json "${_WORKLOADS_JSON}"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/metrics/tools/make_fpga_lab_tar.py"
    "${_MOCK_RUNNER}"
    "${_WORKLOADS_JSON}"
    "${_ALPHA_VMFB}"
    "${_ALPHA_METRICS}"
    "${_BETA_VMFB}"
    "${_BETA_METRICS}"
    "${_BETA_AFFINITY}"
  COMMENT "Building mock FPGA lab tarball"
  VERBATIM
)

add_custom_target(metrics_tests_tools_mock_fpga_lab_tar ALL DEPENDS "${_MOCK_TAR}")
if(TARGET iree-test-deps)
  add_dependencies(iree-test-deps metrics_tests_tools_mock_fpga_lab_tar)
endif()

add_test(
  NAME "metrics/tests/tools/fpga_lab_tar_test"
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/fpga_lab_tar_test.sh" "${_MOCK_TAR}"
)
set_tests_properties("metrics/tests/tools/fpga_lab_tar_test" PROPERTIES
  LABELS "ci;metrics/tests/tools"
  TIMEOUT 60
)
