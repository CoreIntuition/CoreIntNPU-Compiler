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

# CMake rules for CoreIntNPU workload reports, baselines, and FPGA lab tarballs,
# mirroring metrics/tools/defs.bzl.

include_guard(GLOBAL)
include(CMakeParseArguments)

# coreintnpu_workload_report(
#   NAME <name>
#   SRC <mlir_file>
#   [FUNCTION <fn>]
#   [SIMULATORS <sim1> ...]
#   [COMPILER_FLAGS <flag1> ...]
#   [RUN_MODULE_FLAGS <flag1> ...]
#   [INPUTS <input1> ...]
#   [BASELINE <baseline_json>]
#   [TIMEOUT <seconds>]
#   [LABELS <label1> ...]
# )
function(coreintnpu_workload_report)
  if(NOT IREE_BUILD_TESTS)
    return()
  endif()

  cmake_parse_arguments(
    _RULE
    ""
    "NAME;SRC;FUNCTION;BASELINE;TIMEOUT"
    "SIMULATORS;COMPILER_FLAGS;RUN_MODULE_FLAGS;INPUTS;LABELS;DEPENDS"
    ${ARGN}
  )

  if(NOT _RULE_NAME OR NOT _RULE_SRC)
    message(FATAL_ERROR "coreintnpu_workload_report requires NAME and SRC")
  endif()

  if(NOT _RULE_FUNCTION)
    set(_RULE_FUNCTION "main")
  endif()
  if(NOT _RULE_SIMULATORS)
    set(_RULE_SIMULATORS "mpact")
  endif()
  if(NOT _RULE_TIMEOUT)
    set(_RULE_TIMEOUT 120)
  endif()

  if(IS_ABSOLUTE "${_RULE_SRC}")
    set(_SRC_ABS "${_RULE_SRC}")
  else()
    set(_SRC_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${_RULE_SRC}")
  endif()

  set(_VMFB_OUT "${CMAKE_CURRENT_BINARY_DIR}/${_RULE_NAME}_module.vmfb")
  set(_METRICS_OUT "${CMAKE_CURRENT_BINARY_DIR}/${_RULE_NAME}.metrics.json")

  add_custom_command(
    OUTPUT "${_VMFB_OUT}" "${_METRICS_OUT}"
    COMMAND sh -c "\"\$@\" > \"\$0\""
      "${_METRICS_OUT}"
      $<TARGET_FILE:iree-compile>
      "--iree-hal-target-device=coreintnpu"
      ${_RULE_COMPILER_FLAGS}
      "--output-format=vm-bytecode"
      "--mlir-print-op-on-diagnostic=false"
      "--mlir-disable-threading"
      "--coreintnpu-dump-metrics-format=json"
      "--coreintnpu-dump-metrics-dir=-"
      "-o" "${_VMFB_OUT}"
      "${_SRC_ABS}"
    DEPENDS
      iree-compile
      coreintnpu_crt_project
      "${_SRC_ABS}"
      ${_RULE_DEPENDS}
    COMMENT "Compiling workload report module ${_RULE_NAME}_module.vmfb"
    VERBATIM
  )

  set(_BUILD_TARGET "metrics_report_${_RULE_NAME}_module")
  add_custom_target("${_BUILD_TARGET}" ALL DEPENDS "${_VMFB_OUT}" "${_METRICS_OUT}")
  if(TARGET iree-test-deps)
    add_dependencies(iree-test-deps "${_BUILD_TARGET}" iree-run-module)
  endif()

  set(_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/${_RULE_NAME}_outputs")
  set(_WR_ARGS
    "--run-module=$<TARGET_FILE:iree-run-module>"
    "--module=${_VMFB_OUT}"
    "--compiler-metrics=${_METRICS_OUT}"
    "--function=${_RULE_FUNCTION}"
    "--output-dir=${_OUT_DIR}"
    "--flag=--device=coreintnpu"
  )
  foreach(_SIM IN LISTS _RULE_SIMULATORS)
    list(APPEND _WR_ARGS "--simulator=${_SIM}")
  endforeach()
  foreach(_FLAG IN LISTS _RULE_RUN_MODULE_FLAGS)
    list(APPEND _WR_ARGS "--flag=${_FLAG}")
  endforeach()
  foreach(_INP IN LISTS _RULE_INPUTS)
    list(APPEND _WR_ARGS "--input=${_INP}")
  endforeach()

  set(_SIM_LD_PATH
    "${CMAKE_BINARY_DIR}/runtime/sim:${CMAKE_BINARY_DIR}/third_party/iree/runtime/plugins/coreintnpu_runtime/sim"
  )

  if(_RULE_BASELINE)
    if(IS_ABSOLUTE "${_RULE_BASELINE}")
      set(_BASELINE_ABS "${_RULE_BASELINE}")
    else()
      set(_BASELINE_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${_RULE_BASELINE}")
    endif()
    list(APPEND _WR_ARGS
      "--baseline=${_BASELINE_ABS}"
      "--update-hint=cmake --build --preset dev --target ${_RULE_NAME}_update_baseline"
    )

    set(_UPDATE_WR_ARGS
      "--run-module=$<TARGET_FILE:iree-run-module>"
      "--module=${_VMFB_OUT}"
      "--compiler-metrics=${_METRICS_OUT}"
      "--function=${_RULE_FUNCTION}"
      "--output-dir=${_OUT_DIR}"
      "--flag=--device=coreintnpu"
    )
    foreach(_SIM IN LISTS _RULE_SIMULATORS)
      list(APPEND _UPDATE_WR_ARGS "--simulator=${_SIM}")
    endforeach()
    foreach(_INP IN LISTS _RULE_INPUTS)
      list(APPEND _UPDATE_WR_ARGS "--input=${_INP}")
    endforeach()
    foreach(_RF IN LISTS _RULE_RUN_MODULE_FLAGS)
      list(APPEND _UPDATE_WR_ARGS "--flag=${_RF}")
    endforeach()

    add_custom_target("${_RULE_NAME}_update_baseline"
      COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_SOURCE_DIR}"
        "LD_LIBRARY_PATH=${_SIM_LD_PATH}"
        "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/metrics/tools/workload_report.py"
        ${_UPDATE_WR_ARGS}
      COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_SOURCE_DIR}"
        "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/metrics/tools/baseline.py"
        update "${_OUT_DIR}/report.json" --output "${_BASELINE_ABS}"
      DEPENDS "${_BUILD_TARGET}" iree-run-module
      COMMENT "Updating baseline ${_RULE_BASELINE}"
      VERBATIM
    )
  endif()

  set(_TEST_NAME "metrics/tests/report/${_RULE_NAME}")
  set(_LABELS ${_RULE_LABELS} "driver=coreintnpu" "target=coreintnpu" "metrics/tests/report")
  foreach(_SIM IN LISTS _RULE_SIMULATORS)
    list(APPEND _LABELS "simulator=${_SIM}")
  endforeach()

  add_test(
    NAME "${_TEST_NAME}"
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/metrics/tools/workload_report.py"
      ${_WR_ARGS}
  )
  set_tests_properties("${_TEST_NAME}" PROPERTIES
    LABELS "${_LABELS}"
    ENVIRONMENT
      "PYTHONPATH=${CMAKE_SOURCE_DIR};LD_LIBRARY_PATH=${_SIM_LD_PATH}"
    TIMEOUT "${_RULE_TIMEOUT}"
  )
endfunction()
