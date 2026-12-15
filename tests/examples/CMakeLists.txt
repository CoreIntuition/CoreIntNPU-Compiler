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

if(NOT IREE_BUILD_TESTS OR NOT IREE_BUILD_PYTHON_BINDINGS)
  return()
endif()

include(CMakeParseArguments)

set(_EXAMPLES_CACHE_DIR "${CMAKE_BINARY_DIR}/examples_cache")
set(_EXAMPLES_PYTHONPATH
  "${CMAKE_SOURCE_DIR}:${CMAKE_BINARY_DIR}/third_party/iree/compiler/bindings/python:${CMAKE_BINARY_DIR}/third_party/iree/runtime/bindings/python"
)
set(_EXAMPLES_LD_PATH
  "${CMAKE_BINARY_DIR}/runtime/sim:${CMAKE_BINARY_DIR}/third_party/iree/runtime/plugins/coreintnpu_runtime/sim"
)

function(coreintnpu_example_test)
  cmake_parse_arguments(
    _RULE
    "HIGHMEM"
    "NAME;EXPORT_SCRIPT;RUNNER_SCRIPT;REFERENCE;SIMULATOR;TIMEOUT"
    "LABELS"
    ${ARGN}
  )

  if(NOT _RULE_SIMULATOR)
    set(_RULE_SIMULATOR "mpact")
  endif()
  if(NOT _RULE_TIMEOUT)
    set(_RULE_TIMEOUT 300)
  endif()

  set(_TEST_NAME "tests/examples/${_RULE_NAME}")
  set(_WORK_DIR "${CMAKE_CURRENT_BINARY_DIR}/${_RULE_NAME}")

  set(_EXTRA_ARGS "")
  if(_RULE_HIGHMEM)
    list(APPEND _EXTRA_ARGS
      --highmem
      --highmem-ld "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem.ld"
    )
  endif()

  add_test(
    NAME "${_TEST_NAME}"
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/run_example_test.py"
      --name "${_RULE_NAME}"
      --export-script "${CMAKE_SOURCE_DIR}/${_RULE_EXPORT_SCRIPT}"
      --runner-script "${CMAKE_SOURCE_DIR}/${_RULE_RUNNER_SCRIPT}"
      --reference "${CMAKE_SOURCE_DIR}/${_RULE_REFERENCE}"
      --iree-compile $<TARGET_FILE:iree-compile>
      --work-dir "${_WORK_DIR}"
      --cache-dir "${_EXAMPLES_CACHE_DIR}"
      --simulator "${_RULE_SIMULATOR}"
      ${_EXTRA_ARGS}
  )

  set_tests_properties("${_TEST_NAME}" PROPERTIES
    LABELS "${_RULE_LABELS};driver=coreintnpu;requires-network;simulator=${_RULE_SIMULATOR};target=coreintnpu;tests/examples"
    ENVIRONMENT
      "PYTHONPATH=${_EXAMPLES_PYTHONPATH};LD_LIBRARY_PATH=${_EXAMPLES_LD_PATH}"
    TIMEOUT "${_RULE_TIMEOUT}"
  )
endfunction()

coreintnpu_example_test(
  NAME anomaly_detection_test
  EXPORT_SCRIPT examples/anomaly-detection-jax-aot/export_anomaly_detection.py
  RUNNER_SCRIPT examples/anomaly-detection-jax-aot/detect_anomaly.py
  REFERENCE examples/anomaly-detection-jax-aot/reference.npy
  LABELS ci
)

coreintnpu_example_test(
  NAME person_detection_test
  EXPORT_SCRIPT examples/person-detection-jax-aot/export_person_detection.py
  RUNNER_SCRIPT examples/person-detection-jax-aot/detect_person.py
  REFERENCE examples/person-detection-jax-aot/reference.npy
  LABELS ci
)

coreintnpu_example_test(
  NAME resnet8_cifar10_test
  EXPORT_SCRIPT examples/resnet8-cifar10-jax-aot/export_resnet8.py
  RUNNER_SCRIPT examples/resnet8-cifar10-jax-aot/classify_cifar10.py
  REFERENCE examples/resnet8-cifar10-jax-aot/reference.npy
  LABELS ci
)

coreintnpu_example_test(
  NAME keyword_spotting_test
  EXPORT_SCRIPT examples/keyword-spotting-jax-aot/export_keyword_spotting.py
  RUNNER_SCRIPT examples/keyword-spotting-jax-aot/spot_keyword.py
  REFERENCE examples/keyword-spotting-jax-aot/reference.npy
  LABELS ci
)

coreintnpu_example_test(
  NAME mobilenetv1_test
  EXPORT_SCRIPT examples/mobilenetv1-jax-aot/export_mobilenetv1.py
  RUNNER_SCRIPT examples/mobilenetv1-jax-aot/classify_mobilenetv1.py
  REFERENCE examples/mobilenetv1-jax-aot/reference.npy
  LABELS ci
)

coreintnpu_example_test(
  NAME mobilenetv1_tflite_test
  EXPORT_SCRIPT examples/mobilenetv1-tflite-aot/export_mobilenetv1.py
  RUNNER_SCRIPT examples/mobilenetv1-tflite-aot/classify_mobilenetv1.py
  REFERENCE examples/mobilenetv1-tflite-aot/reference.npy
  LABELS ci
)
