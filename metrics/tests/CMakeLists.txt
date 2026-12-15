# Copyright 2026 Google LLC
# Modifications Copyright 2026 CoreIntuition
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.


get_filename_component(IREE_PACKAGE_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

# Host C runtime unit tests (runtime/CMakeLists.txt) are entered from
# build_tools/cmake/iree_runtime_plugin.cmake so they inherit third_party/iree's
# runtime toolchain and sanitizer flags.
add_subdirectory(compiler)
add_subdirectory(report)
add_subdirectory(tools)

# Python runtime metrics tests (stats_test, memory_test) depend on iree-compile,
# iree-check-module, and iree-run-module which are defined after the runtime plugin.
if(IREE_BUILD_TESTS AND TARGET coreintnpu_runtime::sim::simulator_mpact)
  set(_METRICS_RT_LD_PATH
    "${CMAKE_BINARY_DIR}/runtime/sim:${CMAKE_BINARY_DIR}/third_party/iree/runtime/plugins/coreintnpu_runtime/sim"
  )

  set(_STATS_VMFB "${CMAKE_CURRENT_BINARY_DIR}/runtime/stats_test_module.vmfb")
  add_custom_command(
    OUTPUT "${_STATS_VMFB}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/runtime"
    COMMAND $<TARGET_FILE:iree-compile>
      "--iree-hal-target-device=coreintnpu"
      "--output-format=vm-bytecode"
      "--mlir-print-op-on-diagnostic=false"
      "--mlir-disable-threading"
      "${CMAKE_CURRENT_SOURCE_DIR}/runtime/stats_test.mlir"
      -o "${_STATS_VMFB}"
    DEPENDS
      iree-compile
      coreintnpu_crt_project
      "${CMAKE_CURRENT_SOURCE_DIR}/runtime/stats_test.mlir"
    COMMENT "Compiling metrics runtime stats_test_module.vmfb"
    VERBATIM
  )

  set(_MEMORY_VMFB "${CMAKE_CURRENT_BINARY_DIR}/runtime/memory_test_module.vmfb")
  add_custom_command(
    OUTPUT "${_MEMORY_VMFB}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/runtime"
    COMMAND $<TARGET_FILE:iree-compile>
      "--iree-hal-target-device=coreintnpu"
      "--output-format=vm-bytecode"
      "--mlir-print-op-on-diagnostic=false"
      "--mlir-disable-threading"
      "${CMAKE_CURRENT_SOURCE_DIR}/runtime/memory_test.mlir"
      -o "${_MEMORY_VMFB}"
    DEPENDS
      iree-compile
      coreintnpu_crt_project
      "${CMAKE_CURRENT_SOURCE_DIR}/runtime/memory_test.mlir"
    COMMENT "Compiling metrics runtime memory_test_module.vmfb"
    VERBATIM
  )

  add_custom_target(metrics_tests_runtime_py_modules ALL
    DEPENDS "${_STATS_VMFB}" "${_MEMORY_VMFB}"
  )
  if(TARGET iree-test-deps)
    add_dependencies(iree-test-deps
      metrics_tests_runtime_py_modules
      iree-check-module
      iree-run-module
    )
  endif()

  add_test(
    NAME "metrics/tests/runtime/stats_test"
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/runtime/stats_test.py"
      "--check-module=$<TARGET_FILE:iree-check-module>"
      "--module=${_STATS_VMFB}"
  )
  set_tests_properties("metrics/tests/runtime/stats_test" PROPERTIES
    LABELS "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu;metrics/tests/runtime"
    ENVIRONMENT "LD_LIBRARY_PATH=${_METRICS_RT_LD_PATH}"
    TIMEOUT 180
  )

  add_test(
    NAME "metrics/tests/runtime/memory_test"
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/runtime/memory_test.py"
      "--run-module=$<TARGET_FILE:iree-run-module>"
      "--module=${_MEMORY_VMFB}"
  )
  set_tests_properties("metrics/tests/runtime/memory_test" PROPERTIES
    LABELS "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu;metrics/tests/runtime"
    ENVIRONMENT "LD_LIBRARY_PATH=${_METRICS_RT_LD_PATH}"
    TIMEOUT 180
  )
endif()
