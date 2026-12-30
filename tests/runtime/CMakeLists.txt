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

if(NOT IREE_BUILD_TESTS OR NOT TARGET coreintnpu_runtime::sim::simulator_mpact)
  return()
endif()

include("${CMAKE_SOURCE_DIR}/crt/rv32.cmake")

coreintnpu_add_rv32_elf(
  NAME tests_runtime_local_memory_size_firmware_elf
  SRC local_memory_size_firmware.c
  OUT local_memory_size_firmware.elf
  DISPATCH
  OUT_PATH_VAR _LOCAL_MEM_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_runtime_local_memory_size_firmware_highmem_8k_32k_elf
  SRC local_memory_size_firmware.c
  OUT local_memory_size_firmware_highmem_8k_32k.elf
  DISPATCH
  LINKER_SCRIPT "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem_8k_32k.ld"
  OUT_PATH_VAR _LOCAL_MEM_HIGHMEM_8K_32K_ELF
)

set(_SIM_LD_PATH
  "${CMAKE_BINARY_DIR}/runtime/sim:${CMAKE_BINARY_DIR}/third_party/iree/runtime/plugins/coreintnpu_runtime/sim"
)

function(_add_runtime_ctest name src labels)
  cmake_parse_arguments(_TEST "" "" "EXTRA_ARGS;EXTRA_DEPS" ${ARGN})
  set(_TARGET "tests_runtime_${name}")
  add_executable("${_TARGET}" "${src}" test_utils.h)
  set_target_properties("${_TARGET}" PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_SCAN_FOR_MODULES OFF
  )
  target_include_directories("${_TARGET}" PRIVATE
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/third_party/coreintnpu"
  )
  target_link_libraries("${_TARGET}" PRIVATE
    coreintnpu_runtime::driver::coreintnpu
    coreintnpu_runtime::driver::run_hooks
    coreintnpu_runtime::sim::simulation
    coreintnpu_runtime::sim::simulator
    coreintnpu_runtime::sim::simulator_mpact
    iree::base
    iree::hal::local::executable_library
    iree::hal::local::elf::elf_module
  )
  add_dependencies("${_TARGET}"
    coreintnpu_simulator_mpact_staged
    tests_runtime_local_memory_size_firmware_elf
    ${_TEST_EXTRA_DEPS}
  )
  if(TARGET iree-test-deps)
    add_dependencies(iree-test-deps "${_TARGET}")
  endif()

  set(_TEST_NAME "tests/runtime/${name}")
  add_test(
    NAME "${_TEST_NAME}"
    COMMAND $<TARGET_FILE:${_TARGET}> "${_LOCAL_MEM_ELF}" ${_TEST_EXTRA_ARGS}
  )
  set_tests_properties("${_TEST_NAME}" PROPERTIES
    LABELS "${labels};tests/runtime"
    ENVIRONMENT "LD_LIBRARY_PATH=${_SIM_LD_PATH}"
    TIMEOUT 120
  )
endfunction()

_add_runtime_ctest(local_memory_size_test local_memory_size_test.cc
  "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu")
_add_runtime_ctest(simulator_inline_test simulator_inline_test.cc
  "ci"
  EXTRA_ARGS "${_LOCAL_MEM_HIGHMEM_8K_32K_ELF}"
  EXTRA_DEPS tests_runtime_local_memory_size_firmware_highmem_8k_32k_elf)
_add_runtime_ctest(dispatch_counters_test dispatch_counters_test.cc
  "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu")
_add_runtime_ctest(simulator_trace_reuse_test simulator_trace_reuse_test.cc
  "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu")
