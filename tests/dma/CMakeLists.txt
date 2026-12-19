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

set(_DMA_COMMON_HDRS
  "${CMAKE_CURRENT_SOURCE_DIR}/dma_test_common.h"
  "${CMAKE_SOURCE_DIR}/crt/coreintnpu_dma.h"
)

# Standalone CRT-only guest ELFs
coreintnpu_add_rv32_elf(
  NAME tests_dma_runtime_test_elf
  SRC dma_runtime_test.c
  OUT dma_runtime_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  COPTS "-DEXPECTED_DMA_BASE=0x00032000u"
  OUT_PATH_VAR _DMA_RUNTIME_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_runtime_immediate_test_elf
  SRC dma_runtime_test.c
  OUT dma_runtime_immediate_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  COPTS "-DCOREINTNPU_DMA_ISSUE_MODE=0" "-DEXPECTED_DMA_BASE=0x00032000u"
  CRT_ARCHIVE "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_crt_immediate.a"
  OUT_PATH_VAR _DMA_RUNTIME_IMMEDIATE_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_runtime_highmem_test_elf
  SRC dma_runtime_test.c
  OUT dma_runtime_highmem_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  COPTS "-DEXPECTED_DMA_BASE=0x00202000u"
  LINKER_SCRIPT "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem.ld"
  OUT_PATH_VAR _DMA_RUNTIME_HIGHMEM_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_runtime_nowait_test_elf
  SRC dma_runtime_nowait_test.c
  OUT dma_runtime_nowait_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  OUT_PATH_VAR _DMA_NOWAIT_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_chain_test_elf
  SRC dma_chain_test.c
  OUT dma_chain_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  OUT_PATH_VAR _DMA_CHAIN_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_double_buffer_test_elf
  SRC dma_double_buffer_test.c
  OUT dma_double_buffer_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  OUT_PATH_VAR _DMA_DOUBLE_BUFFER_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_timeout_test_elf
  SRC dma_timeout_test.c
  OUT dma_timeout_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  LDFLAGS "--defsym=__dma_base=0x20001000"
  OUT_PATH_VAR _DMA_TIMEOUT_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_timeout_immediate_test_elf
  SRC dma_timeout_test.c
  OUT dma_timeout_immediate_test.elf
  HDRS ${_DMA_COMMON_HDRS}
  COPTS "-DCOREINTNPU_DMA_ISSUE_MODE=0"
  CRT_ARCHIVE "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_crt_immediate.a"
  LDFLAGS "--defsym=__dma_base=0x20001000"
  OUT_PATH_VAR _DMA_TIMEOUT_IMMEDIATE_ELF
)

# Dispatch firmware ELFs
coreintnpu_add_rv32_elf(
  NAME tests_dma_dispatch_test_elf
  SRC dma_dispatch_test.c
  OUT dma_dispatch_test.elf
  HDRS "${CMAKE_SOURCE_DIR}/crt/coreintnpu_dma.h"
  DISPATCH
  OUT_PATH_VAR _DMA_DISPATCH_ELF
)

coreintnpu_add_rv32_elf(
  NAME tests_dma_dispatch_highmem_test_elf
  SRC dma_dispatch_test.c
  OUT dma_dispatch_highmem_test.elf
  HDRS "${CMAKE_SOURCE_DIR}/crt/coreintnpu_dma.h"
  DISPATCH
  LINKER_SCRIPT "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem.ld"
  OUT_PATH_VAR _DMA_DISPATCH_HIGHMEM_ELF
)

set(_SIM_LD_PATH
  "${CMAKE_BINARY_DIR}/runtime/sim:${CMAKE_BINARY_DIR}/third_party/iree/runtime/plugins/coreintnpu_runtime/sim"
)

# Shared standalone DMA host runner
add_executable(tests_dma_sim_runner
  dma_sim_runner.cc
  dma_test_common.h
)
set_target_properties(tests_dma_sim_runner PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(tests_dma_sim_runner PRIVATE
  "${CMAKE_SOURCE_DIR}"
)
target_link_libraries(tests_dma_sim_runner PRIVATE
  coreintnpu_runtime::sim::simulator
  coreintnpu_runtime::sim::simulator_mpact
)
add_dependencies(tests_dma_sim_runner
  coreintnpu_simulator_mpact_staged
  tests_dma_runtime_test_elf
  tests_dma_runtime_immediate_test_elf
  tests_dma_runtime_highmem_test_elf
  tests_dma_runtime_nowait_test_elf
  tests_dma_chain_test_elf
  tests_dma_double_buffer_test_elf
  tests_dma_timeout_test_elf
  tests_dma_timeout_immediate_test_elf
)
if(TARGET iree-test-deps)
  add_dependencies(iree-test-deps tests_dma_sim_runner)
endif()

function(_add_dma_sim_ctest name elf_path expect_hex)
  set(_TEST_NAME "tests/dma/${name}")
  add_test(
    NAME "${_TEST_NAME}"
    COMMAND $<TARGET_FILE:tests_dma_sim_runner> "${elf_path}" --expect "${expect_hex}"
  )
  set_tests_properties("${_TEST_NAME}" PROPERTIES
    LABELS "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu;tests/dma"
    ENVIRONMENT "LD_LIBRARY_PATH=${_SIM_LD_PATH}"
    TIMEOUT 120
  )
endfunction()

_add_dma_sim_ctest(dma_runtime_test "${_DMA_RUNTIME_ELF}" "D11A0000")
_add_dma_sim_ctest(dma_runtime_immediate_test "${_DMA_RUNTIME_IMMEDIATE_ELF}" "D11A0000")
_add_dma_sim_ctest(dma_runtime_highmem_test "${_DMA_RUNTIME_HIGHMEM_ELF}" "D11A0000")
_add_dma_sim_ctest(dma_runtime_nowait_test "${_DMA_NOWAIT_ELF}" "D11B0040")
_add_dma_sim_ctest(dma_chain_test "${_DMA_CHAIN_ELF}" "D11C0000")
_add_dma_sim_ctest(dma_double_buffer_test "${_DMA_DOUBLE_BUFFER_ELF}" "D11E0000")
_add_dma_sim_ctest(dma_timeout_test "${_DMA_TIMEOUT_ELF}" "D11F0000")
_add_dma_sim_ctest(dma_timeout_immediate_test "${_DMA_TIMEOUT_IMMEDIATE_ELF}" "D11F0000")

# Dispatch DMA test runner
add_executable(tests_dma_dispatch_test
  dma_dispatch_runner.cc
)
set_target_properties(tests_dma_dispatch_test PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(tests_dma_dispatch_test PRIVATE
  "${CMAKE_SOURCE_DIR}"
)
target_link_libraries(tests_dma_dispatch_test PRIVATE
  coreintnpu_runtime::sim::simulation
  coreintnpu_runtime::sim::simulator
  coreintnpu_runtime::sim::simulator_mpact
  iree::base
  iree::hal::local::executable_library
)
add_dependencies(tests_dma_dispatch_test
  coreintnpu_simulator_mpact_staged
  tests_dma_dispatch_test_elf
  tests_dma_dispatch_highmem_test_elf
)
if(TARGET iree-test-deps)
  add_dependencies(iree-test-deps tests_dma_dispatch_test)
endif()

add_test(
  NAME "tests/dma/dma_dispatch_test"
  COMMAND $<TARGET_FILE:tests_dma_dispatch_test>
    "${_DMA_DISPATCH_ELF}"
    "${_DMA_DISPATCH_HIGHMEM_ELF}"
)
set_tests_properties("tests/dma/dma_dispatch_test" PROPERTIES
  LABELS "ci;driver=coreintnpu;simulator=mpact;target=coreintnpu;tests/dma"
  ENVIRONMENT "LD_LIBRARY_PATH=${_SIM_LD_PATH}"
  TIMEOUT 120
)
