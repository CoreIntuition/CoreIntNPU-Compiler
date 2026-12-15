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

# ==============================================================================
# FPGA Compile Tests (6 MLIR -> highmem VMFB targets)
# ==============================================================================
set(_FPGA_COMPILE_FLAGS
  "--iree-hal-target-device=coreintnpu"
  "--coreintnpu-dtcm-size-kb=1024"
  "--coreintnpu-linker-script-path=${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem.ld"
  "--iree-scheduling-optimize-bindings=false"
)

set(_FPGA_CHECK_TESTS
  add_i32
  matmul
  matmul_add
  matmul_weight
  medium_10dispatch_net
  mini_multi_dispatch
)

set(_FPGA_VMFB_FILES "")
foreach(_TEST_ID IN LISTS _FPGA_CHECK_TESTS)
  set(_VMFB_OUT "${CMAKE_CURRENT_BINARY_DIR}/${_TEST_ID}.vmfb")
  add_custom_command(
    OUTPUT "${_VMFB_OUT}"
    COMMAND $<TARGET_FILE:iree-compile>
      ${_FPGA_COMPILE_FLAGS}
      "${CMAKE_CURRENT_SOURCE_DIR}/${_TEST_ID}.mlir"
      -o "${_VMFB_OUT}"
    DEPENDS
      iree-compile
      coreintnpu_crt_project
      "${CMAKE_CURRENT_SOURCE_DIR}/${_TEST_ID}.mlir"
    COMMENT "Compiling FPGA test module ${_TEST_ID}.vmfb"
    VERBATIM
  )
  list(APPEND _FPGA_VMFB_FILES "${_VMFB_OUT}")
endforeach()

add_custom_target(tests_fpga_npu_compile_tests ALL DEPENDS ${_FPGA_VMFB_FILES})
if(TARGET iree-test-deps)
  add_dependencies(iree-test-deps tests_fpga_npu_compile_tests)
endif()

add_test(
  NAME "tests/fpga/npu_compile_tests"
  COMMAND "${Python3_EXECUTABLE}" -c
    "import os, sys; paths = sys.argv[1:]; missing = [p for p in paths if not (os.path.isfile(p) and os.path.getsize(p) > 0)]; assert not missing, f'Missing/empty VMFBs: {missing}'; print(f'Verified {len(paths)} FPGA VMFBs')"
    ${_FPGA_VMFB_FILES}
)
set_tests_properties("tests/fpga/npu_compile_tests" PROPERTIES
  LABELS "ci;tests/fpga"
  TIMEOUT 30
)

# ==============================================================================
# Host Unit Tests (Hardware-Free Mock FTDI)
# ==============================================================================
add_executable(tests_fpga_simulator_test
  fpga_simulator_test.cc
  "${CMAKE_SOURCE_DIR}/runtime/sim/fpga/fpga_simulator.cpp"
  "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/sw/utils/nexus_loader/spi_master.cc"
)
set_target_properties(tests_fpga_simulator_test PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(tests_fpga_simulator_test PRIVATE
  "${CMAKE_SOURCE_DIR}"
  "${CMAKE_SOURCE_DIR}/third_party/coreintnpu"
  "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/sw/utils/nexus_loader"
)
if(TARGET iree-test-deps)
  add_dependencies(iree-test-deps tests_fpga_simulator_test)
endif()

add_test(
  NAME "tests/fpga/fpga_simulator_test"
  COMMAND $<TARGET_FILE:tests_fpga_simulator_test>
)
set_tests_properties("tests/fpga/fpga_simulator_test" PROPERTIES
  LABELS "ci;tests/fpga"
  TIMEOUT 60
)
