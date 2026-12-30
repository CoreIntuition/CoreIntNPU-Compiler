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

cmake_minimum_required(VERSION 3.26)

# Set default compilers (prefer clang-19 when present, fall back to clang)
if(NOT CMAKE_C_COMPILER)
  find_program(_COREINT_C_COMPILER NAMES clang-19 clang)
  if(_COREINT_C_COMPILER)
    set(CMAKE_C_COMPILER "${_COREINT_C_COMPILER}" CACHE PATH "C compiler")
  endif()
endif()
if(NOT CMAKE_CXX_COMPILER)
  find_program(_COREINT_CXX_COMPILER NAMES clang++-19 clang++)
  if(_COREINT_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "${_COREINT_CXX_COMPILER}" CACHE PATH "C++ compiler")
  endif()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
endif()

# Enable ccache if available
find_program(CCACHE_PROGRAM NAMES sccache ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE PATH "C compiler launcher" FORCE)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE PATH "C++ compiler launcher" FORCE)
endif()

project(CoreIntNPU LANGUAGES C CXX)

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# we don't checkout all submodules of iree as we don't use them
set(IREE_ERROR_ON_MISSING_SUBMODULES OFF)
# we want to have assertions even if we are building for Release or
# RelWithDebInfo
set(IREE_ENABLE_ASSERTIONS ON)
# add the cmake for our IREE plugin
set(IREE_CMAKE_PLUGIN_PATHS ${CMAKE_CURRENT_LIST_DIR}/build_tools/cmake)
# disable IREE compiler backend plugins by default
set(IREE_TARGET_BACKEND_DEFAULTS OFF)
# enable IREE llvm-cpu backed plugin that is used to compile code for CSS
set(IREE_TARGET_BACKEND_LLVM_CPU ON)
set(IREE_TARGET_BACKEND_COREINTNPU ON)
# disable the default runtime HAL drivers
set(IREE_HAL_DRIVER_DEFAULTS OFF)
# Explicitly enable local-sync driver (needed for host cpu)
set(IREE_HAL_DRIVER_LOCAL_SYNC ON CACHE BOOL "Enable local-sync driver" FORCE)
# Explicitly disable local-task driver
set(IREE_HAL_DRIVER_LOCAL_TASK OFF CACHE BOOL "Disable local-task driver" FORCE)
# enable our hal driver in the runtime
set(IREE_EXTERNAL_HAL_DRIVERS coreintnpu)
# The Spike ISS, Verilator RTL simulator, and FPGA hardware backend are opt-in;
# the MPACT functional simulator is always available.
option(COREINTNPU_ENABLE_SPIKE "Build the Spike instruction-set simulator library" OFF)
option(COREINTNPU_ENABLE_VERILATOR "Build the Verilator RTL simulator library" OFF)
option(COREINTNPU_ENABLE_FPGA "Build the FPGA hardware simulator library" OFF)

# Limit LLVM CPU targets to host architectures and RISC-V (matching MODULE.bazel)
set(IREE_DEFAULT_CPU_LLVM_TARGETS "X86;AArch64;RISCV" CACHE STRING "LLVM CPU targets for CoreIntNPU" FORCE)
set(LLVM_TARGETS_TO_BUILD "X86;AArch64;RISCV" CACHE STRING "LLVM targets to build" FORCE)

# Disable unnecessary IREE features, input dialects, bindings, and shims
set(IREE_INPUT_TORCH OFF CACHE BOOL "Disable Torch input dialect" FORCE)
set(IREE_ENABLE_CPUINFO OFF CACHE BOOL "Disable cpuinfo" FORCE)
set(IREE_BUILD_BINDINGS_TFLITE OFF CACHE BOOL "Disable TFLite C API shim" FORCE)
set(IREE_BUILD_BINDINGS_TFLITE_JAVA OFF CACHE BOOL "Disable TFLite Java bindings" FORCE)
set(IREE_BUILD_DOCS OFF CACHE BOOL "Disable documentation" FORCE)
set(IREE_BUILD_TRACY OFF CACHE BOOL "Disable Tracy tooling" FORCE)
set(LLVM_INCLUDE_BENCHMARKS OFF CACHE BOOL "Disable LLVM benchmarks" FORCE)
set(LLVM_INCLUDE_EXAMPLES OFF CACHE BOOL "Disable LLVM examples" FORCE)
set(LLVM_INCLUDE_TESTS OFF CACHE BOOL "Disable LLVM tests" FORCE)
set(LLVM_INCLUDE_DOCS OFF CACHE BOOL "Disable LLVM docs" FORCE)

if(NOT DEFINED IREE_BUILD_TESTS)
  set(IREE_BUILD_TESTS OFF)
endif()
if(IREE_BUILD_TESTS)
  enable_testing()
endif()
if(NOT DEFINED IREE_BUILD_SAMPLES)
  set(IREE_BUILD_SAMPLES OFF)
endif()
if(NOT DEFINED IREE_BUILD_PYTHON_BINDINGS)
  set(IREE_BUILD_PYTHON_BINDINGS ${IREE_BUILD_TESTS})
endif()
# IREE's runtime Python bindings CMakeLists.txt requires PYRIGHT_EXECUTABLE when
# both IREE_BUILD_TESTS and IREE_BUILD_PYTHON_BINDINGS are ON.
find_program(PYRIGHT_EXECUTABLE NAMES pyright)
if(NOT PYRIGHT_EXECUTABLE)
  set(PYRIGHT_EXECUTABLE "/bin/true" CACHE FILEPATH "Fallback when pyright is not installed" FORCE)
endif()

# Use LLD linker
set(IREE_ENABLE_LLD ON)
# Enable Split DWARF and Thin Archives for faster development builds
set(IREE_ENABLE_SPLIT_DWARF ON)
set(IREE_ENABLE_THIN_ARCHIVES ON)
# Build optimized llvm-tblgen (-O3) to significantly accelerate TableGen steps
set(LLVM_OPTIMIZED_TABLEGEN ON CACHE BOOL "Build optimized TableGen" FORCE)
# Limit parallel link jobs to prevent system memory thrashing
set(LLVM_PARALLEL_LINK_JOBS "4" CACHE STRING "Limit parallel link jobs" FORCE)


set(IREE_COMPILER_PLUGINS
    "coreintnpu"
    CACHE STRING "Statically linked IREE compiler plugins" FORCE)

# Add our custom CMake modules directory to the module path
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/build_tools/cmake")

include(CheckThirdPartyPatches)
include(ManageRV32Toolchain)

set(RISCV_TOOLCHAIN_ROOT "${CMAKE_BINARY_DIR}/toolchain_rv32" CACHE PATH
    "Path to the RISC-V toolchain installation")

download_rv32_toolchain("${RISCV_TOOLCHAIN_ROOT}")

set(IREE_BUNDLED_LLVM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llvm-project" CACHE PATH
    "Path to bundled LLVM source" FORCE)
set(LLVM_EXTERNAL_LIT "${IREE_BUNDLED_LLVM_DIR}/llvm/utils/lit/lit.py" CACHE FILEPATH "Path to llvm-lit" FORCE)

add_subdirectory(third_party/iree)

set(IREE_TEST_TMPDIR_ROOT "${IREE_BINARY_DIR}/test_tmpdir")

list(APPEND CMAKE_MODULE_PATH
  "${CMAKE_CURRENT_LIST_DIR}/third_party/iree/build_tools/cmake"
)
include(iree_copts)

add_subdirectory(tools)

include(ExternalProject)
ExternalProject_Add(
  coreintnpu_crt_project
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/crt"
  BINARY_DIR "${CMAKE_BINARY_DIR}/crt"
  CMAKE_ARGS
    -DCMAKE_TOOLCHAIN_FILE=${CMAKE_CURRENT_SOURCE_DIR}/crt/riscv32-toolchain.cmake
    -DRISCV_TOOLCHAIN_ROOT=${CMAKE_BINARY_DIR}/toolchain_rv32
    -DCMAKE_BUILD_TYPE=Release
  BUILD_ALWAYS TRUE
  BUILD_BYPRODUCTS
    "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_crt.a"
    "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_crt_immediate.a"
    "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_iree.a"
    "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm.ld"
    "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem.ld"
    "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm_highmem_8k_32k.ld"
  INSTALL_COMMAND ""
)

# The driver registration target (and so the plugin) is x86_64-only.
if(TARGET coreintnpu_runtime::driver::registration)
  add_subdirectory(pjrt_plugin)
endif()
# Aggregate target for nightly/full CoreIntNPU CI (populated by coreintnpu_check_test
# and coreintnpu_pr_ci_deps; excludes unrelated upstream IREE local-task e2e targets).
add_custom_target(coreintnpu_full_ci_deps)

add_subdirectory(tests)
add_subdirectory(metrics/tests)
include(Packaging)

# Ensure full `iree-test-deps` also builds dynamically-loaded simulator libraries.
if(TARGET iree-test-deps)
  foreach(_sim_tgt coreintnpu_simulator_mpact_staged coreintnpu_simulator_spike coreintnpu_simulator_vme_staged)
    if(TARGET "${_sim_tgt}")
      add_dependencies(iree-test-deps "${_sim_tgt}")
    endif()
  endforeach()
endif()

# Aggregate target for fast PR CI (all non-model CI tests + check_generated).
add_custom_target(coreintnpu_pr_ci_deps)
foreach(_pr_tgt
  iree-compile
  iree-run-module
  iree-check-module
  iree-opt
  FileCheck
  not
  coreintnpu_crt_project
  coreintnpu_simulator_mpact_staged
  coreintnpu_simulator_spike
  iree_pjrt_common_tensor_utils_test
  iree_pjrt_common_command_line_utils_test
  tests_dma_sim_runner
  tests_dma_dispatch_test
  tests_runtime_local_memory_size_test
  tests_runtime_simulator_inline_test
  tests_runtime_dispatch_counters_test
  tests_runtime_simulator_trace_reuse_test
  tests_fpga_npu_compile_tests
  tests_fpga_simulator_test
  tests_spike_abs_f32_4_8_spike_test
  tests_spike_add_i32_4_8-4_8_spike_test
  tests_spike_matmul_f32_4_8-8_4_spike_test
  tests_spike_matmul_f32_16_8-8_16_spike_test
  tests_spike_matmul_i8_4_8-8_4_spike_test
  tests_spike_matmul_i8_i32_16_8-8_16_spike_test
  tests_spike_matmul_i16_i32_16_8-8_16_spike_test
  tests_spike_matmul_i16_i32_16_8-8_16_mpact_test
  metrics_tests_runtime_inst_decode_test
  metrics_tests_runtime_stack_peak_test
  metrics_tests_runtime_stats_collector_test
  metrics_tests_runtime_stats_json_test
  metrics_tests_runtime_stats_pretty_test
  metrics_tests_runtime_stats_writer_test
  metrics_tests_runtime_py_modules
  metrics_tests_tools_mock_fpga_lab_tar
  metrics_report_mlp_f32_module
  metrics_report_matmul_bf16_module
  metrics_report_matmul_i8_module
  metrics_report_matmul_i16_module
  metrics_report_conv2d_i8_module
  metrics_report_vecmat_bf16_module
  metrics_report_softmax_f32_module
  IREECompilerPythonModules
  iree_runtime_bindings_python_runtime
)
  if(TARGET "${_pr_tgt}")
    add_dependencies(coreintnpu_pr_ci_deps "${_pr_tgt}")
  endif()
endforeach()

add_dependencies(coreintnpu_full_ci_deps coreintnpu_pr_ci_deps)
if(TARGET coreintnpu_simulator_vme_staged)
  add_dependencies(coreintnpu_full_ci_deps coreintnpu_simulator_vme_staged)
endif()
