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

# Packaging targets:
#   - coreintnpu_dist_tar: standalone compiler + runtime + CRT + RV32 ld tar.gz
#   - coreintnpu_compiler_wheel: coreintnpu_compiler Python wheel
#   - coreintnpu_runtime_wheel: coreintnpu_runtime Python wheel
#   - coreintnpu_wheels: builds both wheels

set(_PKG_SCRIPT "${CMAKE_SOURCE_DIR}/build_tools/python_packages/build_wheels.py")
set(_PKG_OUT_DIR "${CMAKE_BINARY_DIR}/packages")
set(_COREINTNPU_PKG_VERSION "0.0.1" CACHE STRING "Package version for wheels")

set(_DIST_TAR_OUT "${_PKG_OUT_DIR}/coreintnpu_dist_tar.tar.gz")
add_custom_command(
  OUTPUT "${_DIST_TAR_OUT}"
  COMMAND "${Python3_EXECUTABLE}" "${_PKG_SCRIPT}"
    --kind dist-tar
    --output "${_DIST_TAR_OUT}"
    --crt-dir "${CMAKE_BINARY_DIR}/crt"
    --rv32-toolchain-root "${RISCV_TOOLCHAIN_ROOT}"
    --mpact-so "${CMAKE_BINARY_DIR}/runtime/sim/libcoreintnpu_simulator_mpact.so"
    --lib-iree-compiler "${CMAKE_BINARY_DIR}/third_party/iree/lib/libIREECompiler.so"
    --iree-compile $<TARGET_FILE:iree-compile>
    --iree-opt $<TARGET_FILE:iree-opt>
    --iree-run-module $<TARGET_FILE:iree-run-module>
    --iree-benchmark-module $<TARGET_FILE:iree-benchmark-module>
  DEPENDS
    "${_PKG_SCRIPT}"
    coreintnpu_crt_project
    coreintnpu_simulator_mpact_staged
    iree-compile
    iree-opt
    iree-run-module
    iree-benchmark-module
  COMMENT "Building CoreIntNPU distribution tarball"
  VERBATIM
)
add_custom_target(coreintnpu_dist_tar DEPENDS "${_DIST_TAR_OUT}")

if(IREE_BUILD_PYTHON_BINDINGS)
  set(_COMPILER_WHL_OUT "${_PKG_OUT_DIR}/coreintnpu_compiler-${_COREINTNPU_PKG_VERSION}-py3-none-any.whl")
  add_custom_command(
    OUTPUT "${_COMPILER_WHL_OUT}"
    COMMAND "${Python3_EXECUTABLE}" "${_PKG_SCRIPT}"
      --kind compiler
      --version "${_COREINTNPU_PKG_VERSION}"
      --output "${_COMPILER_WHL_OUT}"
      --iree-compiler-py-dir "${CMAKE_BINARY_DIR}/third_party/iree/compiler/bindings/python"
      --crt-dir "${CMAKE_BINARY_DIR}/crt"
      --rv32-toolchain-root "${RISCV_TOOLCHAIN_ROOT}"
    DEPENDS
      "${_PKG_SCRIPT}"
      coreintnpu_crt_project
      IREECompilerPythonModules
    COMMENT "Building coreintnpu_compiler Python wheel"
    VERBATIM
  )
  add_custom_target(coreintnpu_compiler_wheel DEPENDS "${_COMPILER_WHL_OUT}")

  set(_RUNTIME_WHL_OUT "${_PKG_OUT_DIR}/coreintnpu_runtime-${_COREINTNPU_PKG_VERSION}-py3-none-any.whl")
  add_custom_command(
    OUTPUT "${_RUNTIME_WHL_OUT}"
    COMMAND "${Python3_EXECUTABLE}" "${_PKG_SCRIPT}"
      --kind runtime
      --version "${_COREINTNPU_PKG_VERSION}"
      --output "${_RUNTIME_WHL_OUT}"
      --iree-runtime-py-dir "${CMAKE_BINARY_DIR}/third_party/iree/runtime/bindings/python"
      --mpact-so "${CMAKE_BINARY_DIR}/runtime/sim/libcoreintnpu_simulator_mpact.so"
      --iree-run-module $<TARGET_FILE:iree-run-module>
      --iree-benchmark-module $<TARGET_FILE:iree-benchmark-module>
    DEPENDS
      "${_PKG_SCRIPT}"
      coreintnpu_simulator_mpact_staged
      iree_runtime_bindings_python_runtime
      iree-run-module
      iree-benchmark-module
    COMMENT "Building coreintnpu_runtime Python wheel"
    VERBATIM
  )
  add_custom_target(coreintnpu_runtime_wheel DEPENDS "${_RUNTIME_WHL_OUT}")

  add_custom_target(coreintnpu_wheels
    DEPENDS coreintnpu_compiler_wheel coreintnpu_runtime_wheel
  )
endif()
