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

# Reusable CMake module to build or locate libcoralnpu_simulator_mpact.so via
# the standalone MPACT CMake project (zero Bazel dependency, zero target
# collision with IREE/LLVM's internal Abseil/Protobuf/RE2).

include(ExternalProject)

function(coreintnpu_fetch_mpact)
  cmake_parse_arguments(
    _ARG
    ""
    "MPACT_SIM_COMMIT;MPACT_RISCV_COMMIT;CORALNPU_MPACT_COMMIT;CACHE_DIR;OUT_SO_VAR;PYBIND_SRC;OUT_PYBIND_SO_VAR"
    "MPACT_SIM_PATCHES;MPACT_RISCV_PATCHES;CORALNPU_MPACT_PATCHES"
    ${ARGN}
  )

  if(NOT _ARG_CACHE_DIR)
    if(DEFINED COREINTNPU_DEPS_CACHE_DIR)
      set(_ARG_CACHE_DIR "${COREINTNPU_DEPS_CACHE_DIR}")
    else()
      set(_ARG_CACHE_DIR "$ENV{HOME}/.cache/coreint-cmake-deps")
    endif()
  endif()
  if(NOT _ARG_MPACT_SIM_COMMIT)
    set(_ARG_MPACT_SIM_COMMIT "de9982fbec0e116ccd4e9cd88f5dfddc7fcdebb3")
  endif()
  if(NOT _ARG_MPACT_RISCV_COMMIT)
    set(_ARG_MPACT_RISCV_COMMIT "3351913edacf2d1d0255190b00b9902a9552debe")
  endif()
  if(NOT _ARG_CORALNPU_MPACT_COMMIT)
    set(_ARG_CORALNPU_MPACT_COMMIT "0b9e64a0eaed694f77de9a4cf7580eeead8cdb44")
  endif()

  # Hash commits + patch file contents so each unique configuration shares one
  # cached install directory across all checkouts and build trees.
  set(_has_pybind "0")
  if(_ARG_PYBIND_SRC)
    set(_has_pybind "1")
  endif()
  set(_has_so "0")
  if(_ARG_OUT_SO_VAR)
    set(_has_so "1")
  endif()
  set(_fp_data "${_ARG_MPACT_SIM_COMMIT}|${_ARG_MPACT_RISCV_COMMIT}|${_ARG_CORALNPU_MPACT_COMMIT}|${CMAKE_CXX_COMPILER}|pybind=${_has_pybind}|so=${_has_so}")
  foreach(_p IN LISTS _ARG_MPACT_SIM_PATCHES _ARG_MPACT_RISCV_PATCHES _ARG_CORALNPU_MPACT_PATCHES)
    if(EXISTS "${_p}")
      file(SHA256 "${_p}" _ph)
      string(APPEND _fp_data "|${_ph}")
    endif()
  endforeach()
  if(_ARG_PYBIND_SRC AND EXISTS "${_ARG_PYBIND_SRC}")
    file(SHA256 "${_ARG_PYBIND_SRC}" _pbh)
    string(APPEND _fp_data "|${_pbh}")
  endif()
  string(SHA256 _fp_hash "${_fp_data}")
  string(SUBSTRING "${_fp_hash}" 0 12 _fp_short)

  set(_mpact_prefix "${_ARG_CACHE_DIR}/mpact-${_fp_short}")
  set(_mpact_so "${_mpact_prefix}/install/lib/libcoralnpu_simulator_mpact.so")
  set(_pybind_so "${_mpact_prefix}/install/lib/coralnpu_v2_sim_pybind.so")

  string(REPLACE ";" "|" _sim_patches_esc "${_ARG_MPACT_SIM_PATCHES}")
  string(REPLACE ";" "|" _riscv_patches_esc "${_ARG_MPACT_RISCV_PATCHES}")
  string(REPLACE ";" "|" _coral_patches_esc "${_ARG_CORALNPU_MPACT_PATCHES}")

  set(_byproducts "")
  set(_extra_cmake_args "")
  if(_ARG_OUT_SO_VAR)
    list(APPEND _byproducts "${_mpact_so}")
  endif()
  if(_ARG_PYBIND_SRC)
    list(APPEND _byproducts "${_pybind_so}")
    list(APPEND _extra_cmake_args
      "-DCOREINTNPU_PYBIND_SRC=${_ARG_PYBIND_SRC}"
      "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}"
    )
    if(NOT _ARG_OUT_SO_VAR)
      list(APPEND _extra_cmake_args "-DCOREINTNPU_MPACT_BUILD_SHARED=OFF")
    endif()
  endif()

  if(NOT TARGET coreintnpu_mpact_external)
    set(_cache_hit TRUE)
    if(NOT _byproducts)
      set(_cache_hit FALSE)
    endif()
    foreach(_bp IN LISTS _byproducts)
      if(NOT EXISTS "${_bp}")
        set(_cache_hit FALSE)
      endif()
    endforeach()

    if(_cache_hit)
      message(STATUS "[CoreIntNPU MPACT] Using cached install at ${_mpact_prefix}/install")
      add_custom_target(coreintnpu_mpact_external)
    else()
      # Build in a per-workspace binary dir so multiple checkouts sharing
      # COREINTNPU_DEPS_CACHE_DIR never collide on CMakeCache.txt SOURCE_DIR.
      ExternalProject_Add(coreintnpu_mpact_external
        SOURCE_DIR "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/mpact"
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/coreintnpu_mpact_build_${_fp_short}"
        INSTALL_DIR "${_mpact_prefix}/install"
        LIST_SEPARATOR "|"
        CMAKE_GENERATOR "Ninja"
        CMAKE_ARGS
          -DCMAKE_BUILD_TYPE=Release
          -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
          -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
          -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
          -DCOREINTNPU_DEPS_CACHE_DIR=${_ARG_CACHE_DIR}
          -DCOREINTNPU_MPACT_SIM_COMMIT=${_ARG_MPACT_SIM_COMMIT}
          -DCOREINTNPU_MPACT_RISCV_COMMIT=${_ARG_MPACT_RISCV_COMMIT}
          -DCOREINTNPU_CORALNPU_MPACT_COMMIT=${_ARG_CORALNPU_MPACT_COMMIT}
          -DCOREINTNPU_MPACT_SIM_PATCHES=${_sim_patches_esc}
          -DCOREINTNPU_MPACT_RISCV_PATCHES=${_riscv_patches_esc}
          -DCOREINTNPU_CORALNPU_MPACT_PATCHES=${_coral_patches_esc}
          ${_extra_cmake_args}
        BUILD_BYPRODUCTS ${_byproducts}
        USES_TERMINAL_BUILD TRUE
      )
    endif()
  endif()

  if(_ARG_OUT_SO_VAR)
    set(${_ARG_OUT_SO_VAR} "${_mpact_so}" PARENT_SCOPE)
  endif()
  if(_ARG_OUT_PYBIND_SO_VAR)
    set(${_ARG_OUT_PYBIND_SO_VAR} "${_pybind_so}" PARENT_SCOPE)
  endif()
endfunction()
