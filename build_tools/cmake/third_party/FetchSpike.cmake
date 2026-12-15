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

# Builds pinned riscv-isa-sim (Spike) with CoralNPU/CoreIntNPU patches into a
# shared cache prefix and exposes imported static library targets.

include(ExternalProject)
include(ProcessorCount)

function(coreintnpu_fetch_spike)
  cmake_parse_arguments(
    _ARG
    ""
    "CORALNPU_HW_DIR;CACHE_DIR;OUT_PREFIX_VAR"
    "EXTRA_PATCHES"
    ${ARGN}
  )

  if(NOT _ARG_CORALNPU_HW_DIR)
    get_filename_component(_ARG_CORALNPU_HW_DIR "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.." ABSOLUTE)
  endif()
  if(NOT _ARG_CACHE_DIR)
    if(DEFINED COREINTNPU_DEPS_CACHE_DIR)
      set(_ARG_CACHE_DIR "${COREINTNPU_DEPS_CACHE_DIR}")
    else()
      set(_ARG_CACHE_DIR "$ENV{HOME}/.cache/coreint-cmake-deps")
    endif()
  endif()

  set(_SPIKE_COMMIT "93a10ae685ac85bd3d8a62054f8f180a4f76fc82")
  set(_SPIKE_SHA256 "064f4c1f22005899fa5106b822bfdc7034ffc9babc2f5821771589047f028a66")
  set(_SPIKE_URL "https://github.com/riscv-software-src/riscv-isa-sim/archive/${_SPIKE_COMMIT}.tar.gz")

  set(_PATCH_DIR "${_ARG_CORALNPU_HW_DIR}/third_party/spike")
  set(_SPIKE_PATCHES
    "${_PATCH_DIR}/0001-Add-mpause.patch"
    "${_PATCH_DIR}/0002-Coral-Deviations.patch"
    "${_PATCH_DIR}/0003-Dump-GPRs-on-EBREAK.patch"
    "${_PATCH_DIR}/0004-Add-custom-CoralNPU-CSRs-and-update-MVENDORID-MARCHI.patch"
    "${_PATCH_DIR}/0005-Force-logging-in-vcompress.patch"
    "${_PATCH_DIR}/0006-Hardwire-misa-as-read-only-WARL.patch"
    "${_PATCH_DIR}/0007-Rename-yield-macro-avoid-boost-std-conflict.patch"
    "${_PATCH_DIR}/0008-Link-libstdc-explicitly-in-LIBS.patch"
    "${_PATCH_DIR}/0009-Fix-Zvt-and-CoralNPU-mstatus-alignment.patch"
    "${_PATCH_DIR}/0010-Add-Zvti16i32mm-support.patch"
    ${_ARG_EXTRA_PATCHES}
  )

  # Cache key based on commit, compiler, and patch contents.
  set(_fp "${_SPIKE_COMMIT}|${CMAKE_CXX_COMPILER}")
  foreach(_p IN LISTS _SPIKE_PATCHES)
    if(EXISTS "${_p}")
      file(SHA256 "${_p}" _ph)
      string(APPEND _fp "|${_ph}")
    else()
      message(FATAL_ERROR "[CoreIntNPU Spike] Patch file not found: ${_p}")
    endif()
  endforeach()
  string(SHA256 _fp_hash "${_fp}")
  string(SUBSTRING "${_fp_hash}" 0 12 _fp_short)

  set(_DL_DIR "${_ARG_CACHE_DIR}/downloads")
  file(MAKE_DIRECTORY "${_DL_DIR}")
  set(_ARCHIVE "${_DL_DIR}/riscv-isa-sim-${_SPIKE_COMMIT}.tar.gz")
  if(NOT EXISTS "${_ARCHIVE}")
    message(STATUS "[CoreIntNPU Spike] Downloading riscv-isa-sim-${_SPIKE_COMMIT}.tar.gz...")
    file(DOWNLOAD "${_SPIKE_URL}" "${_ARCHIVE}"
      EXPECTED_HASH "SHA256=${_SPIKE_SHA256}"
      SHOW_PROGRESS
      STATUS _st
    )
    list(GET _st 0 _code)
    if(NOT _code EQUAL 0)
      file(REMOVE "${_ARCHIVE}")
      message(FATAL_ERROR "[CoreIntNPU Spike] Failed to download Spike: ${_st}")
    endif()
  endif()

  set(_PREFIX "${_ARG_CACHE_DIR}/spike-${_fp_short}")
  set(_INSTALL_DIR "${_PREFIX}/install")
  set(_INCLUDE_DIR "${_INSTALL_DIR}/include")
  set(_LIB_DIR "${_INSTALL_DIR}/lib")
  file(MAKE_DIRECTORY "${_INCLUDE_DIR}" "${_LIB_DIR}")

  set(_LIB_RISCV "${_LIB_DIR}/libriscv.a")
  set(_LIB_SOFTFLOAT "${_LIB_DIR}/libsoftfloat.a")
  set(_LIB_FESVR "${_LIB_DIR}/libfesvr.a")
  set(_LIB_DISASM "${_LIB_DIR}/libdisasm.a")
  set(_LIB_FDT "${_LIB_DIR}/libfdt.a")

  ProcessorCount(_NPROC)
  if(_NPROC EQUAL 0)
    set(_NPROC 4)
  endif()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(_PATCH_SCRIPT "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/mpact/patch_and_prepare.py")

  if(NOT TARGET coreintnpu_spike_external)
    if(EXISTS "${_LIB_RISCV}" AND EXISTS "${_LIB_SOFTFLOAT}" AND EXISTS "${_LIB_FESVR}" AND EXISTS "${_LIB_DISASM}" AND EXISTS "${_LIB_FDT}")
      message(STATUS "[CoreIntNPU Spike] Using cached install at ${_INSTALL_DIR}")
      add_custom_target(coreintnpu_spike_external)
    else()
      ExternalProject_Add(coreintnpu_spike_external
        PREFIX "${_PREFIX}"
        URL "${_ARCHIVE}"
        URL_HASH "SHA256=${_SPIKE_SHA256}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_DIR "${_PREFIX}/source"
        STAMP_DIR "${_PREFIX}/stamp"
        BINARY_DIR "${_PREFIX}/build"
        INSTALL_DIR "${_INSTALL_DIR}"
        PATCH_COMMAND
          "${Python3_EXECUTABLE}" "${_PATCH_SCRIPT}"
            --src-dir "<SOURCE_DIR>"
            --patches ${_SPIKE_PATCHES}
        CONFIGURE_COMMAND
          ${CMAKE_COMMAND} -E env
            "CC=${CMAKE_C_COMPILER}"
            "CXX=${CMAKE_CXX_COMPILER}"
            "CFLAGS=-O3 -fPIC -w"
            "CXXFLAGS=-O3 -std=c++20 -fPIC -w"
          "<SOURCE_DIR>/configure"
            "--prefix=<INSTALL_DIR>"
            "--enable-commitlog"
            "--with-isa=rv32imf_zve32f_zvl128b_zicsr_zifencei_zbb_zicclsm_zfbfmin_zvfbfmin_zvfbfwma_zvfbfa_zvt16t_zvti8i32mm_zvti16i32mm_zvtbf16fmm_zvtfmm"
        BUILD_COMMAND
          make -j${_NPROC}
        INSTALL_COMMAND
          sh -c "make install && cp lib*.a '${_LIB_DIR}/'"
        BUILD_BYPRODUCTS
          "${_LIB_RISCV}"
          "${_LIB_SOFTFLOAT}"
          "${_LIB_FESVR}"
          "${_LIB_DISASM}"
          "${_LIB_FDT}"
        USES_TERMINAL_BUILD TRUE
      )
    endif()
  endif()

  foreach(_pair
      "spike_riscv;${_LIB_RISCV}"
      "spike_softfloat;${_LIB_SOFTFLOAT}"
      "spike_fesvr;${_LIB_FESVR}"
      "spike_disasm;${_LIB_DISASM}"
      "spike_fdt;${_LIB_FDT}")
    list(GET _pair 0 _name)
    list(GET _pair 1 _libpath)
    if(NOT TARGET "coreintnpu::${_name}")
      add_library("coreintnpu::${_name}" STATIC IMPORTED GLOBAL)
      set_target_properties("coreintnpu::${_name}" PROPERTIES
        IMPORTED_LOCATION "${_libpath}"
        INTERFACE_INCLUDE_DIRECTORIES "${_INCLUDE_DIR}"
      )
      add_dependencies("coreintnpu::${_name}" coreintnpu_spike_external)
    endif()
  endforeach()

  if(NOT TARGET coreintnpu::spike)
    add_library(coreintnpu::spike INTERFACE IMPORTED GLOBAL)
    set_target_properties(coreintnpu::spike PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES
        "coreintnpu::spike_riscv;coreintnpu::spike_disasm;coreintnpu::spike_softfloat;coreintnpu::spike_fesvr;coreintnpu::spike_fdt;dl;pthread"
    )
    add_dependencies(coreintnpu::spike coreintnpu_spike_external)
  endif()

  set(COREINTNPU_SPIKE_INCLUDE_DIR "${_INCLUDE_DIR}" CACHE PATH "Spike include dir" FORCE)
  if(_ARG_OUT_PREFIX_VAR)
    set(${_ARG_OUT_PREFIX_VAR} "${_INSTALL_DIR}" PARENT_SCOPE)
  endif()
endfunction()
