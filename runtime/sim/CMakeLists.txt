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

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")

  # MPACT is always built purely via CMake (or supplied via COREINTNPU_MPACT_SIMULATOR_LIB);
  # Spike, Verilator and FPGA are opt-in and built/located purely via CMake (zero Bazel).

  # MPACT (built purely via CMake unless user supplies COREINTNPU_MPACT_SIMULATOR_LIB)
  set(COREINTNPU_MPACT_SIMULATOR_LIB "" CACHE FILEPATH "Optional prebuilt MPACT simulator library")
  set(MPACT_CMAKE_LIB "${CMAKE_CURRENT_BINARY_DIR}/libcoreintnpu_simulator_mpact.so")
  set(MPACT_RUNTIME_LIB "${CMAKE_BINARY_DIR}/runtime/sim/libcoreintnpu_simulator_mpact.so")

  if(COREINTNPU_MPACT_SIMULATOR_LIB AND EXISTS "${COREINTNPU_MPACT_SIMULATOR_LIB}")
    add_custom_command(
      OUTPUT "${MPACT_CMAKE_LIB}" "${MPACT_RUNTIME_LIB}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
      COMMAND ${CMAKE_COMMAND} -E copy "${COREINTNPU_MPACT_SIMULATOR_LIB}" "${MPACT_CMAKE_LIB}"
      COMMAND ${CMAKE_COMMAND} -E copy "${COREINTNPU_MPACT_SIMULATOR_LIB}" "${MPACT_RUNTIME_LIB}"
      DEPENDS "${COREINTNPU_MPACT_SIMULATOR_LIB}"
      COMMENT "Staging prebuilt libcoreintnpu_simulator_mpact.so"
    )
  else()
    include("${CMAKE_SOURCE_DIR}/third_party/coreintnpu/cmake/third_party/FetchMPACT.cmake")
    coreintnpu_fetch_mpact(
      MPACT_SIM_COMMIT "de9982fbec0e116ccd4e9cd88f5dfddc7fcdebb3"
      MPACT_RISCV_COMMIT "3351913edacf2d1d0255190b00b9902a9552debe"
      MPACT_RISCV_PATCHES
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0001-round-vector-fp-to-int-converts.patch"
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0002-zvt-bf16-rounding.patch"
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0003-zvt-i16-matmul.patch"
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0004-speed-up-emulation.patch"
      COREINTNPU_MPACT_PATCHES
        "${CMAKE_SOURCE_DIR}/coreintnpu-mpact-0001-vme-m4-and-dma.patch"
      OUT_SO_VAR _BUILT_MPACT_SO
    )
    add_custom_command(
      OUTPUT "${MPACT_CMAKE_LIB}" "${MPACT_RUNTIME_LIB}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
      COMMAND ${CMAKE_COMMAND} -E copy "${_BUILT_MPACT_SO}" "${MPACT_CMAKE_LIB}"
      COMMAND ${CMAKE_COMMAND} -E copy "${_BUILT_MPACT_SO}" "${MPACT_RUNTIME_LIB}"
      DEPENDS coreintnpu_mpact_external "${_BUILT_MPACT_SO}"
      COMMENT "Staging CMake-built libcoreintnpu_simulator_mpact.so"
    )
  endif()

  add_custom_target(coreintnpu_simulator_mpact_staged ALL
    DEPENDS "${MPACT_CMAKE_LIB}" "${MPACT_RUNTIME_LIB}"
  )

  add_library(coreintnpu_simulator_mpact_imported SHARED IMPORTED GLOBAL)
  set_target_properties(coreintnpu_simulator_mpact_imported PROPERTIES
    IMPORTED_LOCATION "${MPACT_CMAKE_LIB}"
  )
  add_dependencies(coreintnpu_simulator_mpact_imported coreintnpu_simulator_mpact_staged)

  iree_cc_library(
    NAME
      simulator_mpact
    DEPS
      coreintnpu_simulator_mpact_imported
    PUBLIC
  )

  # Spike, Verilator and FPGA are dlopen'd from LD_LIBRARY_PATH; place them in
  # ${CMAKE_BINARY_DIR}/runtime/sim.
  if(COREINTNPU_ENABLE_SPIKE)
    set(COREINTNPU_SPIKE_SIMULATOR_LIB "" CACHE FILEPATH "Optional prebuilt Spike simulator library")
    if(COREINTNPU_SPIKE_SIMULATOR_LIB AND EXISTS "${COREINTNPU_SPIKE_SIMULATOR_LIB}")
      configure_file("${COREINTNPU_SPIKE_SIMULATOR_LIB}" "${CMAKE_BINARY_DIR}/runtime/sim/libcoreintnpu_simulator_spike.so" COPYONLY)
    else()
      add_subdirectory(spike)
    endif()
  endif()

  if(COREINTNPU_ENABLE_VERILATOR)
    # Verilator RTL simulator built by CoreIntNPU CMake (hw_sim/libcoreintnpu_simulator_vme.so).
    set(COREINTNPU_VERILATOR_SIMULATOR_LIB "" CACHE FILEPATH
        "Path to CMake-built libcoreintnpu_simulator_vme.so from CoreIntNPU")
    if(NOT COREINTNPU_VERILATOR_SIMULATOR_LIB OR NOT EXISTS "${COREINTNPU_VERILATOR_SIMULATOR_LIB}")
      foreach(_cand
          "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/build/dev/hw_sim/libcoreintnpu_simulator_vme.so"
          "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/build/ci/hw_sim/libcoreintnpu_simulator_vme.so"
          "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/build/release/hw_sim/libcoreintnpu_simulator_vme.so")
        if(EXISTS "${_cand}")
          set(COREINTNPU_VERILATOR_SIMULATOR_LIB "${_cand}" CACHE FILEPATH
              "Path to CMake-built libcoreintnpu_simulator_vme.so from CoreIntNPU" FORCE)
          break()
        endif()
      endforeach()
    endif()

    set(_STAGED_VME_SO "${CMAKE_BINARY_DIR}/runtime/sim/libcoreintnpu_simulator_vme.so")
    if(COREINTNPU_VERILATOR_SIMULATOR_LIB AND EXISTS "${COREINTNPU_VERILATOR_SIMULATOR_LIB}")
      add_custom_command(
        OUTPUT "${_STAGED_VME_SO}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${COREINTNPU_VERILATOR_SIMULATOR_LIB}"
          "${_STAGED_VME_SO}"
        DEPENDS "${COREINTNPU_VERILATOR_SIMULATOR_LIB}"
        COMMENT "[CoreIntNPU Runtime] Staging prebuilt libcoreintnpu_simulator_vme.so"
      )
    else()
      set(_COREINTNPU_HW_DIR "${CMAKE_SOURCE_DIR}/third_party/coreintnpu")
      if(NOT EXISTS "${_COREINTNPU_HW_DIR}/CMakeLists.txt")
        message(FATAL_ERROR
          "[CoreIntNPU Runtime] COREINTNPU_ENABLE_VERILATOR=ON requires either "
          "-DCOREINTNPU_VERILATOR_SIMULATOR_LIB=/path/to/libcoreintnpu_simulator_vme.so "
          "or initialized third_party/coreintnpu submodule.")
      endif()

      if(DEFINED COREINTNPU_DEPS_CACHE_DIR AND NOT "${COREINTNPU_DEPS_CACHE_DIR}" STREQUAL "")
        set(_VME_CACHE_ROOT "${COREINTNPU_DEPS_CACHE_DIR}")
      else()
        set(_VME_CACHE_ROOT "$ENV{HOME}/.cache/coreint-cmake-deps")
      endif()

      execute_process(
        COMMAND git -C "${_COREINTNPU_HW_DIR}" rev-parse HEAD
        OUTPUT_VARIABLE _vme_hw_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _vme_git_rc
        ERROR_QUIET
      )
      execute_process(
        COMMAND git -C "${_COREINTNPU_HW_DIR}" status --porcelain --untracked-files=no
        OUTPUT_VARIABLE _vme_hw_dirty
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _vme_status_rc
        ERROR_QUIET
      )
      set(_vme_can_cache FALSE)
      if(_vme_git_rc EQUAL 0 AND _vme_status_rc EQUAL 0 AND NOT "${_vme_hw_head}" STREQUAL "" AND "${_vme_hw_dirty}" STREQUAL "")
        set(_vme_can_cache TRUE)
      endif()

      string(SHA256 _vme_fp_hash "coreintnpu-vme=${_vme_hw_head}|${CMAKE_CXX_COMPILER}")
      string(SUBSTRING "${_vme_fp_hash}" 0 12 _vme_fp_short)
      set(_VME_CACHE_DIR "${_VME_CACHE_ROOT}/vme-${_vme_fp_short}")
      set(_VME_CACHE_SO "${_VME_CACHE_DIR}/libcoreintnpu_simulator_vme.so")

      if(_vme_can_cache AND EXISTS "${_VME_CACHE_SO}")
        message(STATUS "[CoreIntNPU Verilator] Using cached libcoreintnpu_simulator_vme.so at ${_VME_CACHE_SO}")
        add_custom_command(
          OUTPUT "${_STAGED_VME_SO}"
          COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_VME_CACHE_SO}"
            "${_STAGED_VME_SO}"
          DEPENDS "${_VME_CACHE_SO}"
          COMMENT "[CoreIntNPU Runtime] Staging cached libcoreintnpu_simulator_vme.so"
        )
      else()
        include(ExternalProject)
        set(_VME_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/coreintnpu_vme_build")
        set(_BUILT_VME_SO "${_VME_BUILD_DIR}/hw_sim/libcoreintnpu_simulator_vme.so")
        if(_vme_can_cache)
          set(_VME_INSTALL_CMD
            sh -c "mkdir -p '${_VME_CACHE_DIR}' && cp '${_BUILT_VME_SO}' '${_VME_CACHE_SO}.tmp' && mv -f '${_VME_CACHE_SO}.tmp' '${_VME_CACHE_SO}'"
          )
        else()
          set(_VME_INSTALL_CMD ${CMAKE_COMMAND} -E true)
        endif()
        ExternalProject_Add(coreintnpu_verilator_vme_external
          SOURCE_DIR "${_COREINTNPU_HW_DIR}"
          BINARY_DIR "${_VME_BUILD_DIR}"
          CMAKE_GENERATOR "Ninja"
          CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=RelWithDebInfo
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -DCOREINTNPU_DEPS_CACHE_DIR=${_VME_CACHE_ROOT}
            -DCOREINTNPU_BUILD_TESTS=OFF
            -DCOREINTNPU_ENABLE_VERILATOR=ON
            -DCOREINTNPU_ENABLE_CHISEL=ON
            -DCOREINTNPU_ENABLE_SIMULATORS=OFF
            -DCOREINTNPU_ENABLE_COCOTB=OFF
          BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target coreintnpu_simulator_vme
          INSTALL_COMMAND ${_VME_INSTALL_CMD}
          BUILD_BYPRODUCTS "${_BUILT_VME_SO}"
          USES_TERMINAL_BUILD TRUE
        )
        add_custom_command(
          OUTPUT "${_STAGED_VME_SO}"
          COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_BUILT_VME_SO}"
            "${_STAGED_VME_SO}"
          DEPENDS coreintnpu_verilator_vme_external "${_BUILT_VME_SO}"
          COMMENT "[CoreIntNPU Runtime] Staging CMake-built libcoreintnpu_simulator_vme.so"
        )
      endif()
    endif()
    add_custom_target(coreintnpu_simulator_vme_staged ALL DEPENDS "${_STAGED_VME_SO}")
  endif()

  if(COREINTNPU_ENABLE_FPGA)
    # FPGA
    find_package(PkgConfig QUIET)
    set(FPGA_INCLUDE_DIRS
      "${CMAKE_SOURCE_DIR}"
      "${CMAKE_SOURCE_DIR}/third_party/coreintnpu"
      "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/sw/utils/nexus_loader"
    )
    set(FPGA_DEPS "")
    if(PKG_CONFIG_FOUND)
      pkg_check_modules(LIBFTDI1 QUIET libftdi1)
      pkg_check_modules(LIBUSB1 QUIET libusb-1.0)
    endif()

    if(LIBFTDI1_FOUND)
      list(APPEND FPGA_INCLUDE_DIRS ${LIBFTDI1_INCLUDE_DIRS})
      list(APPEND FPGA_DEPS ${LIBFTDI1_LIBRARIES})
    else()
      list(APPEND FPGA_INCLUDE_DIRS "/usr/include/libftdi1")
      list(APPEND FPGA_DEPS "ftdi1")
    endif()

    if(LIBUSB1_FOUND)
      list(APPEND FPGA_INCLUDE_DIRS ${LIBUSB1_INCLUDE_DIRS})
      list(APPEND FPGA_DEPS ${LIBUSB1_LIBRARIES})
    else()
      list(APPEND FPGA_INCLUDE_DIRS "/usr/include/libusb-1.0")
      list(APPEND FPGA_DEPS "usb-1.0")
    endif()
    list(REMOVE_DUPLICATES FPGA_INCLUDE_DIRS)
    list(REMOVE_DUPLICATES FPGA_DEPS)

    iree_cc_library(
      SHARED
      NAME
        simulator_fpga
      SRCS
        "fpga/fpga_simulator.cpp"
        "fpga/ftdi_simulator.cpp"
        "${CMAKE_SOURCE_DIR}/third_party/coreintnpu/sw/utils/nexus_loader/spi_master.cc"
      INCLUDES
        ${FPGA_INCLUDE_DIRS}
      COPTS
        "-fvisibility=default"
      DEPS
        ${FPGA_DEPS}
      PUBLIC
    )
    set_target_properties(
      coreintnpu_runtime_sim_simulator_fpga
      PROPERTIES
        OUTPUT_NAME "coreintnpu_simulator_fpga"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_custom_command(
      TARGET coreintnpu_runtime_sim_simulator_fpga POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
      COMMAND ${CMAKE_COMMAND} -E copy
        "$<TARGET_FILE:coreintnpu_runtime_sim_simulator_fpga>"
        "${CMAKE_BINARY_DIR}/runtime/sim/libcoreintnpu_simulator_fpga.so"
    )
  endif()

  iree_cc_library(
    NAME
      simulator
    HDRS
      "simulator_api.h"
    SRCS
      "simulator.cpp"
    INCLUDES
      "${CMAKE_SOURCE_DIR}"
      "${CMAKE_SOURCE_DIR}/third_party/coreintnpu"
    PUBLIC
  )

  iree_cc_library(
    NAME
      simulation
    HDRS
      "simulator_backend.h"
      "simulator_elf_loader.h"
      "simulator_inline.h"
    SRCS
      "simulator_backend.c"
      "simulator_elf_loader.c"
      "simulator_inline.c"
    INCLUDES
      "${CMAKE_SOURCE_DIR}"
    DEPS
      coreintnpu_runtime::driver::coreintnpu
      coreintnpu_runtime::driver::run_hooks
      coreintnpu_runtime::sim::simulator
      iree::base
      iree::base::threading
      iree::hal::local::executable_library
      iree::hal::local::elf::elf_module
    PUBLIC
  )

endif()
