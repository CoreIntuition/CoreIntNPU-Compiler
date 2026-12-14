# Copyright 2026 Google LLC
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

  # MPACT is always required; Spike, Verilator and FPGA are opt-in. Prebuilt
  # MPACT/Spike/Verilator libraries come from CORALNPU_<NAME>_SIMULATOR_LIB or
  # bazel-bin and are built with Bazel if missing; FPGA is built from source.

  # Sets |var| to the library matching |glob|, building Bazel |target| first
  # if needed. A preset cache value for |var| wins if that file exists.
  function(coralnpu_find_bazel_simulator var name target glob)
    set(${var} "" CACHE FILEPATH "Path to the ${name} simulator library")
    if(${var} AND EXISTS "${${var}}")
      return()
    endif()
    foreach(_attempt RANGE 1)
      file(GLOB _found "${glob}")
      if(_found)
        list(GET _found 0 _found)
        set(${var} "${_found}" PARENT_SCOPE)
        return()
      endif()
      if(_attempt EQUAL 1)
        message(FATAL_ERROR "[CoralNPU Runtime] ${name} simulator library was built, but ${glob} does not exist.")
      endif()
      message(STATUS "[CoralNPU Runtime] ${name} simulator library not found. Building with Bazel (${target})...")
      execute_process(
        COMMAND sh -c "cd ${CMAKE_SOURCE_DIR} && export PWD=${CMAKE_SOURCE_DIR} && USE_BAZEL_VERSION=9.1.0 bazel build --config=dev ${target}"
        RESULT_VARIABLE _result
      )
      if(NOT _result EQUAL 0)
        message(FATAL_ERROR "[CoralNPU Runtime] Failed to build ${name} simulator library via Bazel.")
      endif()
    endforeach()
  endfunction()

  # MPACT (built purely via CMake unless user supplies CORALNPU_MPACT_SIMULATOR_LIB)
  set(CORALNPU_MPACT_SIMULATOR_LIB "" CACHE FILEPATH "Optional prebuilt MPACT simulator library")
  set(MPACT_CMAKE_LIB "${CMAKE_CURRENT_BINARY_DIR}/libcoralnpu_simulator_mpact.so")
  set(MPACT_RUNTIME_LIB "${CMAKE_BINARY_DIR}/runtime/sim/libcoralnpu_simulator_mpact.so")

  if(CORALNPU_MPACT_SIMULATOR_LIB AND EXISTS "${CORALNPU_MPACT_SIMULATOR_LIB}")
    add_custom_command(
      OUTPUT "${MPACT_CMAKE_LIB}" "${MPACT_RUNTIME_LIB}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
      COMMAND ${CMAKE_COMMAND} -E copy "${CORALNPU_MPACT_SIMULATOR_LIB}" "${MPACT_CMAKE_LIB}"
      COMMAND ${CMAKE_COMMAND} -E copy "${CORALNPU_MPACT_SIMULATOR_LIB}" "${MPACT_RUNTIME_LIB}"
      DEPENDS "${CORALNPU_MPACT_SIMULATOR_LIB}"
      COMMENT "Staging prebuilt libcoralnpu_simulator_mpact.so"
    )
  else()
    include("${CMAKE_SOURCE_DIR}/build_tools/cmake/third_party/FetchMPACT.cmake")
    coreintnpu_fetch_mpact(
      MPACT_SIM_COMMIT "de9982fbec0e116ccd4e9cd88f5dfddc7fcdebb3"
      MPACT_RISCV_COMMIT "3351913edacf2d1d0255190b00b9902a9552debe"
      CORALNPU_MPACT_COMMIT "0b9e64a0eaed694f77de9a4cf7580eeead8cdb44"
      MPACT_RISCV_PATCHES
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0001-round-vector-fp-to-int-converts.patch"
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0002-zvt-bf16-rounding.patch"
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0003-zvt-i16-matmul.patch"
        "${CMAKE_SOURCE_DIR}/mpact-riscv-0004-speed-up-emulation.patch"
      CORALNPU_MPACT_PATCHES
        "${CMAKE_SOURCE_DIR}/coralnpu-mpact-0001-vme-m4-decoder.patch"
        "${CMAKE_SOURCE_DIR}/coralnpu-mpact-0002-dma-core.patch"
      OUT_SO_VAR _BUILT_MPACT_SO
    )
    add_custom_command(
      OUTPUT "${MPACT_CMAKE_LIB}" "${MPACT_RUNTIME_LIB}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
      COMMAND ${CMAKE_COMMAND} -E copy "${_BUILT_MPACT_SO}" "${MPACT_CMAKE_LIB}"
      COMMAND ${CMAKE_COMMAND} -E copy "${_BUILT_MPACT_SO}" "${MPACT_RUNTIME_LIB}"
      DEPENDS coreintnpu_mpact_external "${_BUILT_MPACT_SO}"
      COMMENT "Staging CMake-built libcoralnpu_simulator_mpact.so"
    )
  endif()

  add_custom_target(coralnpu_simulator_mpact_staged ALL
    DEPENDS "${MPACT_CMAKE_LIB}" "${MPACT_RUNTIME_LIB}"
  )

  add_library(coralnpu_simulator_mpact_imported SHARED IMPORTED GLOBAL)
  set_target_properties(coralnpu_simulator_mpact_imported PROPERTIES
    IMPORTED_LOCATION "${MPACT_CMAKE_LIB}"
  )
  add_dependencies(coralnpu_simulator_mpact_imported coralnpu_simulator_mpact_staged)

  iree_cc_library(
    NAME
      simulator_mpact
    DEPS
      coralnpu_simulator_mpact_imported
    PUBLIC
  )

  # Spike, Verilator and FPGA are dlopen'd from LD_LIBRARY_PATH; place them in
  # ${CMAKE_BINARY_DIR}/runtime/sim.
  if(CORALNPU_ENABLE_SPIKE)
    set(CORALNPU_SPIKE_SIMULATOR_LIB "" CACHE FILEPATH "Optional prebuilt Spike simulator library")
    if(CORALNPU_SPIKE_SIMULATOR_LIB AND EXISTS "${CORALNPU_SPIKE_SIMULATOR_LIB}")
      configure_file("${CORALNPU_SPIKE_SIMULATOR_LIB}" "${CMAKE_BINARY_DIR}/runtime/sim/libcoralnpu_simulator_spike.so" COPYONLY)
    else()
      add_subdirectory(spike)
    endif()
  endif()

  if(CORALNPU_ENABLE_VERILATOR)
    # Verilator
    coralnpu_find_bazel_simulator(CORALNPU_VERILATOR_SIMULATOR_LIB Verilator
      "@coralnpu_hw//hw_sim:libcoralnpu_simulator_vme.so"
      "${CMAKE_SOURCE_DIR}/bazel-bin/external/*coralnpu_hw*/hw_sim/libcoralnpu_simulator_vme.so")
    configure_file("${CORALNPU_VERILATOR_SIMULATOR_LIB}" "${CMAKE_BINARY_DIR}/runtime/sim/libcoralnpu_simulator_vme.so" COPYONLY)
  endif()

  if(CORALNPU_ENABLE_FPGA)
    # FPGA
    find_package(PkgConfig QUIET)
    set(FPGA_INCLUDE_DIRS
      "${CMAKE_SOURCE_DIR}"
      "${CMAKE_SOURCE_DIR}/third_party/coralnpu"
      "${CMAKE_SOURCE_DIR}/third_party/coralnpu/sw/utils/nexus_loader"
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
        "${CMAKE_SOURCE_DIR}/third_party/coralnpu/sw/utils/nexus_loader/spi_master.cc"
      INCLUDES
        ${FPGA_INCLUDE_DIRS}
      COPTS
        "-fvisibility=default"
      DEPS
        ${FPGA_DEPS}
      PUBLIC
    )
    set_target_properties(
      coralnpu_runtime_sim_simulator_fpga
      PROPERTIES
        OUTPUT_NAME "coralnpu_simulator_fpga"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_custom_command(
      TARGET coralnpu_runtime_sim_simulator_fpga POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/runtime/sim"
      COMMAND ${CMAKE_COMMAND} -E copy
        "$<TARGET_FILE:coralnpu_runtime_sim_simulator_fpga>"
        "${CMAKE_BINARY_DIR}/runtime/sim/libcoralnpu_simulator_fpga.so"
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
      "${CMAKE_SOURCE_DIR}/third_party/coralnpu"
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
      coralnpu_runtime::driver::coralnpu
      coralnpu_runtime::driver::run_hooks
      coralnpu_runtime::sim::simulator
      iree::base
      iree::base::threading
      iree::hal::local::executable_library
      iree::hal::local::elf::elf_module
    PUBLIC
  )

endif()
