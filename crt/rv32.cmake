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

# Shared RV32 bare-metal ELF compilation rule mirroring crt/rv32.bzl.
# Host compiler flags are strictly isolated: this invokes the downloaded
# riscv32-unknown-elf-clang and riscv32-unknown-elf-ld directly.

include_guard(GLOBAL)
include(CMakeParseArguments)

# coreintnpu_add_rv32_elf(
#   NAME <target_name>
#   SRC <c_source_file>
#   [OUT <output_elf_filename>]
#   [HDRS <header1> ...]
#   [COPTS <flag1> ...]
#   [LDFLAGS <flag1> ...]
#   [DISPATCH]
#   [LINKER_SCRIPT <path_to_ld>]
#   [OUT_PATH_VAR <var_name>]
# )
function(coreintnpu_add_rv32_elf)
  set(_RV32_COPTS
    -march=rv32imf_zicsr_zifencei_zbb
    -mabi=ilp32
    -mcmodel=medany
    -ffreestanding
    -fno-builtin
    -Os
    -ffunction-sections
    -fdata-sections
  )
  set(_RV32_LDFLAGS
    --build-id=none
    -nostdlib
    -static
    --no-undefined
    --gc-sections
    --no-warn-rwx-segments
  )
  cmake_parse_arguments(
    _RULE
    "DISPATCH"
    "NAME;SRC;OUT;CRT_ARCHIVE;LINKER_SCRIPT;OUT_PATH_VAR"
    "HDRS;COPTS;LDFLAGS"
    ${ARGN}
  )

  if(NOT _RULE_NAME OR NOT _RULE_SRC)
    message(FATAL_ERROR "coreintnpu_add_rv32_elf requires NAME and SRC")
  endif()

  if(NOT _RULE_OUT)
    string(REGEX REPLACE "_elf$" "" _BASE_NAME "${_RULE_NAME}")
    set(_RULE_OUT "${_BASE_NAME}.elf")
  endif()

  if(NOT _RULE_LINKER_SCRIPT)
    set(_RULE_LINKER_SCRIPT "${CMAKE_BINARY_DIR}/crt/coreintnpu_tcm.ld")
  endif()

  if(IS_ABSOLUTE "${_RULE_SRC}")
    set(_SRC_ABS "${_RULE_SRC}")
  else()
    set(_SRC_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${_RULE_SRC}")
  endif()

  set(_HDRS_ABS "")
  foreach(_HDR IN LISTS _RULE_HDRS)
    if(IS_ABSOLUTE "${_HDR}")
      list(APPEND _HDRS_ABS "${_HDR}")
    else()
      list(APPEND _HDRS_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${_HDR}")
    endif()
  endforeach()

  set(_OBJ_FILE "${CMAKE_CURRENT_BINARY_DIR}/${_RULE_NAME}.o")
  set(_ELF_FILE "${CMAKE_CURRENT_BINARY_DIR}/${_RULE_OUT}")

  set(_RV32_CLANG "${RISCV_TOOLCHAIN_ROOT}/bin/riscv32-unknown-elf-clang")
  set(_RV32_LD "${RISCV_TOOLCHAIN_ROOT}/bin/riscv32-unknown-elf-ld")

  set(_COMPILE_ARGS
    "--gcc-toolchain=${RISCV_TOOLCHAIN_ROOT}"
    ${_RV32_COPTS}
    "-I${CMAKE_SOURCE_DIR}"
    ${_RULE_COPTS}
  )

  if(_RULE_CRT_ARCHIVE)
    set(_ARCHIVES "${_RULE_CRT_ARCHIVE}")
  else()
    set(_ARCHIVES "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_crt.a")
  endif()
  if(_RULE_DISPATCH)
    list(APPEND _COMPILE_ARGS "-I${CMAKE_SOURCE_DIR}/third_party/iree/runtime/src")
    list(PREPEND _ARCHIVES "${CMAKE_BINARY_DIR}/crt/libcoreintnpu_iree.a")
    list(APPEND _HDRS_ABS "${CMAKE_SOURCE_DIR}/third_party/iree/runtime/src/iree/hal/local/executable_library.h")
  endif()

  add_custom_command(
    OUTPUT "${_ELF_FILE}"
    COMMAND "${_RV32_CLANG}" ${_COMPILE_ARGS} -c "${_SRC_ABS}" -o "${_OBJ_FILE}"
    COMMAND "${_RV32_LD}" -o "${_ELF_FILE}" ${_RV32_LDFLAGS} ${_RULE_LDFLAGS}
      -T "${_RULE_LINKER_SCRIPT}" "${_OBJ_FILE}"
      --whole-archive ${_ARCHIVES} --no-whole-archive
    DEPENDS
      coreintnpu_crt_project
      ${_ARCHIVES}
      "${_RULE_LINKER_SCRIPT}"
      "${_SRC_ABS}"
      ${_HDRS_ABS}
    COMMENT "Building RV32 bare-metal ELF ${_RULE_OUT}"
    VERBATIM
  )

  add_custom_target("${_RULE_NAME}" ALL DEPENDS "${_ELF_FILE}")
  if(TARGET iree-test-deps)
    add_dependencies(iree-test-deps "${_RULE_NAME}")
  endif()

  if(_RULE_OUT_PATH_VAR)
    set(${_RULE_OUT_PATH_VAR} "${_ELF_FILE}" PARENT_SCOPE)
  endif()
endfunction()
