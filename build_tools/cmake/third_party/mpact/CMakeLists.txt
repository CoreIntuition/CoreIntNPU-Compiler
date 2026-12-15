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

# Standalone CMake build for mpact-sim + mpact-riscv + coralnpu-mpact.
# Produces:
#   - libcoralnpu_simulator_mpact.so (ABI-isolated via simulator.lds)
#   - coreintnpu_coralnpu_mpact_lib  (static library for CoreIntNPU sw/coralnpu_sim)

cmake_minimum_required(VERSION 3.26)
project(CoreIntNPU_MPACT LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(Java COMPONENTS Runtime REQUIRED)
find_package(Threads REQUIRED)
include(FetchContent)

# --- Configurable version pins & patches ---
set(COREINTNPU_DEPS_CACHE_DIR "$ENV{HOME}/.cache/coreint-cmake-deps" CACHE PATH
    "Shared cache directory for downloaded CMake dependencies")
set(COREINTNPU_MPACT_SIM_COMMIT "de9982fbec0e116ccd4e9cd88f5dfddc7fcdebb3" CACHE STRING
    "Pinned google/mpact-sim commit")
set(COREINTNPU_MPACT_RISCV_COMMIT "3351913edacf2d1d0255190b00b9902a9552debe" CACHE STRING
    "Pinned google/mpact-riscv commit")
set(COREINTNPU_CORALNPU_MPACT_COMMIT "0b9e64a0eaed694f77de9a4cf7580eeead8cdb44" CACHE STRING
    "Pinned google-coral/coralnpu-mpact commit")

set(COREINTNPU_MPACT_SIM_PATCHES "" CACHE STRING
    "Semicolon-separated patch files for mpact-sim")
set(COREINTNPU_MPACT_RISCV_PATCHES "" CACHE STRING
    "Semicolon-separated patch files for mpact-riscv")
set(COREINTNPU_CORALNPU_MPACT_PATCHES "" CACHE STRING
    "Semicolon-separated patch files for coralnpu-mpact")

option(COREINTNPU_MPACT_BUILD_SHARED "Build libcoralnpu_simulator_mpact.so" ON)

# Keep downloaded source archives in the shared cache directory.
set(FETCHCONTENT_BASE_DIR "${CMAKE_BINARY_DIR}/_deps")
set(_DL_DIR "${COREINTNPU_DEPS_CACHE_DIR}/downloads")
file(MAKE_DIRECTORY "${_DL_DIR}")

# Helper to download an archive once into shared cache dir.
function(_coreintnpu_download_cached url filename sha256 out_var)
  set(_dest "${_DL_DIR}/${filename}")
  if(NOT EXISTS "${_dest}")
    message(STATUS "[CoreIntNPU MPACT] Downloading ${filename}...")
    if(sha256)
      file(DOWNLOAD "${url}" "${_dest}"
        EXPECTED_HASH "SHA256=${sha256}"
        SHOW_PROGRESS
        STATUS _st
      )
    else()
      file(DOWNLOAD "${url}" "${_dest}"
        SHOW_PROGRESS
        STATUS _st
      )
    endif()
    list(GET _st 0 _code)
    if(NOT _code EQUAL 0)
      file(REMOVE "${_dest}")
      message(FATAL_ERROR "[CoreIntNPU MPACT] Failed to download ${url}: ${_st}")
    endif()
  endif()
  set(${out_var} "${_dest}" PARENT_SCOPE)
endfunction()

# --- 1. Core C++ dependencies: Abseil, RE2, Protobuf, ELFIO, linenoise, ANTLR4 ---
_coreintnpu_download_cached(
  "https://github.com/abseil/abseil-cpp/releases/download/20250814.1/abseil-cpp-20250814.1.tar.gz"
  "abseil-cpp-20250814.1.tar.gz" "1692f77d1739bacf3f94337188b78583cf09bab7e420d2dc6c5605a4f86785a1" _ABSL_ARCHIVE)
_coreintnpu_download_cached(
  "https://github.com/google/re2/releases/download/2024-07-02/re2-2024-07-02.tar.gz"
  "re2-2024-07-02.tar.gz" "eb2df807c781601c14a260a507a5bb4509be1ee626024cb45acbd57cb9d4032b" _RE2_ARCHIVE)
_coreintnpu_download_cached(
  "https://github.com/protocolbuffers/protobuf/releases/download/v33.4/protobuf-33.4.tar.gz"
  "protobuf-33.4.tar.gz" "bc670a4e34992c175137ddda24e76562bb928f849d712a0e3c2fb2e19249bea1" _PROTOBUF_ARCHIVE)
_coreintnpu_download_cached(
  "https://github.com/serge1/ELFIO/releases/download/Release_3.12/elfio-3.12.tar.gz"
  "elfio-3.12.tar.gz" "caf49f3bf55a9c99c98ebea4b05c79281875783802e892729eea0415505f68c4" _ELFIO_ARCHIVE)
_coreintnpu_download_cached(
  "https://github.com/antirez/linenoise/archive/refs/tags/2.0.tar.gz"
  "linenoise-2.0.tar.gz" "97ad7d4041e11d7fa395819fd773c1892dea89e5292342378a8345692ce89c29" _LINENOISE_ARCHIVE)
_coreintnpu_download_cached(
  "https://www.antlr.org/download/antlr-4.13.1-complete.jar"
  "antlr-4.13.1-complete.jar" "bc13a9c57a8dd7d5196888211e5ede657cb64a3ce968608697e4f668251a8487" COREINTNPU_ANTLR4_JAR)
_coreintnpu_download_cached(
  "https://www.antlr.org/download/antlr4-cpp-runtime-4.13.1-source.zip"
  "antlr4-cpp-runtime-4.13.1-source.zip" "d350e09917a633b738c68e1d6dc7d7710e91f4d6543e154a78bb964cfd8eb4de" _ANTLR4_CPP_ARCHIVE)

# MPACT repos (with pinned SHA256 verification for known commits)
set(_MPACT_SIM_SHA256 "${COREINTNPU_MPACT_SIM_SHA256}")
if("${_MPACT_SIM_SHA256}" STREQUAL "")
  if("${COREINTNPU_MPACT_SIM_COMMIT}" STREQUAL "11dfe5a8e841358b41e012bab1fc2fe18a229728")
    set(_MPACT_SIM_SHA256 "ec4485fecba6960c14419c7d2fe9e7b6bf837da5727f3ba57d6e886854c9beb0")
  elseif("${COREINTNPU_MPACT_SIM_COMMIT}" STREQUAL "de9982fbec0e116ccd4e9cd88f5dfddc7fcdebb3")
    set(_MPACT_SIM_SHA256 "e26321848f9dc93a1929351ad853b3be56087c78fe04b9fa2b1bf3e3e8b45c3e")
  endif()
endif()
set(_MPACT_RISCV_SHA256 "${COREINTNPU_MPACT_RISCV_SHA256}")
if("${_MPACT_RISCV_SHA256}" STREQUAL "")
  if("${COREINTNPU_MPACT_RISCV_COMMIT}" STREQUAL "3351913edacf2d1d0255190b00b9902a9552debe")
    set(_MPACT_RISCV_SHA256 "52e3850c52439f8aa314265878ab12372416189bb2ce594d4259123efe087f80")
  endif()
endif()
set(_CORALNPU_MPACT_SHA256 "${COREINTNPU_CORALNPU_MPACT_SHA256}")
if("${_CORALNPU_MPACT_SHA256}" STREQUAL "")
  if("${COREINTNPU_CORALNPU_MPACT_COMMIT}" STREQUAL "0b9e64a0eaed694f77de9a4cf7580eeead8cdb44")
    set(_CORALNPU_MPACT_SHA256 "1d0ea7118e69d7626fb4f97884e58ed67e7a7760902fc127b5b997f40372e811")
  elseif("${COREINTNPU_CORALNPU_MPACT_COMMIT}" STREQUAL "c78da7a8511dd2e1578673a548fbe6ab40558e4a")
    set(_CORALNPU_MPACT_SHA256 "6fb7e70498324441305ad1ca33c287c147227a191ca4f9b5baf2d50a46519d79")
  endif()
endif()

_coreintnpu_download_cached(
  "https://github.com/google/mpact-sim/archive/${COREINTNPU_MPACT_SIM_COMMIT}.tar.gz"
  "mpact-sim-${COREINTNPU_MPACT_SIM_COMMIT}.tar.gz" "${_MPACT_SIM_SHA256}" _MPACT_SIM_ARCHIVE)
_coreintnpu_download_cached(
  "https://github.com/google/mpact-riscv/archive/${COREINTNPU_MPACT_RISCV_COMMIT}.tar.gz"
  "mpact-riscv-${COREINTNPU_MPACT_RISCV_COMMIT}.tar.gz" "${_MPACT_RISCV_SHA256}" _MPACT_RISCV_ARCHIVE)
_coreintnpu_download_cached(
  "https://github.com/google-coral/coralnpu-mpact/archive/${COREINTNPU_CORALNPU_MPACT_COMMIT}.tar.gz"
  "coralnpu-mpact-${COREINTNPU_CORALNPU_MPACT_COMMIT}.tar.gz" "${_CORALNPU_MPACT_SHA256}" _CORALNPU_MPACT_ARCHIVE)

# Abseil
set(ABSL_PROPAGATE_CXX_STD ON CACHE BOOL "" FORCE)
set(ABSL_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ABSL_USE_GOOGLETEST_HEAD OFF CACHE BOOL "" FORCE)
set(ABSL_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(absl URL "${_ABSL_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(absl)

# RE2
set(RE2_BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(re2 URL "${_RE2_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(re2)

# Protobuf (reuse FetchContent absl targets)
set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(protobuf_BUILD_CONFORMANCE OFF CACHE BOOL "" FORCE)
set(protobuf_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(protobuf_BUILD_PROTOC_BINARIES ON CACHE BOOL "" FORCE)
set(protobuf_INSTALL OFF CACHE BOOL "" FORCE)
set(protobuf_ABSL_PROVIDER "package" CACHE STRING "" FORCE)
# Tell protobuf's find_package(absl) that absl targets are already defined.
set(absl_FOUND TRUE CACHE BOOL "" FORCE)
FetchContent_Declare(protobuf URL "${_PROTOBUF_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(protobuf)

# ELFIO (header-only)
FetchContent_Declare(elfio URL "${_ELFIO_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Populate(elfio)

# linenoise (for mpact-riscv debug_command_shell)
FetchContent_Declare(linenoise URL "${_LINENOISE_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Populate(linenoise)
add_library(coreintnpu_linenoise STATIC "${linenoise_SOURCE_DIR}/linenoise.c")
target_include_directories(coreintnpu_linenoise PUBLIC "${linenoise_SOURCE_DIR}")
target_compile_options(coreintnpu_linenoise PRIVATE -O3 -w)

# ANTLR4 C++ runtime (extracted into antlr4-runtime/ matching mpact-sim BUILD.antlr4)
set(_ANTLR4_EXTRACT_DIR "${CMAKE_BINARY_DIR}/_deps/antlr4_runtime_root")
if(NOT EXISTS "${_ANTLR4_EXTRACT_DIR}/antlr4-runtime/antlr4-runtime.h")
  file(MAKE_DIRECTORY "${_ANTLR4_EXTRACT_DIR}/_raw")
  file(ARCHIVE_EXTRACT INPUT "${_ANTLR4_CPP_ARCHIVE}" DESTINATION "${_ANTLR4_EXTRACT_DIR}/_raw")
  file(COPY "${_ANTLR4_EXTRACT_DIR}/_raw/runtime/src/" DESTINATION "${_ANTLR4_EXTRACT_DIR}/antlr4-runtime")
endif()
file(GLOB_RECURSE _ANTLR4_SRCS "${_ANTLR4_EXTRACT_DIR}/antlr4-runtime/*.cpp")
add_library(coreintnpu_antlr4_runtime STATIC ${_ANTLR4_SRCS})
target_include_directories(coreintnpu_antlr4_runtime PUBLIC
  "${_ANTLR4_EXTRACT_DIR}"
  "${_ANTLR4_EXTRACT_DIR}/antlr4-runtime"
)
target_compile_options(coreintnpu_antlr4_runtime PRIVATE -fexceptions -w)

# --- 2. Extract and patch mpact-sim, mpact-riscv, coralnpu-mpact ---
FetchContent_Declare(mpact_sim URL "${_MPACT_SIM_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Populate(mpact_sim)

FetchContent_Declare(mpact_riscv URL "${_MPACT_RISCV_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Populate(mpact_riscv)

FetchContent_Declare(coralnpu_mpact URL "${_CORALNPU_MPACT_ARCHIVE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Populate(coralnpu_mpact)

function(_coreintnpu_prepare_tree src_dir patches rewrite_isa)
  set(_cmd "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/patch_and_prepare.py" --src-dir "${src_dir}")
  if(rewrite_isa)
    list(APPEND _cmd --rewrite-coralnpu-mpact-isa)
  endif()
  if(patches)
    list(APPEND _cmd --patches ${patches})
  endif()
  execute_process(COMMAND ${_cmd} RESULT_VARIABLE _rc)
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "[CoreIntNPU MPACT] Failed to patch/prepare ${src_dir}")
  endif()
endfunction()

_coreintnpu_prepare_tree("${mpact_sim_SOURCE_DIR}" "${COREINTNPU_MPACT_SIM_PATCHES}" FALSE)
_coreintnpu_prepare_tree("${mpact_riscv_SOURCE_DIR}" "${COREINTNPU_MPACT_RISCV_PATCHES}" FALSE)
_coreintnpu_prepare_tree("${coralnpu_mpact_SOURCE_DIR}" "${COREINTNPU_CORALNPU_MPACT_PATCHES}" TRUE)

# --- 3. Build MPACT decoder_gen & bin_format_gen host tools ---
include("${CMAKE_CURRENT_LIST_DIR}/mpact_codegen.cmake")

set(_DECODER_GEN_DIR "${CMAKE_BINARY_DIR}/gen/mpact/sim/decoder")
set(_DECODER_SRC "${mpact_sim_SOURCE_DIR}/mpact/sim/decoder")

coreintnpu_antlr4_cpp(
  NAME coreintnpu_antlr_isa
  GRAMMAR "${_DECODER_SRC}/InstructionSet.g4"
  OUT_DIR "${_DECODER_GEN_DIR}"
  PREFIX "InstructionSet"
  NAMESPACES sim machine_description instruction_set generated
  LISTENER
)

coreintnpu_antlr4_cpp(
  NAME coreintnpu_antlr_bin_format
  GRAMMAR "${_DECODER_SRC}/BinFormat.g4"
  OUT_DIR "${_DECODER_GEN_DIR}"
  PREFIX "BinFormat"
  NAMESPACES mpact sim decoder bin_format generated
  LISTENER
)

add_library(coreintnpu_mpact_decoder_common STATIC
  "${_DECODER_SRC}/decoder_error_listener.cc"
  "${_DECODER_SRC}/format_name.cc"
)
target_include_directories(coreintnpu_mpact_decoder_common PUBLIC "${mpact_sim_SOURCE_DIR}")
target_link_libraries(coreintnpu_mpact_decoder_common PUBLIC
  coreintnpu_antlr4_runtime
  absl::log
  absl::strings
)
target_compile_options(coreintnpu_mpact_decoder_common PRIVATE -fexceptions -w)

add_executable(coreintnpu_mpact_decoder_gen
  "${_DECODER_SRC}/bundle.cc"
  "${_DECODER_SRC}/instruction.cc"
  "${_DECODER_SRC}/instruction_set.cc"
  "${_DECODER_SRC}/instruction_set_visitor.cc"
  "${_DECODER_SRC}/opcode.cc"
  "${_DECODER_SRC}/resource.cc"
  "${_DECODER_SRC}/slot.cc"
  "${_DECODER_SRC}/template_expression.cc"
  "${_DECODER_SRC}/decoder_gen_main.cc"
)
target_include_directories(coreintnpu_mpact_decoder_gen PRIVATE
  "${mpact_sim_SOURCE_DIR}"
  "${CMAKE_BINARY_DIR}/gen"
)
target_link_libraries(coreintnpu_mpact_decoder_gen PRIVATE
  coreintnpu_antlr_isa
  coreintnpu_mpact_decoder_common
  re2::re2
  absl::base
  absl::btree
  absl::flat_hash_map
  absl::flat_hash_set
  absl::flags
  absl::flags_parse
  absl::log
  absl::memory
  absl::bits
  absl::status
  absl::statusor
  absl::strings
  absl::str_format
)
target_compile_options(coreintnpu_mpact_decoder_gen PRIVATE -fexceptions -w)

add_executable(coreintnpu_mpact_bin_format_gen
  "${_DECODER_SRC}/bin_decoder.cc"
  "${_DECODER_SRC}/bin_encoding_info.cc"
  "${_DECODER_SRC}/bin_format_visitor.cc"
  "${_DECODER_SRC}/encoding_group.cc"
  "${_DECODER_SRC}/extract.cc"
  "${_DECODER_SRC}/format.cc"
  "${_DECODER_SRC}/instruction_encoding.cc"
  "${_DECODER_SRC}/instruction_group.cc"
  "${_DECODER_SRC}/overlay.cc"
  "${_DECODER_SRC}/bin_format_gen_main.cc"
)
target_include_directories(coreintnpu_mpact_bin_format_gen PRIVATE
  "${mpact_sim_SOURCE_DIR}"
  "${CMAKE_BINARY_DIR}/gen"
)
target_link_libraries(coreintnpu_mpact_bin_format_gen PRIVATE
  coreintnpu_antlr_bin_format
  coreintnpu_mpact_decoder_common
  re2::re2
  absl::btree
  absl::flat_hash_map
  absl::flat_hash_set
  absl::any_invocable
  absl::bind_front
  absl::flags
  absl::flags_parse
  absl::log
  absl::bits
  absl::status
  absl::statusor
  absl::strings
)
target_compile_options(coreintnpu_mpact_bin_format_gen PRIVATE -fexceptions -w)

# --- 4. mpact-sim protobuf & runtime libraries ---
set(_PROTO_GEN_DIR "${CMAKE_BINARY_DIR}/gen")
set(_COMPONENT_PROTO "${mpact_sim_SOURCE_DIR}/mpact/sim/proto/component_data.proto")
set(_COMPONENT_PB_CC "${_PROTO_GEN_DIR}/mpact/sim/proto/component_data.pb.cc")
set(_COMPONENT_PB_H "${_PROTO_GEN_DIR}/mpact/sim/proto/component_data.pb.h")

add_custom_command(
  OUTPUT "${_COMPONENT_PB_CC}" "${_COMPONENT_PB_H}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_PROTO_GEN_DIR}/mpact/sim/proto"
  COMMAND $<TARGET_FILE:protobuf::protoc>
    "--proto_path=${mpact_sim_SOURCE_DIR}"
    "--cpp_out=${_PROTO_GEN_DIR}"
    "${_COMPONENT_PROTO}"
  DEPENDS protobuf::protoc "${_COMPONENT_PROTO}"
  COMMENT "Generating component_data.pb.{h,cc}"
  VERBATIM
)

add_library(coreintnpu_mpact_sim_lib STATIC
  "${_COMPONENT_PB_CC}"
  # mpact/sim/generic
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/action_point_manager_base.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/arch_state.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/breakpoint_manager.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/complex_resource.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/complex_resource_operand.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/component.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/control_register.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/data_buffer.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/decode_cache.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/fifo.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/fifo_with_notify.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/instruction.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/program_error.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/register.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/resource_bitset.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/simple_resource.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/state_item_base.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/generic/token_fifo.cc"
  # mpact/sim/util/asm
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/asm/resolver.cc"
  # mpact/sim/util/memory
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/atomic_memory.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/atomic_tagged_memory.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/cache.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/flat_demand_memory.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/flat_memory.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/memory_router.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/memory_use_profiler.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/memory_watcher.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/single_initiator_router.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/tagged_flat_demand_memory.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/tagged_memory_watcher.cc"
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/tagged_to_untagged_memory_transactor.cc"
  # mpact/sim/util/program_loader
  "${mpact_sim_SOURCE_DIR}/mpact/sim/util/program_loader/elf_program_loader.cc"
)
if(EXISTS "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/locking_flat_demand_memory.cc")
  target_sources(coreintnpu_mpact_sim_lib PRIVATE
    "${mpact_sim_SOURCE_DIR}/mpact/sim/util/memory/locking_flat_demand_memory.cc"
  )
endif()
target_include_directories(coreintnpu_mpact_sim_lib PUBLIC
  "${mpact_sim_SOURCE_DIR}"
  "${_PROTO_GEN_DIR}"
  "${elfio_SOURCE_DIR}"
)
target_link_libraries(coreintnpu_mpact_sim_lib PUBLIC
  protobuf::libprotobuf
  re2::re2
  absl::base
  absl::btree
  absl::check
  absl::flat_hash_map
  absl::flat_hash_set
  absl::any_invocable
  absl::bind_front
  absl::log
  absl::memory
  absl::numeric
  absl::bits
  absl::span
  absl::status
  absl::statusor
  absl::strings
  absl::str_format
  absl::synchronization
  absl::time
  Threads::Threads
)
target_compile_options(coreintnpu_mpact_sim_lib PRIVATE -O3 -DNDEBUG -w)

# --- 5. mpact-riscv library ---
set(_RISCV_SRC "${mpact_riscv_SOURCE_DIR}/riscv")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(_RISCV_FP_HOST "${_RISCV_SRC}/riscv_fp_host_arm.cc")
else()
  set(_RISCV_FP_HOST "${_RISCV_SRC}/riscv_fp_host_x86.cc")
endif()

set(_RISCV_STRICT_FP_SRCS
  "${_RISCV_FP_HOST}"
  "${_RISCV_SRC}/riscv_fp_state.cc"
  "${_RISCV_SRC}/riscv_d_instructions.cc"
  "${_RISCV_SRC}/riscv_f_instructions.cc"
  "${_RISCV_SRC}/riscv_zfh_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_compare_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_reduction_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_unary_instructions.cc"
)
set_source_files_properties(${_RISCV_STRICT_FP_SRCS} PROPERTIES
  COMPILE_OPTIONS "-ffp-model=strict;-fprotect-parens"
)
set_source_files_properties("${_RISCV_SRC}/stoull_wrapper.cc" PROPERTIES
  COMPILE_OPTIONS "-fexceptions"
)

add_library(coreintnpu_mpact_riscv_lib STATIC
  # riscv_state
  "${_RISCV_SRC}/riscv_csr.cc"
  "${_RISCV_SRC}/riscv_misa.cc"
  "${_RISCV_SRC}/riscv_register.cc"
  "${_RISCV_SRC}/riscv_sim_csrs.cc"
  "${_RISCV_SRC}/riscv_state.cc"
  "${_RISCV_SRC}/riscv_vector_state.cc"
  "${_RISCV_SRC}/riscv_xip_xie.cc"
  "${_RISCV_SRC}/riscv_xstatus.cc"
  # riscv_fp_state
  "${_RISCV_FP_HOST}"
  "${_RISCV_SRC}/riscv_fp_state.cc"
  # riscv_g
  "${_RISCV_SRC}/riscv_a_instructions.cc"
  "${_RISCV_SRC}/riscv_d_instructions.cc"
  "${_RISCV_SRC}/riscv_f_instructions.cc"
  "${_RISCV_SRC}/riscv_i_instructions.cc"
  "${_RISCV_SRC}/riscv_m_instructions.cc"
  "${_RISCV_SRC}/riscv_priv_instructions.cc"
  "${_RISCV_SRC}/riscv_zfencei_instructions.cc"
  "${_RISCV_SRC}/riscv_zicond_instructions.cc"
  "${_RISCV_SRC}/riscv_zicsr_instructions.cc"
  # riscv_bitmanip + zfh + zvt
  "${_RISCV_SRC}/riscv_bitmanip_instructions.cc"
  "${_RISCV_SRC}/riscv_zfh_instructions.cc"
  "${_RISCV_SRC}/riscv_zvt_state.cc"
  "${_RISCV_SRC}/riscv_zvt_instructions.cc"
  # riscv_v
  "${_RISCV_SRC}/riscv_vector_fp_compare_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_reduction_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_fp_unary_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_memory_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_opi_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_opm_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_permute_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_reduction_instructions.cc"
  "${_RISCV_SRC}/riscv_vector_unary_instructions.cc"
  # top / debug / semihost
  "${_RISCV_SRC}/riscv_action_point_memory_interface.cc"
  "${_RISCV_SRC}/riscv_top.cc"
  "${_RISCV_SRC}/riscv32_htif_semihost.cc"
  "${_RISCV_SRC}/debug_command_shell.cc"
  "${_RISCV_SRC}/stoull_wrapper.cc"
)
target_include_directories(coreintnpu_mpact_riscv_lib PUBLIC "${mpact_riscv_SOURCE_DIR}")
target_link_libraries(coreintnpu_mpact_riscv_lib PUBLIC
  coreintnpu_mpact_sim_lib
  coreintnpu_linenoise
)
target_compile_options(coreintnpu_mpact_riscv_lib PRIVATE -O3 -DNDEBUG -w)

# --- 6. coralnpu-mpact decoders & simulator libraries ---
set(_SIM_SRC "${coralnpu_mpact_SOURCE_DIR}/sim")
set(_SIM_GEN_DIR "${CMAKE_BINARY_DIR}/gen/sim")
set(_ISA_INC_DIRS "${_SIM_SRC}" "${mpact_riscv_SOURCE_DIR}" "${_RISCV_SRC}")
set(_SIM_EXTRA_INC_DIRS "${coralnpu_mpact_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/gen")

add_library(coreintnpu_coralnpu_sim_base STATIC
  "${_SIM_SRC}/coralnpu_v2_state.cc"
  "${_SIM_SRC}/coralnpu_m4_state.cc"
  "${_SIM_SRC}/coralnpu_xstatus.cc"
  "${_SIM_SRC}/coralnpu_v2_instructions.cc"
  "${_SIM_SRC}/coralnpu_m3_instructions.cc"
  "${_SIM_SRC}/coralnpu_m4_instructions.cc"
)
target_include_directories(coreintnpu_coralnpu_sim_base PUBLIC
  "${coralnpu_mpact_SOURCE_DIR}"
  "${CMAKE_BINARY_DIR}/gen"
)
target_link_libraries(coreintnpu_coralnpu_sim_base PUBLIC coreintnpu_mpact_riscv_lib)
target_compile_options(coreintnpu_coralnpu_sim_base PRIVATE -O3 -DNDEBUG -w)

# V2 / M3 / M4 ISA & bin_fmt decoders
coreintnpu_mpact_isa_decoder(
  NAME coreintnpu_v2_isa
  ISA "${_SIM_SRC}/coralnpu_v2.isa"
  PREFIX "coralnpu_v2"
  ISA_NAME "CoralNPUV2"
  OUT_DIR "${_SIM_GEN_DIR}"
  INCLUDE_DIRS ${_ISA_INC_DIRS}
  EXTRA_INCLUDE_DIRS ${_SIM_EXTRA_INC_DIRS}
  DEPS coreintnpu_coralnpu_sim_base
)
coreintnpu_mpact_bin_format(
  NAME coreintnpu_v2_bin_fmt
  BIN_FMT "${_SIM_SRC}/coralnpu_v2.bin_fmt"
  PREFIX "coralnpu_v2"
  DECODER_NAME "CoralNPUV2"
  OUT_DIR "${_SIM_GEN_DIR}"
  INCLUDE_DIRS ${_ISA_INC_DIRS}
  EXTRA_INCLUDE_DIRS ${_SIM_EXTRA_INC_DIRS}
  DEPS coreintnpu_v2_isa
)

coreintnpu_mpact_isa_decoder(
  NAME coreintnpu_m3_isa
  ISA "${_SIM_SRC}/coralnpu_m3.isa"
  PREFIX "coralnpu_m3"
  ISA_NAME "CoralNPUM3"
  OUT_DIR "${_SIM_GEN_DIR}"
  INCLUDE_DIRS ${_ISA_INC_DIRS}
  EXTRA_INCLUDE_DIRS ${_SIM_EXTRA_INC_DIRS}
  DEPS coreintnpu_v2_isa
)
coreintnpu_mpact_bin_format(
  NAME coreintnpu_m3_bin_fmt
  BIN_FMT "${_SIM_SRC}/coralnpu_m3.bin_fmt"
  PREFIX "coralnpu_m3"
  DECODER_NAME "CoralNPUM3"
  OUT_DIR "${_SIM_GEN_DIR}"
  INCLUDE_DIRS ${_ISA_INC_DIRS}
  EXTRA_INCLUDE_DIRS ${_SIM_EXTRA_INC_DIRS}
  DEPS coreintnpu_m3_isa coreintnpu_v2_bin_fmt
)

coreintnpu_mpact_isa_decoder(
  NAME coreintnpu_m4_isa
  ISA "${_SIM_SRC}/coralnpu_m4.isa"
  PREFIX "coralnpu_m4"
  ISA_NAME "CoralNPUM4"
  OUT_DIR "${_SIM_GEN_DIR}"
  INCLUDE_DIRS ${_ISA_INC_DIRS}
  EXTRA_INCLUDE_DIRS ${_SIM_EXTRA_INC_DIRS}
  DEPS coreintnpu_m3_isa
)
coreintnpu_mpact_bin_format(
  NAME coreintnpu_m4_bin_fmt
  BIN_FMT "${_SIM_SRC}/coralnpu_m4.bin_fmt"
  PREFIX "coralnpu_m4"
  DECODER_NAME "CoralNPUM4"
  OUT_DIR "${_SIM_GEN_DIR}"
  INCLUDE_DIRS ${_ISA_INC_DIRS}
  EXTRA_INCLUDE_DIRS ${_SIM_EXTRA_INC_DIRS}
  DEPS coreintnpu_m4_isa coreintnpu_m3_bin_fmt
)

add_library(coreintnpu_coralnpu_mpact_lib STATIC
  "${_SIM_SRC}/coralnpu_v2_encoding.cc"
  "${_SIM_SRC}/coralnpu_v2_user_decoder.cc"
  "${_SIM_SRC}/coralnpu_m3_encoding.cc"
  "${_SIM_SRC}/coralnpu_m3_user_decoder.cc"
  "${_SIM_SRC}/coralnpu_m4_encoding.cc"
  "${_SIM_SRC}/coralnpu_m4_user_decoder.cc"
  "${_SIM_SRC}/coralnpu_simulator.cc"
)
target_include_directories(coreintnpu_coralnpu_mpact_lib PUBLIC
  "${coralnpu_mpact_SOURCE_DIR}"
  "${CMAKE_BINARY_DIR}/gen"
)
target_link_libraries(coreintnpu_coralnpu_mpact_lib PUBLIC
  coreintnpu_v2_bin_fmt
  coreintnpu_m3_bin_fmt
  coreintnpu_m4_bin_fmt
  coreintnpu_coralnpu_sim_base
)
target_compile_options(coreintnpu_coralnpu_mpact_lib PRIVATE -O3 -DNDEBUG -w)

if(COREINTNPU_MPACT_BUILD_SHARED AND EXISTS "${_SIM_SRC}/hw_sim/mpact_simulator.cc")
  add_library(coralnpu_simulator_mpact SHARED
    "${_SIM_SRC}/hw_sim/mpact_simulator.cc"
  )
  set_target_properties(coralnpu_simulator_mpact PROPERTIES
    OUTPUT_NAME "coralnpu_simulator_mpact"
    LINK_DEPENDS "${_SIM_SRC}/hw_sim/simulator.lds"
  )
  target_include_directories(coralnpu_simulator_mpact PRIVATE
    "${coralnpu_mpact_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/gen"
  )
  target_link_libraries(coralnpu_simulator_mpact PRIVATE
    coreintnpu_coralnpu_mpact_lib
  )
  target_link_options(coralnpu_simulator_mpact PRIVATE
    "-Wl,--version-script=${_SIM_SRC}/hw_sim/simulator.lds"
  )
  target_compile_options(coralnpu_simulator_mpact PRIVATE -O3 -DNDEBUG -w)

  install(TARGETS coralnpu_simulator_mpact
    LIBRARY DESTINATION lib
  )
endif()

set(COREINTNPU_PYBIND_SRC "" CACHE FILEPATH "Optional pybind11 wrapper source (coralnpu_v2_sim_pybind.cc)")
if(COREINTNPU_PYBIND_SRC AND EXISTS "${COREINTNPU_PYBIND_SRC}")
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_include())"
    OUTPUT_VARIABLE _PYBIND11_INC
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _PB_RC
  )
  if(NOT _PB_RC EQUAL 0 OR NOT EXISTS "${_PYBIND11_INC}/pybind11/pybind11.h")
    message(FATAL_ERROR "pybind11 headers not found via ${Python3_EXECUTABLE}")
  endif()
  add_library(coralnpu_v2_sim_pybind MODULE "${COREINTNPU_PYBIND_SRC}")
  set_target_properties(coralnpu_v2_sim_pybind PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    OUTPUT_NAME "coralnpu_v2_sim_pybind"
  )
  target_include_directories(coralnpu_v2_sim_pybind PRIVATE
    "${_PYBIND11_INC}"
    "${Python3_INCLUDE_DIRS}"
    "${coralnpu_mpact_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/gen"
  )
  target_link_libraries(coralnpu_v2_sim_pybind PRIVATE
    coreintnpu_coralnpu_mpact_lib
  )
  target_compile_options(coralnpu_v2_sim_pybind PRIVATE -O3 -DNDEBUG -fexceptions -w)
  install(TARGETS coralnpu_v2_sim_pybind
    LIBRARY DESTINATION lib
  )
endif()
