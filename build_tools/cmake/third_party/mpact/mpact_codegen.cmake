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

# CMake helpers replicating mpact-sim's antlr_cc.bzl and mpact_sim_isa.bzl.

include(CMakeParseArguments)

# Generate C++ lexer/parser sources from an ANTLR4 .g4 grammar with nested
# namespace post-processing.
function(coreintnpu_antlr4_cpp)
  cmake_parse_arguments(
    _ARG
    "LISTENER;VISITOR"
    "NAME;GRAMMAR;OUT_DIR;PREFIX"
    "NAMESPACES"
    ${ARGN}
  )

  set(_out_names
    "${_ARG_PREFIX}Lexer.h"
    "${_ARG_PREFIX}Lexer.cpp"
    "${_ARG_PREFIX}Parser.h"
    "${_ARG_PREFIX}Parser.cpp"
  )
  set(_flags "")
  if(_ARG_LISTENER)
    list(APPEND _flags "--listener")
    list(APPEND _out_names
      "${_ARG_PREFIX}BaseListener.h"
      "${_ARG_PREFIX}BaseListener.cpp"
      "${_ARG_PREFIX}Listener.h"
      "${_ARG_PREFIX}Listener.cpp"
    )
  endif()
  if(_ARG_VISITOR)
    list(APPEND _flags "--visitor")
    list(APPEND _out_names
      "${_ARG_PREFIX}BaseVisitor.h"
      "${_ARG_PREFIX}BaseVisitor.cpp"
      "${_ARG_PREFIX}Visitor.h"
      "${_ARG_PREFIX}Visitor.cpp"
    )
  endif()

  set(_out_paths "")
  set(_cpp_srcs "")
  foreach(_f IN LISTS _out_names)
    set(_p "${_ARG_OUT_DIR}/${_f}")
    list(APPEND _out_paths "${_p}")
    if(_f MATCHES "\\.cpp$")
      list(APPEND _cpp_srcs "${_p}")
    endif()
  endforeach()

  string(JOIN "," _ns_csv ${_ARG_NAMESPACES})

  add_custom_command(
    OUTPUT ${_out_paths}
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/antlr4_postprocess.py"
      --java "${Java_JAVA_EXECUTABLE}"
      --antlr-jar "${COREINTNPU_ANTLR4_JAR}"
      --grammar "${_ARG_GRAMMAR}"
      --out-dir "${_ARG_OUT_DIR}"
      --namespaces "${_ns_csv}"
      ${_flags}
      --outputs ${_out_names}
    DEPENDS
      "${_ARG_GRAMMAR}"
      "${COREINTNPU_ANTLR4_JAR}"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/antlr4_postprocess.py"
    COMMENT "Generating ANTLR4 C++ parser/lexer for ${_ARG_PREFIX}"
    VERBATIM
  )

  add_library("${_ARG_NAME}" STATIC ${_cpp_srcs})
  target_include_directories("${_ARG_NAME}" PUBLIC "${_ARG_OUT_DIR}")
  target_link_libraries("${_ARG_NAME}" PUBLIC coreintnpu_antlr4_runtime)
  target_compile_options("${_ARG_NAME}" PRIVATE -fexceptions -Wno-nonnull -w)
endfunction()

# Generate C++ ISA decoder/encoder/enums library from a .isa file using
# mpact-sim's decoder_gen tool.
function(coreintnpu_mpact_isa_decoder)
  cmake_parse_arguments(
    _ARG
    ""
    "NAME;ISA;PREFIX;ISA_NAME;OUT_DIR;GENERATOR"
    "INCLUDE_DIRS;DEPENDS_FILES;DEPS;EXTRA_INCLUDE_DIRS"
    ${ARGN}
  )

  if(NOT _ARG_GENERATOR)
    set(_ARG_GENERATOR "1")
  endif()

  set(_outs
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_decoder.h"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_decoder.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_enums.h"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_enums.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_encoder.h"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_encoder.cc"
  )
  set(_srcs
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_decoder.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_enums.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_encoder.cc"
  )

  string(JOIN "," _inc_csv ${_ARG_INCLUDE_DIRS})
  set(_isa_flag "")
  if(_ARG_ISA_NAME)
    set(_isa_flag "--isa_name" "${_ARG_ISA_NAME}")
  endif()

  add_custom_command(
    OUTPUT ${_outs}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_ARG_OUT_DIR}"
    COMMAND $<TARGET_FILE:coreintnpu_mpact_decoder_gen>
      "${_ARG_ISA}"
      --prefix "${_ARG_PREFIX}"
      --generator "${_ARG_GENERATOR}"
      --output_dir "${_ARG_OUT_DIR}"
      --include "${_inc_csv}"
      ${_isa_flag}
    DEPENDS
      coreintnpu_mpact_decoder_gen
      "${_ARG_ISA}"
      ${_ARG_DEPENDS_FILES}
    COMMENT "Generating MPACT ISA decoder ${_ARG_PREFIX}"
    VERBATIM
  )

  add_library("${_ARG_NAME}" STATIC ${_srcs})
  target_include_directories("${_ARG_NAME}" PUBLIC
    "${_ARG_OUT_DIR}"
    ${_ARG_EXTRA_INCLUDE_DIRS}
  )
  target_link_libraries("${_ARG_NAME}" PUBLIC ${_ARG_DEPS})
  target_compile_options("${_ARG_NAME}" PRIVATE -O3 -DNDEBUG -w)
endfunction()

# Generate C++ binary format decoder/encoder/types library from a .bin_fmt file
# using mpact-sim's bin_format_gen tool.
function(coreintnpu_mpact_bin_format)
  cmake_parse_arguments(
    _ARG
    ""
    "NAME;BIN_FMT;PREFIX;DECODER_NAME;OUT_DIR"
    "INCLUDE_DIRS;DEPENDS_FILES;DEPS;EXTRA_INCLUDE_DIRS"
    ${ARGN}
  )

  set(_outs
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_decoder.h"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_decoder.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_encoder.h"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_encoder.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_types.h"
  )
  set(_srcs
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_decoder.cc"
    "${_ARG_OUT_DIR}/${_ARG_PREFIX}_bin_encoder.cc"
  )

  string(JOIN "," _inc_csv ${_ARG_INCLUDE_DIRS})
  set(_dec_flag "")
  if(_ARG_DECODER_NAME)
    set(_dec_flag "--decoder_name" "${_ARG_DECODER_NAME}")
  endif()

  add_custom_command(
    OUTPUT ${_outs}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_ARG_OUT_DIR}"
    COMMAND $<TARGET_FILE:coreintnpu_mpact_bin_format_gen>
      "${_ARG_BIN_FMT}"
      --prefix "${_ARG_PREFIX}"
      --output_dir "${_ARG_OUT_DIR}"
      --include "${_inc_csv}"
      ${_dec_flag}
    DEPENDS
      coreintnpu_mpact_bin_format_gen
      "${_ARG_BIN_FMT}"
      ${_ARG_DEPENDS_FILES}
    COMMENT "Generating MPACT bin_fmt decoder ${_ARG_PREFIX}"
    VERBATIM
  )

  add_library("${_ARG_NAME}" STATIC ${_srcs})
  target_include_directories("${_ARG_NAME}" PUBLIC
    "${_ARG_OUT_DIR}"
    ${_ARG_EXTRA_INCLUDE_DIRS}
  )
  target_link_libraries("${_ARG_NAME}" PUBLIC ${_ARG_DEPS})
  target_compile_options("${_ARG_NAME}" PRIVATE -O3 -DNDEBUG -w)
endfunction()
