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

# Guard that third_party/iree and third_party/llvm-project patches have been
# applied via ./scripts/patch-third_party.sh before running a long build.

set(_COREINTNPU_PATCH_MARKERS
  "${CMAKE_SOURCE_DIR}/third_party/llvm-project/llvm/lib/Target/RISCV/RISCVInstrInfoZvt.td"
  "${CMAKE_SOURCE_DIR}/third_party/iree/build_tools/cmake/iree_llvm.cmake"
)

foreach(_marker IN LISTS _COREINTNPU_PATCH_MARKERS)
  if(NOT EXISTS "${_marker}")
    message(FATAL_ERROR
      "[CoreIntNPU Compiler] Missing patched third-party file: ${_marker}\n"
      "Run './scripts/patch-third_party.sh --restore-first all' from ${CMAKE_SOURCE_DIR} first."
    )
  endif()
endforeach()

file(READ "${CMAKE_SOURCE_DIR}/third_party/iree/build_tools/cmake/iree_llvm.cmake" _iree_llvm_cmake)
string(FIND "${_iree_llvm_cmake}" "IREE_BUNDLED_LLVM_DIR" _has_bundled_llvm)
if(_has_bundled_llvm EQUAL -1)
  message(FATAL_ERROR
    "[CoreIntNPU Compiler] third_party/iree does not appear to have iree-0007 patch applied.\n"
    "Run './scripts/patch-third_party.sh --restore-first all' from ${CMAKE_SOURCE_DIR} first."
  )
endif()
