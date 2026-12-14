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

# Pure-CMake build of libcoralnpu_simulator_spike.so (replaces Bazel fallback).

include("${CMAKE_SOURCE_DIR}/build_tools/cmake/third_party/FetchSpike.cmake")

coreintnpu_fetch_spike(
  CORALNPU_HW_DIR "${CMAKE_SOURCE_DIR}/third_party/coralnpu"
  EXTRA_PATCHES "${CMAKE_SOURCE_DIR}/riscv-isa-sim-0001-zvt-mstatus-ms-initial.patch"
)

add_library(coralnpu_simulator_spike SHARED
  "${CMAKE_CURRENT_SOURCE_DIR}/simulator.cpp"
  "${CMAKE_SOURCE_DIR}/third_party/coralnpu/sw/coralnpu_sim/spike_simulator.cc"
)
set_target_properties(coralnpu_simulator_spike PROPERTIES
  OUTPUT_NAME "coralnpu_simulator_spike"
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_SCAN_FOR_MODULES OFF
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/runtime/sim"
)
target_include_directories(coralnpu_simulator_spike PRIVATE
  "${CMAKE_SOURCE_DIR}"
  "${CMAKE_SOURCE_DIR}/third_party/coralnpu"
  "${COREINTNPU_SPIKE_INCLUDE_DIR}"
)
target_compile_options(coralnpu_simulator_spike PRIVATE
  -O3
  -fvisibility=default
  -w
)
target_link_libraries(coralnpu_simulator_spike PRIVATE
  coreintnpu::spike
)
