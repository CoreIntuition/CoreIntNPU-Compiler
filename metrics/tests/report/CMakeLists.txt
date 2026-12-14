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

if(NOT IREE_BUILD_TESTS)
  return()
endif()

include("${CMAKE_SOURCE_DIR}/metrics/tools/defs.cmake")

set(_MLP_F32_INPUTS
  "16x64xf32=1"
  "64x32xf32=0.5"
  "32xf32=0.25"
  "32x16xf32=-0.1"
)

coreintnpu_workload_report(
  NAME mlp_f32
  SRC mlp_f32.mlir
  BASELINE mlp_f32.baseline.json
  INPUTS ${_MLP_F32_INPUTS}
  LABELS ci
)
