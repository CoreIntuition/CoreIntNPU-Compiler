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

if(COREINTNPU_ENABLE_VERILATOR)
  set(_REPORT_SIMULATORS mpact verilator)
  set(_REPORT_STATS_COLLECT "mpact:stack,inst,mem" "verilator:")
  set(_REPORT_TIMEOUT 300)
else()
  set(_REPORT_SIMULATORS mpact)
  set(_REPORT_STATS_COLLECT "mpact:stack,inst,mem")
  set(_REPORT_TIMEOUT 120)
endif()

set(_MLP_F32_INPUTS
  "16x64xf32=0.25"
  "64x32xf32=0.125"
  "32xf32=-0.5"
  "32x16xf32=-0.03125"
)

set(_MLP_F32_CHECK_FLAGS
  "--expected_output=16x16xf32=0.18242552"
  "--expected_f32_threshold=1e-3"
)

# Multi-dispatch StableHLO 2-layer dense+ReLU+logistic (Zvt f32 + RVV epilogues).
coreintnpu_workload_report(
  NAME mlp_f32
  SRC mlp_f32.mlir
  INPUTS ${_MLP_F32_INPUTS}
  RUN_MODULE_FLAGS ${_MLP_F32_CHECK_FLAGS}
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)

# Zvt bf16->f32->bf16 matmul (TK=2, 1x4 strip, +zvfbfmin drain).
coreintnpu_workload_report(
  NAME matmul_bf16
  SRC matmul_bf16.mlir
  INPUTS "16x64xbf16=0.25" "64x64xbf16=-0.5"
  RUN_MODULE_FLAGS "--equality_mode=exact" "--expected_output=16x64xbf16=-8"
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)

# Zvt transposed-A i8->i32 matmul (TK=4, contiguous A, 2x2 grid, DTCM shrink).
coreintnpu_workload_report(
  NAME matmul_i8
  SRC matmul_i8.mlir
  INPUTS "64x64xi8=3" "64x128xi8=-2"
  RUN_MODULE_FLAGS "--equality_mode=exact" "--expected_output=64x128xi32=-384"
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)

# Zvt seeded transposed-B i16->i32 matmul (TK=2, 2x2 grid, in-place seed).
coreintnpu_workload_report(
  NAME matmul_i16
  SRC matmul_i16.mlir
  INPUTS "32x64xi16=5" "32x64xi16=-3" "32x32xi32=100"
  RUN_MODULE_FLAGS "--equality_mode=exact" "--expected_output=32x32xi32=-860"
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)

# Zvt direct 2D i8->i32 spatial convolution (7-D conv, strided vlse8.v).
coreintnpu_workload_report(
  NAME conv2d_i8
  SRC conv2d_i8.mlir
  INPUTS "1x4x18x16xi8=3" "3x3x16x32xi8=-2"
  RUN_MODULE_FLAGS "--equality_mode=exact" "--expected_output=1x2x16x32xi32=-864"
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)

# RVV BF16 vecmat (+zvfbfwma vfwmaccbf16.vf, jammed 2x m8 microkernel).
coreintnpu_workload_report(
  NAME vecmat_bf16
  SRC vecmat_bf16.mlir
  INPUTS "128xbf16=0.25" "128x64xbf16=-0.5"
  RUN_MODULE_FLAGS "--equality_mode=exact" "--expected_output=64xf32=-16"
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)

# Pure RVV F32 softmax (axis=1, multi-op reductions + fast-math exp).
coreintnpu_workload_report(
  NAME softmax_f32
  SRC softmax_f32.mlir
  INPUTS "16x64xf32=-0.5"
  RUN_MODULE_FLAGS "--equality_mode=exact" "--expected_output=16x64xf32=0.015625"
  SIMULATORS ${_REPORT_SIMULATORS}
  STATS_COLLECT ${_REPORT_STATS_COLLECT}
  TIMEOUT ${_REPORT_TIMEOUT}
  LABELS ci
)
