// Copyright 2026 Google LLC
// Modifications Copyright 2026 CoreIntuition
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Hybrid host + CoreIntNPU smoke workload: an i64 elementwise add stays on the
// host CPU (i64 is unsupported on CoreIntNPU), while an independent 32x32xi8 ->
// i32 matmul (~1.60x Zvt roofline speedup) routes to CoreIntNPU at the default
// --coreintnpu-roofline-speedup-threshold=1.0.
func.func @main(
    %h0: tensor<4xi64>,
    %h1: tensor<4xi64>,
    %a: tensor<32x32xi8>,
    %b: tensor<32x32xi8>) -> (tensor<4xi64>, tensor<32x32xi32>) {
  %h_empty = tensor.empty() : tensor<4xi64>
  %h_out = linalg.elementwise <add> ins(%h0, %h1 : tensor<4xi64>, tensor<4xi64>)
      outs(%h_empty : tensor<4xi64>) -> tensor<4xi64>

  %c0 = arith.constant 0 : i32
  %m_empty = tensor.empty() : tensor<32x32xi32>
  %acc = linalg.fill ins(%c0 : i32) outs(%m_empty : tensor<32x32xi32>)
      -> tensor<32x32xi32>
  %m_out = linalg.matmul ins(%a, %b : tensor<32x32xi8>, tensor<32x32xi8>)
      outs(%acc : tensor<32x32xi32>) -> tensor<32x32xi32>
  return %h_out, %m_out : tensor<4xi64>, tensor<32x32xi32>
}
