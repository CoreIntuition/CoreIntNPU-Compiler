// Copyright 2026 Google LLC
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

// Offline 4-LMUL SRAM-versus-DDR4 hardware latency probe (see
// docs/design/profiling.md §1). Each independent i32 column reduction reads
// 32 KiB (2,048 16-byte beats) unpromoted from external memory across widths
// matching LMUL = 1 (4), 2 (8), 4 (16), and 8 (32) at VLEN = 128.
func.func @main(
    %x1: tensor<2048x4xi32>,
    %x2: tensor<1024x8xi32>,
    %x4: tensor<512x16xi32>,
    %x8: tensor<256x32xi32>)
    -> (tensor<4xi32>, tensor<8xi32>, tensor<16xi32>, tensor<32xi32>) {
  %c0 = arith.constant 0 : i32

  %e1 = tensor.empty() : tensor<4xi32>
  %f1 = linalg.fill ins(%c0 : i32) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %r1 = linalg.reduce ins(%x1 : tensor<2048x4xi32>) outs(%f1 : tensor<4xi32>)
      dimensions = [0] (%in: i32, %acc: i32) {
    %sum = arith.addi %in, %acc : i32
    linalg.yield %sum : i32
  }

  %e2 = tensor.empty() : tensor<8xi32>
  %f2 = linalg.fill ins(%c0 : i32) outs(%e2 : tensor<8xi32>) -> tensor<8xi32>
  %r2 = linalg.reduce ins(%x2 : tensor<1024x8xi32>) outs(%f2 : tensor<8xi32>)
      dimensions = [0] (%in: i32, %acc: i32) {
    %sum = arith.addi %in, %acc : i32
    linalg.yield %sum : i32
  }

  %e4 = tensor.empty() : tensor<16xi32>
  %f4 = linalg.fill ins(%c0 : i32) outs(%e4 : tensor<16xi32>) -> tensor<16xi32>
  %r4 = linalg.reduce ins(%x4 : tensor<512x16xi32>) outs(%f4 : tensor<16xi32>)
      dimensions = [0] (%in: i32, %acc: i32) {
    %sum = arith.addi %in, %acc : i32
    linalg.yield %sum : i32
  }

  %e8 = tensor.empty() : tensor<32xi32>
  %f8 = linalg.fill ins(%c0 : i32) outs(%e8 : tensor<32xi32>) -> tensor<32xi32>
  %r8 = linalg.reduce ins(%x8 : tensor<256x32xi32>) outs(%f8 : tensor<32xi32>)
      dimensions = [0] (%in: i32, %acc: i32) {
    %sum = arith.addi %in, %acc : i32
    linalg.yield %sum : i32
  }

  return %r1, %r2, %r4, %r8
      : tensor<4xi32>, tensor<8xi32>, tensor<16xi32>, tensor<32xi32>
}
