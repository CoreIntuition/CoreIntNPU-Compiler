// Kernels compiled with coreintnpu_tcm_highmem_8k_32k.ld to test runtime
// DDR/SRAM staging selection, high-memory 8/32 KiB TCM execution, and 4 MiB
// SRAM exhaustion on MPACT.
module {
  func.func @add(%lhs: tensor<256xi32>, %rhs: tensor<256xi32>) -> tensor<256xi32> {
    %0 = tensor.empty() : tensor<256xi32>
    %1 = linalg.elementwise <add> ins(%lhs, %rhs : tensor<256xi32>, tensor<256xi32>) outs(%0 : tensor<256xi32>) -> tensor<256xi32>
    return %1 : tensor<256xi32>
  }

  // Three 2 MiB bindings (6 MiB total) exceed the 4 MiB on-chip SRAM window.
  func.func @add_over_sram(%lhs: tensor<524288xi32>, %rhs: tensor<524288xi32>) -> tensor<524288xi32> {
    %0 = tensor.empty() : tensor<524288xi32>
    %1 = linalg.elementwise <add> ins(%lhs, %rhs : tensor<524288xi32>, tensor<524288xi32>) outs(%0 : tensor<524288xi32>) -> tensor<524288xi32>
    return %1 : tensor<524288xi32>
  }
}
