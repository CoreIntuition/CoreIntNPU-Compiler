// RUN: not %iree_compile --coreintnpu-dtcm-size-kb=0 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-ZERO
// RUN: not %iree_compile --coreintnpu-stack-size-kb=1 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-STACK
// RUN: not %iree_compile --coreintnpu-dtcm-reserve-kb=-1 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-RESERVE
// RUN: not %iree_compile --coreintnpu-dtcm-buffers-per-operand=0 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-BUFFERS
// RUN: not %iree_compile --coreintnpu-dtcm-size-kb=11 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-BUDGET
// RUN: not %iree_compile --coreintnpu-roofline-speedup-threshold=-1 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-THRESHOLD
// RUN: not %iree_compile --coreintnpu-pe-count=-1 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-PE-COUNT
// RUN: not %iree_compile --coreintnpu-clock-ghz=0 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-CLOCK-ZERO
// RUN: not %iree_compile --coreintnpu-clock-ghz=-0.5 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-CLOCK-NEG
// RUN: not %iree_compile --coreintnpu-clock-ghz=inf %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-CLOCK-INF
// RUN: not %iree_compile --coreintnpu-axi-bytes-per-cycle=-1 %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-AXI-BPC
// RUN: not %iree_compile --coreintnpu-stack-size-kb=8 --coreintnpu-roofline-speedup-threshold=0 --coreintnpu-linker-script-path=/nonexistent/path.ld %s 2>&1 | FileCheck %s --check-prefix=CHECK-ERR-LINK
// RUN: %iree_compile --coreintnpu-dtcm-size-kb=1024 --coreintnpu-roofline-speedup-threshold=0 --coreintnpu-dump-affinity-profile-format=pretty --mlir-print-ir-after=iree-codegen-math-transform %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-SUCCESS
// RUN: %iree_compile --coreintnpu-roofline-speedup-threshold=0 --coreintnpu-fast-math=false --mlir-print-ir-after=iree-codegen-math-transform %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-NO-FAST-MATH
// RUN: %iree_compile --coreintnpu-stack-size-kb=8 --coreintnpu-roofline-speedup-threshold=0 --compile-to=executable-configurations %s | FileCheck %s --check-prefix=CHECK-STACK

// CHECK-ERR-ZERO: coreintnpu-dtcm-size-kb must be positive, got 0

// CHECK-ERR-STACK: coreintnpu-stack-size-kb must be at least 2, got 1

// CHECK-ERR-RESERVE: coreintnpu-dtcm-reserve-kb must not be negative, got -1

// CHECK-ERR-BUFFERS: coreintnpu-dtcm-buffers-per-operand must be at least 1, got 0

// CHECK-ERR-BUDGET: coreintnpu-dtcm-size-kb (11) minus coreintnpu-stack-size-kb (4) and coreintnpu-dtcm-reserve-kb (4) must leave at least 4 KB for the DTCM tiles

// The stack allocations of a dispatch can use the stack size minus 1 KB.
// CHECK-STACK: #hal.executable.target<"coreintnpu"{{.*}}max_stack_allocation_size = 7168 : i64

// CHECK-ERR-THRESHOLD: coreintnpu-roofline-speedup-threshold must be a finite, non-negative value, got -1

// CHECK-ERR-PE-COUNT: coreintnpu-pe-count must not be negative, got -1

// CHECK-ERR-CLOCK-ZERO: coreintnpu-clock-ghz must be a finite, positive value, got 0

// CHECK-ERR-CLOCK-NEG: coreintnpu-clock-ghz must be a finite, positive value, got -0.5

// CHECK-ERR-CLOCK-INF: coreintnpu-clock-ghz must be a finite, positive value

// CHECK-ERR-AXI-BPC: coreintnpu-axi-bytes-per-cycle must not be negative, got -1

// CHECK-ERR-LINK: --defsym=__stack_size__=8192
// CHECK-ERR-LINK: failed to serialize executables

// CHECK-SUCCESS: Execution Profile by Affinity:
// CHECK-SUCCESS:   Affinity: coreintnpu
// CHECK-SUCCESS:     Dispatches: 1
// 214877.484 is the constant term of CoreIntNPUApproximateMath's tanh.
// CHECK-SUCCESS: 214877.484

// CHECK-NO-FAST-MATH: IR Dump After MathTransformPass
// CHECK-NO-FAST-MATH-NOT: 214877.484

module {
  func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8x4xf32>) -> tensor<4x4xf32> {
    %0 = "stablehlo.dot"(%arg0, %arg1) : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
    %1 = "stablehlo.tanh"(%0) : (tensor<4x4xf32>) -> tensor<4x4xf32>
    return %1 : tensor<4x4xf32>
  }
}
