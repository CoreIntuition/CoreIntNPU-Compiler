// RUN: iree-opt --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(builtin.module(func.func(coreintnpu-promote-stack-to-dtcm)))))' --split-input-file %s | FileCheck %s

// Case 1: Overflowing 1000xi32 stack alloca (4000 B > 3072 B) with an
// expand_shape alias user is folded and promoted to DTCM workgroup_local.
hal.executable private @overflow_softmax {
  hal.executable.variant public @embedded_elf_riscv_32 target(<"coreintnpu", "embedded-elf-riscv_32", {max_stack_allocation_size = 3072 : i64}>) {
    hal.executable.export public @softmax_1000 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      // CHECK-LABEL: func.func @softmax_1000
      // CHECK-NOT: memref.alloca
      // CHECK: %[[DTCM:.*]] = memref.alloc() alignment = 16 : memref<1000xi32, #iree_codegen.workgroup_local>
      // CHECK: vector.store %{{.*}}, %[[DTCM]]
      // CHECK: vector.load %[[DTCM]]
      func.func @softmax_1000(%v: vector<25xi32>) -> vector<25xi32> {
        %c0 = arith.constant 0 : index
        %alloca = memref.alloca() alignment = 16 : memref<1000xi32>
        vector.store %v, %alloca[%c0] : memref<1000xi32>, vector<25xi32>
        %exp = memref.expand_shape %alloca [[0, 1]] output_shape [40, 25] : memref<1000xi32> into memref<40x25xi32>
        %res = vector.load %exp[%c0, %c0] : memref<40x25xi32>, vector<25xi32>
        return %res : vector<25xi32>
      }
      iree_codegen.dispatch_config @softmax_1000 {
      ^bb0(%arg0: !hal.device):
        %c1 = arith.constant 1 : index
        iree_codegen.yield %c1, %c1, %c1 : index, index, index
      }
    }
  }
}

// -----

// Case 2: Non-overflowing stack alloca (1024 B <= 3072 B) stays on stack.
hal.executable private @fits_on_stack {
  hal.executable.variant public @embedded_elf_riscv_32 target(<"coreintnpu", "embedded-elf-riscv_32", {max_stack_allocation_size = 3072 : i64}>) {
    hal.executable.export public @small_buf ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      // CHECK-LABEL: func.func @small_buf
      // CHECK: memref.alloca() alignment = 16 : memref<256xi32>
      // CHECK-NOT: #iree_codegen.workgroup_local
      func.func @small_buf(%v: vector<8xi32>) -> vector<8xi32> {
        %c0 = arith.constant 0 : index
        %alloca = memref.alloca() alignment = 16 : memref<256xi32>
        vector.store %v, %alloca[%c0] : memref<256xi32>, vector<8xi32>
        %res = vector.load %alloca[%c0] : memref<256xi32>, vector<8xi32>
        return %res : vector<8xi32>
      }
      iree_codegen.dispatch_config @small_buf {
      ^bb0(%arg0: !hal.device):
        %c1 = arith.constant 1 : index
        iree_codegen.yield %c1, %c1, %c1 : index, index, index
      }
    }
  }
}

// -----

// Case 3: Overflowing alloca that exceeds remaining DTCM tile budget (24 KiB)
// is NOT promoted.
hal.executable private @exceeds_dtcm {
  hal.executable.variant public @embedded_elf_riscv_32 target(<"coreintnpu", "embedded-elf-riscv_32", {max_stack_allocation_size = 3072 : i64}>) {
    hal.executable.export public @too_big ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      // CHECK-LABEL: func.func @too_big
      // CHECK: memref.alloc() alignment = 16 : memref<5500xi32, #iree_codegen.workgroup_local>
      // CHECK: memref.alloca() alignment = 16 : memref<1000xi32>
      func.func @too_big(%v: vector<8xi32>) -> vector<8xi32> {
        %c0 = arith.constant 0 : index
        %existing = memref.alloc() alignment = 16 : memref<5500xi32, #iree_codegen.workgroup_local>
        %alloca = memref.alloca() alignment = 16 : memref<1000xi32>
        vector.store %v, %existing[%c0] : memref<5500xi32, #iree_codegen.workgroup_local>, vector<8xi32>
        vector.store %v, %alloca[%c0] : memref<1000xi32>, vector<8xi32>
        %res = vector.load %alloca[%c0] : memref<1000xi32>, vector<8xi32>
        return %res : vector<8xi32>
      }
      iree_codegen.dispatch_config @too_big {
      ^bb0(%arg0: !hal.device):
        %c1 = arith.constant 1 : index
        iree_codegen.yield %c1, %c1, %c1 : index, index, index
      }
    }
  }
}

// -----

// Case 4: Escaping alloca passed to a function call is NOT promoted.
hal.executable private @escaping_alloca {
  hal.executable.variant public @embedded_elf_riscv_32 target(<"coreintnpu", "embedded-elf-riscv_32", {max_stack_allocation_size = 3072 : i64}>) {
    hal.executable.export public @escape_case ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func private @sink(memref<1000xi32>)
      // CHECK-LABEL: func.func @escape_case
      // CHECK: memref.alloca() alignment = 16 : memref<1000xi32>
      // CHECK-NOT: #iree_codegen.workgroup_local
      func.func @escape_case() {
        %alloca = memref.alloca() alignment = 16 : memref<1000xi32>
        func.call @sink(%alloca) : (memref<1000xi32>) -> ()
        return
      }
      iree_codegen.dispatch_config @escape_case {
      ^bb0(%arg0: !hal.device):
        %c1 = arith.constant 1 : index
        iree_codegen.yield %c1, %c1, %c1 : index, index, index
      }
    }
  }
}

// -----
// Placing 4097 bytes before the existing buffer costs 4160 after alignment.
// 4160 + 20464 exceeds the 24576-byte budget.
hal.executable private @overflow_softmax {
  hal.executable.variant public @embedded_elf_riscv_32 target(<"coreintnpu", "embedded-elf-riscv_32", {max_stack_allocation_size = 3072 : i64}>) {
    hal.executable.export public @alignment_gap ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      // CHECK-LABEL: func.func @alignment_gap
      // CHECK: memref.alloca() alignment = 16 : memref<4097xi8>
      // CHECK: memref.alloc() alignment = 64 : memref<20464xi8, #iree_codegen.workgroup_local>
      func.func @alignment_gap() -> i8 {
        %c0 = arith.constant 0 : index
        %alloca = memref.alloca() alignment = 16 : memref<4097xi8>
        %old = memref.alloc() alignment = 64 : memref<20464xi8, #iree_codegen.workgroup_local>
        %x = memref.load %alloca[%c0] : memref<4097xi8>
        %y = memref.load %old[%c0] : memref<20464xi8, #iree_codegen.workgroup_local>
        %r = arith.addi %x, %y : i8
        return %r : i8
      }
      iree_codegen.dispatch_config @alignment_gap {
      ^bb0(%arg0: !hal.device):
        %c1 = arith.constant 1 : index
        iree_codegen.yield %c1, %c1, %c1 : index, index, index
      }
    }
  }
}
