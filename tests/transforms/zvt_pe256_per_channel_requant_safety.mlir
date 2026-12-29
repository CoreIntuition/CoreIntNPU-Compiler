// RUN: iree-opt --pass-pipeline="builtin.module(hal.executable(hal.executable.variant(builtin.module(func.func(coreintnpu-matrix-codegen)))))" %s | FileCheck %s

#target = #hal.executable.target<"coreintnpu", "coreintnpu-elf", {
  cpu_features = "+m,+f,+zvl256b,+zve32f,+zvtbase,+zvt8e,+zvti8i32mm"
}>

module {
  hal.executable private @per_channel_safety {
    hal.executable.variant public @coreintnpu_elf target(#target) {
      builtin.module {
        // Positive control: valid per-channel Q31 requant fuses.
        // CHECK-LABEL: func.func @per_channel_valid_fuses(
        // CHECK: llvm.inline_asm
        // CHECK-SAME: vsmul.vv
        // CHECK-NOT: tosa.apply_scale
        func.func @per_channel_valid_fuses(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Positive control: parameter loads hoisted before root with no writes fuse.
        // CHECK-LABEL: func.func @hoisted_param_write_free_fuses(
        // CHECK: llvm.inline_asm
        // CHECK-SAME: vsmul.vv
        // CHECK-NOT: tosa.apply_scale
        func.func @hoisted_param_write_free_fuses(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv2 = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv2 : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 1: SINGLE_ROUND must not fuse per-channel requant (matmul
        // may still lower to Zvt scratch drain while tosa.apply_scale remains).
        // CHECK-LABEL: func.func @single_round_no_fuse(
        // CHECK-NOT: vsmul.vv
        // CHECK: tosa.apply_scale
        func.func @single_round_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<SINGLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 2: Out-of-range clamp [0, 255] must not fuse per-channel requant.
        // CHECK-LABEL: func.func @out_of_range_clamp_no_fuse(
        // CHECK-NOT: vsmul.vv
        // CHECK: tosa.apply_scale
        func.func @out_of_range_clamp_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<0> : vector<32x32xi32>
          %cmax = arith.constant dense<255> : vector<32x32xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 3: Intervening store after root must not fuse.
        // CHECK-LABEL: func.func @post_root_store_no_fuse(
        // CHECK-NOT: llvm.inline_asm
        // CHECK: tosa.apply_scale
        func.func @post_root_store_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>, %flag: memref<1xi32>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %c1_i32 = arith.constant 1 : i32
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          memref.store %c1_i32, %flag[%c0] : memref<1xi32>
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 4: Store between pre-root hoisted param load and root must not fuse.
        // CHECK-LABEL: func.func @pre_root_store_no_fuse(
        // CHECK-NOT: llvm.inline_asm
        // CHECK: tosa.apply_scale
        func.func @pre_root_store_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %c99_i32 = arith.constant 99 : i32
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          memref.store %c99_i32, %bias[%c0] : memref<32xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv2 = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv2 : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 5: Hoisted param load outside outer loop with write after store inside loop must not fuse.
        // CHECK-LABEL: func.func @outer_loop_write_no_fuse(
        // CHECK-NOT: llvm.inline_asm
        // CHECK: tosa.apply_scale
        func.func @outer_loop_write_no_fuse(
            %a: memref<64x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<64x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c32 = arith.constant 32 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %c99_i32 = arith.constant 99 : i32
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          scf.for %m = %c0 to %c64 step %c32 {
            %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
              %av = vector.transfer_read %a[%m, %k], %c0_i8 {in_bounds = [true, true]} : memref<64x64xi8>, vector<32x1xi8>
              %bv2 = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
              %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
              %be = arith.extsi %bv2 : vector<1x32xi8> to vector<1x32xi32>
              %r = vector.contract {
                indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
                iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
              } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
              scf.yield %r : vector<32x32xi32>
            }
            %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
            %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
            %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
            %sum = arith.addi %acc, %bb : vector<32x32xi32>
            %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
            %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
            %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
            %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
            vector.transfer_write %tr, %out[%m, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<64x32xi8>
            memref.store %c99_i32, %bias[%c0] : memref<32xi32>
          }
          return
        }

        // Negative 6: View-aliased output and shift (distinct subviews of same buffer) must not fuse.
        // CHECK-LABEL: func.func @view_aliased_subview_no_fuse(
        // CHECK-NOT: llvm.inline_asm
        // CHECK: tosa.apply_scale
        func.func @view_aliased_subview_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x64xi8>,
            %bias: memref<64xi32>, %mul: memref<64xi32>,
            %shared: memref<32x64xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x64xi32>
          %cmin = arith.constant dense<-128> : vector<32x64xi32>
          %cmax = arith.constant dense<127> : vector<32x64xi32>
          %shiftView = memref.subview %shared[0, 0] [1, 64] [1, 1] : memref<32x64xi8> to memref<64xi8>
          %outView = memref.subview %shared[0, 0] [32, 64] [1, 1] : memref<32x64xi8> to memref<32x64xi8>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x64xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x64xi8>, vector<1x64xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv : vector<1x64xi8> to vector<1x64xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x64xi32> into vector<32x64xi32>
            scf.yield %r : vector<32x64xi32>
          }
          %bv = vector.load %bias[%c0] : memref<64xi32>, vector<64xi32>
          %mv = vector.load %mul[%c0] : memref<64xi32>, vector<64xi32>
          %sv = vector.load %shiftView[%c0] : memref<64xi8>, vector<64xi8>
          %bb = vector.broadcast %bv : vector<64xi32> to vector<32x64xi32>
          %mb = vector.broadcast %mv : vector<64xi32> to vector<32x64xi32>
          %sb = vector.broadcast %sv : vector<64xi8> to vector<32x64xi8>
          %sum = arith.addi %acc, %bb : vector<32x64xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x64xi32>, vector<32x64xi32>, vector<32x64xi8>) -> vector<32x64xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x64xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x64xi32>
          %tr = arith.trunci %hi : vector<32x64xi32> to vector<32x64xi8>
          vector.transfer_write %tr, %outView[%c0, %c0] {in_bounds = [true, true]} : vector<32x64xi8>, memref<32x64xi8>
          return
        }

        // Negative 7: Strided vector.from_elements column load must not fuse per-channel requant.
        // CHECK-LABEL: func.func @strided_from_elements_no_fuse(
        // CHECK-NOT: vsmul.vv
        // CHECK: tosa.apply_scale
        func.func @strided_from_elements_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias2d: memref<32x64xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %c3 = arith.constant 3 : index
          %c4 = arith.constant 4 : index
          %c5 = arith.constant 5 : index
          %c6 = arith.constant 6 : index
          %c7 = arith.constant 7 : index
          %c8 = arith.constant 8 : index
          %c9 = arith.constant 9 : index
          %c10 = arith.constant 10 : index
          %c11 = arith.constant 11 : index
          %c12 = arith.constant 12 : index
          %c13 = arith.constant 13 : index
          %c14 = arith.constant 14 : index
          %c15 = arith.constant 15 : index
          %c16 = arith.constant 16 : index
          %c17 = arith.constant 17 : index
          %c18 = arith.constant 18 : index
          %c19 = arith.constant 19 : index
          %c20 = arith.constant 20 : index
          %c21 = arith.constant 21 : index
          %c22 = arith.constant 22 : index
          %c23 = arith.constant 23 : index
          %c24 = arith.constant 24 : index
          %c25 = arith.constant 25 : index
          %c26 = arith.constant 26 : index
          %c27 = arith.constant 27 : index
          %c28 = arith.constant 28 : index
          %c29 = arith.constant 29 : index
          %c30 = arith.constant 30 : index
          %c31 = arith.constant 31 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %b0 = memref.load %bias2d[%c0, %c0] : memref<32x64xi32>
          %b1 = memref.load %bias2d[%c1, %c0] : memref<32x64xi32>
          %b2 = memref.load %bias2d[%c2, %c0] : memref<32x64xi32>
          %b3 = memref.load %bias2d[%c3, %c0] : memref<32x64xi32>
          %b4 = memref.load %bias2d[%c4, %c0] : memref<32x64xi32>
          %b5 = memref.load %bias2d[%c5, %c0] : memref<32x64xi32>
          %b6 = memref.load %bias2d[%c6, %c0] : memref<32x64xi32>
          %b7 = memref.load %bias2d[%c7, %c0] : memref<32x64xi32>
          %b8 = memref.load %bias2d[%c8, %c0] : memref<32x64xi32>
          %b9 = memref.load %bias2d[%c9, %c0] : memref<32x64xi32>
          %b10 = memref.load %bias2d[%c10, %c0] : memref<32x64xi32>
          %b11 = memref.load %bias2d[%c11, %c0] : memref<32x64xi32>
          %b12 = memref.load %bias2d[%c12, %c0] : memref<32x64xi32>
          %b13 = memref.load %bias2d[%c13, %c0] : memref<32x64xi32>
          %b14 = memref.load %bias2d[%c14, %c0] : memref<32x64xi32>
          %b15 = memref.load %bias2d[%c15, %c0] : memref<32x64xi32>
          %b16 = memref.load %bias2d[%c16, %c0] : memref<32x64xi32>
          %b17 = memref.load %bias2d[%c17, %c0] : memref<32x64xi32>
          %b18 = memref.load %bias2d[%c18, %c0] : memref<32x64xi32>
          %b19 = memref.load %bias2d[%c19, %c0] : memref<32x64xi32>
          %b20 = memref.load %bias2d[%c20, %c0] : memref<32x64xi32>
          %b21 = memref.load %bias2d[%c21, %c0] : memref<32x64xi32>
          %b22 = memref.load %bias2d[%c22, %c0] : memref<32x64xi32>
          %b23 = memref.load %bias2d[%c23, %c0] : memref<32x64xi32>
          %b24 = memref.load %bias2d[%c24, %c0] : memref<32x64xi32>
          %b25 = memref.load %bias2d[%c25, %c0] : memref<32x64xi32>
          %b26 = memref.load %bias2d[%c26, %c0] : memref<32x64xi32>
          %b27 = memref.load %bias2d[%c27, %c0] : memref<32x64xi32>
          %b28 = memref.load %bias2d[%c28, %c0] : memref<32x64xi32>
          %b29 = memref.load %bias2d[%c29, %c0] : memref<32x64xi32>
          %b30 = memref.load %bias2d[%c30, %c0] : memref<32x64xi32>
          %b31 = memref.load %bias2d[%c31, %c0] : memref<32x64xi32>
          %bv = vector.from_elements %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11, %b12, %b13, %b14, %b15, %b16, %b17, %b18, %b19, %b20, %b21, %b22, %b23, %b24, %b25, %b26, %b27, %b28, %b29, %b30, %b31 : vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 8: Multi-block CFG (param load in ^bb0, root in ^bb1) must
        // conservatively decline fusion without crashing.
        // CHECK-LABEL: func.func @cfg_different_block_no_fuse(
        // CHECK-NOT: llvm.inline_asm
        // CHECK: tosa.apply_scale
        func.func @cfg_different_block_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          cf.br ^bb1
        ^bb1:
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
            %bv2 = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
            %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
            %be = arith.extsi %bv2 : vector<1x32xi8> to vector<1x32xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
            scf.yield %r : vector<32x32xi32>
          }
          %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
          %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
          %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
          %sum = arith.addi %acc, %bb : vector<32x32xi32>
          %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
          %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
          %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
          %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
          vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
          return
        }

        // Negative 9: Multi-region scf.while parent (write in before region)
        // must conservatively decline fusion.
        // CHECK-LABEL: func.func @scf_while_hoisted_param_no_fuse(
        // CHECK-NOT: llvm.inline_asm
        // CHECK: tosa.apply_scale
        func.func @scf_while_hoisted_param_no_fuse(
            %a: memref<32x64xi8>, %b: memref<64x32xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<32x32xi8>, %cond: i1) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %c99_i32 = arith.constant 99 : i32
          %cst0 = arith.constant dense<0> : vector<32x32xi32>
          %cmin = arith.constant dense<-128> : vector<32x32xi32>
          %cmax = arith.constant dense<127> : vector<32x32xi32>
          %bv = vector.load %bias[%c0] : memref<32xi32>, vector<32xi32>
          %mv = vector.load %mul[%c0] : memref<32xi32>, vector<32xi32>
          %sv = vector.load %shift[%c0] : memref<32xi8>, vector<32xi8>
          scf.while : () -> () {
            memref.store %c99_i32, %bias[%c0] : memref<32xi32>
            scf.condition(%cond)
          } do {
            %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<32x32xi32>) {
              %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<32x64xi8>, vector<32x1xi8>
              %bv2 = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x32xi8>, vector<1x32xi8>
              %ae = arith.extsi %av : vector<32x1xi8> to vector<32x1xi32>
              %be = arith.extsi %bv2 : vector<1x32xi8> to vector<1x32xi32>
              %r = vector.contract {
                indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
                iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
              } %ae, %be, %it : vector<32x1xi32>, vector<1x32xi32> into vector<32x32xi32>
              scf.yield %r : vector<32x32xi32>
            }
            %bb = vector.broadcast %bv : vector<32xi32> to vector<32x32xi32>
            %mb = vector.broadcast %mv : vector<32xi32> to vector<32x32xi32>
            %sb = vector.broadcast %sv : vector<32xi8> to vector<32x32xi8>
            %sum = arith.addi %acc, %bb : vector<32x32xi32>
            %sc = tosa.apply_scale %sum, %mb, %sb rounding_mode<DOUBLE_ROUND> : (vector<32x32xi32>, vector<32x32xi32>, vector<32x32xi8>) -> vector<32x32xi32>
            %lo = arith.maxsi %sc, %cmin : vector<32x32xi32>
            %hi = arith.minsi %lo, %cmax : vector<32x32xi32>
            %tr = arith.trunci %hi : vector<32x32xi32> to vector<32x32xi8>
            vector.transfer_write %tr, %out[%c0, %c0] {in_bounds = [true, true]} : vector<32x32xi8>, memref<32x32xi8>
            scf.yield
          }
          return
        }

        // CHECK-LABEL: func.func @dual_stores(
        // CHECK-SAME: %[[OUTdual:[a-zA-Z0-9_]+]]: memref<2x8xi32>, %[[TRdual:[a-zA-Z0-9_]+]]: memref<8x2xi32>
        // CHECK: vector.store {{.*}}, %[[OUTdual]]
        // CHECK: memref.extract_strided_metadata %[[TRdual]]
        // CHECK: llvm.inline_asm has_side_effects
        func.func @dual_stores(
            %a: memref<2x64xi8>, %b: memref<64x8xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<2x8xi32>, %tr: memref<8x2xi32>) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<2x8xi32>
          %cmin = arith.constant dense<-128> : vector<2x8xi32>
          %cmax = arith.constant dense<127> : vector<2x8xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<2x8xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<2x64xi8>, vector<2x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x8xi8>, vector<1x8xi8>
            %ae = arith.extsi %av : vector<2x1xi8> to vector<2x1xi32>
            %be = arith.extsi %bv : vector<1x8xi8> to vector<1x8xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<2x1xi32>, vector<1x8xi32> into vector<2x8xi32>
            scf.yield %r : vector<2x8xi32>
          }
          %c2 = arith.constant 2 : index
          %c3 = arith.constant 3 : index
          %c4 = arith.constant 4 : index
          %c5 = arith.constant 5 : index
          %c6 = arith.constant 6 : index
          %c7 = arith.constant 7 : index
          %v0 = vector.extract %acc[0] : vector<8xi32> from vector<2x8xi32>
          vector.store %v0, %out[%c0, %c0] : memref<2x8xi32>, vector<8xi32>
          %v1 = vector.extract %acc[1] : vector<8xi32> from vector<2x8xi32>
          vector.store %v1, %out[%c1, %c0] : memref<2x8xi32>, vector<8xi32>
          %t0 = vector.shuffle %v0, %v1 [0,8] : vector<8xi32>, vector<8xi32>
          vector.store %t0, %tr[%c0, %c0] : memref<8x2xi32>, vector<2xi32>
          %t1 = vector.shuffle %v0, %v1 [1,9] : vector<8xi32>, vector<8xi32>
          vector.store %t1, %tr[%c1, %c0] : memref<8x2xi32>, vector<2xi32>
          %t2 = vector.shuffle %v0, %v1 [2,10] : vector<8xi32>, vector<8xi32>
          vector.store %t2, %tr[%c2, %c0] : memref<8x2xi32>, vector<2xi32>
          %t3 = vector.shuffle %v0, %v1 [3,11] : vector<8xi32>, vector<8xi32>
          vector.store %t3, %tr[%c3, %c0] : memref<8x2xi32>, vector<2xi32>
          %t4 = vector.shuffle %v0, %v1 [4,12] : vector<8xi32>, vector<8xi32>
          vector.store %t4, %tr[%c4, %c0] : memref<8x2xi32>, vector<2xi32>
          %t5 = vector.shuffle %v0, %v1 [5,13] : vector<8xi32>, vector<8xi32>
          vector.store %t5, %tr[%c5, %c0] : memref<8x2xi32>, vector<2xi32>
          %t6 = vector.shuffle %v0, %v1 [6,14] : vector<8xi32>, vector<8xi32>
          vector.store %t6, %tr[%c6, %c0] : memref<8x2xi32>, vector<2xi32>
          %t7 = vector.shuffle %v0, %v1 [7,15] : vector<8xi32>, vector<8xi32>
          vector.store %t7, %tr[%c7, %c0] : memref<8x2xi32>, vector<2xi32>
          return
        }

        // CHECK-LABEL: func.func @read_stores(
        // CHECK-SAME: %[[OUTread:[a-zA-Z0-9_]+]]: memref<2x8xi32>, %[[TRread:[a-zA-Z0-9_]+]]: memref<8x2xi32>
        // CHECK: vector.store {{.*}}, %[[OUTread]]
        // CHECK: memref.load %[[OUTread]]
        // CHECK: {{(vector|memref).store .*}}, %[[TRread]]
        func.func @read_stores(
            %a: memref<2x64xi8>, %b: memref<64x8xi8>,
            %bias: memref<32xi32>, %mul: memref<32xi32>, %shift: memref<32xi8>,
            %out: memref<2x8xi32>, %tr: memref<8x2xi32>) -> i32 {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0_i8 = arith.constant 0 : i8
          %cst0 = arith.constant dense<0> : vector<2x8xi32>
          %cmin = arith.constant dense<-128> : vector<2x8xi32>
          %cmax = arith.constant dense<127> : vector<2x8xi32>
          %acc = scf.for %k = %c0 to %c64 step %c1 iter_args(%it = %cst0) -> (vector<2x8xi32>) {
            %av = vector.transfer_read %a[%c0, %k], %c0_i8 {in_bounds = [true, true]} : memref<2x64xi8>, vector<2x1xi8>
            %bv = vector.transfer_read %b[%k, %c0], %c0_i8 {in_bounds = [true, true]} : memref<64x8xi8>, vector<1x8xi8>
            %ae = arith.extsi %av : vector<2x1xi8> to vector<2x1xi32>
            %be = arith.extsi %bv : vector<1x8xi8> to vector<1x8xi32>
            %r = vector.contract {
              indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
              iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>
            } %ae, %be, %it : vector<2x1xi32>, vector<1x8xi32> into vector<2x8xi32>
            scf.yield %r : vector<2x8xi32>
          }
          %c2 = arith.constant 2 : index
          %c3 = arith.constant 3 : index
          %c4 = arith.constant 4 : index
          %c5 = arith.constant 5 : index
          %c6 = arith.constant 6 : index
          %c7 = arith.constant 7 : index
          %acc2 = arith.addi %acc, %cmax : vector<2x8xi32>
          %v0 = vector.extract %acc2[0] : vector<8xi32> from vector<2x8xi32>
          vector.store %v0, %out[%c0, %c0] : memref<2x8xi32>, vector<8xi32>
          %v1 = vector.extract %acc2[1] : vector<8xi32> from vector<2x8xi32>
          vector.store %v1, %out[%c1, %c0] : memref<2x8xi32>, vector<8xi32>
          %snap = memref.load %out[%c0, %c0] : memref<2x8xi32>
          %t0 = vector.shuffle %v0, %v1 [0,8] : vector<8xi32>, vector<8xi32>
          vector.store %t0, %tr[%c0, %c0] : memref<8x2xi32>, vector<2xi32>
          %t1 = vector.shuffle %v0, %v1 [1,9] : vector<8xi32>, vector<8xi32>
          vector.store %t1, %tr[%c1, %c0] : memref<8x2xi32>, vector<2xi32>
          %t2 = vector.shuffle %v0, %v1 [2,10] : vector<8xi32>, vector<8xi32>
          vector.store %t2, %tr[%c2, %c0] : memref<8x2xi32>, vector<2xi32>
          %t3 = vector.shuffle %v0, %v1 [3,11] : vector<8xi32>, vector<8xi32>
          vector.store %t3, %tr[%c3, %c0] : memref<8x2xi32>, vector<2xi32>
          %t4 = vector.shuffle %v0, %v1 [4,12] : vector<8xi32>, vector<8xi32>
          vector.store %t4, %tr[%c4, %c0] : memref<8x2xi32>, vector<2xi32>
          %t5 = vector.shuffle %v0, %v1 [5,13] : vector<8xi32>, vector<8xi32>
          vector.store %t5, %tr[%c5, %c0] : memref<8x2xi32>, vector<2xi32>
          %t6 = vector.shuffle %v0, %v1 [6,14] : vector<8xi32>, vector<8xi32>
          vector.store %t6, %tr[%c6, %c0] : memref<8x2xi32>, vector<2xi32>
          %t7 = vector.shuffle %v0, %v1 [7,15] : vector<8xi32>, vector<8xi32>
          vector.store %t7, %tr[%c7, %c0] : memref<8x2xi32>, vector<2xi32>
          return %snap : i32
        }
      }
    }
  }
}
