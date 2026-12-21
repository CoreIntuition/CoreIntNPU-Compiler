# Verify a 256-PE kernel on CoreIntNPU

Use matching CoreIntNPU hardware and compiler checkouts with their submodules
initialized. Run the commands below from the compiler checkout. Set `HW` to the
absolute path of the hardware checkout. The hardware checkout pins the MPACT
revision that supports configurable vector widths.

## Compile and compare both targets

Follow the [build prerequisites](../../README.md) first. In a fresh checkout,
apply the compiler patches in order and build the tools.

```bash
export HW="$(realpath ../coreintnpu)"
export CC=clang CXX=clang++
./scripts/patch-third_party.sh all
cmake -G Ninja -B build/dev -S .
cmake --build build/dev --target iree-compile
compiler="$PWD"
(
  cd "$HW"
  cmake --preset dev -B build/pe256 \
    -DCOREINTNPU_MPACT_VLEN=256 \
    -DCOREINTNPU_PE256_COMPILER_DIR="$compiler"
  cmake --build build/pe256 --target pe256_check_deps
  ctest --test-dir build/pe256 -L pe256 -V
)
```

For a different compiler build directory set `COREINTNPU_PE256_IREE_COMPILE`
to the absolute path of `iree-compile` during hardware configuration. Keep a
separate build directory for the default 128-bit simulator.

The tests compile nonconstant `linalg.matmul`, check the Zvt instruction and
extension version, then link the generated dispatch object with the RV32 CRT.
The firmware calls the IREE local executable entry point with three buffers.
Each pair of tests uses the same ELF, deterministic signed inputs and an exact
integer reference. The BF16 cases use small integral values with exactly
representable products and FP32 partial sums. Both runners compare every output
bit and print ELF and result hashes. The RTL test uses generic SRAM, a 256-bit
LSU and a 32 by 32 tile. The cycle counts include firmware overhead. Simulator
instruction counts and RTL cycles measure different quantities.

## Run a VMFB on the 256-bit MPACT runtime

The compiler runtime uses a shared library with the HAL simulator API. Build
it from the same MPACT source with the compiler's runtime patches. Keep this
library separate from the hardware verification Python binding.

```bash
patches=$(printf '%s;' "$PWD"/mpact-riscv-000*.patch)
cmake -G Ninja -S "$HW/third_party/coreintnpu_mpact" -B build/mpact-pe256 \
  -DCMAKE_BUILD_TYPE=Release -DCOREINTNPU_MPACT_VLEN=256 \
  "-DCOREINTNPU_MPACT_RISCV_PATCHES=${patches%;}" \
  "-DCOREINTNPU_MPACT_PATCHES=$PWD/coreintnpu-mpact-0001-vme-m4-and-dma.patch"
cmake --build build/mpact-pe256 --target coreintnpu_simulator_mpact
cmake --build build/dev --target iree-run-module
tools=build/dev/third_party/iree/tools
LD_LIBRARY_PATH="$PWD/build/mpact-pe256" "$tools/iree-run-module" \
  --device=coreintnpu --simulator=mpact --module=gemm.vmfb \
  --function=main --input=32x64xi8=@lhs.bin --input=64x32xi8=@rhs.bin \
  --output=@out.bin
```

For that invocation supply a matching signed INT8 32 by 32 by 64 GEMM module
and row-major binary inputs. Compile with `--iree-hal-target-device=coreintnpu`
and the target features in `tests/cocotb/vme_test/pe256_compile.py` in the
hardware checkout. In particular, specify `+zvl256b` and `+zvti8i32mm`.
