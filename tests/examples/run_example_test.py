#!/usr/bin/env python3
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
"""End-to-end runner for CoreIntNPU AOT example CTest cases.

Mirrors tests/examples/defs.bzl:
  1. Exports the example model to MLIR via --export-script
  2. Compiles MLIR -> VMFB via --iree-compile
  3. Runs --runner-script --vmfb=... --check=<reference.npy> --simulator=...
"""

import argparse
import os
import subprocess
import sys


def run_step(name, cmd, env, cwd=None):
  print(f"[example-test] {name}: {' '.join(cmd)}", flush=True)
  res = subprocess.run(cmd, env=env, cwd=cwd)
  if res.returncode != 0:
    print(f"[example-test] FAILED step '{name}' with exit code {res.returncode}",
          file=sys.stderr, flush=True)
    sys.exit(res.returncode)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--name", required=True)
  parser.add_argument("--export-script", required=True)
  parser.add_argument("--runner-script", required=True)
  parser.add_argument("--reference", required=True)
  parser.add_argument("--iree-compile", required=True)
  parser.add_argument("--work-dir", required=True)
  parser.add_argument("--cache-dir", required=True)
  parser.add_argument("--simulator", default="mpact")
  parser.add_argument("--highmem", action="store_true")
  parser.add_argument("--highmem-ld", default="")
  args = parser.parse_args()

  os.makedirs(args.work_dir, exist_ok=True)
  os.makedirs(args.cache_dir, exist_ok=True)

  mlir_path = os.path.join(args.work_dir, f"{args.name}.mlir")
  vmfb_path = os.path.join(args.work_dir, f"{args.name}.vmfb")

  env = os.environ.copy()
  # Direct downloaded pretrained weights (.h5/.tflite) into a shared cache dir
  # so source tree stays clean and repeated test runs avoid re-downloading.
  env["BUILD_WORKING_DIRECTORY"] = args.cache_dir

  # Step 1: Export MLIR
  run_step(
      "export",
      [sys.executable, args.export_script, f"--output={mlir_path}"],
      env=env,
      cwd=args.work_dir,
  )

  # Step 2: Compile VMFB
  compile_cmd = [
      args.iree_compile,
      "--iree-hal-target-device=local",
      "--iree-hal-local-target-device-backends=llvm-cpu",
      "--iree-llvmcpu-target-cpu=host",
      "--iree-hal-target-device=coreintnpu",
  ]
  if args.highmem:
    compile_cmd.extend([
        "--coreintnpu-dtcm-size-kb=1024",
        f"--coreintnpu-linker-script-path={args.highmem_ld}",
    ])
  compile_cmd.extend([mlir_path, "-o", vmfb_path])
  run_step("compile", compile_cmd, env=env, cwd=args.work_dir)

  # Step 3: Execute and verify against reference.npy
  run_step(
      "run",
      [
          sys.executable,
          args.runner_script,
          f"--vmfb={vmfb_path}",
          f"--check={args.reference}",
          f"--simulator={args.simulator}",
      ],
      env=env,
      cwd=args.work_dir,
  )


if __name__ == "__main__":
  main()
