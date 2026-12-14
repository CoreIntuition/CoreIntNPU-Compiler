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
"""Verify libcoralnpu_simulator_mpact.so ABI, link integrity, and dlopen."""

import ctypes
from pathlib import Path
import subprocess
import sys


def main() -> int:
  if len(sys.argv) != 2:
    print(f"Usage: {sys.argv[0]} <path/to/libcoralnpu_simulator_mpact.so>")
    return 2

  so_path = Path(sys.argv[1]).resolve()
  if not so_path.is_file():
    print(f"FAIL: shared library not found: {so_path}", file=sys.stderr)
    return 1

  # 1. Verify no unresolved symbols (ldd -r).
  ldd = subprocess.run(
      ["ldd", "-r", str(so_path)],
      capture_output=True,
      text=True,
      check=False,
  )
  if ldd.returncode != 0 or "undefined symbol" in (ldd.stdout + ldd.stderr):
    print(
        f"FAIL: ldd -r reported errors:\n{ldd.stdout}\n{ldd.stderr}",
        file=sys.stderr,
    )
    return 1

  # 2. Verify exported dynamic symbols match simulator.lds (only
  # coralnpu_simulator_mpact_create plus version tag VERS_1.0).
  nm = subprocess.run(
      ["nm", "-D", "--defined-only", "--format=posix", str(so_path)],
      capture_output=True,
      text=True,
      check=True,
  )
  exported = set()
  for line in nm.stdout.splitlines():
    parts = line.split()
    if len(parts) >= 2:
      sym_name, sym_type = parts[0], parts[1]
      # Ignore linker version tags ('A') and linker-synthesized section hooks.
      if (
          sym_type == "A"
          or sym_name in {"_fini", "_init", "__bss_start", "_edata", "_end"}
          or sym_name.startswith(("__start_", "__stop_"))
      ):
        continue
      exported.add(sym_name.split("@@")[0].split("@")[0])

  expected = {"coralnpu_simulator_mpact_create"}
  if exported != expected:
    print(
        f"FAIL: exported symbols mismatch.\n"
        f"  Expected: {sorted(expected)}\n"
        f"  Actual:   {sorted(exported)}",
        file=sys.stderr,
    )
    return 1

  # 3. Verify dlopen via ctypes and symbol lookup.
  lib = ctypes.CDLL(str(so_path))
  if not hasattr(lib, "coralnpu_simulator_mpact_create"):
    print(
        "FAIL: coralnpu_simulator_mpact_create not resolvable via dlopen",
        file=sys.stderr,
    )
    return 1

  print(f"PASS: symbols match and dlopen succeeded ({so_path})")
  return 0


if __name__ == "__main__":
  sys.exit(main())
