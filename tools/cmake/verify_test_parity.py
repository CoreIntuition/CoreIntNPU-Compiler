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
"""Verifies CTest CI suite coverage parity against Bazel //tests:ci."""

import argparse
from collections import Counter
import re
import subprocess
import sys

# Required CI test packages and minimum expected test counts matching //tests:ci.
REQUIRED_SUITES = {
    "iree_pjrt/common": 2,
    "metrics/tests/compiler": 6,
    "metrics/tests/report": 1,
    "metrics/tests/runtime": 8,
    "metrics/tests/tools": 5,
    "tests/dma": 7,
    "tests/examples": 6,
    "tests/fpga": 2,
    "tests/models/linalg": 1402,
    "tests/models/stablehlo": 1928,
    "tests/python-bindings": 2,
    "tests/runtime": 4,
    "tests/spike": 8,
    "tests/transforms": 20,
}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--preset", default="dev")
  parser.add_argument(
      "--build-dir",
      default=None,
      help="Explicit CMake build directory (overrides --preset).",
  )
  parser.add_argument("--require-verilator", action="store_true")
  args = parser.parse_args()

  if args.build_dir:
    cmd = ["ctest", "--test-dir", args.build_dir, "-L", "ci", "-N"]
  else:
    cmd = ["ctest", "--preset", args.preset, "-L", "ci", "-N"]

  res = subprocess.run(
      cmd,
      capture_output=True,
      text=True,
      check=True,
  )
  tests = []
  for line in res.stdout.splitlines():
    m = re.match(r"^\s*Test\s+#\d+:\s+(\S+)\s*$", line)
    if m:
      tests.append(m.group(1))

  required = dict(REQUIRED_SUITES)
  if args.require_verilator:
    required["tests/verilator"] = 7

  counts = Counter()
  for t in tests:
    for prefix in required:
      if t.startswith(prefix + "/"):
        counts[prefix] += 1
        break

  failed = False
  print(f"Total CTest -L ci tests discovered: {len(tests)}")
  for suite, min_cnt in sorted(required.items()):
    actual = counts[suite]
    status = "PASS" if actual >= min_cnt else "FAIL"
    print(f"  [{status}] {suite:26s}: {actual:4d} (expected >= {min_cnt})")
    if actual < min_cnt:
      failed = True

  if failed:
    sys.exit(1)
  print("CTest CI parity check PASSED.")


if __name__ == "__main__":
  main()
