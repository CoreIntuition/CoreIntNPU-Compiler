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
"""Pure-Python verification that static generated_*/*_check.mlir files match
generated_manifest.json (zero Bazel dependency).
"""

import argparse
import json
from pathlib import Path
import sys


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--package-dir", required=True)
  parser.add_argument(
      "--types",
      nargs="+",
      default=["bf16", "f32", "i16", "i32", "i8"],
  )
  args = parser.parse_args()

  pkg_dir = Path(args.package_dir).resolve()
  manifest_path = pkg_dir / "generated_manifest.json"
  if not manifest_path.is_file():
    print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
    return 1

  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  all_missing: list[str] = []
  all_stale: list[str] = []

  for dtype in args.types:
    if dtype not in manifest:
      print(f"ERROR: dtype '{dtype}' missing from {manifest_path}", file=sys.stderr)
      return 1
    expected = set(manifest[dtype])
    target_dir = f"generated_{dtype}"
    gen_dir = pkg_dir / target_dir
    existing = {
        f"{target_dir}/{p.name}"
        for p in (gen_dir.glob("*_check.mlir") if gen_dir.is_dir() else [])
    }
    all_missing.extend(sorted(expected - existing))
    all_stale.extend(sorted(existing - expected))

  if all_missing or all_stale:
    if all_missing:
      print(f"ERROR: {len(all_missing)} missing generated check tests:", file=sys.stderr)
      for f in all_missing[:30]:
        print(f"  MISSING: {f}", file=sys.stderr)
    if all_stale:
      print(f"ERROR: {len(all_stale)} stale generated check tests:", file=sys.stderr)
      for f in all_stale[:30]:
        print(f"  STALE:   {f}", file=sys.stderr)
    return 1

  print(f"PASS: generated check tests in {pkg_dir.name} are in sync ({len(args.types)} types).")
  return 0


if __name__ == "__main__":
  sys.exit(main())
