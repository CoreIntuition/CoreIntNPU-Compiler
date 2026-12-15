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
the op_tests_<type>.bzl definitions (zero Bazel dependency).
"""

import argparse
from pathlib import Path
import sys


def parse_instance_to_suffix(instance) -> str:
  instance_str = instance[0] if isinstance(instance, (tuple, list)) else instance
  tag_pos = instance_str.find(", [")
  inst_cli = instance_str[:tag_pos] if tag_pos != -1 else instance_str
  return (
      inst_cli.replace(")(", "-")
      .replace("(", "")
      .replace(")", "")
      .replace(",", "_")
  )


def collect_expected_for_spec(spec_file: Path, target_dir: str) -> set[str]:
  """Evaluate an op_tests_<type>.bzl file in a restricted Python namespace."""
  expected: set[str] = set()

  def fake_load(*_args, **_kwargs):
    return None

  def fake_op_tests(name, instances=(), test="", target_dir=target_dir, **_kw):
    base = Path(test).stem if test else name
    for inst in instances:
      suffix = parse_instance_to_suffix(inst)
      expected.add(f"{target_dir}/{base}_{suffix}_check.mlir")

  ns = {
      "load": fake_load,
      "op_tests": fake_op_tests,
  }
  code = spec_file.read_text(encoding="utf-8")
  exec(compile(code, str(spec_file), "exec"), ns, ns)  # noqa: S102

  # Find and call the single exported registrar function (*_op_tests_*).
  registrars = [
      fn
      for fn_name, fn in ns.items()
      if callable(fn) and "_op_tests_" in fn_name
  ]
  if len(registrars) != 1:
    raise RuntimeError(
        f"Expected 1 *_op_tests_* registrar in {spec_file}, found {len(registrars)}"
    )
  registrars[0](
      check_mlir_files=[],
      generation_targets=[],
      target_dir=target_dir,
  )
  return expected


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
  all_missing: list[str] = []
  all_stale: list[str] = []

  for dtype in args.types:
    spec_file = pkg_dir / f"op_tests_{dtype}.bzl"
    if not spec_file.is_file():
      print(f"ERROR: spec file not found: {spec_file}", file=sys.stderr)
      return 1
    target_dir = f"generated_{dtype}"
    expected = collect_expected_for_spec(spec_file, target_dir)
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
