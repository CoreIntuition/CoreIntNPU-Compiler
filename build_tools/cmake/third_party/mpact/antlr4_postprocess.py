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
"""Run ANTLR4 C++ codegen and apply MPACT's nested namespace post-processing.

Replicates mpact-sim's mpact/sim/decoder/antlr_cc.bzl cleanly without GNU/BSD
sed portability issues.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys


def to_c_macro_name(filename: str) -> str:
  chars = [c if "A" <= c <= "Z" else "_" for c in filename.upper()]
  return "ANTLR4_GEN_" + "".join(chars)


def postprocess_file(path: Path, namespaces: list[str]) -> None:
  text = path.read_text(encoding="utf-8")

  # 1. Nested namespace adjustment (matching antlr_cc.bzl).
  if len(namespaces) > 1:
    first = namespaces[0]
    rest = namespaces[1:]
    if path.suffix == ".h":
      open_extra = "\n".join(f"namespace {ns} {{" for ns in rest)
      close_extra = "\n".join(f"}}  // namespace {ns}" for ns in reversed(rest))
      text = text.replace(f"namespace {first} {{", f"namespace {first} {{\n{open_extra}", 1)
      text = text.replace(
          f"}}  // namespace {first}",
          f"{close_extra}\n}}  // namespace {first}",
          1,
      )
    else:
      full_ns = "::".join(namespaces)
      text = text.replace(f"using namespace {first};", f"using namespace {full_ns};")

  # 2. Rewrite #include "antlr4-runtime.h" -> "antlr4-runtime/antlr4-runtime.h".
  text = re.sub(r'(?<!antlr4-runtime/)antlr4-runtime\.h', 'antlr4-runtime/antlr4-runtime.h', text)

  # 3. Replace #pragma once with include guard (matching antlr_cc.bzl).
  if re.search(r"^#pragma once\b", text, flags=re.MULTILINE):
    macro = to_c_macro_name(path.name)
    text = re.sub(
        r"^#pragma once\b",
        f"#ifndef {macro}\n#define {macro}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text += f"\n#endif  // {macro}\n"

  path.write_text(text, encoding="utf-8")


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--java", required=True)
  parser.add_argument("--antlr-jar", required=True)
  parser.add_argument("--grammar", required=True)
  parser.add_argument("--out-dir", required=True)
  parser.add_argument("--namespaces", required=True, help="Comma-separated C++ namespaces")
  parser.add_argument("--listener", action="store_true")
  parser.add_argument("--visitor", action="store_true")
  parser.add_argument("--outputs", nargs="+", required=True)
  args = parser.parse_args()

  namespaces = [ns.strip() for ns in args.namespaces.split(",") if ns.strip()]
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  cmd = [
      args.java,
      "-jar",
      args.antlr_jar,
      args.grammar,
      "-visitor" if args.visitor else "-no-visitor",
      "-listener" if args.listener else "-no-listener",
      "-Dlanguage=Cpp",
      "-package",
      namespaces[0],
      "-o",
      str(out_dir),
      "-Xexact-output-dir",
  ]
  subprocess.run(cmd, check=True)

  for out_name in args.outputs:
    out_path = out_dir / out_name
    if not out_path.is_file():
      print(f"ERROR: expected ANTLR4 output missing: {out_path}", file=sys.stderr)
      return 1
    postprocess_file(out_path, namespaces)
  return 0


if __name__ == "__main__":
  sys.exit(main())
