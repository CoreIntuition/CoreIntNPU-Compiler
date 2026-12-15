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
"""CI guard verifying zero stray Coral brand references and Apache-2.0 compliance."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

from rebrand import (
    RebrandRules,
    is_binary_file,
    is_excluded_path,
    is_kept_line,
    list_repo_files,
)

CORAL_RE = re.compile(r"coral", re.IGNORECASE)


def check_repo(repo_dir: Path, rules: RebrandRules, use_git: bool = True) -> list[str]:
  violations: list[str] = []

  if not (repo_dir / "LICENSE").is_file():
    violations.append("MISSING COMPLIANCE FILE: LICENSE")
  if not (repo_dir / "NOTICE").is_file():
    violations.append("MISSING COMPLIANCE FILE: NOTICE")

  tracked = list_repo_files(repo_dir, use_git=use_git)
  for rel in tracked:
    if is_excluded_path(rel, rules.exclude_path_globs):
      continue
    if CORAL_RE.search(rel):
      violations.append(f"PATH: {rel}")

    full = repo_dir / rel
    if is_binary_file(full, rules.binary_extensions):
      continue
    try:
      text = full.read_text(encoding="utf-8")
    except UnicodeDecodeError:
      continue
    for lineno, line in enumerate(text.splitlines(), start=1):
      if is_kept_line(line, rules.keep_line_markers):
        continue
      if CORAL_RE.search(line):
        snippet = line.strip()
        if len(snippet) > 120:
          snippet = snippet[:117] + "..."
        violations.append(f"CONTENT: {rel}:{lineno}: {snippet}")

  return violations


def main() -> int:
  parser = argparse.ArgumentParser(description="Verify zero stray Coral references")
  parser.add_argument("--repo", default=".")
  parser.add_argument(
      "--rules",
      default=str(Path(__file__).resolve().parent / "rebrand_rules.json"),
  )
  parser.add_argument("--no-git", action="store_true")
  parser.add_argument("--max-show", type=int, default=60)
  args = parser.parse_args()

  repo_dir = Path(args.repo).resolve()
  rules = RebrandRules.load(Path(args.rules).resolve())
  violations = check_repo(repo_dir, rules, use_git=not args.no_git)

  if violations:
    print(f"FAIL: Found {len(violations)} Coral brand / compliance violation(s):", file=sys.stderr)
    for v in violations[: args.max_show]:
      print(f"  {v}", file=sys.stderr)
    if len(violations) > args.max_show:
      print(f"  ... ({len(violations) - args.max_show} more)", file=sys.stderr)
    return 1

  print("PASS: Zero non-whitelisted Coral references; LICENSE & NOTICE verified.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
