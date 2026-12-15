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
"""Scripted, idempotent Coral NPU -> CoreInt NPU rebranding engine.

Designed for both one-time Phase 3 migration and repeated replay on
`upstream-rebranded` during automated upstream syncs. Uses Python stdlib only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


GOOGLE_COPYRIGHT_RE = re.compile(
    r"^(?P<prefix>\s*(?:#|//|\*|<!--|--|;;)?\s*)Copyright\b.*Google LLC.*$"
)


@dataclass
class RebrandRules:
  replacements: list[tuple[str, str]]
  path_replacements: list[tuple[str, str]]
  exclude_path_globs: list[str]
  keep_line_markers: list[str]
  binary_extensions: set[str]
  modification_notice: str

  @classmethod
  def load(cls, path: Path) -> "RebrandRules":
    data = json.loads(path.read_text(encoding="utf-8"))
    return cls(
        replacements=[(a, b) for a, b in data["replacements"]],
        path_replacements=[(a, b) for a, b in data["path_replacements"]],
        exclude_path_globs=list(data["exclude_path_globs"]),
        keep_line_markers=list(data["keep_line_markers"]),
        binary_extensions={e.lower() for e in data["binary_extensions"]},
        modification_notice=data["modification_notice"],
    )


def is_excluded_path(rel_posix: str, globs: list[str]) -> bool:
  for pattern in globs:
    if pattern.endswith("/**"):
      prefix = pattern[:-3]
      if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
        return True
    elif pattern.startswith("**/"):
      suffix_pat = pattern[3:]
      if fnmatch(rel_posix, suffix_pat) or fnmatch(Path(rel_posix).name, suffix_pat):
        return True
    elif fnmatch(rel_posix, pattern):
      return True
  return False


def is_binary_file(path: Path, binary_exts: set[str]) -> bool:
  if path.suffix.lower() in binary_exts:
    return True
  try:
    with path.open("rb") as f:
      chunk = f.read(4096)
    return b"\x00" in chunk
  except OSError:
    return True


def transform_rel_path(rel_posix: str, path_replacements: list[tuple[str, str]]) -> str:
  parts = rel_posix.split("/")
  new_parts = []
  for part in parts:
    updated = part
    for old, new in path_replacements:
      updated = updated.replace(old, new)
    new_parts.append(updated)
  return "/".join(new_parts)


def is_kept_line(line: str, keep_markers: list[str]) -> bool:
  for marker in keep_markers:
    if marker in line:
      return True
  if GOOGLE_COPYRIGHT_RE.match(line):
    return True
  return False


def transform_text(text: str, rules: RebrandRules) -> tuple[str, bool]:
  lines = text.splitlines(keepends=True)
  out_lines: list[str] = []
  changed = False

  for line in lines:
    if is_kept_line(line, rules.keep_line_markers):
      out_lines.append(line)
      continue
    new_line = line
    for old, new in rules.replacements:
      if old in new_line:
        new_line = new_line.replace(old, new)
    if new_line != line:
      changed = True
    out_lines.append(new_line)

  if not changed:
    return text, False

  # Apache-2.0 §4(b): add modification notice beneath Google LLC copyright header.
  joined = "".join(out_lines)
  if rules.modification_notice not in joined:
    final_lines: list[str] = []
    inserted = False
    for line in out_lines:
      final_lines.append(line)
      if not inserted:
        m = GOOGLE_COPYRIGHT_RE.match(line.rstrip("\r\n"))
        if m:
          newline = "\r\n" if line.endswith("\r\n") else "\n"
          prefix = m.group("prefix")
          suffix = " -->" if "<!--" in prefix else ""
          final_lines.append(f"{prefix}{rules.modification_notice}{suffix}{newline}")
          inserted = True
    joined = "".join(final_lines)

  return joined, True


def list_repo_files(repo_dir: Path, use_git: bool) -> list[str]:
  if use_git:
    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(repo_dir),
        capture_output=True,
        check=True,
    )
    entries = [p for p in res.stdout.decode("utf-8").split("\x00") if p]
    # Filter out gitlink submodules (directories with .git inside or mode 160000).
    files = []
    for rel in entries:
      full = repo_dir / rel
      if full.is_file() and not full.is_symlink():
        files.append(rel)
    return sorted(files)

  files = []
  for root, dirs, filenames in os.walk(repo_dir):
    dirs[:] = sorted(d for d in dirs if d != ".git")
    for fn in sorted(filenames):
      full = Path(root) / fn
      if full.is_file() and not full.is_symlink():
        files.append(full.relative_to(repo_dir).as_posix())
  return sorted(files)


def rename_file(repo_dir: Path, old_rel: str, new_rel: str, use_git: bool) -> None:
  src = repo_dir / old_rel
  dst = repo_dir / new_rel
  dst.parent.mkdir(parents=True, exist_ok=True)
  if use_git:
    subprocess.run(
        ["git", "mv", old_rel, new_rel],
        cwd=str(repo_dir),
        check=True,
    )
  else:
    shutil.move(str(src), str(dst))
  # Prune empty ancestor directories left behind.
  parent = src.parent
  while parent != repo_dir and parent.exists():
    try:
      parent.rmdir()
      parent = parent.parent
    except OSError:
      break


def run_rebrand(
    repo_dir: Path,
    rules: RebrandRules,
    mode: str,
    use_git: bool,
) -> tuple[list[tuple[str, str]], list[str]]:
  tracked = list_repo_files(repo_dir, use_git)

  # 1. Plan path renames (deepest first to avoid directory collisions).
  planned_renames: list[tuple[str, str]] = []
  for rel in sorted(tracked, key=lambda p: (-p.count("/"), p)):
    if is_excluded_path(rel, rules.exclude_path_globs):
      continue
    new_rel = transform_rel_path(rel, rules.path_replacements)
    if new_rel != rel:
      planned_renames.append((rel, new_rel))

  if mode == "apply":
    for old_rel, new_rel in planned_renames:
      rename_file(repo_dir, old_rel, new_rel, use_git)
    tracked = list_repo_files(repo_dir, use_git)

  # 2. Plan/apply content rewrites.
  modified_files: list[str] = []
  for rel in tracked:
    if is_excluded_path(rel, rules.exclude_path_globs):
      continue
    full = repo_dir / rel
    if is_binary_file(full, rules.binary_extensions):
      continue
    try:
      raw = full.read_text(encoding="utf-8")
    except UnicodeDecodeError:
      continue
    updated, changed = transform_text(raw, rules)
    if changed:
      modified_files.append(rel)
      if mode == "apply":
        full.write_text(updated, encoding="utf-8")

  return planned_renames, modified_files


def main() -> int:
  parser = argparse.ArgumentParser(description="CoreInt NPU rebranding engine")
  parser.add_argument("--repo", default=".", help="Repository root directory")
  parser.add_argument(
      "--rules",
      default=str(Path(__file__).resolve().parent / "rebrand_rules.json"),
      help="Path to rebrand_rules.json",
  )
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--dry-run", action="store_true")
  group.add_argument("--apply", action="store_true")
  group.add_argument("--check", action="store_true")
  parser.add_argument("--no-git", action="store_true", help="Operate on filesystem without git")
  args = parser.parse_args()

  repo_dir = Path(args.repo).resolve()
  rules = RebrandRules.load(Path(args.rules).resolve())
  mode = "apply" if args.apply else ("check" if args.check else "dry-run")

  renames, modified = run_rebrand(repo_dir, rules, mode=mode, use_git=not args.no_git)

  print(f"[rebrand:{mode}] path renames: {len(renames)}, content edits: {len(modified)}")
  if mode in ("dry-run", "check"):
    for old_p, new_p in renames[:20]:
      print(f"  RENAME: {old_p} -> {new_p}")
    if len(renames) > 20:
      print(f"  ... ({len(renames) - 20} more renames)")
    for f in modified[:20]:
      print(f"  MODIFY: {f}")
    if len(modified) > 20:
      print(f"  ... ({len(modified) - 20} more files)")

  if mode == "check" and (renames or modified):
    print("FAIL: Repository is not fully rebranded / idempotent.", file=sys.stderr)
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
