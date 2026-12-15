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
"""Idempotently apply patches and rewrite Bazel-only include paths in MPACT trees."""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys


def compute_fingerprint(patches: list[str], rewrite_isa: bool) -> str:
  h = hashlib.sha256()
  h.update(f"rewrite_isa={rewrite_isa}\n".encode())
  for p in patches:
    h.update(Path(p).read_bytes())
    h.update(b"\n---\n")
  return h.hexdigest()


def apply_patch(src_dir: Path, patch_file: Path) -> None:
  # Check if already applied (reverse check succeeds).
  rev = subprocess.run(
      ["patch", "-p1", "--dry-run", "-R", "-N", "-i", str(patch_file)],
      cwd=src_dir,
      capture_output=True,
      text=True,
      check=False,
  )
  if rev.returncode == 0:
    return
  # Prefer `patch --dry-run` before applying so a partial hunk failure never
  # dirties the tree; fall back to `git apply --recount` for hand-edited hunks.
  dry = subprocess.run(
      ["patch", "-p1", "--dry-run", "-N", "-i", str(patch_file)],
      cwd=src_dir,
      capture_output=True,
      text=True,
      check=False,
  )
  if dry.returncode == 0:
    fwd = subprocess.run(
        ["patch", "-p1", "-N", "-i", str(patch_file)],
        cwd=src_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if fwd.returncode == 0:
      return
  ga = subprocess.run(
      ["git", "apply", "--recount", "-p1", str(patch_file)],
      cwd=src_dir,
      capture_output=True,
      text=True,
      check=False,
  )
  if ga.returncode == 0:
    return
  print(
      f"ERROR applying patch {patch_file} in {src_dir}:\n"
      f"patch --dry-run:\n{dry.stdout}\n{dry.stderr}\n"
      f"git apply --recount:\n{ga.stdout}\n{ga.stderr}",
      file=sys.stderr,
  )
  sys.exit(1)


def rewrite_coralnpu_mpact_isa_includes(src_dir: Path) -> None:
  """Rewrite Bazel external/com_google_mpact-riscv/ includes to relative riscv/."""
  sim_dir = src_dir / "sim"
  if not sim_dir.is_dir():
    return
  for pattern in ("*.isa", "*.bin_fmt"):
    for f in sim_dir.glob(pattern):
      text = f.read_text(encoding="utf-8")
      updated = re.sub(
          r'external/(?:com_google_mpact-riscv|mpact-riscv\+)/riscv/',
          "riscv/",
          text,
      )
      if updated != text:
        f.write_text(updated, encoding="utf-8")


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--src-dir", required=True)
  parser.add_argument("--patches", nargs="*", default=[])
  parser.add_argument("--rewrite-coralnpu-mpact-isa", action="store_true")
  args = parser.parse_args()

  src_dir = Path(args.src_dir)
  stamp = src_dir / ".coreintnpu_patch_stamp"
  fp = compute_fingerprint(args.patches, args.rewrite_coralnpu_mpact_isa)
  if stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == fp:
    return 0

  for p in args.patches:
    if p:
      apply_patch(src_dir, Path(p))

  if args.rewrite_coralnpu_mpact_isa:
    rewrite_coralnpu_mpact_isa_includes(src_dir)

  stamp.write_text(fp + "\n", encoding="utf-8")
  return 0


if __name__ == "__main__":
  sys.exit(main())
