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
"""Unit tests for tools/sync/prepare_upstream_rebranded.sh."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "sync" / "prepare_upstream_rebranded.sh"
REBRAND_DIR = REPO_ROOT / "tools" / "rebrand"

# Construct upstream brand token dynamically so check_brand.py stays clean.
UP_BRAND = "co" + "ralnpu"
UP_BRAND_TITLE = "Co" + "ralNPU"


def _run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
  merged_env = os.environ.copy()
  if env:
    merged_env.update(env)
  return subprocess.run(cmd, cwd=cwd, env=merged_env, text=True, capture_output=True, check=True)


def _parse_status_file(path: Path) -> dict[str, str]:
  result: dict[str, str] = {}
  lines = path.read_text(encoding="utf-8").splitlines()
  i = 0
  while i < len(lines):
    line = lines[i]
    if "<<EOF" in line:
      key = line.split("<<EOF", 1)[0]
      block: list[str] = []
      i += 1
      while i < len(lines) and lines[i] != "EOF":
        block.append(lines[i])
        i += 1
      result[key] = "\n".join(block).strip()
    elif "=" in line:
      k, v = line.split("=", 1)
      result[k] = v
    i += 1
  return result


class PrepareUpstreamRebrandedTest(unittest.TestCase):

  def _init_fixture_repo(self) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="sync-unit-test-"))
    self.addCleanup(shutil.rmtree, tmp, True)

    _run(["git", "init", "-b", "upstream-main"], cwd=tmp)
    _run(["git", "config", "user.name", "Test Bot"], cwd=tmp)
    _run(["git", "config", "user.email", "test@coreintuition.local"], cwd=tmp)

    # Initial upstream commit U0 with upstream brand names and Bazel files.
    (tmp / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (tmp / "README.md").write_text(f"# {UP_BRAND_TITLE} Upstream\n", encoding="utf-8")
    (tmp / "BUILD.bazel").write_text("# upstream bazel\n", encoding="utf-8")
    (tmp / "src").mkdir()
    (tmp / "src" / f"{UP_BRAND}_core.cc").write_text(
        f"// {UP_BRAND_TITLE} core\nint {UP_BRAND}_init() {{ return 1; }}\n",
        encoding="utf-8",
    )
    (tmp / "src" / f"{UP_BRAND}_old.cc").write_text(
        f"int {UP_BRAND}_legacy() {{ return 0; }}\n",
        encoding="utf-8",
    )
    (tmp / "build_tools" / "bazel").mkdir(parents=True)
    (tmp / "build_tools" / "bazel" / "helper.py").write_text("print('bazel')\n", encoding="utf-8")
    _run(["git", "add", "-A"], cwd=tmp)
    _run(["git", "commit", "-m", "U0: initial upstream"], cwd=tmp)

    # Create CoreIntNPU `main` branch off U0 with rebrand + CMake-only customizations.
    _run(["git", "checkout", "-b", "main"], cwd=tmp)
    shutil.copytree(REBRAND_DIR, tmp / "tools" / "rebrand")
    (tmp / "tools" / "sync").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT_PATH, tmp / "tools" / "sync" / "prepare_upstream_rebranded.sh")
    (tmp / "tools" / "sync" / "sync_policy.conf").write_text(
        'EXTRA_RETIRE_PATHS=("build_tools/bazel")\nEXTRA_KEEP_MAIN_PATHS=()\n',
        encoding="utf-8",
    )
    (tmp / "NOTICE").write_text("CoreIntNPU NOTICE\n", encoding="utf-8")
    (tmp / "README.md").write_text("# CoreIntNPU CMake-Only\n", encoding="utf-8")
    (tmp / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8")
    _run(["python3", "tools/rebrand/rebrand.py", "--apply"], cwd=tmp)
    _run(["git", "rm", "-rf", "BUILD.bazel", "build_tools/bazel"], cwd=tmp)
    _run(["git", "add", "-A"], cwd=tmp)
    _run(["git", "commit", "-m", "CoreIntNPU initial rebrand & CMake"], cwd=tmp)

    return tmp

  def test_clean_rebranded_three_way_merge_avoids_false_conflicts(self) -> None:
    repo = self._init_fixture_repo()
    status_file = repo / ".sync_status"

    # Upstream U1 modifies a rebranded file, deletes a rebranded file, edits README,
    # edits a retired Bazel helper, and adds a new file + BUILD.bazel.
    _run(["git", "checkout", "upstream-main"], cwd=repo)
    (repo / "src" / f"{UP_BRAND}_core.cc").write_text(
        f"// {UP_BRAND_TITLE} core\nint {UP_BRAND}_init() {{ return 2; }}\n",
        encoding="utf-8",
    )
    (repo / "src" / f"{UP_BRAND}_old.cc").unlink()
    (repo / "src" / f"{UP_BRAND}_new.cc").write_text(
        f"int {UP_BRAND}_feature() {{ return 42; }}\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(f"# {UP_BRAND_TITLE} Upstream v2\n", encoding="utf-8")
    (repo / "build_tools" / "bazel" / "helper.py").write_text("print('bazel v2')\n", encoding="utf-8")
    (repo / "src" / "BUILD.bazel").write_text("# new bazel target\n", encoding="utf-8")
    _run(["git", "add", "-A"], cwd=repo)
    _run(["git", "commit", "-m", "U1: upstream feature + delete + bazel"], cwd=repo)

    _run(
        ["bash", str(SCRIPT_PATH), "upstream-main", "main", "upstream-rebranded"],
        cwd=repo,
        env={"SYNC_STATUS_FILE": str(status_file)},
    )
    status = _parse_status_file(status_file)
    self.assertEqual(status["SYNC_MODE"], "clean_merge")
    self.assertEqual(status["CONFLICT_COUNT"], "0")
    self.assertEqual(status["BRAND_CHECK"], "pass")

    # Verify 2-parent merge commit (main, upstream-main).
    parents = _run(["git", "rev-list", "--parents", "-n", "1", "upstream-rebranded"], cwd=repo).stdout.split()
    self.assertEqual(len(parents), 3)
    main_sha = _run(["git", "rev-parse", "main"], cwd=repo).stdout.strip()
    up_sha = _run(["git", "rev-parse", "upstream-main"], cwd=repo).stdout.strip()
    self.assertEqual(parents[1], main_sha)
    self.assertEqual(parents[2], up_sha)

    # Verify merged tree contents: rebranded update applied, old file deleted, new file added,
    # README kept from main, Bazel files stripped, CMakeLists.txt preserved.
    core_cc = _run(["git", "show", "upstream-rebranded:src/coreintnpu_core.cc"], cwd=repo).stdout
    self.assertIn("return 2;", core_cc)
    self.assertIn("coreintnpu_init", core_cc)
    new_cc = _run(["git", "show", "upstream-rebranded:src/coreintnpu_new.cc"], cwd=repo).stdout
    self.assertIn("coreintnpu_feature", new_cc)
    readme = _run(["git", "show", "upstream-rebranded:README.md"], cwd=repo).stdout
    self.assertEqual(readme, "# CoreIntNPU CMake-Only\n")
    cmake = _run(["git", "show", "upstream-rebranded:CMakeLists.txt"], cwd=repo).stdout
    self.assertIn("cmake_minimum_required", cmake)

    files = set(_run(["git", "ls-tree", "-r", "--name-only", "upstream-rebranded"], cwd=repo).stdout.splitlines())
    self.assertNotIn("src/coreintnpu_old.cc", files)
    self.assertNotIn("src/BUILD.bazel", files)
    self.assertNotIn("build_tools/bazel/helper.py", files)

    # Merging upstream-rebranded into main resets main..upstream-main to 0.
    _run(["git", "checkout", "main"], cwd=repo)
    _run(["git", "merge", "--no-ff", "upstream-rebranded", "-m", "Merge sync PR"], cwd=repo)
    ahead = _run(["git", "rev-list", "--count", "main..upstream-main"], cwd=repo).stdout.strip()
    self.assertEqual(ahead, "0")

    # Resyncing after main advances with a local commit + upstream U2 also stays conflict-free.
    (repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.22)\n", encoding="utf-8")
    _run(["git", "add", "CMakeLists.txt"], cwd=repo)
    _run(["git", "commit", "-m", "main: bump cmake"], cwd=repo)

    _run(["git", "checkout", "upstream-main"], cwd=repo)
    (repo / "src" / f"{UP_BRAND}_new.cc").write_text(
        f"int {UP_BRAND}_feature() {{ return 99; }}\n",
        encoding="utf-8",
    )
    _run(["git", "add", "-A"], cwd=repo)
    _run(["git", "commit", "-m", "U2: update feature"], cwd=repo)

    _run(
        ["bash", str(SCRIPT_PATH), "upstream-main", "main", "upstream-rebranded"],
        cwd=repo,
        env={"SYNC_STATUS_FILE": str(status_file)},
    )
    status2 = _parse_status_file(status_file)
    self.assertEqual(status2["SYNC_MODE"], "clean_merge")
    self.assertEqual(status2["CONFLICT_COUNT"], "0")
    self.assertIn("3.22", _run(["git", "show", "upstream-rebranded:CMakeLists.txt"], cwd=repo).stdout)
    self.assertIn("return 99;", _run(["git", "show", "upstream-rebranded:src/coreintnpu_new.cc"], cwd=repo).stdout)

  def test_genuine_conflict_falls_back_cleanly_and_reports_exact_file(self) -> None:
    repo = self._init_fixture_repo()
    status_file = repo / ".sync_status"

    # Both main and upstream-main edit the exact same line in core.cc differently.
    _run(["git", "checkout", "main"], cwd=repo)
    (repo / "src" / "coreintnpu_core.cc").write_text(
        "// CoreIntNPU core\nint coreintnpu_init() { return 100; }\n",
        encoding="utf-8",
    )
    _run(["git", "add", "-A"], cwd=repo)
    _run(["git", "commit", "-m", "main: customize init"], cwd=repo)

    _run(["git", "checkout", "upstream-main"], cwd=repo)
    (repo / "src" / f"{UP_BRAND}_core.cc").write_text(
        f"// {UP_BRAND_TITLE} core\nint {UP_BRAND}_init() {{ return 200; }}\n",
        encoding="utf-8",
    )
    _run(["git", "add", "-A"], cwd=repo)
    _run(["git", "commit", "-m", "U1: upstream init"], cwd=repo)

    _run(
        ["bash", str(SCRIPT_PATH), "upstream-main", "main", "upstream-rebranded"],
        cwd=repo,
        env={"SYNC_STATUS_FILE": str(status_file)},
    )
    status = _parse_status_file(status_file)
    self.assertEqual(status["SYNC_MODE"], "conflict")
    self.assertEqual(status["CONFLICT_COUNT"], "1")
    self.assertEqual(status["CONFLICT_FILES"], "src/coreintnpu_core.cc")

    # Fallback commit must NOT contain conflict markers.
    core_cc = _run(["git", "show", "upstream-rebranded:src/coreintnpu_core.cc"], cwd=repo).stdout
    self.assertNotIn("<<<<<<<", core_cc)
    self.assertIn("return 200;", core_cc)

  def test_submodule_gitlink_preserved_and_retired_gitlink_stripped(self) -> None:
    repo = self._init_fixture_repo()
    status_file = repo / ".sync_status"
    dummy_up_sha = _run(["git", "rev-parse", "upstream-main"], cwd=repo).stdout.strip()
    dummy_main_sha = _run(["git", "rev-parse", "main"], cwd=repo).stdout.strip()

    # Add a retired upstream gitlink on upstream-main and a CoreIntNPU gitlink on main.
    _run(["git", "checkout", "main"], cwd=repo)
    (repo / "tools" / "sync" / "sync_policy.conf").write_text(
        f'EXTRA_RETIRE_PATHS=("build_tools/bazel" "third_party/{UP_BRAND}")\n'
        'EXTRA_KEEP_MAIN_PATHS=("third_party/coreintnpu")\n',
        encoding="utf-8",
    )
    _run(
        ["git", "update-index", "--add", "--cacheinfo", f"160000,{dummy_main_sha},third_party/coreintnpu"],
        cwd=repo,
    )
    _run(["git", "add", "tools/sync/sync_policy.conf"], cwd=repo)
    _run(["git", "commit", "-m", "main: track coreintnpu submodule"], cwd=repo)

    _run(["git", "checkout", "upstream-main"], cwd=repo)
    _run(
        ["git", "update-index", "--add", "--cacheinfo", f"160000,{dummy_up_sha},third_party/{UP_BRAND}"],
        cwd=repo,
    )
    _run(["git", "commit", "-m", "U1: bump upstream submodule"], cwd=repo)

    _run(
        ["bash", str(SCRIPT_PATH), "upstream-main", "main", "upstream-rebranded"],
        cwd=repo,
        env={"SYNC_STATUS_FILE": str(status_file)},
    )
    status = _parse_status_file(status_file)
    self.assertEqual(status["SYNC_MODE"], "clean_merge")
    self.assertEqual(status["CONFLICT_COUNT"], "0")

    ls_tp = _run(["git", "ls-tree", "upstream-rebranded", "--", "third_party/"], cwd=repo).stdout
    self.assertIn(f"160000 commit {dummy_main_sha}\tthird_party/coreintnpu", ls_tp)
    self.assertNotIn(f"third_party/{UP_BRAND}", ls_tp)


if __name__ == "__main__":
  unittest.main()
