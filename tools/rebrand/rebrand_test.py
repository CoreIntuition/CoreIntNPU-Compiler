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
"""Unit tests for tools/rebrand/{rebrand.py,check_no_coral.py}."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from check_brand import check_repo
from rebrand import RebrandRules, run_rebrand


RULES_PATH = Path(__file__).resolve().parent / "rebrand_rules.json"


class RebrandEngineTest(unittest.TestCase):

  def setUp(self) -> None:
    self.rules = RebrandRules.load(RULES_PATH)

  def test_full_rebrand_compliance_and_idempotency(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      repo = Path(tmp)
      (repo / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
      (repo / "NOTICE").write_text(
          "CoreInt NPU is derived from Coral NPU (google-coral/coralnpu).\n",
          encoding="utf-8",
      )

      # Nested path + all brand case variants + Google copyright + keep-upstream line.
      src = repo / "hdl" / "coralnpu" / "CoralNPUCore.cc"
      src.parent.mkdir(parents=True, exist_ok=True)
      src.write_text(
          "// Copyright 2025 Google LLC\n"
          "// Licensed under the Apache License, Version 2.0\n"
          '#include "sim/coralnpu_simulator.h"  // coreintnpu-rebrand: keep-upstream\n'
          "// Coral NPU / CoralNPU / coralnpu / CORALNPU / coral_npu\n"
          "// CoralFlow / coralflow / CORALFLOW / com.google.coralnpu\n"
          "// https://github.com/google-coral/coralnpu\n"
          "// https://github.com/google-coral/coralnpu-compiler\n",
          encoding="utf-8",
      )

      # Excluded upstream patch must remain untouched.
      patch_file = repo / "third_party" / "coralnpu_mpact" / "0001-fix.patch"
      patch_file.parent.mkdir(parents=True, exist_ok=True)
      patch_orig = "--- a/sim/coralnpu_state.cc\n+++ b/sim/coralnpu_state.cc\n"
      patch_file.write_text(patch_orig, encoding="utf-8")

      # Before apply: check_no_coral must fail.
      pre_violations = check_repo(repo, self.rules, use_git=False)
      self.assertTrue(len(pre_violations) > 0)

      # Apply once.
      renames, modified = run_rebrand(repo, self.rules, mode="apply", use_git=False)
      self.assertEqual(
          renames,
          [("hdl/coralnpu/CoralNPUCore.cc", "hdl/coreintnpu/CoreIntNPUCore.cc")],
      )
      self.assertEqual(modified, ["hdl/coreintnpu/CoreIntNPUCore.cc"])

      dst = repo / "hdl" / "coreintnpu" / "CoreIntNPUCore.cc"
      self.assertTrue(dst.is_file())
      self.assertFalse(src.exists())

      content = dst.read_text(encoding="utf-8")
      # Apache-2.0 preservation + §4(b) modification notice.
      self.assertIn("// Copyright 2025 Google LLC\n", content)
      self.assertIn("// Modifications Copyright 2026 CoreIntuition\n", content)
      # Keep-upstream line preserved verbatim.
      self.assertIn('#include "sim/coralnpu_simulator.h"  // coreintnpu-rebrand: keep-upstream', content)
      # Brand variants replaced accurately.
      self.assertIn("CoreInt NPU / CoreIntNPU / coreintnpu / COREINTNPU / coreint_npu", content)
      self.assertIn("CoreIntFlow / coreintflow / COREINTFLOW / com.coreintuition.coreintnpu", content)
      self.assertIn("https://github.com/CoreIntuition/CoreIntNPU\n", content)
      self.assertIn("https://github.com/CoreIntuition/CoreIntNPU-Compiler\n", content)
      # Patch untouched.
      self.assertEqual(patch_file.read_text(encoding="utf-8"), patch_orig)

      # After apply: check_no_coral must pass with 0 violations.
      self.assertEqual(check_repo(repo, self.rules, use_git=False), [])

      # Idempotency: second pass produces 0 renames and 0 edits, and no duplicate notice.
      renames2, modified2 = run_rebrand(repo, self.rules, mode="check", use_git=False)
      self.assertEqual(renames2, [])
      self.assertEqual(modified2, [])
      self.assertEqual(content.count("Modifications Copyright 2026 CoreIntuition"), 1)

  def test_check_no_coral_requires_license_and_notice(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      repo = Path(tmp)
      violations = check_repo(repo, self.rules, use_git=False)
      self.assertIn("MISSING COMPLIANCE FILE: LICENSE", violations)
      self.assertIn("MISSING COMPLIANCE FILE: NOTICE", violations)


if __name__ == "__main__":
  unittest.main()
