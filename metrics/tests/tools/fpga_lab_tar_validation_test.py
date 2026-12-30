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
"""Unit tests for make_fpga_lab_tar.py mirroring fpga_lab_tar_analysis_test.bzl."""

import os
import tarfile
import tempfile
import unittest

from metrics.tools import make_fpga_lab_tar


class FpgaLabTarValidationTest(unittest.TestCase):

  def _make_fake_wl(self, tmpdir, name, with_affinity=False):
    vmfb = os.path.join(tmpdir, f"{name}_module.vmfb")
    metrics = os.path.join(tmpdir, f"{name}.metrics.json")
    with open(vmfb, "w") as f:
      f.write(f"FAKE_VMFB:{name}\n")
    with open(metrics, "w") as f:
      f.write(f'{{"schema":"coreintnpu.metrics.v1","executable":"{name}"}}\n')
    wl = {
        "name": name,
        "module": vmfb,
        "compiler_metrics": metrics,
        "function": "main",
        "inputs": [],
        "run_module_flags": ["--device=coreintnpu"],
    }
    if with_affinity:
      affinity = os.path.join(tmpdir, f"{name}.affinity.json")
      with open(affinity, "w") as f:
        f.write(
            '{"affinities":{"local":{"dispatch-count":1},'
            '"coreintnpu":{"dispatch-count":1}}}\n'
        )
      wl["affinity_profile"] = affinity
    return wl

  def test_valid_stage_layout_and_modes(self):
    with tempfile.TemporaryDirectory() as tmp:
      runner = os.path.join(tmp, "runner.sh")
      with open(runner, "w") as f:
        f.write("#!/usr/bin/env bash\n")
      out = os.path.join(tmp, "lab.tar.gz")
      wls = [
          self._make_fake_wl(tmp, "alpha"),
          self._make_fake_wl(tmp, "beta", with_affinity=True),
      ]
      make_fpga_lab_tar.build_fpga_lab_tar(out, runner, wls)
      with tarfile.open(out, "r:gz") as tf:
        members = {m.name: m.mode for m in tf.getmembers()}
      self.assertEqual(
          sorted(members.keys()),
          [
              "bin/iree-run-module",
              "run.sh",
              "workloads/alpha/alpha.metrics.json",
              "workloads/alpha/alpha_module.vmfb",
              "workloads/beta/beta.affinity.json",
              "workloads/beta/beta.metrics.json",
              "workloads/beta/beta_module.vmfb",
          ],
      )
      self.assertEqual(members["bin/iree-run-module"], 0o755)
      self.assertEqual(members["run.sh"], 0o755)
      self.assertEqual(members["workloads/alpha/alpha_module.vmfb"], 0o644)
      self.assertEqual(members["workloads/alpha/alpha.metrics.json"], 0o644)
      self.assertEqual(members["workloads/beta/beta.affinity.json"], 0o644)

  def test_empty_workloads(self):
    with self.assertRaisesRegex(ValueError, "requires a non-empty workloads list"):
      make_fpga_lab_tar.validate_workloads([])

  def test_invalid_names(self):
    cases = [
        ("", "invalid workload name"),
        (".", "invalid workload name"),
        ("..", "invalid workload name"),
        ("dir/model", 'unsupported character "/"'),
        ("bad model", 'unsupported character " "'),
        ("-flag", "invalid workload name"),
    ]
    for bad_name, expected in cases:
      with self.subTest(bad_name=bad_name):
        with self.assertRaisesRegex(ValueError, expected):
          make_fpga_lab_tar.validate_workloads([{"name": bad_name}])

  def test_duplicate_name(self):
    with self.assertRaisesRegex(ValueError, 'duplicate workload name "dup"'):
      make_fpga_lab_tar.validate_workloads([{"name": "dup"}, {"name": "dup"}])


if __name__ == "__main__":
  unittest.main()
