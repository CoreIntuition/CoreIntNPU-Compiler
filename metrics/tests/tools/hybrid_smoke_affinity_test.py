# Copyright 2026 Google LLC
# Modifications Copyright 2026 CoreIntuition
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
"""Verifies affinity and compiler metrics JSON captured by coreintnpu_bytecode_module."""

import argparse
import json
import sys
import unittest

from metrics.tools import report

_AFFINITY_PROFILE = None
_COMPILER_METRICS = None


class HybridSmokeAffinityTest(unittest.TestCase):

  def test_local_and_coreintnpu_outputs(self):
    with open(_AFFINITY_PROFILE) as f:
      doc = json.load(f)

    affinities = doc.get("affinities")
    self.assertIsInstance(affinities, dict, doc)
    self.assertEqual(set(affinities.keys()), {"local", "coreintnpu"}, doc)

    for device in ("local", "coreintnpu"):
      entry = affinities[device]
      self.assertGreaterEqual(entry["dispatch-count"], 1, (device, entry))
      self.assertEqual(
          entry["static-dispatch-count"],
          entry["dispatch-count"],
          (device, entry),
      )
      self.assertEqual(entry["dynamic-dispatch-count"], 0, (device, entry))
      self.assertGreater(entry["static-data-size-bytes"], 0, (device, entry))

    bundles = report.load_bundles([_COMPILER_METRICS])
    coreintnpu_dispatches = sum(len(b.get("dispatches", [])) for b in bundles)
    self.assertGreaterEqual(coreintnpu_dispatches, 1, bundles)
    self.assertEqual(coreintnpu_dispatches,
                     affinities["coreintnpu"]["dispatch-count"])


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--affinity-profile", required=True)
  parser.add_argument("--compiler-metrics", required=True)
  args, unittest_args = parser.parse_known_args()
  _AFFINITY_PROFILE = args.affinity_profile
  _COMPILER_METRICS = args.compiler_metrics
  unittest.main(argv=[sys.argv[0]] + unittest_args)
