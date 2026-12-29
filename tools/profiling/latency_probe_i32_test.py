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
"""Manual invariant test for the 4-LMUL latency probe under MPACT SRAM."""

import argparse
import math
import os
import subprocess
import sys
import tempfile
import unittest

from metrics.tools import report

_RUN_MODULE = None
_MODULE = None
_COMPILER_METRICS = None
_RUN_FLAGS = []

_EXPECTED_READ_BYTES = 32 * 1024
_EXPECTED_MAX_WRITE_BYTES = 128
_EXPECTED_MAX_HEAP_BYTES = 4096
_EXPECTED_LOAD_WIDTH_TO_VECTOR_TILE = {
    16: (4, 1),
    32: (8, 1),
    64: (16, 1),
    128: (32, 1),
}


def _clean_env():
  """Returns os.environ stripped of ambient CoreIntNPU and runfiles vars."""
  return {
      k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH" and
      not k.startswith("COREINTNPU_") and not k.startswith("RUNFILES_MANIFEST_")
  }


class LatencyProbeI32Test(unittest.TestCase):

  def test_sram_invariants_across_four_lmuls(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      stats_path = os.path.join(tmpdir, "stats_mpact_sram.jsonl")
      cmd = [
          _RUN_MODULE,
          f"--module={_MODULE}",
          "--function=main",
          *_RUN_FLAGS,
          "--simulator=mpact",
          "--coreintnpu_staging_region=sram",
          "--coreintnpu_stats_format=json",
          f"--coreintnpu_stats_file={stats_path}",
          "--coreintnpu_stats_collect=inst,mem",
      ]
      result = subprocess.run(
          cmd,
          capture_output=True,
          text=True,
          check=False,
          env=_clean_env(),
      )
      self.assertEqual(
          result.returncode,
          0,
          f"iree-run-module failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
      )

      bundles = report.load_bundles([_COMPILER_METRICS])
      records = report.read_stats([stats_path])
      doc = report.build_report(bundles, records)

    self.assertEqual(report.find_problems(doc, ["mpact"]), [], doc)
    self.assertEqual(len(records), 4, records)
    for record in records:
      memory = record["memory"]
      self.assertEqual(
          (memory["itcm"]["start"], memory["itcm"]["size"],
           memory["dtcm"]["start"], memory["dtcm"]["size"]),
          (0, 8 * 1024, 0x00100000, 32 * 1024),
          record,
      )

    dispatches = doc["dispatches"]
    self.assertEqual(len(dispatches), 4, dispatches)
    observed = {}
    for dispatch in dispatches:
      name = dispatch["name"]
      self.assertIs(dispatch.get("zvt", {}).get("lowered"), False, name)

      run = dispatch["runs"]["mpact"]
      self.assertEqual(run["runs"], 1, (name, run))
      self.assertLess(run["memory"]["heap_used"], _EXPECTED_MAX_HEAP_BYTES,
                      name)

      ddr = run["mem_traffic"]["ddr"]
      self.assertEqual(ddr["read_bytes"], _EXPECTED_READ_BYTES, (name, ddr))
      self.assertGreater(ddr["write_bytes"], 0, (name, ddr))
      self.assertLessEqual(ddr["write_bytes"], _EXPECTED_MAX_WRITE_BYTES,
                           (name, ddr))

      rvv_loads = run["inst_mix"]["rvv"]["load"]
      self.assertGreater(rvv_loads, 0, name)
      self.assertEqual(_EXPECTED_READ_BYTES % rvv_loads, 0, (name, rvv_loads))
      bytes_per_load = _EXPECTED_READ_BYTES // rvv_loads

      # Verify compiler work/tile_grid fields consumed by offline calibration.
      work_io = dispatch["work"]["io"]
      loops = dispatch["tile_grid"]["loops"]
      vector_tile = tuple(dispatch["tile_grid"]["vector"])
      self.assertEqual(work_io["read_bytes"], _EXPECTED_READ_BYTES,
                       (name, work_io))
      self.assertGreater(work_io["write_bytes"], 0, (name, work_io))
      self.assertLessEqual(work_io["write_bytes"], _EXPECTED_MAX_WRITE_BYTES,
                           (name, work_io))
      self.assertEqual(len(loops), len(vector_tile), (name, loops, vector_tile))
      loop_elems = math.prod(loops)
      self.assertEqual(work_io["read_bytes"] % loop_elems, 0,
                       (name, loops, work_io))
      self.assertEqual(
          math.prod(vector_tile) * (work_io["read_bytes"] // loop_elems),
          bytes_per_load,
          (name, loops, vector_tile, bytes_per_load),
      )

      self.assertNotIn(bytes_per_load, observed, name)
      observed[bytes_per_load] = vector_tile

    self.assertEqual(observed, _EXPECTED_LOAD_WIDTH_TO_VECTOR_TILE)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-module", required=True)
  parser.add_argument("--module", required=True)
  parser.add_argument("--compiler-metrics", required=True)
  parser.add_argument("--run-flag", action="append", default=[])
  args, unittest_args = parser.parse_known_args()
  _RUN_MODULE = args.run_module
  _MODULE = args.module
  _COMPILER_METRICS = args.compiler_metrics
  _RUN_FLAGS = args.run_flag
  unittest.main(argv=[sys.argv[0]] + unittest_args)
