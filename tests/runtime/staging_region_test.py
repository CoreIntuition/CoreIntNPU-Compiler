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
"""End-to-end tests for --coreintnpu_staging_region and 8/32 KiB highmem TCM."""

import argparse
import json
import os
import subprocess
import sys
import unittest

_SCHEMA = "coreintnpu.stats.v1"

# Set from the command line in main.
_RUN_MODULE = None
_MODULE = None

# Bazel test-protocol and ambient CoreIntNPU variables stripped before spawning
# iree-run-module so tests verify exact CLI semantics without LD_LIBRARY_PATH.
_STRIPPED_ENV = (
    "TEST_PREMATURE_EXIT_FILE",
    "XML_OUTPUT_FILE",
    "GTEST_OUTPUT",
    "TEST_SHARD_STATUS_FILE",
    "TEST_SHARD_INDEX",
    "TEST_TOTAL_SHARDS",
    "TEST_WARNINGS_OUTPUT_FILE",
    "LD_LIBRARY_PATH",
    "COREINTNPU_SIMULATOR",
)


def run_module(function, *flags, simulator="mpact"):
  """Runs |function| via iree-run-module with an isolated environment."""
  env = {
      k: v
      for k, v in os.environ.items()
      if k not in _STRIPPED_ENV and not k.startswith("COREINTNPU_STATS_")
  }
  cmd = [
      _RUN_MODULE,
      f"--module={_MODULE}",
      f"--function={function}",
      "--device=coreintnpu",
      f"--simulator={simulator}",
      *flags,
  ]
  return subprocess.run(cmd,
                        capture_output=True,
                        text=True,
                        check=False,
                        env=env)


def json_records(text):
  """Extracts coreintnpu.stats.v1 JSON records from |text|."""
  prefix = '{"schema":"%s"' % _SCHEMA
  return [
      json.loads(line) for line in text.splitlines() if line.startswith(prefix)
  ]


class StagingRegionTest(unittest.TestCase):

  def test_mpact_sram_cli_and_8k_32k_stats(self):
    result = run_module(
        "add",
        "--coreintnpu_staging_region=sram",
        "--coreintnpu_stats_format=json",
        "--coreintnpu_stats_file=-",
        "--coreintnpu_stats_collect=mem",
        "--input=256xi32=1",
        "--input=256xi32=2",
        "--expected_output=256xi32=3",
    )
    self.assertEqual(result.returncode, 0, result.stderr)
    records = json_records(result.stdout)
    self.assertEqual(len(records), 1, result.stdout)
    record = records[0]
    self.assertEqual(record["status"], {"code": "OK"}, record)
    memory = record["memory"]
    self.assertEqual(memory["itcm"]["start"], 0)
    self.assertEqual(memory["itcm"]["size"], 8 * 1024)
    self.assertEqual(memory["dtcm"]["start"], 0x00100000)
    self.assertEqual(memory["dtcm"]["size"], 32 * 1024)
    mem = record["mem_traffic"]
    self.assertGreater(mem["ddr"]["read_bytes"], 0)
    self.assertGreater(mem["ddr"]["write_bytes"], 0)
    # Active-window reporting keeps SRAM binding accesses out of `other`.
    self.assertEqual(mem["other"], {"read_bytes": 0, "write_bytes": 0})

  def test_mpact_default_ddr_fits_over_sram(self):
    # Default staging is DDR, so the 6 MiB kernel succeeds.
    result = run_module(
        "add_over_sram",
        "--input=524288xi32=1",
        "--input=524288xi32=2",
        "--expected_output=524288xi32=3",
    )
    self.assertEqual(result.returncode, 0, result.stderr)

  def test_sram_overflow_rejected(self):
    result = run_module(
        "add_over_sram",
        "--coreintnpu_staging_region=sram",
        "--input=524288xi32=1",
        "--input=524288xi32=2",
    )
    self.assertNotEqual(result.returncode, 0)
    combined = result.stdout + result.stderr
    self.assertIn("RESOURCE_EXHAUSTED", combined)
    self.assertIn("SRAM region", combined)
    self.assertIn("--iree-scheduling-optimize-bindings=false", combined)

  def test_unknown_staging_region_rejected_pre_dlopen(self):
    for simulator, region in (("mpact", "bogus"), ("verilator", "SRAM")):
      with self.subTest(simulator=simulator, region=region):
        result = run_module(
            "add",
            f"--coreintnpu_staging_region={region}",
            "--input=256xi32=1",
            "--input=256xi32=2",
            simulator=simulator,
        )
        self.assertNotEqual(result.returncode, 0)
        combined = result.stdout + result.stderr
        self.assertIn("INVALID_ARGUMENT", combined)
        self.assertIn("unknown CoreIntNPU staging region", combined)
        self.assertNotIn("libcoreintnpu_simulator_", combined)

  def test_unsupported_backends_sram_rejected_pre_dlopen(self):
    for simulator in ("verilator", "spike"):
      with self.subTest(simulator=simulator):
        result = run_module(
            "add",
            "--coreintnpu_staging_region=sram",
            "--input=256xi32=1",
            "--input=256xi32=2",
            simulator=simulator,
        )
        self.assertNotEqual(result.returncode, 0)
        combined = result.stdout + result.stderr
        self.assertIn("UNIMPLEMENTED", combined)
        self.assertIn(simulator, combined)
        self.assertNotIn("libcoreintnpu_simulator_", combined)

  def test_hw_alias_accepts_sram_before_dlopen(self):
    # "hw" canonicalizes to "fpga" (supports SRAM) and reaches dlopen.
    result = run_module(
        "add",
        "--coreintnpu_staging_region=sram",
        "--input=256xi32=1",
        "--input=256xi32=2",
        simulator="hw",
    )
    self.assertNotEqual(result.returncode, 0)
    combined = result.stdout + result.stderr
    self.assertIn("libcoreintnpu_simulator_fpga.so", combined)
    self.assertNotIn("UNIMPLEMENTED", combined)
    self.assertNotIn("INVALID_ARGUMENT", combined)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-module", required=True)
  parser.add_argument("--module", required=True)
  args, unittest_args = parser.parse_known_args()
  _RUN_MODULE = args.run_module
  _MODULE = args.module
  unittest.main(argv=[sys.argv[0]] + unittest_args)
