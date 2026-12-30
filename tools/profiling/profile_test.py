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
"""Unit tests for tools/profiling/profile.py."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from tools.profiling import profile


def _gemm(b=1, m=16, n=32, k=64):
  return {"b": b, "m": m, "n": n, "k": k}


def _make_profile(
    name="preset_a",
    *,
    clock_mhz=500,
    npu_dispatches=2,
    host_dispatches=None,
    macs=32768,
    cycles=1000,
    peak_sram_bytes=None,
    ext_rd=None,
    ext_wr=None,
    buckets=...,
    caveats=None,
    metadata=None,
):
  """Builds a valid `coreintnpu.profile.v1` preset dict for testing."""
  offload = {"npu_dispatches": npu_dispatches}
  if host_dispatches is not None:
    offload["host_dispatches"] = host_dispatches
  totals = {"macs": macs, "cycles": cycles}
  if peak_sram_bytes is not None:
    totals["peak_sram_bytes"] = peak_sram_bytes
  if ext_rd is not None:
    totals["external_read_bytes"] = ext_rd
  if ext_wr is not None:
    totals["external_write_bytes"] = ext_wr

  entry = {
      "name": name,
      "clock_mhz": clock_mhz,
      "offload": offload,
      "totals": totals,
  }
  if buckets is ...:
    entry["buckets"] = [
        {
            "category": "gemm",
            "shape": "b1_m16_n32_k64",
            "runs": 1,
            "macs": macs,
            "cycles": cycles * 0.8,
        },
        {
            "category": "non_gemm",
            "shape": "non_gemm",
            "runs": max(1, npu_dispatches - 1),
            "macs": 0,
            "cycles": cycles * 0.2,
        },
    ]
  elif buckets is not None:
    entry["buckets"] = buckets
  if caveats is not None:
    entry["caveats"] = caveats
  if metadata is not None:
    entry["metadata"] = metadata
  return entry


def _make_doc(*profiles):
  return {"schema": profile.SCHEMA, "profiles": list(profiles)}


class ClassifyDispatchTest(unittest.TestCase):

  def test_all_six_categories_and_matvec_orientation(self):
    cases = [
        ({
            "work": {
                "gemms": [_gemm(1, 16, 32, 64)]
            }
        }, "gemm", "b1_m16_n32_k64", 32768, False),
        ({
            "work": {
                "gemms": [_gemm(32, 12544, 1, 9)]
            }
        }, "depthwise_conv", "b32_m12544_n1_k9", 3612672, False),
        # Depthwise conv with C=1 and transposed matvec orient to m=1.
        ({
            "work": {
                "gemms": [_gemm(1, 16, 1, 64)]
            }
        }, "matvec", "b1_m1_n16_k64", 1024, False),
        ({
            "work": {
                "gemms": [_gemm(1, 1, 16, 64)]
            }
        }, "matvec", "b1_m1_n16_k64", 1024, False),
        ({
            "work": {
                "gemms": [_gemm(4, 1, 1, 8)]
            }
        }, "matvec", "b4_m1_n1_k8", 32, False),
        # multi_gemm sorts canonical constituent shapes deterministically.
        ({
            "work": {
                "gemms": [_gemm(1, 32, 1, 16),
                          _gemm(1, 8, 8, 16)]
            }
        }, "multi_gemm", "b1_m1_n32_k16+b1_m8_n8_k16", 1536, False),
        ({
            "work": {
                "gemms": []
            }
        }, "non_gemm", "non_gemm", 0, False),
        ({
            "work": {}
        }, "non_gemm", "non_gemm", 0, False),
        ({}, "unknown", "unknown", 0, True),
    ]
    for dispatch, cat, shape, macs, missing in cases:
      with self.subTest(cat=cat, shape=shape):
        self.assertEqual(
            profile.classify_dispatch(dispatch),
            {
                "category": cat,
                "shape": shape,
                "macs": macs,
                "missing_work": missing,
            },
        )

  def test_malformed_work_raises(self):
    for bad in (
        "not_a_dict",
        {
            "work": None
        },
        {
            "work": {
                "gemms": "bad"
            }
        },
        {
            "work": {
                "gemms": [_gemm(1, 0, 8, 8)]
            }
        },
        {
            "work": {
                "gemms": [{
                    "b": True,
                    "m": 8,
                    "n": 8,
                    "k": 8
                }]
            }
        },
    ):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        profile.classify_dispatch(bad)


class RollupAndValidationTest(unittest.TestCase):

  def test_rollup_by_category_order_and_optional_completeness(self):
    buckets = [
        {
            "category": "non_gemm",
            "shape": "non_gemm",
            "runs": 2,
            "macs": 0,
            "cycles": 50,
            "external_read_bytes": 100,
            "external_write_bytes": 200,
        },
        {
            "category": "gemm",
            "shape": "b1_m4_n4_k4",
            "runs": 1,
            "macs": 64,
            "cycles": 10,
            "external_read_bytes": 64,
            "external_write_bytes": 32,
        },
        # Second gemm omits cycles and external_write_bytes -> dropped on rollup.
        {
            "category": "gemm",
            "shape": "b1_m8_n8_k8",
            "runs": 3,
            "macs": 512,
            "external_read_bytes": 128,
        },
    ]
    rollup = profile.rollup_by_category(buckets)
    self.assertEqual(list(rollup.keys()), ["gemm", "non_gemm"])
    self.assertEqual(
        rollup["gemm"],
        {
            "buckets": 2,
            "runs": 4,
            "macs": 576,
            "external_read_bytes": 192,
        },
    )
    self.assertEqual(
        rollup["non_gemm"],
        {
            "buckets": 1,
            "runs": 2,
            "macs": 0,
            "cycles": 50,
            "external_read_bytes": 100,
            "external_write_bytes": 200,
        },
    )

  def test_valid_documents_accepted(self):
    # Totals-only preset (buckets omitted) and zero-offload empty buckets.
    doc = _make_doc(
        _make_profile("totals_only", buckets=None, host_dispatches=1),
        _make_profile(
            "zero_offload",
            npu_dispatches=0,
            macs=0,
            cycles=0,
            buckets=[],
            peak_sram_bytes=4096,
            ext_rd=0,
            ext_wr=0,
            caveats=["zero offload"],
            metadata={"source": "unit_test"},
        ),
    )
    self.assertIs(profile.validate_profile_doc(doc), doc)

  def test_schema_rejections(self):
    # Bad schema, unknown root/bucket keys (including dropped workload/dtypes),
    # non-finite / huge overflow int, non-canonical shapes, duplicate buckets,
    # and MAC/run conservation mismatches.
    cases = [
        ("bad_schema", {
            "schema": "other.v1",
            "profiles": [_make_profile()]
        }),
        ("unknown_root_key", {
            "schema": profile.SCHEMA,
            "workload": "dropped",
            "profiles": [_make_profile()],
        }),
        ("empty_profiles", {
            "schema": profile.SCHEMA,
            "profiles": []
        }),
        ("duplicate_name", _make_doc(_make_profile("a"), _make_profile("a"))),
        ("blank_name", _make_doc(_make_profile("   ", buckets=None))),
        ("multiline_name", _make_doc(_make_profile("a\n```", buckets=None))),
        ("blank_caveat", _make_doc(_make_profile(caveats=["  "],
                                                 buckets=None))),
        ("multiline_caveat",
         _make_doc(_make_profile(caveats=["line1\nline2"], buckets=None))),
        ("bad_clock", _make_doc(_make_profile(clock_mhz=0))),
        ("overflow_clock_divisor",
         _make_doc(_make_profile(clock_mhz=1e308, buckets=None))),
        ("overflow_total_latency_ms",
         _make_doc(_make_profile(clock_mhz=1e-309, cycles=1000, buckets=None))),
        (
            "overflow_bucket_latency_ms",
            _make_doc(
                _make_profile(
                    clock_mhz=1e-309,
                    npu_dispatches=1,
                    macs=64,
                    cycles=0,
                    buckets=[{
                        "category": "gemm",
                        "shape": "b1_m4_n4_k4",
                        "runs": 1,
                        "macs": 64,
                        "cycles": 1000,
                    }],
                )),
        ),
        ("huge_overflow_cycles",
         _make_doc(_make_profile(cycles=10**400, buckets=None))),
        ("huge_overflow_macs",
         _make_doc(_make_profile(macs=10**400, buckets=None))),
        ("nan_cycles",
         _make_doc(_make_profile(cycles=float("nan"), buckets=None))),
        ("bool_macs", _make_doc(_make_profile(macs=True, buckets=None))),
        (
            "unknown_bucket_key_dtypes",
            _make_doc(
                _make_profile(
                    npu_dispatches=1,
                    macs=64,
                    buckets=[{
                        "category": "gemm",
                        "shape": "b1_m4_n4_k4",
                        "runs": 1,
                        "macs": 64,
                        "dtypes": ["i8"],
                    }],
                )),
        ),
        (
            "non_canonical_matvec",
            _make_doc(
                _make_profile(
                    npu_dispatches=1,
                    macs=16,
                    buckets=[{
                        "category": "matvec",
                        "shape": "b1_m4_n1_k4",
                        "runs": 1,
                        "macs": 16,
                    }],
                )),
        ),
        (
            "unsorted_multi_gemm",
            _make_doc(
                _make_profile(
                    npu_dispatches=1,
                    macs=128,
                    buckets=[{
                        "category": "multi_gemm",
                        "shape": "b1_m8_n8_k1+b1_m4_n4_k4",
                        "runs": 1,
                        "macs": 128,
                    }],
                )),
        ),
        (
            "non_gemm_nonzero_macs",
            _make_doc(
                _make_profile(
                    npu_dispatches=1,
                    macs=1,
                    buckets=[{
                        "category": "non_gemm",
                        "shape": "non_gemm",
                        "runs": 1,
                        "macs": 1,
                    }],
                )),
        ),
        (
            "duplicate_bucket",
            _make_doc(
                _make_profile(
                    npu_dispatches=2,
                    macs=0,
                    buckets=[
                        {
                            "category": "non_gemm",
                            "shape": "non_gemm",
                            "runs": 1,
                            "macs": 0,
                        },
                        {
                            "category": "non_gemm",
                            "shape": "non_gemm",
                            "runs": 1,
                            "macs": 0,
                        },
                    ],
                )),
        ),
        (
            "mac_conservation",
            _make_doc(
                _make_profile(
                    npu_dispatches=1,
                    macs=100,
                    buckets=[{
                        "category": "gemm",
                        "shape": "b1_m4_n4_k4",
                        "runs": 1,
                        "macs": 64,
                    }],
                )),
        ),
        (
            "run_conservation",
            _make_doc(
                _make_profile(
                    npu_dispatches=2,
                    macs=64,
                    buckets=[{
                        "category": "gemm",
                        "shape": "b1_m4_n4_k4",
                        "runs": 1,
                        "macs": 64,
                    }],
                )),
        ),
        ("bad_caveats", _make_doc(_make_profile(caveats=[""]))),
    ]
    for label, doc in cases:
      with self.subTest(label=label), self.assertRaises(ValueError):
        profile.validate_profile_doc(doc)

  def test_load_profiles_rejects_nan_and_cross_file_duplicate(self):
    with tempfile.TemporaryDirectory() as tmp:
      nan_path = os.path.join(tmp, "nan.json")
      with open(nan_path, "w") as f:
        f.write('{"schema":"coreintnpu.profile.v1","profiles":[{"name":"a",'
                '"clock_mhz":500,"offload":{"npu_dispatches":0},'
                '"totals":{"macs":0,"cycles":NaN}}]}')
      with self.assertRaises(ValueError):
        profile.load_profiles([nan_path])

      p1 = os.path.join(tmp, "p1.json")
      p2 = os.path.join(tmp, "p2.json")
      for p in (p1, p2):
        with open(p, "w") as f:
          json.dump(_make_doc(_make_profile("dup", buckets=None)), f)
      with self.assertRaisesRegex(ValueError, "duplicate profile name"):
        profile.load_profiles([p1, p2])


class FormatComparisonTest(unittest.TestCase):

  def test_totals_inline_ext_bytes_bottleneck_order_and_caveats(self):
    # P1: SRAM (omits bucket external bytes -> no ext_B breakdown column).
    # P2: CoreIntNPU DRAM (reports per-bucket external bytes -> ext_B column).
    # P3: External DRAM (different MACs on gemm, non-additive total cycles).
    p1 = _make_profile(
        "coreintnpu_sram_500",
        clock_mhz=500,
        npu_dispatches=3,
        host_dispatches=1,
        macs=32768 + 1024,
        cycles=2000,
        peak_sram_bytes=20000,
        ext_rd=0,
        ext_wr=0,
        buckets=[
            {
                "category": "gemm",
                "shape": "b1_m16_n32_k64",
                "runs": 1,
                "macs": 32768,
                "cycles": 1200,
            },
            {
                "category": "gemm",
                "shape": "b1_m4_n4_k64",
                "runs": 1,
                "macs": 1024,
                "cycles": 500,
            },
            {
                "category": "non_gemm",
                "shape": "non_gemm",
                "runs": 1,
                "macs": 0,
                "cycles": 300,
            },
        ],
        caveats=["shared caveat", "sram only"],
    )
    p2 = _make_profile(
        "coreintnpu_dram_500",
        clock_mhz=500,
        npu_dispatches=3,
        host_dispatches=1,
        macs=32768 + 1024,
        cycles=3000,
        peak_sram_bytes=20000,
        ext_rd=6000,
        ext_wr=2000,
        buckets=[
            {
                "category": "gemm",
                "shape": "b1_m16_n32_k64",
                "runs": 1,
                "macs": 32768,
                "cycles": 2000,
                "external_read_bytes": 4000,
                "external_write_bytes": 1000,
            },
            {
                "category": "gemm",
                "shape": "b1_m4_n4_k64",
                "runs": 1,
                "macs": 1024,
                "cycles": 600,
                "external_read_bytes": 1500,
                "external_write_bytes": 500,
            },
            {
                "category": "non_gemm",
                "shape": "non_gemm",
                "runs": 1,
                "macs": 0,
                "cycles": 400,
                "external_read_bytes": 500,
                "external_write_bytes": 500,
            },
        ],
        caveats=["shared caveat"],
    )
    p3 = _make_profile(
        "ext_dram_500",
        clock_mhz=500,
        npu_dispatches=2,
        macs=32768,
        cycles=1500,  # Bucket sum is 1000 -> non-additive note for P3.
        ext_rd=3000,
        ext_wr=500,
        buckets=[
            {
                "category": "gemm",
                "shape": "b1_m16_n32_k64",
                "runs": 1,
                "macs": 32768,
                "cycles": 800,
                "external_read_bytes": 2500,
                "external_write_bytes": 500,
            },
            {
                "category": "non_gemm",
                "shape": "non_gemm",
                "runs": 1,
                "macs": 0,
                "cycles": 200,
                "external_read_bytes": 500,
                "external_write_bytes": 0,
            },
        ],
        caveats=["shared caveat", "shared caveat", "ext only"],
    )

    md = profile.format_comparison([p1, p2, p3])
    self.assertIn("# Accelerator profile comparison", md)
    self.assertIn("## Totals", md)
    self.assertIn("peak_sram_B", md)
    self.assertIn("- ext_B -", md)
    self.assertIn("differing NPU totals.macs (32768..33792)", md)
    totals_section = md.split("## Totals")[1].split("## By op category")[0]
    totals_lines = totals_section.splitlines()
    totals_banner = [line for line in totals_lines if "offload" in line][0]
    totals_header_line = [
        line for line in totals_lines if line.startswith("id ")
    ][0]
    self.assertEqual(
        totals_header_line.split(),
        [
            "id",
            "profile",
            "mhz",
            "npu",
            "host",
            "macs",
            "cycles",
            "ms",
            "slowdown",
            "mac/cyc",
            "peak_sram_B",
            "rd",
            "wr",
        ],
    )
    # Banner spans stay aligned over offload (npu..host) and ext_B (rd..wr).
    self.assertIn("- ext_B -", totals_banner)
    self.assertEqual(totals_banner.index("-"), totals_header_line.index("npu"))
    self.assertEqual(totals_banner.index("- ext_B -"),
                     totals_header_line.index("rd"))
    # P3 (1500 cyc = 0.003 ms) is fastest (1.00x); P1=1.33x, P2=2.00x.
    p1_row = [line for line in totals_lines if line.startswith("P1 ")][0]
    p2_row = [line for line in totals_lines if line.startswith("P2 ")][0]
    p3_row = [line for line in totals_lines if line.startswith("P3 ")][0]
    self.assertEqual(p1_row.split()[7:],
                     ["0.004", "1.33x", "16.90", "20000", "0", "0"])
    self.assertEqual(p2_row.split()[7:],
                     ["0.006", "2.00x", "11.26", "20000", "6000", "2000"])
    self.assertEqual(p3_row.split()[7:],
                     ["0.003", "1.00x", "21.85", "n/a", "3000", "500"])

    # Breakdown sections include inline ext_B ONLY for P2 and P3 (not P1 SRAM).
    cat_section = md.split("## By op category")[1].split(
        "## By shape bucket")[0]
    self.assertIn("P1", cat_section)
    self.assertIn("- ext_B -", cat_section)
    header_line = [
        line for line in cat_section.splitlines() if line.startswith("category")
    ][0]
    self.assertEqual(header_line.split(),
                     ["category", "macs", "P1", "P2", "P3", "P2", "P3"])
    # P2 gemm ext_B = 5000 + 2000 = 7000; P3 gemm (different macs) = 3000.
    self.assertIn("7000", cat_section)
    self.assertIn("3000", cat_section)
    # Non-additive note fires for P3 only.
    self.assertIn("Note (P3): bucket cycles sum to 0.002 ms (1000 cycles)",
                  cat_section)
    self.assertNotIn("Note (P1)", cat_section)
    self.assertNotIn("Note (P2)", cat_section)

    # Bottleneck ordering puts b1_m16_n32_k64 (peak 0.004 ms) before b1_m4_n4_k64.
    shape_section = md.split("## By shape bucket")[1].split("## Caveats")[0]
    self.assertLess(
        shape_section.index("b1_m16_n32_k64"),
        shape_section.index("b1_m4_n4_k64"),
    )
    # P3 lacks b1_m4_n4_k64 -> '-' in both latency and ext_B columns.
    small_row = [
        line for line in shape_section.splitlines() if "b1_m4_n4_k64" in line
    ][0]
    self.assertEqual(small_row.split()[-4:], ["0.001", "-", "2000", "-"])

    # Caveats deduplicate across and within presets.
    caveats_section = md.split("## Caveats")[1]
    self.assertIn("- [all] shared caveat", caveats_section)
    self.assertIn("- [P1] sram only", caveats_section)
    self.assertIn("- [P3] ext only", caveats_section)

  def test_sram_only_and_totals_only_omit_empty_ext_and_empty_bucket_note(self):
    # Zero-offload preset with buckets=[] and totals.cycles > 0 must NOT emit
    # a vacuous non-additive warning even alongside a bucketed preset.
    empty_b = _make_profile(
        "empty_buckets",
        npu_dispatches=0,
        macs=0,
        cycles=500,
        ext_rd=0,
        ext_wr=0,
        buckets=[],
    )
    bucketed = _make_profile(
        "sram_only",
        npu_dispatches=1,
        macs=64,
        cycles=100,
        ext_rd=0,
        ext_wr=0,
        buckets=[{
            "category": "gemm",
            "shape": "b1_m4_n4_k4",
            "runs": 1,
            "macs": 64,
            "cycles": 100,
        }],
    )
    md = profile.format_comparison([empty_b, bucketed])
    self.assertNotIn("ext_B", md)
    self.assertNotIn("Note (P1)", md)

    # All totals-only presets omit breakdown sections.
    totals_only = _make_profile("t1",
                                buckets=None,
                                ext_rd=4096,
                                ext_wr=1024,
                                cycles=-0.0)
    totals_only_md = profile.format_comparison([totals_only])
    self.assertNotIn("## By op category", totals_only_md)
    self.assertNotIn("## By shape bucket", totals_only_md)
    self.assertNotIn("-0.000", totals_only_md)

    # Mixed totals-only + bucketed renders 'n/a' for totals-only in breakdowns
    # and keeps totals-only external bytes out of breakdown ext_B columns.
    mixed_md = profile.format_comparison([totals_only, bucketed])
    mixed_cat = mixed_md.split("## By op category")[1].split(
        "## By shape bucket")[0]
    self.assertNotIn("ext_B", mixed_cat)
    gemm_row = [l for l in mixed_cat.splitlines() if l.startswith("gemm")][0]
    self.assertEqual(gemm_row.split()[-2:], ["n/a", "0.000"])

    # Summed bucket cycles overflowing float raise ValueError (not OverflowError).
    overflow_buckets = _make_profile(
        "overflow_sum",
        npu_dispatches=2,
        macs=128,
        cycles=1e308,
        buckets=[
            {
                "category": "gemm",
                "shape": "b1_m4_n4_k4",
                "runs": 1,
                "macs": 64,
                "cycles": 10**308,
            },
            {
                "category": "gemm",
                "shape": "b1_m4_n8_k2",
                "runs": 1,
                "macs": 64,
                "cycles": 10**308,
            },
        ],
    )
    with self.assertRaises(ValueError):
      profile.format_comparison([overflow_buckets])

  def test_untimed_and_partial_ext_bytes_render_na(self):
    p = _make_profile(
        "partial",
        npu_dispatches=2,
        macs=128,
        cycles=200,
        buckets=[
            {
                "category": "gemm",
                "shape": "b1_m4_n4_k4",
                "runs": 1,
                "macs": 64,
                "cycles": 0,
                "external_read_bytes": 512,
                "external_write_bytes": 0,
            },
            {
                "category": "gemm",
                "shape": "b1_m4_n8_k2",
                "runs": 1,
                "macs": 64,
                # Untimed and missing external_write_bytes -> n/a in both.
                "external_read_bytes": 128,
            },
        ],
    )
    md = profile.format_comparison([p])
    shape_section = md.split("## By shape bucket")[1]
    # Timed 0.000 ms bucket sorts strictly before untimed n/a bucket.
    self.assertLess(
        shape_section.index("b1_m4_n4_k4"),
        shape_section.index("b1_m4_n8_k2"),
    )
    untimed_row = [
        line for line in shape_section.splitlines() if "b1_m4_n8_k2" in line
    ][0]
    self.assertEqual(untimed_row.split()[-2:], ["n/a", "n/a"])

  def test_totals_slowdown_column_and_edge_cases(self):
    # Single preset omits slowdown column.
    single = _make_profile("only", clock_mhz=500, cycles=1000, buckets=None)
    self.assertNotIn("slowdown", profile.format_comparison([single]))

    # Differing clocks: slowdown compares exact unrounded latency (ms), not raw
    # cycles or rounded display values:
    #   fast:     1000 cyc @  500 MHz = 0.0020 ms (displays 0.002, 1.00x)
    #   fast_tie: 2000 cyc @ 1000 MHz = 0.0020 ms (tied fastest,   1.00x)
    #   slower:   2000 cyc @  800 MHz = 0.0025 ms (displays 0.003, 1.25x)
    fast = _make_profile("fast_500", clock_mhz=500, cycles=1000, buckets=None)
    fast_tie = _make_profile("fast_1000",
                             clock_mhz=1000,
                             cycles=2000,
                             buckets=None)
    slower = _make_profile("slower_800",
                           clock_mhz=800,
                           cycles=2000,
                           buckets=None)
    zero = _make_profile("cpu_only", clock_mhz=500, cycles=0, buckets=None)
    # Positive cycles whose derived total_ms underflows to 0.0 also renders n/a.
    underflow = _make_profile("underflow",
                              clock_mhz=1e305,
                              cycles=1e-20,
                              buckets=None)

    # Zero-cycle + 1 positive preset (< 2 positive latencies) omits slowdown.
    self.assertNotIn("slowdown", profile.format_comparison([zero, fast]))
    # Two zero-cycle presets omit slowdown.
    zero2 = _make_profile("cpu_only_2", clock_mhz=500, cycles=0, buckets=None)
    self.assertNotIn("slowdown", profile.format_comparison([zero, zero2]))

    # Zero-cycle / underflow + positive presets (with a tie at min_pos_ms).
    md = profile.format_comparison([zero, underflow, slower, fast, fast_tie])
    rows = {
        line.split()[0]: line.split()
        for line in md.splitlines()
        if line.startswith(("id ", "P1 ", "P2 ", "P3 ", "P4 ", "P5 "))
    }
    self.assertEqual(rows["id"][7:10], ["ms", "slowdown", "mac/cyc"])
    self.assertEqual(rows["P1"][7:9], ["0.000", "n/a"])
    self.assertEqual(rows["P2"][7:9], ["0.000", "n/a"])
    self.assertEqual(rows["P3"][7:9], ["0.003", "1.25x"])
    self.assertEqual(rows["P4"][7:9], ["0.002", "1.00x"])
    self.assertEqual(rows["P5"][7:9], ["0.002", "1.00x"])

    # Non-finite slowdown ratio (extreme latency spread) raises ValueError.
    tiny = _make_profile("tiny", clock_mhz=1e200, cycles=1, buckets=None)
    huge = _make_profile("huge", clock_mhz=1, cycles=1e200, buckets=None)
    with self.assertRaisesRegex(ValueError, "slowdown"):
      profile.format_comparison([tiny, huge])


class CliTest(unittest.TestCase):

  def test_cli_stdout_output_and_build_working_directory(self):
    with tempfile.TemporaryDirectory() as tmp:
      in_path = os.path.join(tmp, "in.json")
      with open(in_path, "w") as f:
        json.dump(_make_doc(_make_profile("p1")), f)

      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        rc = profile.main([in_path])
      self.assertEqual(rc, 0)
      self.assertIn("## Totals", buf.getvalue())
      self.assertIn("p1", buf.getvalue())

      with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": tmp}):
        rc = profile.main(["in.json", "--output", "sub/out.md"])
      self.assertEqual(rc, 0)
      with open(os.path.join(tmp, "sub", "out.md")) as f:
        self.assertIn("## By shape bucket", f.read())

  def test_cli_errors_exit_2(self):
    for argv in ([""], ["/nonexistent/profile.json"]):
      stderr = io.StringIO()
      with contextlib.redirect_stderr(stderr):
        rc = profile.main(argv)
      self.assertEqual(rc, 2)
      self.assertIn("error:", stderr.getvalue())


if __name__ == "__main__":
  unittest.main()
