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
"""Unit tests for tools/profiling/asic_latency.py."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from tools.profiling import asic_latency
from tools.profiling import profile


def _make_bundle(exe, dispatches, *, vlen=128, itcm_used=2048, dtcm_used=512):
  bundle = {
      "schema": "coreintnpu.metrics.v1",
      "executable": exe,
      "target": {
          "vlen": vlen
      },
      "dispatches": dispatches,
  }
  if itcm_used is not None and dtcm_used is not None:
    bundle["elf"] = {
        "regions": {
            "itcm": {
                "used": itcm_used
            },
            "dtcm": {
                "used": dtcm_used
            },
        },
    }
  return bundle


def _make_stat(
    exe,
    name,
    *,
    simulator="fpga",
    cycles=1000,
    instret=500,
    status="OK",
    heap_used=4096,
    stack_peak=512,
    stack_overflow=False,
    ddr_rd=None,
    ddr_wr=None,
):
  rec = {
      "schema": "coreintnpu.stats.v1",
      "backend": {
          "simulator": simulator
      },
      "dispatch": {
          "executable": exe,
          "name": name
      },
      "status": {
          "code": status
      },
      "cycles": {
          "kernel": cycles
      },
      "instret": {
          "kernel": instret
      },
      "memory": {
          "heap": {
              "used": heap_used
          },
          "stack": {
              "overflow": stack_overflow
          },
      },
  }
  if stack_peak is not None:
    rec["memory"]["stack"]["peak"] = stack_peak
  if ddr_rd is not None and ddr_wr is not None:
    rec["mem_traffic"] = {"ddr": {"read_bytes": ddr_rd, "write_bytes": ddr_wr}}
  return rec


def _make_probe_fixtures(sram_cycles_by_lmul, ddr_cycles_by_lmul, *, vlen=128):
  """Builds 4-LMUL probe bundles and SRAM/DDR4 stats traces."""
  beat_b = vlen // 8
  read_b = 32 * 1024
  dispatches = []
  sram_recs = []
  ddr_recs = []
  for lmul in asic_latency.PROBE_LMULS:
    elems = (beat_b * lmul) // 4
    rows = read_b // (elems * 4)
    name = f"probe_l{lmul}"
    dispatches.append({
        "name": name,
        "tile_grid": {
            "loops": [elems, rows],
            "vector": [elems, 1]
        },
        "work": {
            "read_bytes": read_b,
            "write_bytes": elems * 4
        },
    })
    sram_recs.append(
        _make_stat("probe",
                   name,
                   cycles=sram_cycles_by_lmul[lmul],
                   instret=1000))
    ddr_recs.append(
        _make_stat("probe", name, cycles=ddr_cycles_by_lmul[lmul],
                   instret=1000))
  return [_make_bundle("probe", dispatches, vlen=vlen)], sram_recs, ddr_recs


def _write_jsonl(path, records):
  with open(path, "w") as f:
    for rec in records:
      f.write(json.dumps(rec) + "\n")


class LoadAffinityProfileTest(unittest.TestCase):

  def test_valid_grouping_and_rejections(self):
    with tempfile.TemporaryDirectory() as tmp:
      good = os.path.join(tmp, "good.affinity.json")
      with open(good, "w") as f:
        json.dump(
            {
                "affinities": {
                    "coreintnpu": {
                        "dispatch-count": 32
                    },
                    "local": {
                        "dispatch-count": 1
                    },
                    "cpu_aux": {
                        "dispatch-count": 2
                    },
                }
            },
            f,
        )
      self.assertEqual(
          asic_latency.load_affinity_profile(good),
          {
              "coreintnpu": 32,
              "host": 3,
              "total": 35,
              "devices": {
                  "coreintnpu": 32,
                  "local": 1,
                  "cpu_aux": 2
              },
          },
      )

      bad_cases = [
          '{"wrong": {}}',
          '{"affinities": {"coreintnpu": {"dispatch-count": -1}}}',
          '{"affinities": {"coreintnpu": {"dispatch-count": true}}}',
          '{"affinities": {"coreintnpu": {"dispatch-count": NaN}}}',
          '{"affinities": {"Default": {"dispatch-count": 1}}}',
          '{"affinities": {"local/coreintnpu": {"dispatch-count": 1}}}',
      ]
      for idx, text in enumerate(bad_cases):
        p = os.path.join(tmp, f"bad_{idx}.affinity.json")
        with open(p, "w") as f:
          f.write(text)
        with self.subTest(idx=idx), self.assertRaises(ValueError):
          asic_latency.load_affinity_profile(p)


class CalibrationAndProjectionTest(unittest.TestCase):

  def test_calibrate_serialized_and_pipelined_regimes(self):
    # Serialized: delta_probe(8) = 16 > delta_probe(1) = 12.
    sram_c = {1: 12000, 2: 8000, 4: 6000, 8: 5000}
    ddr_ser = {
        l: sram_c[l] + 2048 * d for l, d in ((1, 12), (2, 13), (4, 15), (8, 16))
    }
    bundles, s_recs, d_recs = _make_probe_fixtures(sram_c, ddr_ser)
    cal = asic_latency.calibrate_probe(bundles, s_recs, d_recs)
    self.assertEqual(cal["regime"], "serialized")
    self.assertEqual(cal["anchor_lmul"], 8)
    self.assertEqual(cal["primary_model"], "serialized_lmul8")
    self.assertTrue(cal["monotonic"])
    self.assertEqual(cal["delta_probe"], {1: 12.0, 2: 13.0, 4: 15.0, 8: 16.0})

    # Pipelined: delta_probe(8) = 2 <= delta_probe(1) = 12.
    ddr_pipe = {
        l: sram_c[l] + 2048 * d for l, d in ((1, 12), (2, 6), (4, 3), (8, 2))
    }
    bundles, s_recs, d_recs = _make_probe_fixtures(sram_c, ddr_pipe)
    cal_p = asic_latency.calibrate_probe(bundles, s_recs, d_recs)
    self.assertEqual(cal_p["regime"], "pipelined")
    self.assertEqual(cal_p["anchor_lmul"], 1)
    self.assertEqual(cal_p["primary_model"], "pipelined")
    self.assertTrue(cal_p["monotonic"])

    # Non-monotonic serialized & pipelined deltas set monotonic=False and add
    # a caveat + [non-monotonic] summary tag without hard-failing.
    for ddr_nm, expected_regime in (
        ({
            l: sram_c[l] + 2048 * d
            for l, d in ((1, 12), (2, 20), (4, 14), (8, 16))
        }, "serialized"),
        ({
            l: sram_c[l] + 2048 * d
            for l, d in ((1, 12), (2, 4), (4, 8), (8, 2))
        }, "pipelined"),
    ):
      nm_b, nm_s, nm_d = _make_probe_fixtures(sram_c, ddr_nm)
      cal_nm = asic_latency.calibrate_probe(nm_b, nm_s, nm_d)
      self.assertEqual(cal_nm["regime"], expected_regime)
      self.assertFalse(cal_nm["monotonic"])
      w_b = [_make_bundle("e", [{"name": "d"}])]
      doc_nm = asic_latency.project_dram(
          w_b,
          [_make_stat("e", "d", cycles=100, instret=50)],
          [_make_stat("e", "d", cycles=200, instret=50)],
          [
              _make_stat("e",
                         "d",
                         simulator="mpact",
                         cycles=90,
                         instret=50,
                         ddr_rd=64,
                         ddr_wr=64)
          ],
          cal_nm,
          clock_mhz=500,
          dram_latency_ns=80,
          dram_bw_gbps=6.4,
      )
      self.assertTrue(
          any("non-monotonic" in c for c in doc_nm["profiles"][0]["caveats"]))
      self.assertIn("[non-monotonic]",
                    asic_latency.format_summary(doc_nm, cal_nm))

    # Swapped probe traces and multi-run probes fail closed.
    with self.assertRaisesRegex(ValueError, "swapped"):
      asic_latency.calibrate_probe(bundles, d_recs, s_recs)
    with self.assertRaisesRegex(ValueError, "exactly once"):
      asic_latency.calibrate_probe(bundles, s_recs + [s_recs[0]],
                                   d_recs + [d_recs[0]])

  def test_sram_and_dram_projections_and_comparison_integration(self):
    # Three dispatches: 2 merged identical GEMMs (runs=2 on one + runs=1 on
    # another), plus 1 work-less dispatch ("unknown") with slight jitter clamp.
    bundles = [
        _make_bundle(
            "exe",
            [
                {
                    "name": "g1",
                    "work": {
                        "gemms": [{
                            "b": 1,
                            "m": 16,
                            "n": 32,
                            "k": 64
                        }]
                    }
                },
                {
                    "name": "g2",
                    "work": {
                        "gemms": [{
                            "b": 1,
                            "m": 16,
                            "n": 32,
                            "k": 64
                        }]
                    }
                },
                {
                    "name": "tail"
                },
            ],
            itcm_used=2000,
            dtcm_used=500,
        )
    ]
    fpga_sram = [
        _make_stat("exe", "g1", cycles=1000, instret=800),
        _make_stat("exe", "g1", cycles=1000, instret=800),
        _make_stat("exe", "g2", cycles=500, instret=400),
        _make_stat("exe", "tail", cycles=200, instret=100),
    ]
    fpga_ddr = [
        _make_stat("exe", "g1", cycles=2600, instret=800),
        _make_stat("exe", "g1", cycles=2600, instret=800),
        _make_stat("exe", "g2", cycles=1300, instret=400),
        # C_ddr < C_sram single-dispatch jitter clamps to 0.
        _make_stat("exe", "tail", cycles=190, instret=100),
    ]
    mpact = [
        _make_stat(
            "exe",
            "g1",
            simulator="mpact",
            cycles=900,
            instret=800,
            heap_used=4096,
            stack_peak=512,
            ddr_rd=16000,
            ddr_wr=4000,
        ),
        _make_stat(
            "exe",
            "g1",
            simulator="mpact",
            cycles=900,
            instret=800,
            heap_used=4096,
            stack_peak=512,
            ddr_rd=16000,
            ddr_wr=4000,
        ),
        _make_stat(
            "exe",
            "g2",
            simulator="mpact",
            cycles=450,
            instret=400,
            heap_used=8192,
            stack_peak=256,
            ddr_rd=8000,
            ddr_wr=2000,
        ),
        _make_stat(
            "exe",
            "tail",
            simulator="mpact",
            cycles=150,
            instret=100,
            heap_used=512,
            stack_peak=128,
            ddr_rd=200000,
            ddr_wr=0,
        ),
    ]
    affinity = {"coreintnpu": 4, "host": 1, "total": 5, "devices": {}}

    # SRAM projection: clock-invariant cycles, totals ext=0, buckets omit ext.
    sram_doc = asic_latency.project_sram(
        bundles,
        fpga_sram,
        clock_mhz=500,
        affinity=affinity,
        profile_name="m_sram",
    )
    sp = sram_doc["profiles"][0]
    self.assertEqual(sp["totals"]["cycles"], 2700)
    self.assertEqual(sp["totals"]["macs"], 3 * 32768)
    self.assertEqual(sp["totals"]["external_read_bytes"], 0)
    self.assertEqual(sp["totals"]["external_write_bytes"], 0)
    self.assertNotIn("peak_sram_bytes", sp["totals"])
    self.assertEqual(sp["offload"], {"npu_dispatches": 4, "host_dispatches": 1})
    for b in sp["buckets"]:
      self.assertNotIn("external_read_bytes", b)
      self.assertNotIn("external_write_bytes", b)
      self.assertNotIn("dtypes", b)

    # Serialized DRAM projection at 500 MHz, 80 ns (L_dram = 40), 6.4 GB/s:
    # - g1 (2 runs): dc=3200, n_exp=3200/16=200, c_lat=2000+200*(40-1.5)=9700
    # - g2 (1 run):  dc=800,  n_exp=50,          c_lat=500+50*38.5=2425
    # - tail: dc=0 (clamped), c_bw=200000*500/6400=15625 > c_sram=200 -> 15625
    cal = {
        "vlen": 128,
        "regime": "serialized",
        "anchor_lmul": 8,
        "primary_model": "serialized_lmul8",
        "delta_probe": {
            1: 12.0,
            2: 13.0,
            4: 15.0,
            8: 16.0
        },
    }
    dram_doc = asic_latency.project_dram(
        bundles,
        fpga_sram,
        fpga_ddr,
        mpact,
        cal,
        clock_mhz=500,
        dram_latency_ns=80,
        dram_bw_gbps=6.4,
        affinity=affinity,
        profile_name="m_dram",
    )
    dp = dram_doc["profiles"][0]
    self.assertEqual(dp["totals"]["cycles"], 9700 + 2425 + 15625)
    # Peak core TCM = max(2500 + 8192 + 256, 2500 + 4096 + 512) = 10948.
    self.assertEqual(dp["totals"]["peak_sram_bytes"], 10948)
    self.assertEqual(dp["totals"]["external_read_bytes"], 240000)
    self.assertEqual(dp["totals"]["external_write_bytes"], 10000)
    self.assertTrue(any("Clamped C_ddr < C_sram" in c for c in dp["caveats"]))
    self.assertTrue(any("unknown" in c for c in dp["caveats"]))
    self.assertIn("serialized_lmul1", dp["metadata"]["sensitivity"])
    self.assertIn("bw_floor", dp["metadata"]["sensitivity"])
    # Merged gemm bucket carries external bytes.
    gemm_b = [b for b in dp["buckets"] if b["category"] == "gemm"][0]
    self.assertEqual(gemm_b["runs"], 3)
    self.assertEqual(gemm_b["external_read_bytes"], 40000)
    self.assertEqual(gemm_b["external_write_bytes"], 10000)

    # Feeding SRAM + DRAM directly into profile.format_comparison emits inline
    # ext_B column for P2 (DRAM) only.
    md = profile.format_comparison([sp, dp])
    cat_header = [
        l for l in md.split("## By op category")[1].splitlines()
        if l.startswith("category")
    ][0]
    self.assertEqual(cat_header.split(), ["category", "macs", "P1", "P2", "P2"])

    # format_summary prints probe regime and diagnostic brackets.
    summary = asic_latency.format_summary(dram_doc, cal)
    self.assertIn("probe: serialized (anchor LMUL=8", summary)
    self.assertIn("bw_floor=", summary)
    self.assertIn("serialized_lmul1=", summary)

  def test_pipelined_and_low_latency_inversion_and_missing_stack_peak(self):
    # Keep valid ELF TCM regions so missing stack.peak path is actually reached.
    bundles = [
        _make_bundle("e", [{
            "name": "d",
            "work": {
                "gemms": [{
                    "b": 1,
                    "m": 8,
                    "n": 8,
                    "k": 8
                }]
            }
        }])
    ]
    sram = [_make_stat("e", "d", cycles=1000, instret=500)]
    ddr = [_make_stat("e", "d", cycles=2200, instret=500)]
    mpact = [
        _make_stat("e",
                   "d",
                   simulator="mpact",
                   cycles=800,
                   instret=500,
                   stack_peak=None,
                   ddr_rd=1024,
                   ddr_wr=0)
    ]
    # L_dram_asic = 5 ns * 500 MHz / 1000 = 2.5 < sram(5) -> exc_1 = 0,
    # exc_p = 2.5 - 1.5 = 1.0 -> serialized_lmul8 > serialized_lmul1.
    cal_ser = {
        "vlen": 128,
        "regime": "serialized",
        "anchor_lmul": 8,
        "primary_model": "serialized_lmul8",
        "delta_probe": {
            1: 12.0,
            2: 13.0,
            4: 15.0,
            8: 16.0
        },
    }
    doc = asic_latency.project_dram(
        bundles,
        sram,
        ddr,
        mpact,
        cal_ser,
        clock_mhz=500,
        dram_latency_ns=5,
        dram_bw_gbps=10,
    )
    p = doc["profiles"][0]
    self.assertNotIn("peak_sram_bytes", p["totals"])
    sens = p["metadata"]["sensitivity"]
    self.assertGreater(sens["serialized_lmul8"]["cycles"],
                       sens["serialized_lmul1"]["cycles"])

    # Pipelined regime omits serialized_lmul1.
    cal_pipe = {
        "vlen": 128,
        "regime": "pipelined",
        "anchor_lmul": 1,
        "primary_model": "pipelined",
        "delta_probe": {
            1: 12.0,
            2: 6.0,
            4: 3.0,
            8: 2.0
        },
    }
    doc_p = asic_latency.project_dram(
        bundles,
        sram,
        ddr,
        mpact,
        cal_pipe,
        clock_mhz=500,
        dram_latency_ns=80,
        dram_bw_gbps=10,
    )
    self.assertNotIn("serialized_lmul1",
                     doc_p["profiles"][0]["metadata"]["sensitivity"])

  def test_parity_and_swap_rejections(self):
    bundles = [_make_bundle("e", [{"name": "d", "work": {"gemms": []}}])]
    sram = [_make_stat("e", "d", cycles=1000, instret=500)]
    ddr = [_make_stat("e", "d", cycles=2000, instret=500)]
    mpact = [
        _make_stat("e",
                   "d",
                   simulator="mpact",
                   cycles=800,
                   instret=500,
                   ddr_rd=64,
                   ddr_wr=64)
    ]
    cal = {
        "vlen": 128,
        "regime": "pipelined",
        "anchor_lmul": 1,
        "primary_model": "pipelined",
        "delta_probe": {
            1: 12.0,
            2: 6.0,
            4: 3.0,
            8: 2.0
        },
    }

    # Swapped workload SRAM/DDR4.
    with self.assertRaisesRegex(ValueError, "swapped"):
      asic_latency.project_dram(bundles,
                                ddr,
                                sram,
                                mpact,
                                cal,
                                clock_mhz=500,
                                dram_latency_ns=80,
                                dram_bw_gbps=6.4)
    # instret mismatch.
    bad_mpact = [
        _make_stat("e",
                   "d",
                   simulator="mpact",
                   cycles=800,
                   instret=501,
                   ddr_rd=64,
                   ddr_wr=64)
    ]
    with self.assertRaisesRegex(ValueError, "instret"):
      asic_latency.project_dram(bundles,
                                sram,
                                ddr,
                                bad_mpact,
                                cal,
                                clock_mhz=500,
                                dram_latency_ns=80,
                                dram_bw_gbps=6.4)
    # Missing mem_traffic.ddr on MPACT.
    no_ddr = [_make_stat("e", "d", simulator="mpact", cycles=800, instret=500)]
    with self.assertRaisesRegex(ValueError, "mem_traffic.ddr"):
      asic_latency.project_dram(bundles,
                                sram,
                                ddr,
                                no_ddr,
                                cal,
                                clock_mhz=500,
                                dram_latency_ns=80,
                                dram_bw_gbps=6.4)
    # Stack overflow, wrong simulator, failed dispatch, vlen/affinity mismatch.
    with self.assertRaises(ValueError):
      asic_latency.project_sram(
          bundles,
          [_make_stat("e", "d", stack_overflow=True)],
          clock_mhz=500,
      )
    with self.assertRaises(ValueError):
      asic_latency.project_sram(
          bundles,
          [_make_stat("e", "d", simulator="mpact")],
          clock_mhz=500,
      )
    with self.assertRaises(ValueError):
      asic_latency.project_sram(
          bundles,
          [_make_stat("e", "d", status="ERROR")],
          clock_mhz=500,
      )
    with self.assertRaisesRegex(ValueError, "vlen"):
      asic_latency.project_dram(
          bundles,
          sram,
          ddr,
          mpact,
          {
              **cal, "vlen": 256
          },
          clock_mhz=500,
          dram_latency_ns=80,
          dram_bw_gbps=6.4,
      )
    with self.assertRaises(ValueError):
      asic_latency.project_sram(
          bundles,
          sram,
          clock_mhz=500,
          affinity={
              "coreintnpu": 99,
              "host": 0
          },
      )
    with self.assertRaises(ValueError):
      asic_latency.project_sram(bundles, sram, clock_mhz=1e-309)

  def test_malformed_subobjects_and_overflow_raise_value_error(self):
    # Non-dict sub-objects in bundles or stats raise ValueError (not AttributeError).
    good_sram = [_make_stat("e", "d", cycles=1000, instret=500)]
    bad_elf = _make_bundle("e", [{"name": "d"}])
    bad_elf["elf"] = "bad"
    with self.assertRaises(ValueError):
      asic_latency.project_sram([bad_elf], good_sram, clock_mhz=500)

    bad_target = _make_bundle("e", [{"name": "d"}])
    bad_target["target"] = "bad"
    cal = {
        "vlen": 128,
        "regime": "pipelined",
        "anchor_lmul": 1,
        "primary_model": "pipelined",
        "delta_probe": {
            1: 12.0,
            2: 6.0,
            4: 3.0,
            8: 2.0
        },
    }
    with self.assertRaises(ValueError):
      asic_latency.project_dram([bad_target],
                                good_sram,
                                good_sram,
                                good_sram,
                                cal,
                                clock_mhz=500,
                                dram_latency_ns=80,
                                dram_bw_gbps=6.4)

    good_bundle = [_make_bundle("e", [{"name": "d"}])]
    for field in ("dispatch", "backend", "status", "cycles", "memory"):
      bad_rec = _make_stat("e", "d", cycles=1000, instret=500)
      bad_rec[field] = "bad"
      with self.subTest(field=field), self.assertRaises(ValueError):
        asic_latency.project_sram(good_bundle, [bad_rec], clock_mhz=500)

    p_b, p_s, p_d = _make_probe_fixtures(
        {
            1: 100,
            2: 100,
            4: 100,
            8: 100
        },
        {
            1: 200,
            2: 200,
            4: 200,
            8: 200
        },
    )
    p_b[0]["dispatches"][0]["tile_grid"] = "bad"
    with self.assertRaises(ValueError):
      asic_latency.calibrate_probe(p_b, p_s, p_d)

    # Oversized 10**400 ints and multi-dispatch float-sum overflow raise ValueError.
    p_b2, p_s2, p_d2 = _make_probe_fixtures(
        {
            1: 100,
            2: 100,
            4: 100,
            8: 100
        },
        {
            1: 10**400,
            2: 200,
            4: 200,
            8: 200
        },
    )
    with self.assertRaises(ValueError):
      asic_latency.calibrate_probe(p_b2, p_s2, p_d2)

    huge_b = [_make_bundle("e", [{"name": "d1"}, {"name": "d2"}])]
    huge_s = [
        _make_stat("e", "d1", cycles=10**308, instret=1),
        _make_stat("e", "d2", cycles=10**308, instret=1),
    ]
    huge_d = [
        _make_stat("e", "d1", cycles=10**308, instret=1),
        _make_stat("e", "d2", cycles=10**308, instret=1),
    ]
    huge_m = [
        _make_stat("e",
                   "d1",
                   simulator="mpact",
                   cycles=1,
                   instret=1,
                   ddr_rd=64,
                   ddr_wr=64),
        _make_stat("e",
                   "d2",
                   simulator="mpact",
                   cycles=1,
                   instret=1,
                   ddr_rd=64,
                   ddr_wr=64),
    ]
    with self.assertRaises(ValueError):
      asic_latency.project_dram(huge_b,
                                huge_s,
                                huge_d,
                                huge_m,
                                cal,
                                clock_mhz=500,
                                dram_latency_ns=80,
                                dram_bw_gbps=6.4)
    with self.assertRaises(ValueError):
      asic_latency.project_dram(
          good_bundle,
          [_make_stat("e", "d", cycles=100, instret=1)],
          [_make_stat("e", "d", cycles=10**400, instret=1)],
          [
              _make_stat("e",
                         "d",
                         simulator="mpact",
                         cycles=1,
                         instret=1,
                         ddr_rd=10**400,
                         ddr_wr=0)
          ],
          cal,
          clock_mhz=500,
          dram_latency_ns=80,
          dram_bw_gbps=6.4,
      )


class CliTest(unittest.TestCase):

  def test_sram_and_dram_cli_end_to_end_and_errors(self):
    with tempfile.TemporaryDirectory() as tmp:
      w_dir = os.path.join(tmp, "model")
      p_dir = os.path.join(tmp, "probe")
      os.makedirs(w_dir)
      os.makedirs(p_dir)

      w_bundles = [
          _make_bundle("e", [{
              "name": "d",
              "work": {
                  "gemms": [{
                      "b": 1,
                      "m": 8,
                      "n": 8,
                      "k": 8
                  }]
              }
          }])
      ]
      with open(os.path.join(w_dir, "model.metrics.json"), "w") as f:
        json.dump(w_bundles[0], f)
      with open(os.path.join(w_dir, "model.affinity.json"), "w") as f:
        json.dump(
            {
                "affinities": {
                    "coreintnpu": {
                        "dispatch-count": 1
                    },
                    "local": {
                        "dispatch-count": 2
                    },
                }
            },
            f,
        )
      _write_jsonl(os.path.join(w_dir, "stats_fpga_sram.jsonl"),
                   [_make_stat("e", "d", cycles=1000, instret=500)])

      # sram subcommand succeeds without DDR4, MPACT, or probe files.
      buf = io.StringIO()
      with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": tmp}):
        with contextlib.redirect_stdout(buf):
          rc = asic_latency.main([
              "sram",
              "--workload-dir=model",
              "--clock-mhz=500",
              "--output-profile=out/sram.json",
          ])
      self.assertEqual(rc, 0)
      self.assertIn("model_500mhz_sram:", buf.getvalue())
      with open(os.path.join(tmp, "out", "sram.json")) as f:
        sram_doc = json.load(f)
      self.assertEqual(sram_doc["profiles"][0]["offload"]["host_dispatches"], 2)

      # Populate DDR4, MPACT, and probe dirs and run dram subcommand.
      _write_jsonl(os.path.join(w_dir, "stats_fpga_ddr.jsonl"),
                   [_make_stat("e", "d", cycles=2600, instret=500)])
      _write_jsonl(
          os.path.join(w_dir, "stats_mpact_ddr.jsonl"),
          [
              _make_stat("e",
                         "d",
                         simulator="mpact",
                         cycles=900,
                         instret=500,
                         ddr_rd=4096,
                         ddr_wr=1024)
          ],
      )
      sram_c = {1: 12000, 2: 8000, 4: 6000, 8: 5000}
      ddr_c = {
          l: sram_c[l] + 2048 * d
          for l, d in ((1, 12), (2, 13), (4, 15), (8, 16))
      }
      p_bundles, p_sram, p_ddr = _make_probe_fixtures(sram_c, ddr_c)
      with open(os.path.join(p_dir, "probe.metrics.json"), "w") as f:
        json.dump(p_bundles[0], f)
      _write_jsonl(os.path.join(p_dir, "stats_fpga_sram.jsonl"), p_sram)
      _write_jsonl(os.path.join(p_dir, "stats_fpga_ddr.jsonl"), p_ddr)

      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        rc = asic_latency.main([
            "dram",
            f"--workload-dir={w_dir}",
            f"--probe-dir={p_dir}",
            "--clock-mhz=500",
            "--dram-latency-ns=80",
            "--dram-bw-gbps=6.4",
            "--profile-name=custom_dram",
            f"--output-profile={os.path.join(tmp, 'dram.json')}",
        ])
      self.assertEqual(rc, 0)
      self.assertIn("custom_dram:", buf.getvalue())
      loaded = profile.load_profiles([
          os.path.join(tmp, "out", "sram.json"),
          os.path.join(tmp, "dram.json")
      ])
      self.assertEqual([p["name"] for p in loaded],
                       ["model_500mhz_sram", "custom_dram"])

      # Invalid paths / non-positive clock / ambiguous affinity return exit 2.
      for argv in (
          ["sram", "--workload-dir=", "--clock-mhz=500"],
          [
              "sram",
              f"--workload-dir={w_dir}",
              "--clock-mhz=500",
              "--output-profile=",
          ],
          ["sram", f"--workload-dir={w_dir}", "--clock-mhz=0"],
          ["sram", f"--workload-dir={w_dir}", "--clock-mhz=nan"],
          ["sram", f"--workload-dir={w_dir}", "--clock-mhz=1e-309"],
          [
              "dram",
              f"--workload-dir={w_dir}",
              f"--probe-dir={p_dir}",
              "--clock-mhz=1e200",
              "--dram-latency-ns=1e200",
              "--dram-bw-gbps=6.4",
          ],
          [
              "dram",
              f"--workload-dir={w_dir}",
              f"--probe-dir={p_dir}",
              "--clock-mhz=1e-309",
              "--dram-latency-ns=80",
              "--dram-bw-gbps=6.4",
          ],
      ):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
          rc = asic_latency.main(argv)
        self.assertEqual(rc, 2)
        self.assertIn("error:", err.getvalue())

      with open(os.path.join(w_dir, "extra.affinity.json"), "w") as f:
        json.dump({"affinities": {}}, f)
      err = io.StringIO()
      with contextlib.redirect_stderr(err):
        rc = asic_latency.main(
            ["sram", f"--workload-dir={w_dir}", "--clock-mhz=500"])
      self.assertEqual(rc, 2)
      self.assertIn("ambiguous", err.getvalue())

      # --no-affinity bypasses *.affinity.json auto-loading (and omits host_dispatches).
      no_aff_out = os.path.join(tmp, "no_aff_sram.json")
      with contextlib.redirect_stdout(io.StringIO()):
        rc = asic_latency.main([
            "sram",
            f"--workload-dir={w_dir}",
            "--clock-mhz=500",
            "--no-affinity",
            f"--output-profile={no_aff_out}",
        ])
      self.assertEqual(rc, 0)
      with open(no_aff_out) as f:
        no_aff_doc = json.load(f)
      self.assertNotIn("host_dispatches", no_aff_doc["profiles"][0]["offload"])
      with contextlib.redirect_stdout(io.StringIO()):
        rc = asic_latency.main([
            "dram",
            f"--workload-dir={w_dir}",
            f"--probe-dir={p_dir}",
            "--clock-mhz=500",
            "--dram-latency-ns=80",
            "--dram-bw-gbps=6.4",
            "--no-affinity",
        ])
      self.assertEqual(rc, 0)


if __name__ == "__main__":
  unittest.main()
