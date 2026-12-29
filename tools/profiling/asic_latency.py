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
"""Offline CoreIntNPU ASIC latency estimator & `coreintnpu.profile.v1` emitter.

Projects one explicit `coreintnpu.profile.v1` preset per run from `run.sh` result
directories:
  - `sram`: clock-invariant on-chip SRAM latency from FPGA SRAM `cycles.kernel`.
  - `dram`: probe-calibrated, MPACT bandwidth-floored external DRAM latency.

Emits validated `coreintnpu.profile.v1` JSON (`--output-profile`) and a compact
summary on stdout. Exits 0 on success or 2 on validation/I/O errors.
"""

import argparse
import json
import math
import os
import sys

from metrics.tools import report
from tools.profiling import profile

SRAM_LATENCY_CYCLES = 5
PROBE_LMULS = (1, 2, 4, 8)


def _is_int(value):
  """Returns True if |value| is a non-bool integer."""
  return isinstance(value, int) and not isinstance(value, bool)


def _reject_non_finite(token):
  """Rejects non-standard JSON constants (`NaN`, `Infinity`, `-Infinity`)."""
  raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _get_dict(obj, key, ctx):
  """Returns `obj[key]` as a dict (defaulting absent/None to `{}`), else raises ValueError."""
  val = obj.get(key)
  if val is None:
    return {}
  if not isinstance(val, dict):
    raise ValueError(f"{ctx}: {key!r} must be a JSON object")
  return val


def _safe_float(value, label):
  """Converts |value| to a finite float, raising ValueError on overflow."""
  try:
    fv = float(value)
  except OverflowError as exc:
    raise ValueError(f"{label} overflows float: {value!r}") from exc
  if not math.isfinite(fv):
    raise ValueError(f"{label} is not finite: {value!r}")
  return fv


def _safe_div(num, den, label):
  """Divides |num| by |den| into a finite float, raising ValueError on overflow."""
  try:
    res = num / den
  except OverflowError as exc:
    raise ValueError(f"{label} overflows float") from exc
  if not math.isfinite(res):
    raise ValueError(f"{label} overflowed to a non-finite value")
  return res


def _req_pos_num(value, name, *, scale_check=1.0):
  """Validates a finite non-bool number > 0, normalizing exact integer floats."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
  try:
    fv = float(value)
  except OverflowError as exc:
    raise ValueError(f"{name} overflows float: {value!r}") from exc
  if not math.isfinite(fv) or fv <= 0 or not math.isfinite(fv * scale_check):
    raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
  return int(fv) if fv.is_integer() else fv


def load_affinity_profile(path):
  """Loads a compiler `.affinity.json` profile from |path|.

  Returns `{"coreintnpu": int, "host": int, "total": int, "devices": {str: int}}`,
  grouping `"coreintnpu"` against the sum of all other unambiguous devices
  (`"host"`). Rejects ambiguous `"Default"` and `"/"`-joined `DeviceSelectAttr`
  keys. Parity against runtime `runs` assumes a straight-line, single-entrypoint
  workload (use `--no-affinity` in the CLI for looped, branched, or
  multi-entrypoint models).
  """
  with open(path) as f:
    try:
      doc = json.loads(f.read(), parse_constant=_reject_non_finite)
    except ValueError as exc:
      raise ValueError(f"{path}: {exc}") from exc
  if not isinstance(doc, dict) or not isinstance(doc.get("affinities"), dict):
    raise ValueError(f"{path}: missing or non-object 'affinities'")

  devices = {}
  coreintnpu = 0
  host = 0
  for device, entry in doc["affinities"].items():
    if not isinstance(device, str) or not device or not isinstance(entry, dict):
      raise ValueError(f"{path}: invalid affinities entry {device!r}")
    if device == "Default" or "/" in device:
      raise ValueError(f"{path}: ambiguous affinity device key {device!r} "
                       "(pass --no-affinity to ignore .affinity.json)")
    count = entry.get("dispatch-count")
    if not _is_int(count) or count < 0:
      raise ValueError(
          f"{path}: affinities[{device!r}]['dispatch-count'] must be a "
          f"non-negative integer, got {count!r}")
    devices[device] = count
    if device == "coreintnpu":
      coreintnpu = count
    else:
      host += count
  return {
      "coreintnpu": coreintnpu,
      "host": host,
      "total": coreintnpu + host,
      "devices": devices,
  }


def _index_bundles(bundles, ctx, *, require_vlen=False):
  """Indexes |bundles| and returns `(vlen, [(exe, name, raw, static_tcm)])`."""
  if not bundles:
    raise ValueError(f"{ctx}: no compiler metrics bundles found")
  shared_vlen = None
  seen = set()
  entries = []
  for bundle in bundles:
    if not isinstance(bundle, dict):
      raise ValueError(f"{ctx}: bundle must be a JSON object")
    exe = bundle.get("executable")
    if not isinstance(exe, str) or not exe:
      raise ValueError(f"{ctx}: missing bundle 'executable'")
    bctx = f"{ctx} ({exe})"
    if require_vlen:
      vlen = _get_dict(bundle, "target", bctx).get("vlen")
      if not _is_int(vlen) or vlen <= 0 or vlen % 32 != 0:
        raise ValueError(f"{bctx}: invalid target.vlen {vlen!r}")
      if shared_vlen is not None and vlen != shared_vlen:
        raise ValueError(
            f"{ctx}: mismatched target.vlen ({shared_vlen} vs {vlen})")
      shared_vlen = vlen

    elf = _get_dict(bundle, "elf", bctx)
    regs = _get_dict(elf, "regions", f"{bctx} elf")
    itcm_u = _get_dict(regs, "itcm", f"{bctx} elf.regions").get("used")
    dtcm_u = _get_dict(regs, "dtcm", f"{bctx} elf.regions").get("used")
    static_tcm = (itcm_u + dtcm_u if _is_int(itcm_u) and itcm_u >= 0 and
                  _is_int(dtcm_u) and dtcm_u >= 0 else None)

    dispatches = bundle.get("dispatches")
    if not isinstance(dispatches, list) or not dispatches:
      raise ValueError(f"{bctx}: 'dispatches' must be non-empty")
    for disp in dispatches:
      name = disp.get("name") if isinstance(disp, dict) else None
      if not isinstance(name, str) or not name:
        raise ValueError(f"{bctx}: dispatch missing 'name'")
      if (exe, name) in seen:
        raise ValueError(f"{ctx}: duplicate dispatch ({exe!r}, {name!r})")
      seen.add((exe, name))
      entries.append((exe, name, disp, static_tcm))
  return shared_vlen, entries


def _group_and_verify_traces(entries, trace_specs):
  """Validates runtime stats traces against |entries| and enforces parity."""
  expected_keys = {(exe, name) for exe, name, _, _ in entries}
  grouped_traces = {}
  for label, expected_sim, records, req_ddr in trace_specs:
    if not records:
      raise ValueError(f"{label}: no runtime stats records found")
    grouped = {}
    for rec in records:
      if not isinstance(rec, dict):
        raise ValueError(f"{label}: stats record must be a JSON object")
      disp = _get_dict(rec, "dispatch", label)
      key = (disp.get("executable"), disp.get("name"))
      if key not in expected_keys:
        raise ValueError(f"{label}: unbundled dispatch {key[0]}::{key[1]}")
      rctx = f"{label} ({key[0]}::{key[1]})"
      sim = _get_dict(rec, "backend", rctx).get("simulator")
      if sim != expected_sim:
        raise ValueError(
            f"{label}: bad simulator {sim!r} (!= {expected_sim!r})")
      code = _get_dict(rec, "status", rctx).get("code")
      if code != "OK":
        raise ValueError(
            f"{label}: failed dispatch {key[0]}::{key[1]} ({code!r})")
      cyc = _get_dict(rec, "cycles", rctx).get("kernel")
      ins = _get_dict(rec, "instret", rctx).get("kernel")
      if not _is_int(cyc) or cyc < 0 or not _is_int(ins) or ins < 0:
        raise ValueError(f"{label}: missing kernel cycles/instret on {key}")
      mem = _get_dict(rec, "memory", rctx)
      if _get_dict(mem, "stack", f"{rctx} memory").get("overflow") is True:
        raise ValueError(f"{label}: stack overflow on {key[0]}::{key[1]}")
      if req_ddr:
        traffic = _get_dict(rec, "mem_traffic", rctx)
        ddr = _get_dict(traffic, "ddr", f"{rctx} mem_traffic")
        rd, wr = ddr.get("read_bytes"), ddr.get("write_bytes")
        if not _is_int(rd) or rd < 0 or not _is_int(wr) or wr < 0:
          raise ValueError(f"{label}: missing mem_traffic.ddr on {key}")
      grouped.setdefault(key, []).append(rec)

    missing = sorted(expected_keys - set(grouped))
    if missing:
      raise ValueError(f"{label}: bundled dispatch(es) did not run: {missing}")
    grouped_traces[label] = grouped

  ref = grouped_traces[trace_specs[0][0]]
  for label, _, _, _ in trace_specs[1:]:
    cur = grouped_traces[label]
    for exe, name, _, _ in entries:
      key = (exe, name)
      r0s, r1s = ref[key], cur[key]
      if len(r1s) != len(r0s):
        raise ValueError(f"{label}: run count mismatch on {key[0]}::{key[1]}")
      for i, (r0, r1) in enumerate(zip(r0s, r1s)):
        if r1["instret"]["kernel"] != r0["instret"]["kernel"]:
          raise ValueError(
              f"{label}: instret.kernel mismatch on {key[0]}::{key[1]} run {i}")
  return grouped_traces


def calibrate_probe(probe_bundles, probe_sram_records, probe_ddr_records):
  """Calibrates 4-LMUL per-beat DDR4 stall deltas and classifies bus regime."""
  vlen, entries = _index_bundles(probe_bundles,
                                 "probe metrics",
                                 require_vlen=True)
  if len(entries) != len(PROBE_LMULS):
    raise ValueError(
        f"probe must contain exactly {len(PROBE_LMULS)} dispatches")
  grouped = _group_and_verify_traces(
      entries, [("probe_sram", "fpga", probe_sram_records, False),
                ("probe_ddr", "fpga", probe_ddr_records, False)])

  beat_bytes = vlen // 8
  deltas = {}
  for exe, name, raw, _ in entries:
    key, ks = (exe, name), f"{exe}::{name}"
    s_recs, d_recs = grouped["probe_sram"][key], grouped["probe_ddr"][key]
    if len(s_recs) != 1:
      raise ValueError(f"probe {ks} must run exactly once (got {len(s_recs)})")
    c_sram = s_recs[0]["cycles"]["kernel"]
    c_ddr = d_recs[0]["cycles"]["kernel"]
    if c_sram <= 0 or c_ddr <= c_sram:
      raise ValueError(f"probe {ks} requires C_ddr > C_sram > 0 "
                       f"(got {c_ddr} vs {c_sram}; check swapped traces)")

    grid = _get_dict(raw, "tile_grid", f"probe {ks}")
    work = _get_dict(raw, "work", f"probe {ks}")
    loops, vec = grid.get("loops"), grid.get("vector")
    read_b = work.get("read_bytes")
    if (not isinstance(loops, list) or not isinstance(vec, list) or not loops or
        len(loops) != len(vec) or
        not all(_is_int(v) and v > 0 for v in loops + vec) or
        not _is_int(read_b) or read_b <= 0):
      raise ValueError(f"probe {ks}: invalid tile_grid loops/vector or work")
    loop_elems = math.prod(loops)
    if read_b % loop_elems != 0 or read_b % beat_bytes != 0:
      raise ValueError(f"probe {ks}: read_bytes ({read_b}) not divisible by "
                       f"loops ({loop_elems}) or beat_bytes ({beat_bytes})")
    vec_b = math.prod(vec) * (read_b // loop_elems)
    lmul = vec_b // beat_bytes if vec_b % beat_bytes == 0 else None
    if lmul not in PROBE_LMULS or lmul in deltas:
      raise ValueError(f"probe {ks}: invalid or duplicate LMUL={lmul}")
    deltas[lmul] = _safe_div(c_ddr - c_sram, read_b // beat_bytes,
                             f"probe {ks} delta_probe")

  ser = deltas[8] > deltas[1]
  ordered = [deltas[lmul] for lmul in PROBE_LMULS]
  # Serialized DDR4 increases delta_probe with LMUL; pipelined DDR4 decreases it.
  monotonic = (all(
      a <= b for a, b in zip(ordered, ordered[1:])) if ser else all(
          a >= b for a, b in zip(ordered, ordered[1:])))
  return {
      "vlen": vlen,
      "regime": "serialized" if ser else "pipelined",
      "anchor_lmul": 8 if ser else 1,
      "primary_model": "serialized_lmul8" if ser else "pipelined",
      "monotonic": monotonic,
      "delta_probe": {
          lmul: deltas[lmul] for lmul in PROBE_LMULS
      },
  }


def _compute_peak_tcm(entries, mpact_grouped):
  """Computes exact per-invocation peak core TCM from MPACT, or None."""
  peak_tcm = 0
  for exe, name, _, static_tcm in entries:
    if static_tcm is None:
      return None
    for rec in mpact_grouped[(exe, name)]:
      mctx = f"mpact ({exe}::{name}) memory"
      mem = _get_dict(rec, "memory", f"mpact ({exe}::{name})")
      heap = _get_dict(mem, "heap", mctx).get("used")
      stack = _get_dict(mem, "stack", mctx).get("peak")
      if not _is_int(heap) or heap < 0 or not _is_int(stack) or stack < 0:
        return None
      peak_tcm = max(peak_tcm, static_tcm + heap + stack)
  return peak_tcm


def _build_offload(runs_tot, affinity):
  """Builds `offload` dict and checks optional straight-line `.affinity.json` parity."""
  offload = {"npu_dispatches": runs_tot}
  if affinity is not None:
    if (not isinstance(affinity, dict) or
        not _is_int(affinity.get("coreintnpu")) or
        affinity["coreintnpu"] != runs_tot or not _is_int(affinity.get("host")) or
        affinity["host"] < 0):
      raise ValueError(
          f"affinity mismatch or invalid counts (expected coreintnpu={runs_tot}; "
          "pass --no-affinity for looped, branched, or multi-entrypoint workloads)"
      )
    offload["host_dispatches"] = affinity["host"]
  return offload


def _collect_rows(entries, grouped, cal=None):
  """Classifies dispatches and sums per-dispatch SRAM (and optional DRAM/MPACT) metrics."""
  rows = []
  runs_tot = sram_tot = ddr_tot = unk_d = unk_r = clamped = 0
  ser = cal is not None and cal["regime"] == "serialized"
  d_anchor = cal["delta_probe"][cal["anchor_lmul"]] if cal is not None else None

  for exe, name, raw, _ in entries:
    key = (exe, name)
    cls = profile.classify_dispatch(raw)
    s_recs = grouped["fpga_sram"][key]
    runs = len(s_recs)
    c_sram = sum(r["cycles"]["kernel"] for r in s_recs)
    runs_tot += runs
    sram_tot += c_sram
    if cls["missing_work"]:
      unk_d += 1
      unk_r += runs
    row = {
        "category": cls["category"],
        "shape": cls["shape"],
        "macs_per_run": cls["macs"],
        "runs": runs,
        "c_sram": c_sram,
    }
    if cal is not None:
      c_ddr = sum(r["cycles"]["kernel"] for r in grouped["fpga_ddr"][key])
      rd = sum(
          r["mem_traffic"]["ddr"]["read_bytes"] for r in grouped["mpact"][key])
      wr = sum(
          r["mem_traffic"]["ddr"]["write_bytes"] for r in grouped["mpact"][key])
      ddr_tot += c_ddr
      clamped += int(c_ddr < c_sram)
      dc = max(0, c_ddr - c_sram)
      row.update({
          "n_exp": _safe_div(dc, d_anchor, f"{exe}::{name} n_exp"),
          "rd": rd,
          "wr": wr,
          "ext_bytes": rd + wr,
      })
      if ser:
        row["n_exp_l1"] = _safe_div(dc, cal["delta_probe"][1],
                                    f"{exe}::{name} n_exp_l1")
    rows.append(row)

  if cal is not None and ddr_tot < sram_tot:
    raise ValueError(f"workload DDR4 cycles ({ddr_tot}) < SRAM ({sram_tot}); "
                     "check for swapped SRAM/DDR4 traces")
  return rows, runs_tot, unk_d, unk_r, clamped


def _build_buckets(rows, cycles_iter, *, emit_ext_bytes):
  """Groups dispatch rows into sorted `coreintnpu.profile.v1` buckets."""
  cat_order = {cat: idx for idx, cat in enumerate(profile.OP_CATEGORIES)}
  grouped = {}
  for r, cyc in zip(rows, cycles_iter):
    key = (r["category"], r["shape"])
    if key not in grouped:
      bucket = {
          "category": key[0],
          "shape": key[1],
          "runs": 0,
          "macs": 0,
          "cycles": 0,
      }
      if emit_ext_bytes:
        bucket["external_read_bytes"] = 0
        bucket["external_write_bytes"] = 0
      grouped[key] = bucket
    b = grouped[key]
    b["runs"] += r["runs"]
    b["macs"] += r["runs"] * r["macs_per_run"]
    b["cycles"] += cyc
    if emit_ext_bytes:
      b["external_read_bytes"] += r["rd"]
      b["external_write_bytes"] += r["wr"]
  return [
      grouped[key]
      for key in sorted(grouped, key=lambda k: (cat_order[k[0]], k[1]))
  ]


def _make_doc(name, clk, offload, buckets, meta, caveats, *, peak=None):
  """Builds and validates a single-profile `coreintnpu.profile.v1` document."""
  totals = {
      "macs":
          sum(b["macs"] for b in buckets),
      "cycles":
          sum(b["cycles"] for b in buckets),
      "external_read_bytes":
          sum(b.get("external_read_bytes", 0) for b in buckets),
      "external_write_bytes":
          sum(b.get("external_write_bytes", 0) for b in buckets),
  }
  if peak is not None:
    totals["peak_sram_bytes"] = peak
  entry = {
      "name": name,
      "clock_mhz": clk,
      "offload": dict(offload),
      "totals": totals,
      "buckets": buckets,
      "caveats": caveats,
      "metadata": meta,
  }
  doc = {"schema": profile.SCHEMA, "profiles": [entry]}
  profile.validate_profile_doc(doc)
  return doc


def _finite_round(value, label):
  """Rounds finite |value| to int, raising ValueError on non-finite results."""
  if not math.isfinite(value):
    raise ValueError(f"{label} overflowed to a non-finite value")
  return round(value)


def _project_external(rows, clk, cal, dram_lat_ns, dram_bw_gbps):
  """Projects external cycles and sensitivity endpoints at |clk| MHz."""
  f_asic = float(clk)
  denom_bw = 1000.0 * float(dram_bw_gbps)
  l_dram = float(dram_lat_ns) * f_asic / 1000.0
  if not math.isfinite(l_dram):
    raise ValueError("dram_latency_ns * clock_mhz overflowed")
  s = float(SRAM_LATENCY_CYCLES)
  # Amortized per-beat SRAM latency: 8 pipelined beats overlap in LMUL=8.
  t_sram = (s + 7.0) / 8.0 if cal["anchor_lmul"] == 8 else s
  exc_p = max(0.0, l_dram - t_sram)
  ser = cal["regime"] == "serialized"
  exc_1 = max(0.0, l_dram - s) if ser else 0.0

  ext_cyc = []
  bw_sum = prim_sum = l1_sum = 0
  for r in rows:
    c_sram = _safe_float(r["c_sram"], "c_sram")
    c_bw = _safe_div(
        _safe_float(r["ext_bytes"], "ext_bytes") * f_asic,
        denom_bw,
        "bandwidth floor cycle projection",
    )
    c_ext = _finite_round(max(c_sram + r["n_exp"] * exc_p, c_bw),
                          "projected external cycles")
    ext_cyc.append(c_ext)
    bw_sum += _finite_round(max(c_sram, c_bw), "bandwidth floor cycles")
    prim_sum += c_ext
    if ser:
      l1_sum += _finite_round(max(c_sram + r["n_exp_l1"] * exc_1, c_bw),
                              "serialized LMUL=1 cycles")

  def ep(cyc):
    ms = _safe_div(cyc, f_asic * 1000.0, "projected latency_ms")
    return {"cycles": cyc, "latency_ms": ms}

  sens = {"bw_floor": ep(bw_sum), cal["primary_model"]: ep(prim_sum)}
  if ser:
    sens["serialized_lmul1"] = ep(l1_sum)
  return ext_cyc, sens


def _base_caveats(unk_d, unk_r):
  """Returns shared kernel-only and optional unknown-work caveats."""
  cavs = [
      "Cycles reflect kernel workgroup execution (cycles.kernel) and exclude "
      "host launch, staging, and DMA overhead.",
  ]
  if unk_d > 0:
    cavs.append(f"{unk_d} dispatch(es) ({unk_r} run(s)) lack static compiler "
                "work metadata and are bucketed under 'unknown' with 0 MACs.")
  return cavs


def project_sram(
    bundles,
    fpga_sram_records,
    *,
    clock_mhz,
    affinity=None,
    profile_name="coreintnpu_sram",
):
  """Projects clock-invariant SRAM latency into a 1-profile v1 document."""
  if not isinstance(profile_name, str) or not profile_name.strip():
    raise ValueError("profile_name must be a non-empty string")
  clk = _req_pos_num(clock_mhz, "clock_mhz", scale_check=1000.0)
  _, entries = _index_bundles(bundles, "workload metrics")
  grouped = _group_and_verify_traces(
      entries, [("fpga_sram", "fpga", fpga_sram_records, False)])
  rows, runs_tot, unk_d, unk_r, _ = _collect_rows(entries, grouped)
  offload = _build_offload(runs_tot, affinity)
  caveats = _base_caveats(unk_d, unk_r) + [
      "totals.peak_sram_bytes is omitted because coreintnpu.stats.v1 measures "
      "core TCM rather than live occupancy in Nexus's 4 MiB System SRAM.",
  ]
  buckets = _build_buckets(rows, (r["c_sram"] for r in rows),
                           emit_ext_bytes=False)
  return _make_doc(profile_name, clk, offload, buckets,
                   {"model": "sram_clock_invariant"}, caveats)


def project_dram(
    bundles,
    fpga_sram_records,
    fpga_ddr_records,
    mpact_records,
    calibration,
    *,
    clock_mhz,
    dram_latency_ns,
    dram_bw_gbps,
    affinity=None,
    profile_name="coreintnpu_dram",
):
  """Projects external DRAM latency as a 1-profile `coreintnpu.profile.v1`."""
  if not isinstance(profile_name, str) or not profile_name.strip():
    raise ValueError("profile_name must be a non-empty string")
  clk = _req_pos_num(clock_mhz, "clock_mhz", scale_check=1000.0)
  dram_latency_ns = _req_pos_num(dram_latency_ns, "dram_latency_ns")
  dram_bw_gbps = _req_pos_num(dram_bw_gbps, "dram_bw_gbps", scale_check=1000.0)

  vlen, entries = _index_bundles(bundles, "workload metrics", require_vlen=True)
  if not isinstance(calibration, dict) or calibration.get("vlen") != vlen:
    raise ValueError(
        f"mismatched target.vlen between probe and workload ({vlen})")

  grouped = _group_and_verify_traces(
      entries, [("fpga_sram", "fpga", fpga_sram_records, False),
                ("fpga_ddr", "fpga", fpga_ddr_records, False),
                ("mpact", "mpact", mpact_records, True)])
  peak_tcm = _compute_peak_tcm(entries, grouped["mpact"])
  rows, runs_tot, unk_d, unk_r, clamped = _collect_rows(entries,
                                                        grouped,
                                                        cal=calibration)
  offload = _build_offload(runs_tot, affinity)

  caveats = _base_caveats(unk_d, unk_r) + [
      "External DRAM stalls use the read-dominated latency_probe_i32 anchor "
      "and read+write MPACT bandwidth floor.",
  ]
  if calibration["regime"] == "serialized":
    caveats.append(
        "Nexus FPGA DDR4 serializes to 1 in-flight beat (TLUL2Axi axi2IdBits "
        "= 1); primary external cycles anchor on LMUL=8 (serialized_lmul8).")
  if calibration.get("monotonic") is False:
    deltas_str = ", ".join(
        f"{l}: {calibration['delta_probe'][l]:.2f}" for l in PROBE_LMULS)
    caveats.append(
        f"Probe delta_probe(1,2,4,8) is non-monotonic ({{{deltas_str}}} "
        "cyc/beat); check FPGA DDR4 jitter or probe traces.")
  if clamped > 0:
    caveats.append(
        f"Clamped C_ddr < C_sram jitter to 0 on {clamped} dispatch(es).")

  ext_cyc, sens = _project_external(rows, clk, calibration, dram_latency_ns,
                                    dram_bw_gbps)
  buckets = _build_buckets(rows, ext_cyc, emit_ext_bytes=True)
  meta = {
      "model": calibration["primary_model"],
      "dram_latency_ns": dram_latency_ns,
      "dram_bw_gbps": dram_bw_gbps,
      "sensitivity": sens,
  }
  return _make_doc(profile_name,
                   clk,
                   offload,
                   buckets,
                   meta,
                   caveats,
                   peak=peak_tcm)


def format_summary(doc, calibration=None):
  """Renders a compact summary of optional |calibration| and |doc|."""
  lines = []
  if calibration is not None:
    deltas = ", ".join(
        f"{l}: {calibration['delta_probe'][l]:.2f}" for l in PROBE_LMULS)
    suffix = " [non-monotonic]" if calibration.get("monotonic") is False else ""
    lines.append(f"probe: {calibration['regime']} "
                 f"(anchor LMUL={calibration['anchor_lmul']}, "
                 f"delta_probe={{{deltas}}} cyc/beat){suffix}")
  for p in doc["profiles"]:
    t = p["totals"]
    cyc, macs = t["cycles"], t["macs"]
    ms = cyc / (float(p["clock_mhz"]) * 1000.0)
    rate = "n/a" if cyc <= 0 else f"{macs / cyc:.2f}"
    ext_b = t.get("external_read_bytes", 0) + t.get("external_write_bytes", 0)
    line = (f"{p['name']}: {cyc} cyc ({ms:.3f} ms), "
            f"{macs} MACs ({rate} MAC/cyc), {ext_b} B ext")
    sens = (p.get("metadata") or {}).get("sensitivity") or {}
    diags = [
        f"{k}={sens[k]['cycles']}" for k in ("bw_floor", "serialized_lmul1")
        if k in sens
    ]
    if diags:
      line += f" [{', '.join(diags)}]"
    lines.append(line)
  return "\n".join(lines) + "\n"


def _find_affinity(directory):
  """Returns the sole `*.affinity.json` file in |directory|, or None."""
  matches = sorted(n for n in os.listdir(directory)
                   if n.endswith(".affinity.json") and
                   os.path.isfile(os.path.join(directory, n)))
  if len(matches) > 1:
    raise ValueError(f"{directory}: ambiguous multiple *.affinity.json files")
  return os.path.join(directory, matches[0]) if matches else None


def _add_common_args(parser):
  """Adds shared flags common to the `sram` and `dram` subcommands."""
  parser.add_argument("--workload-dir",
                      required=True,
                      help="run.sh results/<workload>/ directory.")
  parser.add_argument("--clock-mhz",
                      required=True,
                      type=float,
                      help="Target ASIC clock frequency in MHz.")
  parser.add_argument("--profile-name",
                      help="Optional exact emitted profile name.")
  parser.add_argument("--output-profile",
                      help="Optional output coreintnpu.profile.v1 JSON path.")
  parser.add_argument(
      "--no-affinity",
      action="store_true",
      help="Ignore *.affinity.json in --workload-dir (for looped, branched, "
      "or multi-entrypoint workloads).",
  )


def _parse_args(argv):
  """Parses CLI arguments for the `sram` and `dram` subcommands."""
  p = argparse.ArgumentParser(
      description="Project one CoreIntNPU ASIC-clock profile from run.sh dirs.")
  sub = p.add_subparsers(dest="command", required=True)

  sram_p = sub.add_parser("sram",
                          help="Project clock-invariant on-chip SRAM latency.")
  _add_common_args(sram_p)

  dram_p = sub.add_parser(
      "dram", help="Project probe-calibrated external DRAM latency.")
  _add_common_args(dram_p)
  dram_p.add_argument("--probe-dir",
                      required=True,
                      help="run.sh results/latency_probe_i32/ directory.")
  dram_p.add_argument("--dram-latency-ns",
                      required=True,
                      type=float,
                      help="Target ASIC DRAM latency in ns.")
  dram_p.add_argument("--dram-bw-gbps",
                      required=True,
                      type=float,
                      help="Target ASIC DRAM bandwidth in GB/s.")
  return p.parse_args(argv)


def _run_cli(args):
  """Runs one SRAM or DRAM projection, writing optional JSON and stdout."""
  w_dir = report.resolve_cli_path(args.workload_dir)
  if not os.path.isdir(w_dir):
    raise ValueError(f"--workload-dir is not a directory: {w_dir}")

  clk = _req_pos_num(args.clock_mhz, "--clock-mhz", scale_check=1000.0)
  default_prefix = os.path.basename(os.path.abspath(w_dir)) or "coreintnpu"
  name = (args.profile_name if args.profile_name is not None else
          f"{default_prefix}_{float(clk):g}mhz_{args.command}")
  aff_path = None if args.no_affinity else _find_affinity(w_dir)
  affinity = load_affinity_profile(aff_path) if aff_path else None
  bundles = report.load_bundles([w_dir])
  sram_recs = report.read_stats([os.path.join(w_dir, "stats_fpga_sram.jsonl")])

  if args.command == "sram":
    cal = None
    doc = project_sram(bundles,
                       sram_recs,
                       clock_mhz=clk,
                       affinity=affinity,
                       profile_name=name)
  else:
    p_dir = report.resolve_cli_path(args.probe_dir)
    if not os.path.isdir(p_dir):
      raise ValueError(f"--probe-dir is not a directory: {p_dir}")
    cal = calibrate_probe(
        report.load_bundles([p_dir]),
        report.read_stats([os.path.join(p_dir, "stats_fpga_sram.jsonl")]),
        report.read_stats([os.path.join(p_dir, "stats_fpga_ddr.jsonl")]))
    doc = project_dram(
        bundles,
        sram_recs,
        report.read_stats([os.path.join(w_dir, "stats_fpga_ddr.jsonl")]),
        report.read_stats([os.path.join(w_dir, "stats_mpact_ddr.jsonl")]),
        cal,
        clock_mhz=clk,
        dram_latency_ns=args.dram_latency_ns,
        dram_bw_gbps=args.dram_bw_gbps,
        affinity=affinity,
        profile_name=name)

  summary = format_summary(doc, cal)
  if args.output_profile is not None:
    out_path = report.resolve_cli_path(args.output_profile)
    parent = os.path.dirname(out_path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    with open(out_path, "w") as f:
      f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
  sys.stdout.write(summary)


def main(argv=None):
  """CLI entry point; returns 0 on success or 2 on validation/I/O errors."""
  try:
    _run_cli(_parse_args(argv))
  except (OSError, ValueError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 2
  return 0


if __name__ == "__main__":
  sys.exit(main())
