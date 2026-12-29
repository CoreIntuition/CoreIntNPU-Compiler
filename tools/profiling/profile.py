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
"""Canonical op/shape bucketing, `coreintnpu.profile.v1` schema, and comparison.

Pure-stdlib module shared by CoreIntNPU latency estimators and external profile
exporters:
  - Canonical op-category and pure-geometry shape bucketing (`OP_CATEGORIES`,
    `classify_dispatch`, `rollup_by_category`) mapping each compiler dispatch
    atomically from raw `work.gemms`.
  - Universal timed accelerator profile schema (`SCHEMA`,
    `validate_profile_doc`, `load_profiles`).
  - Multi-profile Markdown comparison report (`format_comparison`) and CLI
    validating one or more `coreintnpu.profile.v1` files and rendering tables via
    `report.format_table`.

`coreintnpu.profile.v1` JSON document keys (strict allowlist; `?` = optional,
omitted when absent; all ints are non-bool, all floats must be finite):
  schema       "coreintnpu.profile.v1"
  profiles     non-empty list of preset objects:
    name       non-blank single-line str, unique within file and across `load_profiles`
    clock_mhz  int | float > 0 (finite `clock_mhz * 1000.0` and derived
               `latency_ms = cycles / (clock_mhz * 1000.0)`)
    offload    {npu_dispatches: int >= 0,
                host_dispatches?: int >= 0 (omit if unknown; never fake 0)}
    totals     {macs: int >= 0,
                cycles: int | float >= 0,
                peak_sram_bytes?: int >= 0,
                external_read_bytes?: int >= 0,
                external_write_bytes?: int >= 0}
    buckets?   list of unique `(category, shape)` bucket objects (omit for
               totals-only; `[]` is a valid zero-offload bucketed preset):
      category               one of `OP_CATEGORIES` below
      shape                  canonical pure-geometry key matching `category`
      runs                   int >= 1 (dispatches or ops merged in this bucket)
      macs                   int >= 0 (`0` for `non_gemm` and `unknown`)
      cycles?                int | float >= 0 (omit if untimed)
      external_read_bytes?   int >= 0 (omit when no external memory, e.g. SRAM)
      external_write_bytes?  int >= 0 (omit when no external memory, e.g. SRAM)
    caveats?   list of non-blank single-line str (verbatim 1-line producer notes)
    metadata?  JSON object (arbitrary provenance)

Canonical op categories and shape keys (positive integer `b, m, n, k >= 1`):
  gemm            1 GEMM (`m > 1, n > 1`)          -> `b{b}_m{m}_n{n}_k{k}`
  depthwise_conv  1 GEMM (`b > 1, m > 1, n == 1`)  -> `b{b}_m{m}_n1_k{k}`
  matvec          1 GEMM (`m == 1` or `n == 1`)    -> `b{b}_m1_n{m*n}_k{k}`
  multi_gemm      >= 2 fused GEMMs                 -> `"+"`-joined sorted shapes
  non_gemm        known non-MAC op (`gemms == []`) -> `"non_gemm"` (`macs == 0`)
  unknown         static work metadata unavailable -> `"unknown"` (`macs == 0`)

External exporter `(b, m, n, k)` mapping (derive from pre-optimization source
operators so backend transforms such as stride-folding preserve shape joins):
  Conv2D (N, OH, OW, OC, KH, KW, IC), groups G:
      b=G, m=N*OH*OW, n=OC//G, k=KH*KW*(IC//G)
  DepthwiseConv2D (channels C, depth multiplier dm):
      b=C, m=N*OH*OW, n=dm, k=KH*KW
  MatMul / FullyConnected (B, M, N, K):
      b=B, m=M, n=N, k=K

Conservation invariants (when `buckets` is present):
  - `sum(b.macs) == totals.macs` and `sum(b.runs) == offload.npu_dispatches`.
  - Intentionally NOT enforced: `b.macs == b.runs * b * m * n * k` (permits
    sparse/effective MACs) and bucket cycle/byte sums vs. `totals` (permits
    cascaded/pipelined whole-model totals and launch overhead).

Exit codes for CLI execution:
  0  All input files are valid and the Markdown comparison report was written.
  2  Empty or unreadable path, invalid JSON, non-finite constant, schema
     violation, non-canonical shape, duplicate preset name, or conservation
     mismatch.

Usage:
  profile.py <profile.json> [<profile.json> ...] [--output FILE]
"""

import argparse
import json
import math
import os
import re
import sys

from metrics.tools import report

SCHEMA = "coreintnpu.profile.v1"

OP_CATEGORIES = (
    "gemm",
    "depthwise_conv",
    "matvec",
    "multi_gemm",
    "non_gemm",
    "unknown",
)

_CATEGORY_ORDER = {cat: idx for idx, cat in enumerate(OP_CATEGORIES)}
_NON_GEMM_CATEGORIES = frozenset(("non_gemm", "unknown"))
_SINGLE_GEMM_SHAPE_RE = re.compile(
    r"b([1-9][0-9]*)_m([1-9][0-9]*)_n([1-9][0-9]*)_k([1-9][0-9]*)")

_DOC_KEYS = frozenset(("schema", "profiles"))
_PROFILE_KEYS = frozenset((
    "name",
    "clock_mhz",
    "offload",
    "totals",
    "buckets",
    "caveats",
    "metadata",
))
_OFFLOAD_KEYS = frozenset(("npu_dispatches", "host_dispatches"))
_TOTALS_KEYS = frozenset((
    "macs",
    "cycles",
    "peak_sram_bytes",
    "external_read_bytes",
    "external_write_bytes",
))
_BUCKET_KEYS = frozenset((
    "category",
    "shape",
    "runs",
    "macs",
    "cycles",
    "external_read_bytes",
    "external_write_bytes",
))
_BUCKET_BYTE_KEYS = ("external_read_bytes", "external_write_bytes")
_ROLLUP_OPTIONAL_KEYS = ("cycles",) + _BUCKET_BYTE_KEYS
_CYCLE_REL_TOL = 1e-9
_CYCLE_ABS_TOL = 1e-6


def _is_int(value):
  """Returns True if |value| is a non-bool integer."""
  return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value):
  """Returns True if |value| is a finite non-bool int or float."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return False
  try:
    return math.isfinite(value)
  except OverflowError:
    return False


def _is_nonempty_str(value):
  """Returns True if |value| is a non-empty string."""
  return isinstance(value, str) and bool(value)


def _is_single_line_str(value):
  """Returns True if |value| is a non-blank single-line string."""
  return (isinstance(value, str) and bool(value.strip()) and
          len(value.splitlines()) == 1 and value.splitlines()[0] == value)


def _clock_divisor(clock_mhz, label):
  """Returns finite positive `clock_mhz * 1000.0`, raising ValueError on overflow."""
  try:
    divisor = clock_mhz * 1000.0
  except OverflowError as exc:
    raise ValueError(f"{label} * 1000 overflows float: {exc}") from exc
  if not math.isfinite(divisor) or divisor <= 0:
    raise ValueError(
        f"{label} * 1000 must be a finite positive float, got {clock_mhz!r}")
  return divisor


def _cycles_to_ms(cycles, divisor, label):
  """Converts |cycles| to finite non-negative milliseconds, raising ValueError on overflow."""
  try:
    ms = cycles / divisor + 0.0
  except OverflowError as exc:
    raise ValueError(f"{label} overflows float: {exc}") from exc
  if not math.isfinite(ms):
    raise ValueError(f"{label} derived latency_ms is not finite: {cycles!r}")
  return ms


def _reject_non_finite(token):
  """Rejects non-standard JSON constants (`NaN`, `Infinity`, `-Infinity`)."""
  raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _check_keys(obj, allowed, path, prefix):
  """Raises ValueError if |obj| contains keys outside |allowed|."""
  unknown = sorted(repr(key) for key in set(obj) - allowed)
  if unknown:
    raise ValueError(f"{prefix}unknown key(s) in {path}: {', '.join(unknown)}")


def _check_num(obj,
               key,
               path,
               prefix,
               *,
               int_only=False,
               min_val=0,
               strict_min=False):
  """Validates numeric `obj[key]` bounds and type and returns its value."""
  value = obj.get(key)
  ok = _is_finite_num(value) and (not int_only or _is_int(value))
  if not ok or (value <= min_val if strict_min else value < min_val):
    kind = "integer" if int_only else "finite number"
    op = ">" if strict_min else ">="
    raise ValueError(
        f"{prefix}{path}.{key} must be a {kind} {op} {min_val}, got {value!r}")
  return value


def _extract_gemm_dims(gemm):
  """Validates and returns `(b, m, n, k)` positive non-bool ints from |gemm|."""
  if not isinstance(gemm, dict):
    raise ValueError(f"GEMM entry must be a dict, got {type(gemm).__name__}")
  dims = []
  for dim in ("b", "m", "n", "k"):
    value = gemm.get(dim)
    if not _is_int(value) or value <= 0:
      raise ValueError(
          f"GEMM dimension {dim!r} must be a positive integer, got {value!r}")
    dims.append(value)
  return tuple(dims)


def _classify_single_gemm_dims(b, m, n, k):
  """Returns `(category, shape)` for positive `(b, m, n, k)` dimensions."""
  if m > 1 and n > 1:
    return ("gemm", f"b{b}_m{m}_n{n}_k{k}")
  if b > 1 and m > 1 and n == 1:
    return ("depthwise_conv", f"b{b}_m{m}_n1_k{k}")
  # Orient all matvec shapes (including b > 1 batched dots and C == 1 depthwise
  # convolutions) to m = 1 so transposed forms join in one canonical bucket.
  return ("matvec", f"b{b}_m1_n{m * n}_k{k}")


def classify_dispatch(dispatch):
  """Maps one compiler metrics dispatch atomically to one canonical bucket dict.

  Returns `{"category": str, "shape": str, "macs": int, "missing_work": bool}`.
  Consumes only `dispatch["work"]["gemms"]`. An absent `"work"` key maps to
  `"unknown"` with `missing_work=True`; a malformed `"work"` or `"gemms"` entry
  raises ValueError.
  """
  if not isinstance(dispatch, dict):
    raise ValueError(f"dispatch must be a dict, got {type(dispatch).__name__}")
  if "work" not in dispatch:
    return {
        "category": "unknown",
        "shape": "unknown",
        "macs": 0,
        "missing_work": True,
    }

  work = dispatch["work"]
  if not isinstance(work, dict):
    raise ValueError(
        f"dispatch 'work' must be a dict, got {type(work).__name__}")

  gemms = work.get("gemms", [])
  if not isinstance(gemms, list):
    raise ValueError(f"work 'gemms' must be a list, got {type(gemms).__name__}")

  parsed_dims = []
  for idx, gemm in enumerate(gemms):
    try:
      parsed_dims.append(_extract_gemm_dims(gemm))
    except ValueError as exc:
      raise ValueError(f"work.gemms[{idx}]: {exc}") from exc

  if not parsed_dims:
    category, shape = ("non_gemm", "non_gemm")
  elif len(parsed_dims) == 1:
    category, shape = _classify_single_gemm_dims(*parsed_dims[0])
  else:
    shapes = sorted(
        _classify_single_gemm_dims(*dims)[1] for dims in parsed_dims)
    category, shape = ("multi_gemm", "+".join(shapes))

  return {
      "category": category,
      "shape": shape,
      "macs": sum(b * m * n * k for b, m, n, k in parsed_dims),
      "missing_work": False,
  }


def rollup_by_category(buckets):
  """Aggregates canonical shape |buckets| by op category in canonical order.

  Returns `{category: {"buckets": int, "runs": int, "macs": int, ...}}` for
  each category present in |buckets|. Optional additive fields (`cycles`,
  `external_read_bytes`, `external_write_bytes`) are included for a category
  only when every bucket in that category reports the field.
  """
  grouped = {}
  for bucket in buckets:
    grouped.setdefault(bucket["category"], []).append(bucket)

  rollup = {}
  for category in OP_CATEGORIES:
    entries = grouped.get(category)
    if not entries:
      continue
    summary = {
        "buckets": len(entries),
        "runs": sum(entry["runs"] for entry in entries),
        "macs": sum(entry["macs"] for entry in entries),
    }
    for key in _ROLLUP_OPTIONAL_KEYS:
      if all(key in entry for entry in entries):
        summary[key] = sum(entry[key] for entry in entries)
    rollup[category] = summary
  return rollup


def _parse_single_gemm_shape(shape):
  """Parses a canonical `b<N>_m<N>_n<N>_k<N>` shape into `(b, m, n, k)`."""
  match = _SINGLE_GEMM_SHAPE_RE.fullmatch(shape)
  return tuple(int(g) for g in match.groups()) if match else None


def _validate_bucket_shape(category, shape, path, prefix):
  """Verifies that |shape| is canonical for |category|."""
  if not _is_nonempty_str(shape):
    raise ValueError(f"{prefix}{path}.shape must be a non-empty string")
  if category in _NON_GEMM_CATEGORIES:
    if shape != category:
      raise ValueError(
          f"{prefix}{path}.shape must equal {category!r}, got {shape!r}")
    return

  if category == "multi_gemm":
    parts = shape.split("+")
    if len(parts) < 2:
      raise ValueError(
          f"{prefix}{path}.shape for 'multi_gemm' must join >= 2 GEMM shapes "
          f"with '+', got {shape!r}")
    for part in parts:
      dims = _parse_single_gemm_shape(part)
      if dims is None or part != _classify_single_gemm_dims(*dims)[1]:
        raise ValueError(
            f"{prefix}{path}.shape has non-canonical multi_gemm constituent "
            f"{part!r}")
    if parts != sorted(parts):
      raise ValueError(
          f"{prefix}{path}.shape multi_gemm constituents must be sorted: "
          f"{shape!r}")
    return

  dims = _parse_single_gemm_shape(shape)
  if dims is None:
    raise ValueError(f"{prefix}{path}.shape {shape!r} does not match "
                     "'b<N>_m<N>_n<N>_k<N>'")
  expected_category, canonical = _classify_single_gemm_dims(*dims)
  if expected_category != category or shape != canonical:
    raise ValueError(
        f"{prefix}{path}.shape {shape!r} is not canonical for category "
        f"{category!r} (expected ({expected_category!r}, {canonical!r}))")


def _validate_bucket(bucket, path, prefix, divisor):
  """Validates one `coreintnpu.profile.v1` bucket entry."""
  if not isinstance(bucket, dict):
    raise ValueError(f"{prefix}{path} must be a JSON object")
  _check_keys(bucket, _BUCKET_KEYS, path, prefix)

  category = bucket.get("category")
  if category not in OP_CATEGORIES:
    raise ValueError(f"{prefix}{path}.category must be one of {OP_CATEGORIES}, "
                     f"got {category!r}")
  _validate_bucket_shape(category, bucket.get("shape"), path, prefix)

  _check_num(bucket, "runs", path, prefix, int_only=True, min_val=1)
  macs = _check_num(bucket, "macs", path, prefix, int_only=True)
  if category in _NON_GEMM_CATEGORIES and macs != 0:
    raise ValueError(
        f"{prefix}{path}.macs must be 0 for category {category!r}, got {macs!r}"
    )
  if "cycles" in bucket:
    bucket_cycles = _check_num(bucket, "cycles", path, prefix)
    _cycles_to_ms(bucket_cycles, divisor, f"{prefix}{path}.cycles")
  for byte_key in _BUCKET_BYTE_KEYS:
    if byte_key in bucket:
      _check_num(bucket, byte_key, path, prefix, int_only=True)


def _validate_profile(entry, path, prefix):
  """Validates one profile entry inside `coreintnpu.profile.v1` `profiles[]`."""
  if not isinstance(entry, dict):
    raise ValueError(f"{prefix}{path} must be a JSON object")
  _check_keys(entry, _PROFILE_KEYS, path, prefix)

  if not _is_single_line_str(entry.get("name")):
    raise ValueError(
        f"{prefix}{path}.name must be a non-blank single-line string")
  clock_mhz = _check_num(entry, "clock_mhz", path, prefix, strict_min=True)
  divisor = _clock_divisor(clock_mhz, f"{prefix}{path}.clock_mhz")

  offload = entry.get("offload")
  if not isinstance(offload, dict):
    raise ValueError(f"{prefix}{path}.offload must be a JSON object")
  offload_path = f"{path}.offload"
  _check_keys(offload, _OFFLOAD_KEYS, offload_path, prefix)
  npu_dispatches = _check_num(offload,
                              "npu_dispatches",
                              offload_path,
                              prefix,
                              int_only=True)
  if "host_dispatches" in offload:
    _check_num(offload, "host_dispatches", offload_path, prefix, int_only=True)

  totals = entry.get("totals")
  if not isinstance(totals, dict):
    raise ValueError(f"{prefix}{path}.totals must be a JSON object")
  totals_path = f"{path}.totals"
  _check_keys(totals, _TOTALS_KEYS, totals_path, prefix)
  total_macs = _check_num(totals, "macs", totals_path, prefix, int_only=True)
  total_cycles = _check_num(totals, "cycles", totals_path, prefix)
  _cycles_to_ms(total_cycles, divisor, f"{prefix}{totals_path}.cycles")
  for byte_key in ("peak_sram_bytes",) + _BUCKET_BYTE_KEYS:
    if byte_key in totals:
      _check_num(totals, byte_key, totals_path, prefix, int_only=True)

  if "buckets" in entry:
    buckets = entry["buckets"]
    if not isinstance(buckets, list):
      raise ValueError(f"{prefix}{path}.buckets must be a list")
    seen_buckets = set()
    mac_sum = 0
    run_sum = 0
    for idx, bucket in enumerate(buckets):
      bucket_path = f"{path}.buckets[{idx}]"
      _validate_bucket(bucket, bucket_path, prefix, divisor)
      key = (bucket["category"], bucket["shape"])
      if key in seen_buckets:
        raise ValueError(
            f"{prefix}{bucket_path} duplicates bucket ({key[0]!r}, {key[1]!r})")
      seen_buckets.add(key)
      mac_sum += bucket["macs"]
      run_sum += bucket["runs"]
    if mac_sum != total_macs:
      raise ValueError(
          f"{prefix}{path} bucket MAC sum ({mac_sum}) does not equal "
          f"totals.macs ({total_macs})")
    if run_sum != npu_dispatches:
      raise ValueError(
          f"{prefix}{path} bucket run sum ({run_sum}) does not equal "
          f"offload.npu_dispatches ({npu_dispatches})")

  if "caveats" in entry:
    caveats = entry["caveats"]
    if not isinstance(caveats, list) or not all(
        _is_single_line_str(c) for c in caveats):
      raise ValueError(
          f"{prefix}{path}.caveats must be a list of non-blank single-line strings"
      )

  if "metadata" in entry and not isinstance(entry["metadata"], dict):
    raise ValueError(f"{prefix}{path}.metadata must be a JSON object")


def validate_profile_doc(doc, context=""):
  """Validates a `coreintnpu.profile.v1` JSON document and returns it.

  Enforces the strict key allowlist, required timing and offload fields, unique
  preset names, canonical bucket shapes, and exact MAC and `npu_dispatches`
  conservation when `buckets` is present.
  """
  prefix = f"{context}: " if context else ""
  if not isinstance(doc, dict):
    raise ValueError(f"{prefix}expected a JSON object")
  _check_keys(doc, _DOC_KEYS, "root", prefix)

  schema = doc.get("schema")
  if schema != SCHEMA:
    raise ValueError(
        f"{prefix}unexpected schema {schema!r} (expected {SCHEMA!r})")

  profiles = doc.get("profiles")
  if not isinstance(profiles, list) or not profiles:
    raise ValueError(f"{prefix}'profiles' must be a non-empty list")

  seen_names = set()
  for idx, entry in enumerate(profiles):
    _validate_profile(entry, f"profiles[{idx}]", prefix)
    name = entry["name"]
    if name in seen_names:
      raise ValueError(f"{prefix}duplicate profile name {name!r}")
    seen_names.add(name)

  return doc


def load_profiles(paths):
  """Loads and validates `coreintnpu.profile.v1` files and returns all profiles."""
  loaded = []
  seen_names = {}
  for path in paths:
    with open(path) as f:
      try:
        doc = json.loads(f.read(), parse_constant=_reject_non_finite)
      except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    validate_profile_doc(doc, context=str(path))
    for entry in doc["profiles"]:
      name = entry["name"]
      if name in seen_names:
        raise ValueError(f"{path}: duplicate profile name {name!r} "
                         f"(already defined in {seen_names[name]})")
      seen_names[name] = str(path)
      loaded.append(entry)
  return loaded


def _format_cycles(cycles):
  """Formats exact integer or finite float cycle counts."""
  if isinstance(cycles, int):
    return str(cycles)
  val = cycles + 0.0
  if val.is_integer():
    return str(int(val))
  return f"{val:.1f}"


def _combined_ext_bytes(obj):
  """Returns `external_read_bytes + external_write_bytes` if both exist, else None."""
  if "external_read_bytes" in obj and "external_write_bytes" in obj:
    return obj["external_read_bytes"] + obj["external_write_bytes"]
  return None


def _prepare_preset(pid, entry):
  """Precomputes derived timing, rollup, and external-byte maps for |entry|."""
  name = entry["name"]
  totals = entry["totals"]
  divisor = _clock_divisor(entry["clock_mhz"], f"{name}.clock_mhz")
  total_cycles = totals["cycles"]
  total_ms = _cycles_to_ms(total_cycles, divisor, f"{name}.totals.cycles")
  if total_cycles:
    rate = totals["macs"] / total_cycles
    if not math.isfinite(rate):
      raise ValueError(f"{name} derived throughput is not finite")
    throughput = f"{rate:.2f}"
  else:
    throughput = "n/a"

  has_buckets = "buckets" in entry
  cat_ms = {}
  cat_ext_b = {}
  shape_ms = {}
  shape_ext_b = {}
  non_additive = None

  if has_buckets:
    buckets = entry["buckets"]
    for category, summary in rollup_by_category(buckets).items():
      key = (category, summary["macs"])
      cat_ms[key] = (_cycles_to_ms(summary["cycles"], divisor,
                                   f"{name}.{category}.cycles")
                     if "cycles" in summary else None)
      cat_ext_b[key] = _combined_ext_bytes(summary)

    for bucket in buckets:
      key = (bucket["category"], bucket["shape"], bucket["macs"])
      shape_ms[key] = (_cycles_to_ms(
          bucket["cycles"], divisor,
          f"{name}.{bucket['category']}.{bucket['shape']}.cycles")
                       if "cycles" in bucket else None)
      shape_ext_b[key] = _combined_ext_bytes(bucket)

    # Gate on non-empty buckets so empty `buckets: []` does not trigger a
    # vacuous cycle-sum mismatch warning.
    if buckets and all("cycles" in b for b in buckets):
      bucket_cycles = sum(b["cycles"] for b in buckets)
      bucket_ms = _cycles_to_ms(bucket_cycles, divisor,
                                f"{name} bucket cycle sum")
      if not math.isclose(
          bucket_cycles,
          total_cycles,
          rel_tol=_CYCLE_REL_TOL,
          abs_tol=_CYCLE_ABS_TOL,
      ):
        non_additive = (bucket_cycles, bucket_ms)

  return {
      "id": pid,
      "entry": entry,
      "total_cycles": total_cycles,
      "total_ms": total_ms,
      "throughput": throughput,
      "has_buckets": has_buckets,
      "cat_ms": cat_ms,
      "cat_ext_b": cat_ext_b,
      "shape_ms": shape_ms,
      "shape_ext_b": shape_ext_b,
      "non_additive": non_additive,
  }


def _format_totals_section(presets):
  """Renders the `## Totals` table and optional differing-MACs note."""
  pos_ms = [preset["total_ms"] for preset in presets if preset["total_ms"] > 0]
  # Show relative slowdown only when at least two presets have positive latency.
  min_pos_ms = min(pos_ms) if len(pos_ms) >= 2 else None
  show_peak_sram = any(
      "peak_sram_bytes" in preset["entry"]["totals"] for preset in presets)
  # Show external byte columns only when at least one preset has positive bytes.
  show_ext_bytes = any(
      preset["entry"]["totals"].get("external_read_bytes", 0) > 0 or
      preset["entry"]["totals"].get("external_write_bytes", 0) > 0
      for preset in presets)

  header = [
      "id",
      "profile",
      "mhz",
      "npu",
      "host",
      "macs",
      "cycles",
      "ms",
  ]
  if min_pos_ms is not None:
    header.append("slowdown")
  header.append("mac/cyc")
  groups = [("offload", 3, 4)]
  if show_peak_sram:
    header.append("peak_sram_B")
  if show_ext_bytes:
    ext_lo = len(header)
    header.extend(["rd", "wr"])
    groups.append(("ext_B", ext_lo, ext_lo + 1))

  rows = []
  macs_values = set()
  for preset in presets:
    entry = preset["entry"]
    offload = entry["offload"]
    totals = entry["totals"]
    macs_values.add(totals["macs"])
    row = [
        preset["id"],
        entry["name"],
        f"{entry['clock_mhz']:g}",
        offload["npu_dispatches"],
        offload.get("host_dispatches"),
        totals["macs"],
        _format_cycles(preset["total_cycles"]),
        f"{preset['total_ms']:.3f}",
    ]
    if min_pos_ms is not None:
      if preset["total_ms"] > 0:
        ratio = preset["total_ms"] / min_pos_ms
        if not math.isfinite(ratio):
          raise ValueError(f"{entry['name']} derived slowdown is not finite")
        row.append(f"{ratio:.2f}x")
      else:
        row.append("n/a")
    row.append(preset["throughput"])
    if show_peak_sram:
      row.append(totals.get("peak_sram_bytes"))
    if show_ext_bytes:
      row.append(totals.get("external_read_bytes"))
      row.append(totals.get("external_write_bytes"))
    rows.append(row)

  out = ["\n## Totals\n\n", report.format_table(header, rows, groups=groups)]
  if len(macs_values) > 1:
    out.append(
        "\nNote: Presets report differing NPU totals.macs "
        f"({min(macs_values)}..{max(macs_values)}); compare latency alongside "
        "MACs and offload counts.\n")
  return "".join(out)


def _format_breakdown_table(presets, ext_presets, prefix_header, ordered_keys,
                            ms_key, ext_key):
  """Renders a breakdown latency matrix with optional inline `ext_B` columns."""
  lo = len(prefix_header)
  header = list(prefix_header) + [p["id"] for p in presets]
  groups = [("latency (ms)", lo, lo + len(presets) - 1)]
  if ext_presets:
    ext_lo = len(header)
    header.extend(p["id"] for p in ext_presets)
    groups.append(("ext_B", ext_lo, ext_lo + len(ext_presets) - 1))

  rows = []
  for key in ordered_keys:
    row = list(key)
    for preset in presets:
      if not preset["has_buckets"]:
        row.append("n/a")
        continue
      mapping = preset[ms_key]
      if key not in mapping:
        row.append("-")
      elif mapping[key] is None:
        row.append("n/a")
      else:
        row.append(f"{mapping[key]:.3f}")
    for preset in ext_presets:
      mapping = preset[ext_key]
      if key not in mapping:
        row.append("-")
      elif mapping[key] is None:
        row.append("n/a")
      else:
        row.append(mapping[key])
    rows.append(row)
  return report.format_table(header, rows, groups=groups)


def _format_category_section(presets, ext_presets):
  """Renders `## By op category` and any non-additive bucket-cycle notes."""
  all_keys = {key for preset in presets for key in preset["cat_ms"]}
  ordered_keys = sorted(all_keys,
                        key=lambda key: (_CATEGORY_ORDER[key[0]], -key[1]))
  out = [
      "\n## By op category\n\n",
      _format_breakdown_table(presets, ext_presets, ("category", "macs"),
                              ordered_keys, "cat_ms", "cat_ext_b"),
  ]
  notes = []
  for preset in presets:
    if preset["non_additive"] is None:
      continue
    bucket_cycles, bucket_ms = preset["non_additive"]
    notes.append(
        f"- Note ({preset['id']}): bucket cycles sum to {bucket_ms:.3f} ms "
        f"({_format_cycles(bucket_cycles)} cycles) vs. reported total "
        f"{preset['total_ms']:.3f} ms "
        f"({_format_cycles(preset['total_cycles'])} cycles); "
        "totals are not rescaled.")
  if notes:
    out.append("\n" + "\n".join(notes) + "\n")
  return "".join(out)


def _format_shape_section(presets, ext_presets):
  """Renders `## By shape bucket` sorted by peak latency per category."""
  all_keys = {key for preset in presets for key in preset["shape_ms"]}

  def _shape_sort_key(key):
    category, shape, macs = key
    peak_ms = max(
        (ms for preset in presets
         if (ms := preset["shape_ms"].get(key)) is not None),
        default=None,
    )
    # Place untimed rows strictly after timed rows (including 0.000 ms rows).
    return (
        _CATEGORY_ORDER[category],
        0 if peak_ms is not None else 1,
        -peak_ms if peak_ms is not None else 0.0,
        -macs,
        shape,
    )

  ordered_keys = sorted(all_keys, key=_shape_sort_key)
  return "\n## By shape bucket\n\n" + _format_breakdown_table(
      presets, ext_presets,
      ("category", "shape", "macs"), ordered_keys, "shape_ms", "shape_ext_b")


def _format_caveats_section(presets):
  """Renders `## Caveats` deduplicated in `P1..Pn` order."""
  caveat_pids = {}
  for preset in presets:
    pid = preset["id"]
    seen_in_preset = set()
    for text in preset["entry"].get("caveats", ()):
      if text in seen_in_preset:
        continue
      seen_in_preset.add(text)
      caveat_pids.setdefault(text, []).append(pid)

  if not caveat_pids:
    return ""

  total = len(presets)
  lines = ["\n## Caveats\n\n"]
  for text, pids in caveat_pids.items():
    tag = "[all]" if total > 1 and len(
        pids) == total else f"[{', '.join(pids)}]"
    lines.append(f"- {tag} {text}\n")
  return "".join(lines)


def format_comparison(profiles):
  """Formats validated `coreintnpu.profile.v1` |profiles| into a Markdown report.

  Preserves input order across `P1..Pn`. Raises ValueError on invalid inputs or
  duplicate preset names.
  """
  if isinstance(profiles,
                (str, bytes, dict)) or not hasattr(profiles, "__iter__"):
    raise ValueError(
        f"profiles must be an iterable of dicts, got {type(profiles).__name__}")

  profile_list = list(profiles)
  validate_profile_doc({"schema": SCHEMA, "profiles": profile_list})

  presets = [
      _prepare_preset(f"P{idx}", entry)
      for idx, entry in enumerate(profile_list, start=1)
  ]
  ext_presets = [
      p for p in presets if any((v or 0) > 0 for v in p["shape_ext_b"].values())
  ]

  out = ["# Accelerator profile comparison\n", _format_totals_section(presets)]
  if any(preset["shape_ms"] for preset in presets):
    out.append(_format_category_section(presets, ext_presets))
    out.append(_format_shape_section(presets, ext_presets))
  out.append(_format_caveats_section(presets))
  return "".join(out)


def _parse_args(argv):
  """Parses CLI arguments for the profile validator and comparison report."""
  parser = argparse.ArgumentParser(
      description="Validate and compare one or more coreintnpu.profile.v1 files.")
  parser.add_argument(
      "profiles",
      nargs="+",
      help="Paths to coreintnpu.profile.v1 JSON files.",
  )
  parser.add_argument(
      "--output",
      default=None,
      help="Optional output Markdown file path (default: stdout).",
  )
  return parser.parse_args(argv)


def main(argv=None):
  """Validates `coreintnpu.profile.v1` files and writes the Markdown comparison."""
  args = _parse_args(argv)
  try:
    paths = [report.resolve_cli_path(path) for path in args.profiles]
    profiles = load_profiles(paths)
    markdown = format_comparison(profiles)
    if args.output is not None:
      out_path = report.resolve_cli_path(args.output)
      parent = os.path.dirname(out_path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      with open(out_path, "w") as f:
        f.write(markdown)
    else:
      sys.stdout.write(markdown)
  except (OSError, ValueError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 2
  return 0


if __name__ == "__main__":
  sys.exit(main())
