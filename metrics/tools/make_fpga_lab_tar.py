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
"""Packages 1 or more CoreIntNPU workloads into a zero-Python FPGA lab tarball.

Pure-Python equivalent of coreintnpu_fpga_lab_tar in metrics/tools/defs.bzl.
"""

import argparse
import io
import json
import os
import shlex
import sys
import tarfile

_SAFE_WORKLOAD_NAME_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def validate_workload_name(name: str) -> None:
  """Validates that |name| is a safe single-segment workload name."""
  if not name or name in (".", "..") or name.startswith("-"):
    raise ValueError(
        f"invalid workload name {name!r}: must be a non-empty single-segment "
        "name not starting with '-'"
    )
  for ch in name:
    if ch not in _SAFE_WORKLOAD_NAME_CHARS:
      raise ValueError(
          f'invalid workload name {name!r}: unsupported character "{ch}"'
      )


def validate_workloads(workloads: list[dict]) -> None:
  """Validates a non-empty list of workload descriptors."""
  if not workloads:
    raise ValueError("coreintnpu_fpga_lab_tar requires a non-empty workloads list")
  seen = set()
  for wl in workloads:
    name = wl["name"]
    validate_workload_name(name)
    if name in seen:
      raise ValueError(f'duplicate workload name "{name}" in coreintnpu_fpga_lab_tar')
    seen.add(name)


def render_fpga_lab_run_script(workloads: list[dict]) -> str:
  """Returns pure-Bash run.sh content for the packaged workloads."""
  quoted_names = " ".join(shlex.quote(wl["name"]) for wl in workloads)
  lines = [
      "#!/usr/bin/env bash",
      "set -euo pipefail",
      "",
      'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
      'RUNNER="${SCRIPT_DIR}/bin/iree-run-module"',
      'SIMULATOR="fpga"',
      'COLLECT="stack,inst,mem"',
      'OUTPUT_DIR="./results"',
      "SELECTED=()",
      f"ALL_WORKLOADS=({quoted_names})",
      "",
      "usage() {",
      "  cat <<EOF",
      "Usage: $0 [options] [workload ...]",
      "",
      "Runs packaged CoreIntNPU workloads and collects runtime stats JSONL traces",
      "alongside each workload's compiler metrics bundle.",
      "",
      "Options:",
      "  --simulator=SIM    Simulator backend (default: fpga; also mpact)",
      "  --collect=FIELDS   Opt-in stats collectors (default: stack,inst,mem)",
      "  --output-dir=DIR   Output directory (default: ./results)",
      "  --list             List packaged workloads and exit",
      "  -h, --help         Show this help message",
      "",
      "Packaged workloads: ${ALL_WORKLOADS[*]}",
      "EOF",
      "}",
      "",
      'while [ "$#" -gt 0 ]; do',
      '  case "$1" in',
      "    --simulator=*)",
      '      SIMULATOR="${1#*=}"',
      "      shift",
      "      ;;",
      "    --simulator)",
      '      if [ "$#" -lt 2 ]; then',
      '        echo "error: --simulator requires a value" >&2',
      "        exit 2",
      "      fi",
      '      SIMULATOR="$2"',
      "      shift 2",
      "      ;;",
      "    --collect=*)",
      '      COLLECT="${1#*=}"',
      "      shift",
      "      ;;",
      "    --collect)",
      '      if [ "$#" -lt 2 ]; then',
      '        echo "error: --collect requires a value" >&2',
      "        exit 2",
      "      fi",
      '      COLLECT="$2"',
      "      shift 2",
      "      ;;",
      "    --output-dir=*)",
      '      OUTPUT_DIR="${1#*=}"',
      "      shift",
      "      ;;",
      "    --output-dir)",
      '      if [ "$#" -lt 2 ]; then',
      '        echo "error: --output-dir requires a value" >&2',
      "        exit 2",
      "      fi",
      '      OUTPUT_DIR="$2"',
      "      shift 2",
      "      ;;",
      "    --list)",
      "      printf '%s\\n' \"${ALL_WORKLOADS[@]}\"",
      "      exit 0",
      "      ;;",
      "    -h|--help)",
      "      usage",
      "      exit 0",
      "      ;;",
      "    --)",
      "      shift",
      '      while [ "$#" -gt 0 ]; do',
      '        SELECTED+=("$1")',
      "        shift",
      "      done",
      "      ;;",
      "    -*)",
      '      echo "error: unknown option: $1" >&2',
      "      usage >&2",
      "      exit 2",
      "      ;;",
      "    *)",
      '      SELECTED+=("$1")',
      "      shift",
      "      ;;",
      "  esac",
      "done",
      "",
      'if [ -z "$SIMULATOR" ]; then',
      '  echo "error: --simulator must not be empty" >&2',
      "  exit 2",
      "fi",
      'if [ -z "$OUTPUT_DIR" ]; then',
      '  echo "error: --output-dir must not be empty" >&2',
      "  exit 2",
      "fi",
      "",
      'if [ "${#SELECTED[@]}" -eq 0 ]; then',
      '  SELECTED=("${ALL_WORKLOADS[@]}")',
      "fi",
      "",
      'for w in "${SELECTED[@]}"; do',
      "  found=0",
      '  for known in "${ALL_WORKLOADS[@]}"; do',
      '    if [ "$w" = "$known" ]; then',
      "      found=1",
      "      break",
      "    fi",
      "  done",
      '  if [ "$found" -eq 0 ]; then',
      '    echo "error: unknown workload: $w (available: ${ALL_WORKLOADS[*]})" >&2',
      "    exit 2",
      "  fi",
      "done",
      "",
      "clear_coreintnpu_env() {",
      "  unset COREINTNPU_SIMULATOR",
      "  local var",
      "  for var in $(compgen -v COREINTNPU_STATS_ || true); do",
      '    unset "$var"',
      "  done",
      "}",
      "",
      "run_workload() {",
      '  local w="$1"',
      '  local stats_file="$2"',
      '  case "$w" in',
  ]

  for wl in workloads:
    name = wl["name"]
    fn = wl.get("function", "main")
    flags = wl.get("run_module_flags", ["--device=coreintnpu"])
    inputs = wl.get("inputs", [])
    cmd = [
        '"$RUNNER"',
        f'"--module=${{SCRIPT_DIR}}/workloads/{name}/{name}_module.vmfb"',
        shlex.quote(f"--function={fn}"),
        '"--simulator=${SIMULATOR}"',
        "--coreintnpu_stats_format=json",
        '"--coreintnpu_stats_file=${stats_file}"',
        '"--coreintnpu_stats_collect=${COLLECT}"',
    ]
    for flag in flags:
      cmd.append(shlex.quote(flag))
    for value in inputs:
      cmd.append(shlex.quote(f"--input={value}"))
    lines.append(f"    {shlex.quote(name)})")
    lines.append("      " + " \\\n        ".join(cmd))
    lines.append("      ;;")

  lines.extend([
      "    *)",
      '      echo "error: unknown workload: $w" >&2',
      "      return 2",
      "      ;;",
      "  esac",
      "}",
      "",
      "clear_coreintnpu_env",
      "failed=()",
      'for w in "${SELECTED[@]}"; do',
      '  out_dir="${OUTPUT_DIR}/${w}"',
      '  stats_file="${out_dir}/stats_${SIMULATOR}.jsonl"',
      '  mkdir -p "$out_dir"',
      '  rm -f "$stats_file"',
      '  cp -f "${SCRIPT_DIR}/workloads/${w}/${w}.metrics.json" "${out_dir}/${w}.metrics.json"',
      '  echo "Running ${w} on ${SIMULATOR}..." >&2',
      '  if ! run_workload "$w" "$stats_file"; then',
      '    echo "error: workload ${w} failed on ${SIMULATOR}" >&2',
      '    failed+=("$w")',
      "  fi",
      "done",
      "",
      'if [ "${#failed[@]}" -gt 0 ]; then',
      '  echo "Failed workloads (${#failed[@]}/${#SELECTED[@]}): ${failed[*]}" >&2',
      "  exit 1",
      "fi",
      "",
      'echo "Wrote results to ${OUTPUT_DIR}/"',
      'echo "To render reports locally after copying ${OUTPUT_DIR}/ back:"',
      'for w in "${SELECTED[@]}"; do',
      "  printf '  bazel run --config=dev //metrics/tools:report -- --compiler-metrics %q --runtime-stats %q\\n' \\",
      '    "${OUTPUT_DIR}/${w}/${w}.metrics.json" "${OUTPUT_DIR}/${w}/stats_${SIMULATOR}.jsonl"',
      "done",
  ])
  return "\n".join(lines) + "\n"


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int) -> None:
  ti = tarfile.TarInfo(name=arcname)
  ti.size = len(data)
  ti.mode = mode
  ti.mtime = 0
  tf.addfile(ti, io.BytesIO(data))


def _add_file(tf: tarfile.TarFile, arcname: str, src_path: str, mode: int) -> None:
  with open(src_path, "rb") as f:
    data = f.read()
  _add_bytes(tf, arcname, data, mode)


def build_fpga_lab_tar(output_path: str, run_module_path: str, workloads: list[dict]) -> None:
  validate_workloads(workloads)
  run_sh = render_fpga_lab_run_script(workloads).encode("utf-8")
  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  with tarfile.open(output_path, "w:gz") as tf:
    _add_file(tf, "bin/iree-run-module", run_module_path, 0o755)
    _add_bytes(tf, "run.sh", run_sh, 0o755)
    for wl in workloads:
      name = wl["name"]
      _add_file(tf, f"workloads/{name}/{name}_module.vmfb", wl["module"], 0o644)
      _add_file(tf, f"workloads/{name}/{name}.metrics.json", wl["compiler_metrics"], 0o644)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", required=True)
  parser.add_argument("--run-module", required=True)
  parser.add_argument("--workloads-json", required=True)
  args = parser.parse_args()

  with open(args.workloads_json, "r", encoding="utf-8") as f:
    workloads = json.load(f)

  build_fpga_lab_tar(args.output, args.run_module, workloads)


if __name__ == "__main__":
  try:
    main()
  except ValueError as e:
    print(f"error: {e}", file=sys.stderr)
    sys.exit(1)
