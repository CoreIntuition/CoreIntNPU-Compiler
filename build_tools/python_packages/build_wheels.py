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
"""Pure-CMake packaging script for CoreIntNPU dist tarball and Python wheels.

Replaces build_tools/bazel/{BUILD.bazel,create_wheel.py,python_packages/*}.
"""

import argparse
import base64
import glob
import hashlib
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile


def _urlsafe_b64encode(data: bytes) -> str:
  return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _create_wheel(
    package_dir: str,
    dist_name: str,
    version: str,
    summary: str,
    requires_dist: list[str],
    py_tag: str,
    output_path: str,
) -> None:
  dist_info_dir = f"{dist_name}-{version}.dist-info"
  wheel_metadata = (
      "Wheel-Version: 1.0\n"
      "Generator: coreintnpu_wheelmaker\n"
      "Root-Is-Purelib: false\n"
      f"Tag: {py_tag}\n"
  )
  pkg_metadata_lines = [
      "Metadata-Version: 2.1",
      f"Name: {dist_name}",
      f"Version: {version}",
      f"Summary: {summary}",
  ]
  for req in requires_dist:
    pkg_metadata_lines.append(f"Requires-Dist: {req}")
  pkg_metadata = "\n".join(pkg_metadata_lines) + "\n"

  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  record_lines = []
  with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as zf:
    for root, _, files in os.walk(package_dir):
      for fname in sorted(files):
        if "__pycache__" in root.split(os.sep) or fname.endswith(".pyc"):
          continue
        abs_path = os.path.join(root, fname)
        rel_path = os.path.relpath(abs_path, package_dir)
        with open(abs_path, "rb") as f:
          data = f.read()
        b64_hash = _urlsafe_b64encode(hashlib.sha256(data).digest())
        st_mode = os.stat(abs_path).st_mode
        zi = zipfile.ZipInfo(rel_path)
        zi.external_attr = st_mode << 16
        zf.writestr(zi, data)
        record_lines.append(f"{rel_path},sha256={b64_hash},{len(data)}")

    for name, content in [("WHEEL", wheel_metadata), ("METADATA", pkg_metadata)]:
      data = content.encode("utf-8")
      b64_hash = _urlsafe_b64encode(hashlib.sha256(data).digest())
      arc = f"{dist_info_dir}/{name}"
      zf.writestr(arc, data)
      record_lines.append(f"{arc},sha256={b64_hash},{len(data)}")

    record_path = f"{dist_info_dir}/RECORD"
    record_lines.append(f"{record_path},,")
    zf.writestr(record_path, "\n".join(record_lines) + "\n")
  print(f"Created wheel: {output_path}")


def _copy_real(src: str, dst: str, executable: bool = False) -> None:
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  shutil.copy2(os.path.realpath(src), dst)
  if executable:
    st = os.stat(dst).st_mode
    os.chmod(dst, st | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def build_compiler_wheel(args) -> None:
  with tempfile.TemporaryDirectory(prefix="coreintnpu_compiler_whl_") as stage:
    pkg_root = os.path.join(stage, "coreintnpu")
    comp_dir = os.path.join(pkg_root, "compiler")
    libs_dir = os.path.join(comp_dir, "_mlir_libs")
    crt_dir = os.path.join(pkg_root, "crt")
    tc_bin_dir = os.path.join(pkg_root, "toolchain_rv32", "bin")
    for d in (pkg_root, comp_dir, libs_dir, crt_dir, tc_bin_dir):
      os.makedirs(d, exist_ok=True)

    open(os.path.join(pkg_root, "__init__.py"), "w").close()

    # Copy all Python sources from built iree/compiler tree
    src_comp = os.path.join(args.iree_compiler_py_dir, "iree", "compiler")
    for root, dirs, files in os.walk(src_comp, followlinks=True):
      dirs[:] = [d for d in dirs if d != "__pycache__"]
      for fname in files:
        if not fname.endswith(".py"):
          continue
        src_path = os.path.join(root, fname)
        rel = os.path.relpath(src_path, src_comp)
        dst_path = os.path.join(comp_dir, rel)
        _copy_real(src_path, dst_path)

    # Rewrite iree.compiler -> coreintnpu.compiler
    core_py = os.path.join(comp_dir, "tools", "core.py")
    if os.path.isfile(core_py):
      with open(core_py, "r", encoding="utf-8") as f:
        text = f.read()
      text = text.replace('find_tool("iree-lld")', '""')
      with open(core_py, "w", encoding="utf-8") as f:
        f.write(text)

    for root, _, files in os.walk(comp_dir):
      for fname in files:
        if not fname.endswith(".py"):
          continue
        p = os.path.join(root, fname)
        with open(p, "r", encoding="utf-8") as f:
          text = f.read()
        new_text = re.sub(r"iree\.compiler", "coreintnpu.compiler", text)
        if new_text != text:
          with open(p, "w", encoding="utf-8") as f:
            f.write(new_text)

    with open(os.path.join(comp_dir, "__init__.py"), "w", encoding="utf-8") as f:
      f.write(
          '"""CoreIntNPU Compiler Package."""\n'
          "from coreintnpu.compiler import _mlir_libs\n"
          "try:\n"
          "    from coreintnpu.compiler._mlir_libs._site_initialize_0 import *\n"
          "except Exception:\n"
          "    pass\n"
          "from coreintnpu.compiler.tools.core import compile_str, compile_file\n"
          "from coreintnpu.compiler.tools.binaries import CompilerToolError\n"
      )

    # Shared objects and compiler binaries from _mlir_libs
    src_libs = os.path.join(src_comp, "_mlir_libs")
    for pattern in ("*.so", "*.so.*"):
      for path in glob.glob(os.path.join(src_libs, pattern)):
        _copy_real(path, os.path.join(libs_dir, os.path.basename(path)), executable=True)
    for exe in ("iree-compile", "iree-opt"):
      p = os.path.join(src_libs, exe)
      if os.path.exists(p):
        _copy_real(p, os.path.join(libs_dir, exe), executable=True)
    open(os.path.join(libs_dir, "__init__.py"), "w").close()

    # RV32 linker and CRT files
    _copy_real(
        os.path.join(args.rv32_toolchain_root, "bin", "riscv32-unknown-elf-ld"),
        os.path.join(tc_bin_dir, "riscv32-unknown-elf-ld"),
        executable=True,
    )
    for crt_file in ("coreintnpu_tcm.ld", "coreintnpu_tcm_highmem.ld", "coreintnpu_tcm_highmem_8k_32k.ld", "libcoreintnpu_crt.a", "libcoreintnpu_iree.a"):
      p = os.path.join(args.crt_dir, crt_file)
      if os.path.exists(p):
        _copy_real(p, os.path.join(crt_dir, crt_file))

    _create_wheel(
        package_dir=stage,
        dist_name="coreintnpu_compiler",
        version=args.version,
        summary="CoreIntNPU Compiler for IREE",
        requires_dist=["numpy", "ml_dtypes"],
        py_tag=args.py_tag,
        output_path=args.output,
    )


def build_runtime_wheel(args) -> None:
  with tempfile.TemporaryDirectory(prefix="coreintnpu_runtime_whl_") as stage:
    pkg_root = os.path.join(stage, "coreintnpu")
    rt_dir = os.path.join(pkg_root, "runtime")
    libs_dir = os.path.join(rt_dir, "_runtime_libs")
    for d in (pkg_root, rt_dir, libs_dir):
      os.makedirs(d, exist_ok=True)

    open(os.path.join(pkg_root, "__init__.py"), "w").close()

    src_rt = os.path.join(args.iree_runtime_py_dir, "iree", "runtime")
    for root, dirs, files in os.walk(src_rt, followlinks=True):
      dirs[:] = [d for d in dirs if d != "__pycache__"]
      for fname in files:
        if not fname.endswith(".py"):
          continue
        src_path = os.path.join(root, fname)
        rel = os.path.relpath(src_path, src_rt)
        dst_path = os.path.join(rt_dir, rel)
        _copy_real(src_path, dst_path)

    for root, _, files in os.walk(rt_dir):
      for fname in files:
        if not fname.endswith(".py"):
          continue
        p = os.path.join(root, fname)
        with open(p, "r", encoding="utf-8") as f:
          text = f.read()
        text = re.sub(r"iree\.runtime", "coreintnpu.runtime", text)
        text = re.sub(r"iree\._runtime_libs", "coreintnpu.runtime._runtime_libs", text)
        text = re.sub(r"iree\._runtime", "coreintnpu.runtime._runtime_libs", text)
        text = re.sub(r"\.\._runtime\.libs", "coreintnpu.runtime._runtime_libs", text)
        text = re.sub(r"\.\._runtime_libs", "coreintnpu.runtime._runtime_libs", text)
        with open(p, "w", encoding="utf-8") as f:
          f.write(text)

    with open(os.path.join(rt_dir, "__init__.py"), "w", encoding="utf-8") as f:
      f.write(
          '"""CoreIntNPU Runtime Package."""\n'
          "import os, sys, types\n"
          "from coreintnpu.runtime.system_api import SystemContext, Config, load_vm_flatbuffer, load_vm_module\n"
          "from coreintnpu.runtime._binding import *\n"
          "from coreintnpu.runtime import array_interop\n"
          'if "iree" not in sys.modules:\n'
          '    sys.modules["iree"] = types.ModuleType("iree")\n'
          'sys.modules["iree"].runtime = sys.modules[__name__]\n'
          'sys.modules["iree.runtime"] = sys.modules[__name__]\n'
          'sys.modules["iree.runtime.array_interop"] = array_interop\n'
      )

    src_libs = os.path.join(args.iree_runtime_py_dir, "iree", "_runtime_libs")
    for path in glob.glob(os.path.join(src_libs, "_runtime*.so")):
      _copy_real(path, os.path.join(libs_dir, os.path.basename(path)), executable=True)
    _copy_real(
        args.mpact_so,
        os.path.join(libs_dir, "libcoreintnpu_simulator_mpact.so"),
        executable=True,
    )
    for exe in (args.iree_run_module, args.iree_benchmark_module):
      _copy_real(exe, os.path.join(libs_dir, os.path.basename(exe)), executable=True)
    open(os.path.join(libs_dir, "__init__.py"), "w").close()

    _create_wheel(
        package_dir=stage,
        dist_name="coreintnpu_runtime",
        version=args.version,
        summary="CoreIntNPU Runtime for IREE",
        requires_dist=["numpy", "ml_dtypes"],
        py_tag=args.py_tag,
        output_path=args.output,
    )


def build_dist_tar(args) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  entries = [
      ("bin/iree-compile", args.iree_compile, 0o755),
      ("bin/iree-opt", args.iree_opt, 0o755),
      ("bin/iree-run-module", args.iree_run_module, 0o755),
      ("bin/iree-benchmark-module", args.iree_benchmark_module, 0o755),
      ("lib/libIREECompiler.so", args.lib_iree_compiler, 0o755),
      ("lib/libcoreintnpu_simulator_mpact.so", args.mpact_so, 0o755),
      ("toolchain_rv32/bin/riscv32-unknown-elf-ld",
       os.path.join(args.rv32_toolchain_root, "bin", "riscv32-unknown-elf-ld"), 0o755),
  ]
  for crt_file in ("coreintnpu_tcm.ld", "coreintnpu_tcm_highmem.ld", "coreintnpu_tcm_highmem_8k_32k.ld", "libcoreintnpu_crt.a", "libcoreintnpu_iree.a"):
    p = os.path.join(args.crt_dir, crt_file)
    if os.path.exists(p):
      entries.append((f"crt/{crt_file}", p, 0o644))

  with tarfile.open(args.output, "w:gz", compresslevel=1) as tf:
    for arcname, src_path, mode in entries:
      real = os.path.realpath(src_path)
      if not os.path.isfile(real):
        raise FileNotFoundError(f"Missing dist artifact for {arcname}: {real}")
      ti = tf.gettarinfo(real, arcname=arcname)
      ti.mode = mode
      with open(real, "rb") as f:
        tf.addfile(ti, f)
  print(f"Created dist tarball: {args.output}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--kind", required=True, choices=["compiler", "runtime", "dist-tar"])
  parser.add_argument("--output", required=True)
  parser.add_argument("--version", default="0.0.1")
  parser.add_argument("--py-tag", default="py3-none-any")
  parser.add_argument("--iree-compiler-py-dir", default="")
  parser.add_argument("--iree-runtime-py-dir", default="")
  parser.add_argument("--crt-dir", default="")
  parser.add_argument("--rv32-toolchain-root", default="")
  parser.add_argument("--mpact-so", default="")
  parser.add_argument("--lib-iree-compiler", default="")
  parser.add_argument("--iree-compile", default="")
  parser.add_argument("--iree-opt", default="")
  parser.add_argument("--iree-run-module", default="")
  parser.add_argument("--iree-benchmark-module", default="")
  args = parser.parse_args()

  if args.kind == "compiler":
    build_compiler_wheel(args)
  elif args.kind == "runtime":
    build_runtime_wheel(args)
  elif args.kind == "dist-tar":
    build_dist_tar(args)


if __name__ == "__main__":
  main()
