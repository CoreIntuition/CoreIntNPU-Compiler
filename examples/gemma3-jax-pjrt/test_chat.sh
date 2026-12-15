#!/usr/bin/env bash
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

# Exit immediately on error (including in a pipeline), or when accessing an
# unset variable
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

main() {
  local cpu_only=false
  for arg in "$@"; do
    if [[ "${arg}" == "--cpu" ]]; then
      cpu_only=true
      break
    fi
  done

  echo "=== Phase 1: Building Targets ==="
  bazel build --config=dev \
    @iree_core//lib:IREECompiler \
    //pjrt_plugin:iree_pjrt_coreintnpu_dylib \
    @iree_core//tools:iree-compile \
    //crt:coreintnpu_tcm_highmem_ld \
    //examples/gemma3-jax-pjrt:chat

  # Link CRT and toolchain outputs so libIREECompiler.so in external/iree_core+/lib can resolve relative paths
  mkdir -p "${ROOT_DIR}/bazel-bin/external"
  ln -sf ../crt ../toolchain_rv32 "${ROOT_DIR}/bazel-bin/external/"

  echo
  export IREE_PJRT_COMPILER_LIB_PATH="${ROOT_DIR}/bazel-bin/external/iree_core+/lib/libIREECompiler.so"
  export PJRT_NAMES_AND_LIBRARY_PATHS="coreintnpu_plugin:${ROOT_DIR}/bazel-bin/pjrt_plugin/libiree_pjrt_coreintnpu_dylib.so"
  export IREE_PJRT_LOG_LEVEL=ERROR
  export ENABLE_PJRT_COMPATIBILITY=1
  export PYTHONUNBUFFERED=1

  if [[ "${cpu_only}" == "true" ]]; then
    echo "=== Phase 2: Running on CPU ==="
  else
    echo "=== Phase 2: Running Multi-Device (CPU + CoreIntNPU) ==="
    export IREE_PJRT_IREE_COMPILER_OPTIONS="--coreintnpu-linker-script-path=${ROOT_DIR}/bazel-bin/external/crt/coreintnpu_tcm_highmem.ld --coreintnpu-dtcm-size-kb=1024"
  fi
  "${ROOT_DIR}/bazel-bin/examples/gemma3-jax-pjrt/chat" "$@" <<EOF
What is the capital of France?
And the second largest city?
exit
EOF

  echo
  echo "=== DONE ==="
}

main "$@"
