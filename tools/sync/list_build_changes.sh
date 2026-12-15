#!/usr/bin/env bash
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
#
# Lists Bazel build file changes between two git refs so upstream sync PRs
# highlight any new/modified targets that require corresponding CMake updates.

set -euo pipefail

BASE_REF="${1:-origin/main}"
HEAD_REF="${2:-upstream-main}"

CHANGES="$(git diff --name-status "${BASE_REF}...${HEAD_REF}" -- \
  'BUILD' 'BUILD.bazel' 'MODULE.bazel' \
  '**/BUILD' '**/BUILD.bazel' '**/*.bzl' || true)"

if [[ -z "${CHANGES}" ]]; then
  echo "No Bazel build-file changes between ${BASE_REF} and ${HEAD_REF}."
  exit 0
fi

echo "Bazel build-file changes requiring CMake review (${BASE_REF}...${HEAD_REF}):"
echo "${CHANGES}"
