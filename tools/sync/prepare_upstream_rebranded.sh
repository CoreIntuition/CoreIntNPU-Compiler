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
# Builds or resets a local `upstream-rebranded` branch from `upstream-main` by:
#   1. Bringing in `tools/rebrand`, `tools/sync`, and `NOTICE` from `origin/main`
#   2. Replaying `python3 tools/rebrand/rebrand.py --apply`
#   3. Removing retired Bazel build files
#   4. Committing the replay result on `upstream-rebranded`

set -euo pipefail

UPSTREAM_REF="${1:-upstream-main}"
MAIN_REF="${2:-origin/main}"
TARGET_BRANCH="${3:-upstream-rebranded}"

git checkout -B "${TARGET_BRANCH}" "${UPSTREAM_REF}"
git checkout "${MAIN_REF}" -- tools/rebrand tools/sync
if git cat-file -e "${MAIN_REF}:NOTICE" 2>/dev/null; then
  git checkout "${MAIN_REF}" -- NOTICE
fi

python3 tools/rebrand/rebrand.py --apply

# Strip retired Bazel build files so the sync PR aligns with the CMake-only main branch.
git rm -f --ignore-unmatch \
  .bazelrc .bazelversion WORKSPACE WORKSPACE.bazel MODULE.bazel MODULE.bazel.lock || true
while IFS= read -r -d '' f; do
  git rm -f --ignore-unmatch -- "${f}" || true
done < <(git ls-files -z \
  'BUILD' 'BUILD.bazel' '**/BUILD' '**/BUILD.bazel' '*.bzl' '**/*.bzl')

git add -A
if ! git diff --cached --quiet; then
  git commit -m "chore(sync): replay CoreIntNPU rebrand and Bazel retirement on ${UPSTREAM_REF}"
fi
