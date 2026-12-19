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
# Prepares a local `upstream-rebranded` branch from `upstream-main` using a
# rebranded-base 3-way merge so rebrand diffs never cause spurious conflicts:
#   1. Compute BASE_UPSTREAM = merge-base(MAIN_REF, UPSTREAM_REF).
#   2. Deterministically build rebranded + Bazel-retired snapshots for both
#      BASE_UPSTREAM (R_PREV) and UPSTREAM_REF (R_NEW) using MAIN_REF's
#      tools/rebrand, tools/sync, and keep-main policy.
#   3. Run `git merge-tree --write-tree --merge-base=R_PREV MAIN_REF R_NEW`.
#   4. On 0 conflicts: create a clean 2-parent merge commit (MAIN_REF, UPSTREAM_REF)
#      whose diff against MAIN_REF contains ONLY the genuine rebranded upstream changes.
#   5. On genuine conflicts (or disjoint history): fall back to R_NEW (parent: UPSTREAM_REF)
#      without committing conflict markers, and report exact conflicting files via
#      SYNC_STATUS_FILE (when set).

set -euo pipefail

UPSTREAM_REF="${1:-upstream-main}"
MAIN_REF="${2:-origin/main}"
TARGET_BRANCH="${3:-upstream-rebranded}"
SYNC_STATUS_FILE="${SYNC_STATUS_FILE:-}"

REPO_ROOT="$(git rev-parse --show-toplevel)"
UPSTREAM_SHA="$(git rev-parse "${UPSTREAM_REF}^{commit}")"
MAIN_SHA="$(git rev-parse "${MAIN_REF}^{commit}")"
BASE_UPSTREAM_SHA="$(git merge-base "${MAIN_SHA}" "${UPSTREAM_SHA}" || true)"

# Default paths always kept from MAIN_REF in both R_PREV and R_NEW so upstream
# edits to CMake-only / CoreIntNPU-owned files never conflict.
KEEP_MAIN_PATHS=(
  "tools/rebrand"
  "tools/sync"
  "NOTICE"
  "README.md"
  ".gitmodules"
  ".github"
)

# Optional repo-specific policy arrays (EXTRA_RETIRE_PATHS, EXTRA_KEEP_MAIN_PATHS).
EXTRA_RETIRE_PATHS=()
EXTRA_KEEP_MAIN_PATHS=()

TMP_POLICY="$(mktemp)"
TMP_WORKTREES=()
cleanup() {
  rm -f "${TMP_POLICY}"
  for wt in "${TMP_WORKTREES[@]}"; do
    git -C "${REPO_ROOT}" worktree remove --force "${wt}" >/dev/null 2>&1 || true
    rm -rf "${wt}"
  done
}
trap cleanup EXIT

if git cat-file -e "${MAIN_SHA}:tools/sync/sync_policy.conf" 2>/dev/null; then
  git show "${MAIN_SHA}:tools/sync/sync_policy.conf" > "${TMP_POLICY}"
  # shellcheck source=/dev/null
  source "${TMP_POLICY}"
fi
if [[ ${#EXTRA_KEEP_MAIN_PATHS[@]} -gt 0 ]]; then
  KEEP_MAIN_PATHS+=("${EXTRA_KEEP_MAIN_PATHS[@]}")
fi

write_status() {
  local mode="$1"
  local conflict_count="$2"
  local conflict_files="$3"
  local brand_check="$4"
  local result_commit="$5"
  if [[ -n "${SYNC_STATUS_FILE}" ]]; then
    {
      printf 'SYNC_MODE=%s\n' "${mode}"
      printf 'CONFLICT_COUNT=%s\n' "${conflict_count}"
      printf 'BRAND_CHECK=%s\n' "${brand_check}"
      printf 'UPSTREAM_SHA=%s\n' "${UPSTREAM_SHA}"
      printf 'BASE_UPSTREAM_SHA=%s\n' "${BASE_UPSTREAM_SHA}"
      printf 'MAIN_SHA=%s\n' "${MAIN_SHA}"
      printf 'RESULT_COMMIT=%s\n' "${result_commit}"
      printf 'CONFLICT_FILES<<EOF\n%s\nEOF\n' "${conflict_files}"
    } > "${SYNC_STATUS_FILE}"
  fi
}

# Builds a detached commit on top of <commit_sha> with MAIN_SHA's rebrand rules,
# Bazel retirement, and KEEP_MAIN_PATHS applied. Prints "<commit_sha>".
build_rebranded_commit() {
  local commit_sha="$1"
  local wt
  wt="$(mktemp -d "${TMPDIR:-/tmp}/coreint-sync-wt.XXXXXX")"
  TMP_WORKTREES+=("${wt}")

  git -C "${REPO_ROOT}" worktree add --detach --no-checkout "${wt}" "${commit_sha}" >/dev/null 2>&1
  git -C "${wt}" checkout -f "${commit_sha}" >/dev/null 2>&1

  # 1. Bring in MAIN_SHA's rebrand & sync tooling so both BASE and UPSTREAM use identical rules.
  for tool_dir in tools/rebrand tools/sync; do
    git -C "${wt}" rm -rf --ignore-unmatch -- "${tool_dir}" >/dev/null 2>&1 || true
    if git -C "${wt}" cat-file -e "${MAIN_SHA}:${tool_dir}" 2>/dev/null; then
      git -C "${wt}" checkout "${MAIN_SHA}" -- "${tool_dir}" >/dev/null 2>&1
    fi
  done

  # 2. Replay deterministic rebrand rules.
  (cd "${wt}" && python3 tools/rebrand/rebrand.py --apply >/dev/null)

  # 3. Strip retired Bazel build files and repo-specific retired paths.
  git -C "${wt}" rm -f --ignore-unmatch \
    .bazelrc .bazelversion WORKSPACE WORKSPACE.bazel MODULE.bazel MODULE.bazel.lock >/dev/null 2>&1 || true

  local bazel_files=()
  while IFS= read -r -d '' f; do
    bazel_files+=("${f}")
  done < <(git -C "${wt}" ls-files -z \
    'BUILD' 'BUILD.bazel' '**/BUILD' '**/BUILD.bazel' '*.bzl' '**/*.bzl' '*.BUILD' '**/*.BUILD')
  if [[ ${#bazel_files[@]} -gt 0 ]]; then
    git -C "${wt}" rm -f --ignore-unmatch -- "${bazel_files[@]}" >/dev/null 2>&1 || true
  fi

  if [[ ${#EXTRA_RETIRE_PATHS[@]} -gt 0 ]]; then
    local retire_p
    for retire_p in "${EXTRA_RETIRE_PATHS[@]}"; do
      git -C "${wt}" rm -rf --ignore-unmatch -- "${retire_p}" >/dev/null 2>&1 || true
    done
  fi

  # 4. Overlay non-gitlink KEEP_MAIN_PATHS from MAIN_SHA.
  local gitlink_entries=()
  local keep_p ls_line obj_mode obj_type obj_sha
  for keep_p in "${KEEP_MAIN_PATHS[@]}"; do
    ls_line="$(git -C "${wt}" ls-tree "${MAIN_SHA}" -- "${keep_p}" | head -n 1 || true)"
    if [[ -z "${ls_line}" ]]; then
      continue
    fi
    read -r obj_mode obj_type obj_sha _ <<< "${ls_line}"
    if [[ "${obj_mode}" == "160000" ]]; then
      gitlink_entries+=("${obj_sha}:${keep_p}")
    else
      git -C "${wt}" rm -rf --ignore-unmatch -- "${keep_p}" >/dev/null 2>&1 || true
      git -C "${wt}" checkout "${MAIN_SHA}" -- "${keep_p}" >/dev/null 2>&1
    fi
  done

  git -C "${wt}" add -A

  # 5. Apply gitlink (submodule) KEEP_MAIN_PATHS after `git add -A` so missing
  #    empty submodule directories do not drop the 160000 index entries.
  local gl_entry gl_sha gl_path
  if [[ ${#gitlink_entries[@]} -gt 0 ]]; then
    for gl_entry in "${gitlink_entries[@]}"; do
      gl_sha="${gl_entry%%:*}"
      gl_path="${gl_entry#*:}"
      git -C "${wt}" rm -rf --cached --ignore-unmatch -- "${gl_path}" >/dev/null 2>&1 || true
      git -C "${wt}" update-index --add --cacheinfo "160000,${gl_sha},${gl_path}"
    done
  fi

  local tree_sha out_commit
  tree_sha="$(git -C "${wt}" write-tree)"
  out_commit="$(git -C "${wt}" commit-tree "${tree_sha}" -p "${commit_sha}" \
    -m "chore(sync): replay CoreIntNPU rebrand and Bazel retirement on ${commit_sha:0:8}")"

  # Remove worktree immediately to bound disk usage.
  git -C "${REPO_ROOT}" worktree remove --force "${wt}" >/dev/null 2>&1 || true
  rm -rf "${wt}"

  printf '%s\n' "${out_commit}"
}

run_brand_check_on_commit() {
  local commit_sha="$1"
  local wt status="fail"
  wt="$(mktemp -d "${TMPDIR:-/tmp}/coreint-brand-wt.XXXXXX")"
  TMP_WORKTREES+=("${wt}")
  git -C "${REPO_ROOT}" worktree add --detach "${wt}" "${commit_sha}" >/dev/null 2>&1
  if (cd "${wt}" && python3 tools/rebrand/check_brand.py >/dev/null 2>&1); then
    status="pass"
  fi
  git -C "${REPO_ROOT}" worktree remove --force "${wt}" >/dev/null 2>&1 || true
  rm -rf "${wt}"
  printf '%s\n' "${status}"
}

update_target_branch() {
  local target_commit="$1"
  local current_branch
  current_branch="$(git symbolic-ref --quiet --short HEAD || true)"
  if [[ "${current_branch}" == "${TARGET_BRANCH}" ]]; then
    git reset --hard "${target_commit}" >/dev/null
  else
    git update-ref "refs/heads/${TARGET_BRANCH}" "${target_commit}"
  fi
}

R_NEW_COMMIT="$(build_rebranded_commit "${UPSTREAM_SHA}")"

if [[ -z "${BASE_UPSTREAM_SHA}" ]]; then
  echo "[sync] No merge-base between ${MAIN_REF} and ${UPSTREAM_REF}; falling back to direct rebrand commit."
  BRAND_STATUS="$(run_brand_check_on_commit "${R_NEW_COMMIT}")"
  update_target_branch "${R_NEW_COMMIT}"
  write_status "fallback_no_base" "0" "" "${BRAND_STATUS}" "${R_NEW_COMMIT}"
  exit 0
fi

R_PREV_COMMIT="$(build_rebranded_commit "${BASE_UPSTREAM_SHA}")"

set +e
MERGE_OUT="$(git merge-tree --write-tree --no-messages --name-only \
  --merge-base="${R_PREV_COMMIT}" "${MAIN_SHA}" "${R_NEW_COMMIT}" 2>&1)"
MERGE_RC=$?
set -e

if [[ "${MERGE_RC}" -eq 0 ]]; then
  MERGED_TREE="$(printf '%s\n' "${MERGE_OUT}" | head -n 1)"
  MERGE_COMMIT="$(git commit-tree "${MERGED_TREE}" \
    -p "${MAIN_SHA}" \
    -p "${UPSTREAM_SHA}" \
    -m "chore(sync): merge rebranded ${UPSTREAM_REF} (${UPSTREAM_SHA:0:8}) into main")"
  BRAND_STATUS="$(run_brand_check_on_commit "${MERGE_COMMIT}")"
  update_target_branch "${MERGE_COMMIT}"
  echo "[sync] Clean rebranded-base 3-way merge succeeded -> ${TARGET_BRANCH} (${MERGE_COMMIT:0:8}, brand=${BRAND_STATUS})."
  write_status "clean_merge" "0" "" "${BRAND_STATUS}" "${MERGE_COMMIT}"
else
  # Lines after the tree OID (up to the first blank line) are the exact conflicted file paths.
  CONFLICT_FILES="$(printf '%s\n' "${MERGE_OUT}" | tail -n +2 | awk 'NF==0{exit} {print}' | sort -u)"
  if [[ -n "${CONFLICT_FILES}" ]]; then
    CONFLICT_COUNT="$(printf '%s\n' "${CONFLICT_FILES}" | wc -l | tr -d ' ')"
  else
    CONFLICT_COUNT="1"
  fi
  BRAND_STATUS="$(run_brand_check_on_commit "${R_NEW_COMMIT}")"
  echo "[sync] Genuine 3-way merge conflict in ${CONFLICT_COUNT} file(s); falling back to ${R_NEW_COMMIT:0:8}:"
  printf '  %s\n' ${CONFLICT_FILES}
  update_target_branch "${R_NEW_COMMIT}"
  write_status "conflict" "${CONFLICT_COUNT}" "${CONFLICT_FILES}" "${BRAND_STATUS}" "${R_NEW_COMMIT}"
fi
