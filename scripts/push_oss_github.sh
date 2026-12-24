#!/usr/bin/env bash
# Push ONLY the clean-room orphan branch (oss-main) to public ClimbHillTmr/ebl-sim (force-replacing any prior root commit)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
[ -x "/opt/anaconda3/bin/python" ] && PYTHON_BIN="/opt/anaconda3/bin/python"

CUR_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "${CUR_BRANCH}" != "oss-main" ]; then
  echo "ABORT: Current branch is '${CUR_BRANCH}'. Checkout 'oss-main' first!" >&2
  exit 1
fi

if git show-ref --verify --quiet refs/heads/private/pro; then
  if git merge-base private/pro oss-main >/dev/null 2>&1; then
    echo "ABORT: oss-main shares history with private/pro!" >&2
    exit 1
  fi
fi

if [ -z "${EBL_OSS_AUDIT_RULESET_FILE:-}" ] && [ -z "${EBL_OSS_AUDIT_RULESET_JSON:-}" ]; then
  echo "ABORT: Fail-closed compliance gate requires EBL_OSS_AUDIT_RULESET_FILE or EBL_OSS_AUDIT_RULESET_JSON." >&2
  exit 2
fi

echo "[1/4] Running strict Clean-Room compliance gate (worktree + all reachable HEAD Git blobs)..."
"${PYTHON_BIN}" scripts/audit_oss_compliance.py --git-rev HEAD

echo "[2/4] Verifying public repository..."
gh auth status
OWNER="${GITHUB_OWNER:-$(gh api user --jq .login)}"
OSS_REPO="${OWNER}/ebl-sim"

if ! gh repo view "${OSS_REPO}" >/dev/null 2>&1; then
  gh repo create "${OSS_REPO}"     --public     --description "Clean-room open-source 30/100 kV Electron-Beam Lithography (EBL) exposure physics, 3D Mack resist model & client-side PEC workbench"
else
  gh repo edit "${OSS_REPO}"     --description "Clean-room open-source 30/100 kV Electron-Beam Lithography (EBL) exposure physics, 3D Mack resist model & client-side PEC workbench" || true
fi

REMOTE_URL="$(gh repo view "${OSS_REPO}" --json url --jq .url).git"
if git remote get-url oss >/dev/null 2>&1; then
  git remote set-url oss "${REMOTE_URL}"
else
  git remote add oss "${REMOTE_URL}"
fi

echo "[3/4] Force-replacing remote main with clean orphan oss-main (wiping any older history)..."
git push --force-with-lease -u oss oss-main:main

echo "[4/4] Enabling GitHub Actions Pages..."
PAGES_PAYLOAD='{"build_type":"workflow"}'
if gh api "repos/${OSS_REPO}/pages" >/dev/null 2>&1; then
  printf '%s' "${PAGES_PAYLOAD}" | gh api --method PUT "repos/${OSS_REPO}/pages" --input - >/dev/null || true
else
  printf '%s' "${PAGES_PAYLOAD}" | gh api --method POST "repos/${OSS_REPO}/pages" --input - >/dev/null || true
fi
echo "DONE: Clean-room open-source EBL-Sim published to ${OSS_REPO}."
