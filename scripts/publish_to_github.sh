#!/usr/bin/env bash
# Publish this repository to GitHub as a new repo and push the first commit.
#
# Usage:
#   scripts/publish_to_github.sh <github-user-or-org>/<repo-name> [--public]
#
# Requires git. If the GitHub CLI (gh) is installed and authenticated, the
# remote repository is created for you; otherwise create an EMPTY repo with
# that name at https://github.com/new first (no README, no license, no
# .gitignore) and the script will only add the remote and push.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <owner>/<repo> [--public]" >&2
  exit 2
fi
SLUG="$1"
VISIBILITY="--private"
if [[ "${2:-}" == "--public" ]]; then
  VISIBILITY="--public"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .git ]]; then
  git init -b main
fi

git add -A
if git diff --cached --quiet; then
  echo "nothing new to commit"
else
  git commit -m "Initial commit: vol-surface-hedging-engine 0.1.0"
fi

if ! git remote get-url origin >/dev/null 2>&1; then
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh repo create "$SLUG" "$VISIBILITY" --source . --remote origin \
      --description "C++20/pybind11 volatility surface calibration and hedging engine"
  else
    git remote add origin "https://github.com/${SLUG}.git"
  fi
fi

git push -u origin main

cat <<MSG

Pushed to https://github.com/${SLUG}

Next steps (one time):
  1. Actions tab: enable workflows if GitHub asks.
  2. Settings > Actions > General > Workflow permissions: choose
     "Read and write permissions" so the snapshot collector can push.
  3. Actions > collect-snapshots > Run workflow (force: true) to create
     the data-snapshots branch. It then runs daily at 08:05 UTC.
MSG
