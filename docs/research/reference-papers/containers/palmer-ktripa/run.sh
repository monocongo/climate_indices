#!/usr/bin/env bash
# REFIMPL-30: run ktripa/scpdsi-tools (Python, MIT) on the 344 fixture divisions.
# Upstream is cloned at run time at a pinned commit; nothing from it is committed.
#
# usage: run.sh <repo-root> <work-dir>      needs: git, uv; the repo environment supplies numpy and pandas
set -euo pipefail
REPO=$(cd "$1" && pwd)
WORK=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
# taken before any input is read: provenance refuses a moved HEAD and remembers a modified tree
START=$(uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO")
UPSTREAM_SHA=c73b22c89218236e766fbf2895f2a16ebd8f366e   # ktripa/scpdsi-tools main, 2026-10-21

mkdir -p "$WORK"
# Refuse to discard local changes in a reused checkout; ignored build artifacts are left in place.
if [[ -d "$WORK/upstream/.git" ]]; then
  # --untracked-files=all overrides status.showUntrackedFiles, which clean -fd ignores.
  if [[ -n "$(git -C "$WORK/upstream" status --porcelain --untracked-files=all)" ]]; then
    echo "error: $WORK/upstream has local changes; remove it or choose another work directory" >&2
    exit 1
  fi
else
  git clone -q https://github.com/ktripa/scpdsi-tools.git "$WORK/upstream"
fi
git -C "$WORK/upstream" reset --hard -q "$UPSTREAM_SHA"
git -C "$WORK/upstream" clean -fd -q
rm -f "$WORK/out/provenance.json"  # written last: marks a complete run
uv run --project "$REPO" python -I -B "$HERE/run_all.py" "$WORK/upstream" "$REPO" "$WORK/out"
uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO" "$WORK/out" "$START" "upstream_commit=$UPSTREAM_SHA"
