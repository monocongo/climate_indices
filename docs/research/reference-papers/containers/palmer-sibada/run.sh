#!/usr/bin/env bash
# REFIMPL-35: build Sibada/scPDSI (R, GPL-3) outside the repository and run it on the 344 fixture
# divisions. Upstream is cloned at run time at a pinned commit; nothing from it is committed.
#
# usage: run.sh <repo-root> <work-dir>      needs: git, uv, R with Rcpp and a C++ compiler
set -euo pipefail
REPO=$(cd "$1" && pwd)
WORK=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
# taken before any input is read: provenance refuses a moved HEAD and remembers a modified tree
START=$(uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO")
UPSTREAM_SHA=10f8c3b20465fca0547f2df60e2759d61d3d66b3   # Sibada/scPDSI, version 0.1.3

mkdir -p "$WORK/data" "$WORK/out" "$WORK/rlib"
# Refuse a reused checkout holding anything of the user's, ignored files included.
if [[ -d "$WORK/upstream/.git" ]]; then
  if [[ -n "$(git -C "$WORK/upstream" status --porcelain --untracked-files=all --ignored)" ]]; then
    echo "error: $WORK/upstream has local changes or ignored files; remove it or choose another work directory" >&2
    exit 1
  fi
else
  git clone -q https://github.com/Sibada/scPDSI.git "$WORK/upstream"
fi
git -C "$WORK/upstream" reset --hard -q "$UPSTREAM_SHA"
rm -f "$WORK/out/provenance.json"  # written last: marks a complete run
uv run --project "$REPO" python -I "$HERE/../palmer-jonking93/prep.py" "$REPO" "$WORK/data"
export R_LIBS="$WORK/rlib"
# scPDSI's one non-base dependency; an Rcpp already on R's default path is used as it is.
# install.packages() only warns when it fails, so Rcpp is loaded afterwards
Rscript -e 'if (!requireNamespace("Rcpp", quietly = TRUE)) install.packages("Rcpp", lib = Sys.getenv("R_LIBS"), repos = "https://cloud.r-project.org"); invisible(loadNamespace("Rcpp"))' \
  > "$WORK/rcpp.log" 2>&1 || { tail -30 "$WORK/rcpp.log" >&2; exit 1; }
R CMD INSTALL --preclean -l "$WORK/rlib" "$WORK/upstream" > "$WORK/install.log" 2>&1 \
  || { tail -30 "$WORK/install.log" >&2; exit 1; }
git -C "$WORK/upstream" clean -fdx -q  # the build writes objects into the checkout
for INDEX in pdsi scpdsi; do
  Rscript "$HERE/run.R" "$WORK/rlib" "$WORK/data" "$WORK/out/$INDEX.txt" "$INDEX"
done
CXX_VERSION=$($(R CMD config CXX) --version | sed -n 1p)  # unquoted: the setting carries its own flags
uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO" "$WORK/out" "$START" \
  "upstream_commit=$UPSTREAM_SHA" "r=$(Rscript -e 'cat(R.version.string)')" \
  "rcpp=$(Rscript -e 'cat(as.character(packageVersion("Rcpp")))')" \
  "cxx=$(R CMD config CXX)" "cxx_version=$CXX_VERSION" "cxxflags=$(R CMD config CXXFLAGS)"
