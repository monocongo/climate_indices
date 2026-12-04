#!/usr/bin/env bash
# REFIMPL-35: build Sibada/scPDSI (R, GPL-3) outside the repository and run it on the 344 fixture
# divisions. Upstream is cloned at run time at a pinned commit; nothing from it is committed.
#
# usage: run.sh <repo-root> <work-dir>      needs: git, uv, R and a C++ compiler
set -euo pipefail
REPO=$(cd "$1" && pwd)
WORK=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
# taken before any input is read: provenance refuses a moved HEAD and remembers a modified tree
START=$(uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO")
UPSTREAM_SHA=10f8c3b20465fca0547f2df60e2759d61d3d66b3   # Sibada/scPDSI, version 0.1.3

mkdir -p "$WORK/data" "$WORK/out" "$WORK/rlib"
STAGE=$(mktemp -d "$WORK/.sibada-build.XXXXXX")
trap 'rm -rf -- "$STAGE"' EXIT
git clone -q https://github.com/Sibada/scPDSI.git "$STAGE/upstream"
git -C "$STAGE/upstream" checkout --detach -q "$UPSTREAM_SHA"
rm -f "$WORK/out/provenance.json"  # written last: marks a complete run
uv run --project "$REPO" python -I "$HERE/../palmer-jonking93/prep.py" "$REPO" "$WORK/data"
export R_LIBS="$WORK/rlib"
RCPP_VERSION=1.1.2
RCPP_SHA256=2746cf2fb188e5f0a84dbf5c8f68915b54564ed33e5754572f174e7b32e7f4f3
RCPP="Rcpp_$RCPP_VERSION.tar.gz"
CRAN=https://cloud.r-project.org/src/contrib
curl --proto '=https' --tlsv1.2 -fsSL "$CRAN/$RCPP" -o "$STAGE/$RCPP" || \
  curl --proto '=https' --tlsv1.2 -fsSL "$CRAN/Archive/Rcpp/$RCPP" -o "$STAGE/$RCPP"
(cd "$STAGE" && echo "$RCPP_SHA256  $RCPP" | shasum -a 256 -c -)
R CMD INSTALL -l "$WORK/rlib" "$STAGE/$RCPP" > "$WORK/rcpp.log" 2>&1 \
  || { tail -30 "$WORK/rcpp.log" >&2; exit 1; }
R CMD INSTALL -l "$WORK/rlib" "$STAGE/upstream" > "$WORK/install.log" 2>&1 \
  || { tail -30 "$WORK/install.log" >&2; exit 1; }
for INDEX in pdsi scpdsi; do
  Rscript --vanilla "$HERE/run.R" "$WORK/rlib" "$WORK/data" "$WORK/out/$INDEX.txt" "$INDEX"
done
PDSI_DIGEST=$(uv run --project "$REPO" python -I "$HERE/../_provenance.py" --artifact "$WORK/rlib/scPDSI")
RCPP_DIGEST=$(uv run --project "$REPO" python -I "$HERE/../_provenance.py" --artifact "$WORK/rlib/Rcpp")
CXX_CONFIG=$(R CMD config CXX)
CXX_VERSION=$(uv run --project "$REPO" python -I -c '
import shlex, subprocess, sys
print(subprocess.check_output([*shlex.split(sys.argv[1]), "--version"], text=True).splitlines()[0])
' "$CXX_CONFIG") || CXX_VERSION=unknown
uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO" "$WORK/out" "$START" \
  "upstream_commit=$UPSTREAM_SHA" "r=$(Rscript --vanilla -e 'cat(R.version.string)')" \
  "rcpp=$RCPP_VERSION" "rcpp_sha256=$RCPP_SHA256" \
  "scpdsi_artifact_sha256=$PDSI_DIGEST" "rcpp_artifact_sha256=$RCPP_DIGEST" \
  "cxx=$CXX_CONFIG" "cxx_version=$CXX_VERSION" "cxxflags=$(R CMD config CXXFLAGS)"
