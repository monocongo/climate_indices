#!/bin/sh
# Build the Palmer manuscript: sh paper/palmer/build.sh (from anywhere). Writes build/main.pdf.
# Deletes any old PDF first, then stops before the LaTeX run if a committed table or figure is out of date,
# the text quotes a number the ledger lacks or a section is over budget.
set -eu
cd "$(dirname "$0")"
if [ -L build ]; then echo "build.sh: refusing to delete through a symlinked build directory" >&2; exit 1; fi
case "$#:$*" in
  0:) rm -f build/main.pdf build/preprint.pdf ;;
  1:--submission) rm -f build/submission.pdf build/submission.zip ;;
  *) echo "usage: sh build.sh [--submission]" >&2; exit 2 ;;
esac
uv run --no-build python ../../intercomparison/figures/make.py --check
uv run --no-build python ../../intercomparison/figures/check_numbers.py main.tex sections/*.tex
uv run --no-build python wordcount.py
mkdir -p build
if [ "$#" -eq 0 ]; then
  tectonic -X compile main.tex --outdir build
else
  uv run --no-build python submission.py
fi
