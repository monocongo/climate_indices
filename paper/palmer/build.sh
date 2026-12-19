#!/bin/sh
# Build the Palmer manuscript: sh paper/palmer/build.sh (from anywhere). Writes build/main.pdf.
# Deletes any old PDF first, then stops before the LaTeX run if a committed table or figure is out of date,
# the text quotes a number the ledger lacks or a section is over budget.
set -eu
cd "$(dirname "$0")"
if [ -L build ]; then echo "build.sh: refusing to delete through a symlinked build directory" >&2; exit 1; fi
rm -f build/main.pdf
uv run --no-build python ../../intercomparison/figures/make.py --check
uv run --no-build python ../../intercomparison/figures/check_numbers.py main.tex sections/*.tex
uv run --no-build python wordcount.py
mkdir -p build
tectonic -X compile main.tex --outdir build
