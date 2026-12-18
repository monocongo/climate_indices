#!/bin/sh
# Build the Palmer manuscript: sh paper/palmer/build.sh (from anywhere). Writes build/main.pdf.
# Stops before the LaTeX run if the text quotes a number the ledger lacks or a section is over budget.
set -eu
cd "$(dirname "$0")"
uv run python ../../intercomparison/figures/check_numbers.py main.tex sections/*.tex
uv run python wordcount.py
mkdir -p build
tectonic -X compile main.tex --outdir build
