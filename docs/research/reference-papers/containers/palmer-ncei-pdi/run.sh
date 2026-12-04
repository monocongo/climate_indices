#!/usr/bin/env bash
# REFIMPL-30: run NCEI's public Fortran Palmer program (pdi.f) on the 344 fixture divisions.
# Nothing from upstream is committed; this fetches it, verifies the pinned checksums, patches
# only the documented parameter statement in a scratch copy, compiles and runs.
#
# REFIMPL-31 modes: "published" (default) is that program. "supplied-sp" and "supplied-dp" also
# apply instrument.py (supplied PET, 12-decimal input and output) and build in the published
# single precision or in double precision. PALMER_DIVISIONS=0101,... limits the divisions.
#
# usage: run.sh <repo-root> <work-dir> [published|supplied-sp|supplied-dp]
# needs: curl, gfortran, uv
set -euo pipefail
MODE=${3:-published}
PREP=()
FLAGS=()
case "$MODE" in
  published) ;;
  supplied-sp) PREP=(supplied) ;;
  supplied-dp) PREP=(supplied); FLAGS=(-fdefault-real-8 -fdefault-double-8) ;;
  *) echo "error: unknown mode $MODE" >&2; exit 2 ;;
esac
REPO=$(cd "$1" && pwd)
WORK=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
# taken before any input is read: provenance refuses a moved HEAD and remembers a modified tree
START=$(uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO")
BASE=https://www1.ncdc.noaa.gov/pub/data/nidis/software/ncei/palmer
PDI_SHA256=e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e   # pdi.f, 2013-04-03, 33877 bytes
SOIL_SHA256=40fc3a55a0c91aa1f83ce753b45950b2dbebad7c2fb7d23c9e829416cae588c2  # soilcnst.asc, 1998-01-12, 17286 bytes

mkdir -p "$WORK/upstream" "$WORK/run"
cd "$WORK/upstream"
curl --proto '=https' --tlsv1.2 -sSfL -o pdi.f "$BASE/pdi.f"
curl --proto '=https' --tlsv1.2 -sSfL -o soilcnst.asc "$BASE/soilcnst.asc"
echo "$PDI_SHA256  pdi.f" | shasum -a 256 -c -
echo "$SOIL_SHA256  soilcnst.asc" | shasum -a 256 -c -

# Rows 1-58 of soilcnst.asc are another series whose ids collide with division ids under
# Fortran blank-null reads (division 1010 would read the row for "101 0"); rows 59+ are the
# 344 divisions. prep.py asserts each division's AWC matches tests/fixture/palmer_awc.json.
tail -n +59 soilcnst.asc > soilcnst_div.asc

cd "$WORK/run"
rm -f provenance.json  # written last: marks a complete run
cp ../upstream/soilcnst_div.asc fort.14
# ${a[@]+...}: bash 3.2 treats an empty array as unset under set -u.
uv run --project "$REPO" python -I "$HERE/prep.py" "$REPO" "$WORK/upstream/soilcnst_div.asc" "$WORK/run" \
  ${PREP[@]+"${PREP[@]}"}

# The program documents that analysis years are set by editing its parameter statement.
sed -e 's/nendyr=2000,/nendyr=2022,/' -e 's/nendmo= 9,/nendmo=12,/' -e 's/iouteyr=2000)/iouteyr=2022)/' \
  ../upstream/pdi.f > pdi_patched.f
if [[ "$MODE" != published ]]; then
  uv run --project "$REPO" python -I "$HERE/instrument.py" "$WORK/run/pdi_patched.f" "$WORK/run/pdi_instrumented.f"
  mv pdi_instrumented.f pdi_patched.f
fi
gfortran -std=legacy -O0 -w ${FLAGS[@]+"${FLAGS[@]}"} -o pdi pdi_patched.f
./pdi
# Outputs, 344 divisions x 1895-2022: fort.21 WPLM (PMDI), fort.22 PDSI, fort.23 Z, fort.24 PHDI.
# Checked explicitly: bash 3.2 does not abort on a failed [[ ]] under set -e.
NDIV=$(($(wc -l < fort.10) / 128))
for u in 21 22 23 24; do
  [[ "$(wc -l < "fort.$u")" -eq $((NDIV * 128)) ]] || { echo "error: fort.$u has the wrong row count" >&2; exit 1; }
done
uv run --project "$REPO" python -I "$HERE/../_provenance.py" "$REPO" "$WORK/run" "$START" \
  "mode=$MODE" "pdi_f_sha256=$PDI_SHA256" "soilcnst_sha256=$SOIL_SHA256" \
  "pdi_executable_sha256=$(shasum -a 256 pdi | cut -d ' ' -f 1)" \
  "gfortran=$(gfortran --version | head -n 1)" "gfortran_flags=-std=legacy -O0 -w ${FLAGS[*]-}"
echo "ok: $WORK/run/fort.2[1-4] hold $NDIV x 128 rows each ($MODE)"
