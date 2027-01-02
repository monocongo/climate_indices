# Palmer comparator implementations (REFIMPL-30)

Ticket: [REFIMPL-30](https://github.com/monocongo/climate_indices/issues/1632), part of
[the map](https://github.com/monocongo/climate_indices/issues/1602). Out of scope here:
the comparison itself (REFIMPL-31, #1633).

## Status

Apart from this paragraph, the sections down to "Rules" are as committed in `2bb81070`, before
any comparator was run. The results below were added afterwards. Where results departed from the
pre-registration, "Deviations" says so.

## Question

Which Palmer implementations outside `climate_indices` can run today on common division
inputs, which lineage does each follow, and on what terms?

## Candidates (from the ticket)

NCEI operational `pdi.f`; Wells, Goddard and Hayes C++ (NDMC); `Sibada/scPDSI` (R, GPL-3);
Jacobi et al. (2013) MATLAB tool; Ficklin et al. Penman-Monteith extension
(`dficklin/CAGEO-paper`); `JonKing93/pdsi` (MATLAB, MIT); gridded products (gridMET
pentad PDSI, WestWide Drought Tracker scPDSI, CRU scPDSI, Dai PDSI); `xclim`; other
Python, Julia, or R ports.

Every "known so far" statement in the ticket is a lead to verify, not a finding.

## Hypotheses

- **H1.** `JonKing93/pdsi` runs under GNU Octave, without MATLAB, on division inputs.
- **H2.** The Jacobi tool and the Ficklin extension need MATLAB or heavy porting
  because of their `.fig` launchers; their computational functions may run headless.
- **H3.** Of the runnable implementations, those derived from Jacobi et al. (2013)
  follow the NCEI-like lineage, because that paper checked its tool against the NCDC
  Fortran.
- **H4.** No source for NCEI `pdi.f` or the original NDMC C++ is publicly downloadable
  under a stated licence; both need a request, handled by REFIMPL-06 (#1608).
- **H5.** The gridded products are external products, not runnable implementations.
- **H6.** `xclim` has no Palmer function at the pinned version.
- **H7.** Python and Julia ports that exist derive from `climate_indices` or from a
  comparator above, so none is an independent lineage.

H1 to H7 can each be wrong. A wrong hypothesis is reported as such.

## Lineage rubric (decided from source, before running)

Lineage is read from source, not inferred from outputs. For each implementation record:

1. **Spell logic.** `pdi.f`-style (two tracked indices, `Backtrack` after an established
   spell) or Wells-style (the recursion in `drought/_palmer_wells.py`).
2. **K factor.** Palmer (1965) climate-characteristic form, or Wells duration-factor
   calibration.
3. **PET method.** Thornthwaite, Hamon, Penman-Monteith, or user-supplied.
4. **AWC split.** Surface layer 1 inch and underlying layer remainder, or other.
5. **Calibration handling.** Fixed period or whole record; whether self-calibrating.

Classes: *NCEI-like*, *Wells-like*, *neither*, *undetermined*. A class is asserted only
when items 1 and 2 are both read from source.

## Sample

- **Smoke run:** division 0101, January 1895 to December 2022 (1536 months), inputs
  `tests/fixture/palmer/0101/{precips,pet,temps}.npy` in inches and degrees as stored,
  AWC from `tests/fixture/palmer_awc.json`, calibration 1931-1990.
- **Recipe check:** all 344 divisions, run once to confirm completion.

## Thresholds (fixed before running)

| Claim | Threshold |
| --- | --- |
| Implementation "runs" | At least 99% of the 1536 months finite for division 0101 |
| "Runs under Octave" | Completes with no MATLAB-only call; the exact error is recorded if not |
| Numeric NCEI-like signal | Median absolute difference from `tests/fixture/nclimdiv/zindex.npy` for 0101 of at most 0.05, with the same PET and AWC supplied |
| Numeric Wells-like signal | Standard-mode PDSI agrees with `tests/fixture/palmer/0101/pdsi.npy` while spell months disagree as the 6.3% figure in `tests/fixture/palmer/provenance.json` describes |
| Included in the survey | Runs, licence permits private runs, and the recipe fetches upstream at run time |

The numeric signals corroborate the source reading. They never replace it, and a
mismatch between them is logged on the
[discrepancy ledger](https://github.com/monocongo/climate_indices/issues/1626) rather
than resolved here.

Inputs that a comparator cannot take unchanged (it computes its own PET from
temperature, or expects millimetres) are recorded as an input mismatch. The smoke run
is repeated with the nearest equivalent input where one exists.

## Rules

- Comparator code is never committed. Recipes fetch a pinned upstream at run time.
- Licence is recorded from the upstream repository. A repository with no licence is
  all rights reserved: run privately, never redistribute.
- Outputs stay out of the repository. REFIMPL-31 commits any outputs with provenance
  under `tests/fixture/provenance_schema.json`.
- The include or exclude set is a proposal until the maintainer approves it.

## Results

Observed 2026-11-18 and 2026-11-19. Upstream sources were cloned or downloaded into scratch
directories outside the repository. "Library" means the committed `tests/fixture/palmer`
arrays (the library's own output); "nClimDiv" means `tests/fixture/nclimdiv` (NCEI
operational). Differences are absolute, in index units; "within 0.05" is the share of
division-months.

### Summary

The last two rows were read on 2026-12-23, after the survey.
[Other public Palmer code](#other-public-palmer-code) has a later reading of both.

| Implementation | Source and pin | Licence | Runtime | Runs on divisions? | Lineage (from source) | Proposal |
| --- | --- | --- | --- | --- | --- | --- |
| NCEI public `pdi.f` | `pdi.f` 2013-04-03, sha256 `e0c58ccb...`; `soilcnst.asc` 1998-01-12, sha256 `40fc3a55...` | None stated; US Government work, "as is" | Fortran 77; gfortran 16.2 `-std=legacy` | Yes, 344 divisions, 1 s | NCEI, by construction | Include as a check on the library's port; same lineage, not independent |
| `JonKing93/pdsi` | `9a636117577f476a93f206897fb91dc94d4eddc2` | MIT | MATLAB; runs under GNU Octave 9.2.0 | Yes, 344 divisions, 2 min | NCEI-like (K and spell logic read) | **Include**: the NCEI-like comparator for REFIMPL-31; independence from `pdi.f` not established |
| `noaa-nws-cpc/libperl-cpc-palmer` 0.50 | `e694083f101a86e36fa9ba6426dab4d8653e64eb` | CC0 in `LICENSE.md`; `Makefile.PL` says `artistic_2` | Perl 5 | **No**, not as published (three defects below) | NCEI-like K and accountings; PMDI without backtracking | Exclude as published; report defects through REFIMPL-06 |
| `ktripa/scpdsi-tools` | `c73b22c89218236e766fbf2895f2a16ebd8f366e`, 2026-10-21 | MIT | Python, NumPy and pandas | Yes, 344 divisions, 8 s | Neither (K Wells-like; spell logic corrected below) | **Include**: an independent self-calibrating comparator, with a large unexplained gap to the Wells oracle |
| `Sibada/scPDSI` | `10f8c3b20465fca0547f2df60e2759d61d3d66b3` | GPL-3.0 | C++ via R | Already used for the scPDSI oracle | Wells | Not independent of the existing fixtures |
| `rpkgs/scPDSI2003` | `8cfa1634fa57bf6241ab77abfd7a9f254567c4d0` | MIT | C++ (CMake) | Not run | Wells: README says only an ET module was changed | Exclude: same C++ lineage as `Sibada/scPDSI` |
| `dficklin/CAGEO-paper` (Ficklin et al.) | `76680f874d7e27e3b866ba46fea0c5587dca9b2c` | None stated (all rights reserved) | MATLAB, `.fig` launcher | Not run | Not determined | Exclude: holds only the amended files, not the Jacobi core |
| Jacobi et al. (2013) tool | Wiley supporting information of doi:10.1002/wrcr.20342; a 2015 news item says to email the author | Unknown | MATLAB | Not obtained | Undetermined (abstract suggests NCEI-like; source not read) | Open: needs the author or the Wiley file |
| Wells, Goddard, Hayes C++ (original) | `src/scpdsi.cpp` v2.0, 5,179 lines, and the manual, from `greenleaf.unl.edu/downloads/scPDSI.zip`; no NDMC download page found | None stated in the zip or the manual | C++ | Obtained outside the repository and read only; not run in this survey | NCEI: its header says it derives from NCDC `pdi.f` and `palmcode.f` (`docs/algorithm_refs/palmer-provenance.md`) | Not independent of the scPDSI oracle: the fixtures come from `Sibada/scPDSI`, a port of this code |
| `abatz/WATERBALANCE`, `PDSI/` | `4d920f15837eef01fa0cbff2f2999157cff70065`, 2021-03-08 | None stated | MATLAB | Not run: needs a function, `gettingout`, that is not in the repository | Undetermined: Palmer 1965 constants with X1/X2/X3 and no backtracking; the end-probability function was not available to read | Exclude: cannot be run from the repository alone |
| `carbonplan/cmip6-downscaling`, `cmip6_downscaling/disagg/terraclimate.py` | `ff336c24d77983c3b6e027b6a255fd0c3a4d4262` | MIT | Python | Not run | This library: it calls `climate_indices.palmer.pdsi` | Exclude: not independent |

Product-only items (`gridMET` pentad PDSI, WestWide Drought Tracker scPDSI, CRU scPDSI, Dai
PDSI) are external products, not runnable implementations; they are not assessed further
here, except that [Other public Palmer code](#other-public-palmer-code) records a search for the
gridMET code. `research-notes.md` records no Palmer function in the SPI and SPEI modules of `xclim`
1.0.0, which is the version REFIMPL-03 pins; the package as a whole was not searched. GitHub
repository searches ("palmer drought", "pdsi",
"scpdsi", and Julia-language queries) found no Julia Palmer repository. Other ports seen but
not read: `cszang/pdsi` (no licence, wraps the Wells C++), `TreeGuo/Drought_Index` (no
licence, Python), `joergsteinkamp/PDSI_for_LPJ-GUESS` (GPL-3, C header), `alexdum/scpdsi`,
`carlosdobler/global_scpdsi_ww`, `BruceCai98/drought-PDSI-county`.

### NCEI public `pdi.f`

NCEI publishes the Fortran program with a drought.gov page
(`https://drought.gov/data-maps-tools/drought-indices-fortran-spi-pdsi`) that states the code
"is not an exact copy of what is run on NCEI's internal servers, but represents general use
version approved for public release" and is furnished "as is". Files:
`https://www1.ncdc.noaa.gov/pub/data/nidis/software/ncei/palmer/{pdi.f,soilcnst.asc,spi.f}`.
This contradicts H4. The `www.ncei.noaa.gov/pub/data/cirs/software/palmer/pdi_v2.f90` URL that a
web search returned gave 404 and was not used. On 2026-12-24 a web archive copy of that file was
run on NCEI's current inputs ([`palmer-matched-inputs.md`](palmer-matched-inputs.md)).

Recipe: `containers/palmer-ncei-pdi/run.sh`, then
`containers/palmer-ncei-pdi/smoke_compare.py <repo> <work-dir>/run` for the table below. The
recipe verifies both checksums, edits only the documented parameter statement (`nendyr=2022`,
`nendmo=12`, `iouteyr=2022`) in a scratch copy, and reads the committed temperature and
precipitation inputs, which are nClimDiv divisional values in inches
(`tests/fixture/palmer/provenance.json`) and degrees F (`tests/test_speibase_reference.py`).
`pdi.f` computes its own Thornthwaite PE from the constants in `soilcnst.asc`, so no PET is
supplied.

Input adaptation: rows 1-58 of `soilcnst.asc` belong to another series whose ids collide with
division ids under Fortran blank-null reads (the row `101 0` reads as 1010), so `pdi.f`, which
takes the first matching row, would give division 1010 an AWC of 6.0 where the fixture has
7.0. The recipe uses rows 59 onward (exactly 344 rows) and `prep.py` asserts that every
division's AWC equals `tests/fixture/palmer_awc.json`.

| Index | vs library fixtures: within 0.05 | vs nClimDiv: within 0.05 | vs nClimDiv: months > 1 of 528,384 |
| --- | --- | --- | --- |
| PDSI | 98.59% | 84.81% | 3,863 |
| Z-Index | 100.0% | 87.26% | 2 |
| PHDI | 98.62% | 82.47% | 2,837 |
| PMDI (WPLM) | 98.27% | 76.77% | 522 |

`pdi.f` writes two decimals, so differences of 0.005 are rounding. The 1.4% of PDSI months
more than 0.05 from the library fixtures is unexplained here; REFIMPL-31 owns the cause.
REFIMPL-48 found it: the table is from a run of all 344 divisions in one `pdi.f` process, in
which a division inherits one array element from the division before it
([`pdi-f-fidelity.md`](pdi-f-fidelity.md) section 4.4, ledger P48-X).

On 2026-12-19, REFIMPL-48 reran the program at commit `5a1e69d0` with one process per division
and no change to `smoke_compare.py`. Both tables compare against the stored `float32` nClimDiv values.
A difference of exactly 0.05 or 1 in the printed decimals can exceed that threshold after storage
(see [`pdi-f-fidelity.md`](pdi-f-fidelity.md) section 4.4).

| Index | Run | vs library fixtures: within 0.05 | vs nClimDiv: within 0.05 | vs nClimDiv: months > 1 of 528,384 |
| --- | --- | --- | --- | --- |
| PDSI | one process | 98.56% | 84.81% | 3,863 |
| PDSI | one process per division | 99.96% | 86.03% | 3,645 |
| Z-Index | one process | 100.0% | 87.26% | 2 |
| Z-Index | one process per division | 100.0% | 87.26% | 2 |
| PHDI | one process | 98.62% | 82.47% | 2,837 |
| PHDI | one process per division | 99.99% | 83.62% | 2,554 |
| PMDI (WPLM) | one process | 98.12% | 76.77% | 522 |
| PMDI (WPLM) | one process per division | 99.84% | 78.15% | 440 |

Run one division per process, 0.04% of PDSI months are more than 0.05 from the library
fixtures, against 1.44% in one process. The one-process rows repeat the first table on the same
day as the per-division rows. Their nClimDiv columns equal the first table's. Their library
column differs from it for PDSI (98.59% there) and PMDI (98.27%), because the library fixtures
were regenerated on 2026-11-22 for the end-of-record changes of ADR-0030 (`1f6fa516`,
`10ae6aa7`), after the first table was made.

The repository does not store the per-division outputs. After `run.sh ... published`, run
this from the repository root. Each run uses a fresh directory under the gitignored `work/`.

```bash
(
  set -eu
  export LC_ALL=C
  W="$PWD/intercomparison/studies/refimpl-46-pdi-fidelity/work"
  run="$W/pdi_f-published/run"
  out=$(mktemp -d "$W/pdi_f-published-per-division.XXXXXX")
  split -l 128 -a 3 "$run/fort.10" "$out/t."
  split -l 128 -a 3 "$run/fort.11" "$out/p."
  for t in "$out"/t.*; do
    part=${t##*.}
    mkdir "$out/$part"
    mv "$t" "$out/$part/fort.10"
    mv "$out/p.$part" "$out/$part/fort.11"
    cp "$run/fort.14" "$out/$part/"
    (cd "$out/$part" && "$run/pdi" > /dev/null)
    for u in 21 22 23 24; do cat "$out/$part/fort.$u" >> "$out/fort.$u"; done
  done
  uv run python -I docs/research/reference-papers/containers/palmer-ncei-pdi/smoke_compare.py . "$out"
)
```

`isolate.py` makes the same per-division runs from the same rows and counts the months that
differ from the one-process run (10,493 PDSI months, `isolation.json`); the concatenated files
above give the same count.

Read this against `docs/algorithm_refs/palmer-provenance.md` D9, which records a different
comparison on the same 344 divisions: the library reproduces a double-precision `pdi.f` build
to within 1.2e-14, and the published single-precision build differs from that build by at most
2.8e-5. This run is not directly comparable, because it patches `pdi.f`'s parameter statement,
restricts `soilcnst.asc` to rows 59 onward, and fixes its own period. Reconciling the 2.8e-5
bound with the 1.4% measured here is REFIMPL-31's. REFIMPL-46 has since run both builds one division per process ([`pdi-f-fidelity.md`](pdi-f-fidelity.md) section 4.4): Z differs by at most 2.8e-5, and the library matches a double-precision `pdi.f` to 5.6e-12 before the flush fixes; D9's 1.2e-14 was not reproduced.

### `JonKing93/pdsi`

Recipe: `containers/palmer-jonking93/run.sh`, then
`containers/palmer-jonking93/summarize.py <repo> <work-dir>/out` for the table below (Octave
9.2.0, image pinned by digest, amd64 under emulation, no network in the container). H1 holds:
`pdsi()` and the upstream
`soilMoisture` and `zPDSI` run under Octave unmodified.

Lineage, read from source: `zPDSI.m` uses the Palmer 1965 constants (0.897, -2.691, 0.5,
1.5, 0.15) with X1/X2/X3 accountings, `probEnd`, and retroactive assignment of X1/X2 over a
spell (`useX1(t-nump...)`, backtracking); `pdsi.m` computes K' = 1.5 log10(w/D) + 0.5 and
K = 17.67 K' / sum(D K'). The README makes no validation claim against NCEI and does not
state a derivation, so independence from `pdi.f` is not established. Its recursion differs from
`pdi.f` in two rules: in a month without an established spell it takes the larger of X1 and X2 in
magnitude (`maxwet`, end of `zPDSI.m`), where `pdi.f` leaves the month open while both are nonzero
and backtracks over the open months when it assigns a value, and it has no counterpart of the test that ends a spell at |X3| <= 0.5. A further difference to carry
into REFIMPL-31: it starts the soil-moisture model by running ten years on calibration-period
monthly means.

Two runs. "Supplied PE" runs the steps of `pdsi.m` in order with the fixture's `pet.npy`
(the division fixtures store no latitude), on all 344 divisions. "As published" calls
`pdsi()` with its own Thornthwaite PE for division 0101 at the latitude implied by
`soilcnst.asc` (-tan(lat) = -0.6899, about 34.6 degrees). Recorded input mismatch: the
as-published call is made in millimetres and degrees C (`jk_run_all.m`, with the temperature
conversion in `prep.py`), while the supplied-PE run stays in inches, so the two runs are not
like-for-like in units.

| Check | Result |
| --- | --- |
| Runs (supplied PE, 344 divisions) | 528,384 of 528,384 months finite |
| Runs (as published, 0101) | 1,536 of 1,536 finite; Z differs from the supplied-PE run by a median 0.0118 |
| Pre-registered NCEI-like signal, 0101, Z vs nClimDiv | median 0.0199 (threshold 0.05): met |
| Z vs nClimDiv, 344 divisions | median of per-division medians 0.0278; 68.7% within 0.05; 803 months > 1 |
| PDSI vs nClimDiv, 344 divisions | 0.0327; 63.6% within 0.05; 10,421 months > 1 |
| PMDI (Xm) vs nClimDiv | 0.0463; 53.1% within 0.05; 1,658 months > 1 |
| PDSI vs library fixtures | 0.0286; 69.9% within 0.05 |

For comparison, the library's own PDSI is 98.6% within 0.05 of the nClimDiv fixture for
division 0101, and the earlier validation map records 86.2% across all divisions. The
disagreement with nClimDiv is larger for this comparator than for the library or for
`pdi.f`; the cause is unexplained here.

### `noaa-nws-cpc/libperl-cpc-palmer` 0.50: does not run as published

Source reading shows the Palmer 1965 K formula (`Climatology.pm:191,206`), X1/X2/X3
accountings with the Palmer constants, and a probability-weighted PMDI with no backtracking
(`get_palmer_pmdi`). Three defects were observed in a scratch probe (Perl 5.34) that is not
kept in the repository, so they cannot be re-run from here:

1. Neither module declares `Exporter` or `@EXPORT_OK`, so the documented
   `use CPC::Palmer qw(get_palmer_accountings ...)` leaves the functions undefined. The
   documentation also names `get_palmer`, which does not exist (`update_palmer` does).
2. `get_k_coeff` dies on any non-trivial input: `Climatology.pm:190` computes `($$P + $$L)`
   where `$P` is an array reference, giving `Not a SCALAR reference` (probably `$$P[$i] +
   $$L[$i]` was meant).
3. In `get_palmer_accountings` the early `&_return_palmer_accountings(...)` calls have no
   `return`, so control falls through. With `Z_INDEX=-7`, `X3=3` (a wet spell that should
   end), the expected result is X2=-2.333, PROB_SPELL_END=1; it returns X2=0,
   PROB_SPELL_END=0.

Running it would need a patched copy, which is a different comparator. Excluded as published.

### `ktripa/scpdsi-tools`

Recipe: `containers/palmer-ktripa/run.sh` (clones the pinned commit; needs numpy and pandas,
which the repository environment supplies). It calls the low-level `scpdsi()` with the
committed monthly precipitation and PET, per-division AWC, and the 1931-1990 calibration
window, so inputs match the Wells-oracle fixtures `tests/fixture/palmer/<div>/sc*.npy`.

Lineage, read from source: K has no 17.67 renormalisation (the Wells form), duration factors
are fitted to the calibration period, and the recursion backtracks (`flush`). It is a Python
reimplementation, not a port of the C++. Corrected 2026-11-30 (REFIMPL-31): this survey first
classed it *Wells-like*. Its spell rules at the pin are not the Wells ones. `_recursion` in
`scpdsi_tools.py` establishes a spell at 1.0 (lines 242 and 244), ends a quiet spell when
`|X3| <= 0.5` (line 220), and abates on a fixed 0.15 (line 222). `drought/_palmer_wells.py` uses
0.5, has no such ending, and abates on half the fitted slope. These are mechanisms E, T, and A of
[`palmer-recursion-divergence.md`](palmer-recursion-divergence.md), on the `pdi.f` side. Its K and
duration factors follow Wells, so under the rubric it is *neither*. It rescales Z by a damped iteration (at most 8
steps) towards calibration-period 2nd and 98th percentiles of -4 and +4 rather than a fixed
number of passes, which REFIMPL-33 should compare with the library's three passes. It is
one month old, single-author, with a synthetic self-check only.

| Check | Result |
| --- | --- |
| Runs, 344 divisions | 528,384 of 528,384 months finite for all four outputs |
| scPDSI vs Wells oracle | median of per-division medians 0.1331; 0.1% within 5e-5; 24.7% within 0.05; 34,988 months > 1 |
| scZ-Index vs Wells oracle | 0.0549; 0.1% within 5e-5; 48.4% within 0.05; 1,116 months > 1 |
| scPHDI vs Wells oracle | 0.1673; 19.7% within 0.05; 40,380 months > 1 |
| scPMDI vs Wells oracle | 0.1795; 17.0% within 0.05; 15,930 months > 1 |

The library matches the same oracle at `atol=5e-5`, so `scpdsi-tools` does not reproduce the
Wells result on identical inputs. Its scZ-Index is off by a median 0.055, but the compared
value is the final self-calibrated Z, rescaled from percentiles of the recursive PDSI, so
this offset does not place the gap before the recursion or rescaling. Locating it would need
the intermediate departures and the unscaled Z compared separately. The cause is unexplained
here.

### Not run

`rpkgs/scPDSI2003`, `dficklin/CAGEO-paper`, the Jacobi tool, and the NDMC C++: see the summary.

## Deviations from the pre-registration

- **H4 was wrong.** NCEI source is public. The Jacobi zip was not found. The authors' original
  Wells C++ was obtained outside the repository and read only, with no licence stated, as
  `docs/algorithm_refs/palmer-provenance.md` records; the NDMC-hosted copy was not found, so
  that part of H4 is partly wrong.
- **H6 not tested.** The `xclim` statement rests on the module-scoped `research-notes.md`
  entry, not on a search of the whole package.
- **H2 and H3 untested.** The Jacobi core was not obtained, and the Ficklin repository
  holds only amended files.
- **H7 not tested.** The search found no Julia Palmer repository. `ktripa/scpdsi-tools` is
  Python, but source reading established its method, not its derivation, so it neither
  confirms nor refutes H7. `JonKing93/pdsi` (MATLAB) and `libperl-cpc-palmer` (Perl) are
  neither derived from `climate_indices` nor from a comparator in the ticket's table, but
  neither is a Python or Julia port, so neither tests H7.
- **Numeric thresholds.** The "NCEI-like" signal was applied to `JonKing93/pdsi` only. The
  pre-registered "Wells-like" signal was written for standard-mode PDSI and does not apply
  to `scpdsi-tools`, which computes scPDSI; it was compared with the Wells-oracle fixtures
  instead, which was not pre-registered.
- **Order of runs.** `scpdsi-tools` was run after the first commit of results, once the
  maintainer approved running it.
- **Additions not pre-registered:** the `pdi.f` run on all 344 divisions (not only 0101), the
  `soilcnst.asc` row restriction, and latitude taken from `soilcnst.asc`.

## Ledger candidates for REFIMPL-24

| Item | Observation | Proposed class |
| --- | --- | --- |
| `JonKing93/pdsi` vs nClimDiv and library | PDSI 63.6% within 0.05, 10,421 months > 1 | Unexplained |
| `pdi.f` public release vs library fixtures | 1.4% of PDSI months more than 0.05 apart | Unexplained; reconcile with `palmer-provenance.md` D9, which bounds the same single-precision comparison at 2.8e-5, before opening (REFIMPL-46, [`pdi-f-fidelity.md`](pdi-f-fidelity.md) section 4.4: the 2.8e-5 bounds Z, not the indices). Explained by REFIMPL-48: the cross-division carry-over of ledger P48-X; 0.04% when `pdi.f` is run one division per process |
| `soilcnst.asc` id collision | Row `101 0` reads as 1010 and is matched first | Defect in comparator (data file); draft upstream note |
| `libperl-cpc-palmer` 0.50 | Three defects above | Defect in comparator; draft upstream report |
| `scpdsi-tools` vs Wells oracle | scPDSI 24.7% within 0.05, 34,988 months > 1; Z-Index median 0.055 off | Unexplained |
| `pdi.f` sync check | `if(iyr.ne.jyr.and.id.ne.jd) STOP` stops only when both differ, probably `.or.`; read from source, not triggered | Defect in comparator (not reproduced) |

## Other public Palmer code

Added for [#2040](https://github.com/monocongo/climate_indices/issues/2040), after the survey. It
records what an outside reader can obtain of other groups' Palmer code, with the evaluated release of
`climate_indices` as the last row for comparison. "Not published" and "no public copy found" describe
what could be read on the date given. They limit what a reader can check, and they are not evidence
of an error. Each row says whether the code was read, run, or only described by its authors.

Naming a group here does not mean that it has reviewed or endorsed the Palmer code of
`climate_indices`. The project began as a fork of code developed by NIDIS and NCEI
([licensing](../../licensing.md)); that is its origin, not an endorsement.

Checked on 2027-01-01, except where a row gives another date.

| Implementation | Version read | What is public | Runs as published | Relation to `climate_indices` |
| --- | --- | --- | --- | --- |
| CarbonPlan `cmip6-downscaling`, [`terraclimate.py`](https://github.com/carbonplan/cmip6-downscaling/blob/ff336c24d77983c3b6e027b6a255fd0c3a4d4262/cmip6_downscaling/disagg/terraclimate.py) | `ff336c24d77983c3b6e027b6a255fd0c3a4d4262`, 2026-06-23 (default branch) | The wrapper `pdsi()`, MIT licence. It puts 10 years of monthly climatology before the record (`pad_years=10`), converts precipitation, PET and AWC from millimeters to inches, replaces precipitation of zero or less by 1e-10 in (`SMALL_PPT`), and limits the PDSI to ±16 | Not run | Calls `climate_indices.palmer.pdsi()`. No version is given ([below](#the-climate_indices-version-behind-the-carbonplan-wrapper)) |
| [`abatz/WATERBALANCE`](https://github.com/abatz/WATERBALANCE/tree/c42dc14d437eab37a6c7f8b5fe983b5c8fa4ca1b), `PDSI/` | `c42dc14d437eab37a6c7f8b5fe983b5c8fa4ca1b`, 2026-12-30 (default branch) | MATLAB code for the PDSI and for a monthly water balance, and a soil file, `terraclimate_awc.nc`. Since this commit, which adds `gettingout.m`, every project function that the PDSI code calls is there. No sample input, README or licence statement | Not in plain Octave. With two missing general functions supplied, its files ran unchanged ([below](#trial-of-calcpdsi)) | None found. The repository does not say which product uses the folder |
| gridMET drought indices (PDSI and Z-Index every 5 days) | Documentation, read 2027-01-01 | The data and a description of the method. We found no public copy of the PDSI code ([pages searched](#search-for-the-gridmet-code)) | Not applicable | None known |
| NCEI [`pdi.f`](https://www.ncei.noaa.gov/pub/data/nidis/software/ncei/palmer/pdi.f) | SHA-256 `e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e`, dated 2013-04-03 | Source, with no licence statement in the file. [drought.gov](https://www.drought.gov/data-maps-tools/drought-indices-fortran-spi-pdsi) says that it is furnished "as is" and "is not an exact copy of what is run on NCEI's internal servers" | Yes, with GNU Fortran, after setting the end of the period in its parameter statement, as its comments direct. We also left out rows 1-58 of its soil file, which belong to another series ([above](#ncei-public-pdif)) | The standard path follows the `pdi.f` lineage. Which version of the file was ported is not confirmed ([provenance](../../algorithm_refs/palmer-provenance.md#statement-for-the-paper)) |
| NCEI `pdi_v2.f90` | SHA-256 `57c4842bd2255b0ef23bdba6c5257b306d8fb536de57388516e4576654c2bef2`, dated 2024-01-22; [web archive copy](http://web.archive.org/web/20250218053536/https://www.ncei.noaa.gov/pub/data/cirs/software/palmer/pdi_v2.f90), read and run 2026-12-24 | Source, with no licence statement in the file. Its control files are not published. NCEI's own address still gave 404 on 2027-01-01 | Not from the published files alone. With control files that we rebuilt, it ran unchanged | A later NCEI program for the same indices. On NCEI's inputs for the full record, 1895 to November 2026, it gives the nClimDiv product within 0.01 in all 544,552 division-months ([record](palmer-matched-inputs.md#44-nceis-programs)). NCEI has not said that it is the operational program |
| Wells et al. (2004) C++, [`scPDSI.zip`](https://greenleaf.unl.edu/downloads/scPDSI.zip) | v2.0 of 2007-05-18; archive SHA-256 `52ceeb4287396e969556548bd8c2c12baa95bf14f80a92e366f6aeaef24e30ba`, confirmed by a new download on 2027-01-01 | Source and manual. We found no licence statement in either. An R port with most of this code is in [`Sibada/scPDSI`](https://github.com/Sibada/scPDSI/tree/10f8c3b20465fca0547f2df60e2759d61d3d66b3/src), `src/`, under GPL-3: about 95% of the lines of its `pdsi.cpp` are also in the archive's `scpdsi.cpp`, ignoring white space | The archive: read, not run. The port: its C++ was run outside this repository for our scPDSI fixtures (`tests/fixture/palmer/provenance.json`) | Context only: the scPDSI is outside the paper's evaluation. The self-calibrating path of releases up to 3.4.1 was written with reference to `Sibada/scPDSI`, a port of this code ([provenance](../../algorithm_refs/palmer-provenance.md#statement-for-the-paper)) |
| `climate_indices` | [3.4.1](https://github.com/monocongo/climate_indices/releases/tag/v3.4.1), commit `e27bcd9a876d152bc6275bd92c6f976d0b40edc4` | Source, tests, releases and these study records | Yes | The evaluated release |

### The `climate_indices` version behind the CarbonPlan wrapper

*Read.* The import and the call are in `terraclimate.py`. `climate_indices` is not in the project's
declared dependencies. We searched every commit of `pyproject.toml`, `setup.py`, `requirements.txt`,
`dev-requirements.txt`, `pixi.lock`, `ci/environment.yaml`, `docs/environment.yml` and
`envs/python-notebook/environment.yml` for `climate_indices` and `climate-indices`, and found neither.
Only `setup.cfg` named it, from 2020-11-11 (`c26ede8`) to 2024-01-31 (`0d8508c`), in a list for
sorting imports that has no versions. The call was added on 2020-11-25 (`ef6c120`) and the limit of
±16 on 2021-04-15 (`0439631`).

*Inferred.* Release 1.0.9 (2020-02-11) was the newest on PyPI during those months; 1.0.10 came on
2021-11-05. The wrapper was therefore probably written against 1.0.9. Nothing in the repository
confirms it, and the version used for any published result is not known.

### Trial of `calcPDSI`

Run on 2027-01-01, outside this repository, to see only whether the code runs and what it needs. Its
values were not compared with anything. The code has no licence statement, so none of it is here; the
recipe below is ours.

- Commit `c42dc14d`; image `gnuoctave/octave@sha256:100d394c57b86469748d26ddafcf73a1074338a66dabcababe2e4e05146772b9`
  (Octave 9.2.0, no packages installed; amd64 under emulation), without network.
- Input: division 0101, 1895 to 2022. The committed `precips.npy` and `pet.npy` are stored in inches
  (`tests/fixture/palmer/provenance.json`) and were multiplied by 25.4 to give millimeters. Capacity of
  25.4 mm in the upper layer and 127 mm in the lower; calibration 1931 to 1990. The array shape and
  the call follow `samplerun.m`.
- **As published, it stops** at line 19 of `calcPDSI.m`: `nansum` is undefined. `nansum` and `nanmean`
  are not part of Octave itself. Octave's message names its `statistics` package.
- **With those two functions supplied by us**, and no change to the repository's files, it finishes
  and returns 1,536 finite PDSI values for 1,536 months. The count shows only that the code ran: it is
  the same if the input is left in inches. Octave warns that in `calcPDSI.m` and `pdsicoeff.m` the
  function name differs from the file name; it uses the file name. It also warns, about 48,000 times,
  of a "Matlab-style short-circuit operation" for the operator `&` in `PDSIr.m` and `gettingout.m`.

To repeat the second run from the root of this repository, set `UP` and `W` to two new directories, as
absolute paths. Without the two functions in `trial.m`, the same commands give the first result.

```bash
git clone https://github.com/abatz/WATERBALANCE.git "$UP"
git -C "$UP" checkout --detach c42dc14d437eab37a6c7f8b5fe983b5c8fa4ca1b
mkdir -p "$W"
uv run python - "$W" <<'EOF'
import sys
import numpy as np
for name in ("precips", "pet"):
    inches = np.load(f"tests/fixture/palmer/0101/{name}.npy")
    np.savetxt(f"{sys.argv[1]}/{name}.txt", inches.reshape(-1, 12) * 25.4, fmt="%.17g")
EOF
cat > "$W/trial.m" <<'EOF'
1;
function y = nansum(x, d)
  x(isnan(x)) = 0;
  y = sum(x, d);
end
function y = nanmean(x, d)
  y = nansum(x, d) ./ sum(~isnan(x), d);
end
addpath("/up/PDSI");
ppt = reshape(load("/w/precips.txt")', 1, 12, 128);
pet = reshape(load("/w/pet.txt")', 1, 12, 128);
PDSI = calcPDSI(pet, ppt, 25.4, 127, 37:96);
printf("%d finite of %d\n", sum(isfinite(PDSI)), numel(PDSI));
EOF
docker run --rm --platform linux/amd64 --network none -v "$UP:/up:ro" -v "$W:/w:ro" \
  gnuoctave/octave@sha256:100d394c57b86469748d26ddafcf73a1074338a66dabcababe2e4e05146772b9 \
  octave-cli /w/trial.m 2> "$W/warnings.txt"
```

MATLAB itself was not tried.

### Search for the gridMET code

Searched on 2027-01-01. None of these pages links to code that computes the gridMET PDSI:

- Climatology Lab: [gridMET](https://www.climatologylab.org/gridmet.html),
  [datasets](https://www.climatologylab.org/datasets.html),
  [products](https://www.climatologylab.org/products.html) and
  [tools](https://www.climatologylab.org/tools.html)
- drought.gov, [U.S. Gridded PDSI from gridMET](https://www.drought.gov/data-maps-tools/us-gridded-palmer-drought-severity-index-pdsi-gridmet)
- Google Earth Engine, [GRIDMET/DROUGHT](https://developers.google.com/earth-engine/datasets/catalog/GRIDMET_DROUGHT)
- the [data directory](https://www.northwestknowledge.net/metdata/data/) and the
  [THREDDS catalog](http://thredds.northwestknowledge.net:8080/thredds/reacch_climate_MET_aggregated_catalog.html)
  at Northwest Knowledge Network, which hold the PDSI and Z-Index data

Three web searches gave no such code in their lists of ten results; the results themselves were not
all opened, and another search engine or date can give other lists:

- `gridMET pentad PDSI source code GitHub`
- `gridMET Palmer Drought Severity Index MATLAB code Abatzoglou`
- `gridMET PDSI calculation Python code 5-day Z-index 0.9828`

The GitHub account `abatz`, whose profile links to the Climatology Lab, has nine public repositories:
`firemodel`, `law-nat_comm`, `law_comm-e-e`, `MATLAB`, `snowmodel`, `VIC` (a fork), `VPD`,
`WATERBALANCE` and `WebInterface`. We searched the file names and contents of every branch of all nine
for "palmer" and "pdsi", ignoring case. Apart from `WATERBALANCE`, only two contain either word:
`WebInterface`, in descriptions and in the display of existing PDSI data, and `VIC`, in the names of
weather stations. Code that uses neither word would have been missed.

The method is described by drought.gov, which bases the 5-day version on Rhee and Carbone (2007, *J.
Climate*, 20(24), 6033-6044): a modified Palmer formula with reference evapotranspiration and
precipitation from gridMET and a STATSGO soil capacity; a Z-Index from blocks of six 5-day periods;
the recursion `X(i) = 0.9828 X(i-1) + Z/3` with Z divided by 6; effective wetness and dryness modified
for the shorter step; and a baseline of 1979 to 2018. The page calls the 5-day PDSI and Z-Index
experimental. We did not read or run the code, so nothing here says how it behaves.
