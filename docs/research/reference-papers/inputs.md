# Benchmark input tiers

REFIMPL-10, [#1612](https://github.com/monocongo/climate_indices/issues/1612).
Status: [approved by the maintainer](https://github.com/monocongo/climate_indices/pull/1724) on 2026-11-30.
The approval covers the thresholds in the `T1b` and `T3` selection rules and the `T3` sample design.
A change to one of them needs a dated amendment.
This version pins `T0`, `T1`, `T1b`, `T2`, `T3/global-sample` and `T4`.
It fixes the rules for the other tiers, whose preparation scripts and provenance records are still open.

Every study names its inputs as `<tier>/<subset>`, for example `T1/precip`.
A study records the checksum of each input it reads.

## Rules for all tiers

- A tier holds inputs only.
  Zero replacement, masking, padding, unit conversion, PET estimation, and accumulation belong to the study configuration, not to the tier.
  A step that a tier's own rule states, such as the T1b monthly construction, is part of that tier.
- A selection rule uses raw inputs and station or cell metadata only.
  No index output takes part in a selection.
- T1, the two T2 subsets, `T3/speibase-divisions`, and T4 have already been used to compute index outputs.
  Their rules keep every series or cell in the declared extent, so they leave nothing to choose.
  `T3/speibase-divisions` is a development subset and does not stand for a global sample.
- A change to a selection rule after its data are acquired needs a dated amendment in this file that states the reason.
- A recorded digest detects an accidental change.
  It is not tamper evidence: a commit that changes the inputs and their recorded digests together passes every check.

| Subset | State | Committed | Acquisition owner |
| --- | --- | --- | --- |
| `T0` | pinned | generator, grid, and manifest; no arrays | REFIMPL-11, [#1613](https://github.com/monocongo/climate_indices/issues/1613) |
| `T1/precip`, `T1/pet`, `T1/temp`, `T1/awc` | pinned | yes | this ticket |
| `T1b/stations` | pinned | yes | [#1718](https://github.com/monocongo/climate_indices/issues/1718) |
| `T2/morocco-chirps3`, `T2/acf-gridmet` | pinned by one digest each, with provenance records | records only; the data are not committed | [#1719](https://github.com/monocongo/climate_indices/issues/1719) |
| `T3/speibase-divisions` | pinned | yes | existing fixture |
| `T3/global-sample` | pinned by raw-file digests and a tier content digest | records and cell list only; the data are not committed | [#1720](https://github.com/monocongo/climate_indices/issues/1720) |
| `T4/nclimgrid` | pinned by raw-file digests and a tier content digest | records only; the data are not committed | [#1721](https://github.com/monocongo/climate_indices/issues/1721) |
| `T1b/era5-pm` | pinned by raw-file digests and a tier content digest | records only; the tier file is not committed, see [ERA5 meteorology](#era5-meteorology-t1bera5-pm-and-t3era5-pm) | [#1723](https://github.com/monocongo/climate_indices/issues/1723) |
| `T3/era5-pm` | pinned by raw-file digests and a tier content digest | records only; the data are not committed | [#1723](https://github.com/monocongo/climate_indices/issues/1723) |

## T0: synthetic series

Series with known distributions, and stress cases.
[`intercomparison/synthetic.py`](../../../intercomparison/synthetic.py) generates them from [`grid.json`](../../../intercomparison/inputs/t0/grid.json).
The arrays are not committed.
[`manifest.json`](../../../intercomparison/inputs/t0/manifest.json) records each case, the SHA-256 of its bytes, and the oracle baseline of each truth case.
[`provenance.json`](../../../intercomparison/inputs/t0/provenance.json) pins `grid.json`.

**Selection rule.** The set is every case and seed in the parameter grid and case manifest that REFIMPL-11 commits.
They are committed before any comparator runs on them, and each study cites that commit in its pre-registration.
A case added or removed later is a dated amendment, and no case is dropped because of its results.
The C5 stress cases in [`protocol.md`](protocol.md) and the stress cases listed in [#1613](https://github.com/monocongo/climate_indices/issues/1613) are the minimum content.

**Regimes.** Each family has a base case: moderate shape, no zeros, 50 years, calibration over the full record, and no seasonal cycle.
The other cases change one of these at a time.

| Factor | Values | Families |
| --- | --- | --- |
| Shape | skewed, moderate, near-normal | all |
| Probability of zero | 0, 0.1, 0.5, 0.9 | gamma, Pearson III, lognormal (precipitation) |
| Record length | 20, 30, 50, 100 years | all |
| Calibration Period | full record, or the first 30 of 50 years | all |
| Seasonal cycle of the scale | none, or an amplitude of 0.5 | all |

This is 49 truth cases of 100 replicates each, not the full factorial, and 19 stress cases.
Log-logistic and GEV are water-balance families: they take both signs and have no probability of zero.
The lognormal family is the misspecification case.
It is mismatched only for a configuration that fits another family: xclim offers `dist='lognorm'`, so a misspecification run must not select it.
The seed is 1613, and replicate `k` draws from stream 4 with key `k`, as [`protocol.md`](protocol.md) fixes.
Cases therefore share their random numbers, so summaries across cases are not independent.

**Bytes.** SciPy's quantile and distribution functions differ in the last bits between macOS arm64 and Linux x86_64.
The generator rounds each value to 6 decimals, computes the truth from the rounded value, and rounds the truth to 8 decimals.
With this, every digest matched on both platforms, with NumPy 2.4.6 and SciPy 1.17.1, and with NumPy 2.5.5 and SciPy 1.18.1.
Another library version could move a value across a rounding boundary, and the digest test would fail.

**Oracle baseline.** The oracle knows the family and fits each calendar month by maximum likelihood on the calibration years.
It starts at the true parameters.
SciPy's default start does not reach a maximum for the shifted log-logistic: its likelihood stays below that of the truth.
A month with fewer than 4 non-zero values is not fitted.
Water-balance values have no zeros, so negative values count toward that minimum.
The baseline is the median and the 2.5th and 97.5th percentiles across replicates, rounded to six significant digits.
It depends on the optimizer, so it has no byte-level guarantee.
Each case's `counts` are totals over the 100 replicates.
The `n_months_*` counts are month fits, 12 per replicate and 1,200 per case: not fitted (`n_months_unfitted`), raised (`n_months_fit_failed`), and irregular (`n_months_irregular`).
The other counts are individual values.
`n_index_infinite` is the part of `n_index_not_finite` that is infinite, where a scored value is outside the fitted support or its probability rounds to 0 or 1.
Infinite values are left out of the error measures, so RMSE and maximum absolute error understate the error, and bias omits these misses.
Read the baseline with these limits:

- A fit is irregular when its shape lets the three-parameter likelihood grow without bound: Pearson III with a skew of magnitude 2 or more, log-logistic with `c` below 1, or GEV with SciPy's `c` above 1.
  The fitted support bound can then collapse onto the most extreme calibration value.
  In the Pearson III fits that were checked, every irregular fit had its bound there.
  These fits stay in the baseline, so a case with many of them does not show the error of an efficient estimator, and its maximum error can be several index units.
  Irregular fits occur in `pearson3-base`, `pearson3-seasonal`, `pearson3-shape-skewed`, every Pearson III `p0` case, `pearson3-years-20`, `pearson3-years-30`, `pearson3-short-calibration`, `fisk-years-20`, and `genextreme-years-20`.
  They are most frequent in `pearson3-shape-skewed`, whose true gamma shape is 1, and `pearson3-p0-0.9`.
  A study that uses one of these baselines reports the count.
- A change that the fit absorbs leaves the oracle error about the same; the differences come from the rounding and the optimizer.
  This holds for the lognormal shape cases, and for the `seasonal` cases of every family, because the oracle fits each calendar month.
  The `seasonal` cases can show an implementation that pools calendar months.

**Calibration Period fields.** A truth case gives `calibration_years` as year offsets from the start of the record, counted from zero, with the end excluded: `[0, 30]` is the first 30 years.
A stress case gives `calibration` as calendar years with both ends included: `[1961, 1970]` is ten years.

**Stress cases.** Each case has an input and an `affected_mask`, the positions on which a robustness outcome is judged.
The mask assumes the accumulation in the case's `scale`.
REFIMPL-22 ([#1624](https://github.com/monocongo/climate_indices/issues/1624)) pre-registers `expected` and `tolerance` before it runs a comparator.

**Limits.** Synthetic series test behavior against a known truth, not agreement on observed climate.

## T1: CONUS climate divisions

344 divisions, monthly, January 1895 through December 2022 (1,536 months).
The record is [`intercomparison/inputs/t1/provenance.json`](../../../intercomparison/inputs/t1/provenance.json).
Per-subset digests are in [`checksums.json`](../../../intercomparison/inputs/t1/checksums.json).

| Subset | Files under `tests/fixture/` | Unit |
| --- | --- | --- |
| `T1/precip` | `palmer/<division>/precips.npy` | inches per month |
| `T1/pet` | `palmer/<division>/pet.npy` | inches per month |
| `T1/temp` | `palmer/<division>/temps.npy` | degrees Fahrenheit |
| `T1/awc` | `palmer_awc.json` | inches |

**Selection rule.** All 344 divisions and all 1,536 months.
A study that uses fewer states a rule that uses raw inputs or metadata only, with a seed if it samples.
It records `n_units` and the reason, as the Sample rule in [`protocol.md`](protocol.md) requires, and any earlier look at T1 outputs.

**Regimes.** Mean annual precipitation ranges from 5.2 to 108.8 inches.
Of the 528,384 division-months, 1,617 (0.31%) are zero, in 115 divisions.
Division 0205 has the most, 241.
AWC ranges from 4 to 11 inches.

**Limits.**

- Each series is an area average over a division, not a station or a grid cell, so T1 says little about zero-heavy series.
- T1 has one region, one time step, and one record length.
  Longer accumulation timescales come from the same monthly series.
- `T1/temp` uses a legacy object dtype that mixes numbers and strings.
  Read each element as `float(str(value).split()[0])`.
- Version 1.0.1 of T1 corrects `T1/temp` ([#1722](https://github.com/monocongo/climate_indices/issues/1722)).
  Compared with NCEI `climdiv-tmpcdv-v1.0.0-20261105` (SHA-256 `89e86ca6...`), 47 values at or below -10.0 °F had lost their minus sign: 35 in January and 12 in February, in divisions 2101-2103, 2403, 2406, and 3201-3209.
  Twelve January 1936 strings also ended in a stray ` -`, the February sign split off in parsing.
  Version 1.0.0 had the digests `bacdcd59...` (`T1/temp`) and `3de80dbd...` (tier), recorded in the repository history for any result computed from it.
  No value changed except those 47 and the 12 strings.
  Another 2,691 of 528,384 values differ from the NCEI file by up to 2.2 °F (2,392 of them in 2022), which looks like later NCEI revisions, so `T1/temp` is not the current NCEI series.
  Thornthwaite PE is zero at or below 32 °F, and every corrected value is a winter value far below it either way, so `T1/pet` and the Palmer inputs are not affected by the sign.
- [`palmer-provenance.md`](../../algorithm_refs/palmer-provenance.md) records `T1/pet` as equal to the single-precision Thornthwaite PE of NCEI `pdi.f`.
  A study of PET methods does not treat it as method-free input.
- The run that produced `T1/pet`, the source of `T1/temp`, and the retrieval date of all four subsets were not recorded.
- No script rebuilds T1 from the NCEI files.
  The committed bytes are the input.

The NCEI index values in `tests/fixture/nclimdiv/` and `tests/fixture/ncei_spi/` are provider outputs for the same divisions.
They are comparison targets, not inputs, and each has its own provenance record.
The `pdsi.npy`, `phdi.npy`, `pmdi.npy`, `zindex.npy`, `sc*.npy`, and coefficient arrays beside the T1 inputs are also outputs.

**Verify.**

```bash
uv run pytest tests/test_input_tiers.py
```

Without Python, from the repository root, this prints the tier digest in `provenance.json`.
It reads the working tree, as the test does, so check that it lists 1,033 paths before hashing:

```bash
FILES=$( { find tests/fixture/palmer -mindepth 2 -maxdepth 2 \( -name precips.npy -o -name pet.npy -o -name temps.npy \) -print
  echo tests/fixture/palmer_awc.json
} | LC_ALL=C sort )
echo "$FILES" | wc -l                          # must print 1033
echo "$FILES" | xargs shasum -a 256 | shasum -a 256
```

`sha256sum` prints the same listing, so either tool gives the recorded value.
An empty listing still hashes, so the line count is the check that the paths are right.

## T1b: long station records

A small set of monthly station records that span regimes which area averages hide.
The licence and the redistribution terms are recorded at acquisition, for each station source.
A series is committed where those terms allow it, or where the maintainer decides to commit it and the gap in the terms is recorded under **Terms.**

**Selection rule.**

1. All counts use data through December 2024.
   The acquisition records the source version, retrieval date, and a SHA-256 for each file, and commits the selected station IDs.
   A later retrieval does not select again.
2. The anchor is De Bilt, chosen by name because `spei` and `pyet` examples use KNMI data.
   It is the KNMI daily station file for station 260 (`etmgeg_260`), variables `RH`, `TN`, and `TX`, in tenths of mm and of degrees Celsius.
   An `RH` of -1 is a trace and counts as 0, and a blank value is missing.
   It follows the month rule in step 4.
   It need not match the series in either package's examples.
   De Bilt is always included and does not compete in the classes.
3. The other four stations, one per class in steps 5 to 8, are drawn from every station in the retrieved NCEI GHCN-Daily station list, worldwide, excluding De Bilt (WMO 06260).
   They use `PRCP`, `TMAX`, and `TMIN`, in tenths of mm and of degrees Celsius.
   An absent value, -9999, or a value with a quality flag is missing.
   So is `PRCP` with measurement flag `P` (missing presumed zero); a trace (flag `T`) counts as 0.
4. A month is valid with no missing precipitation day and at most 3 missing days each of maximum and minimum temperature.
   Monthly precipitation is the sum of the daily values.
   Monthly maximum and minimum temperature are the means of their available days, and mean temperature is the average of those two means.
   Every variable of an invalid month is missing.
   Monthly series are stored in mm and degrees Celsius, and this monthly construction is part of the tier.
5. A station is eligible when the span from its first to its last valid month, counting both, is at least 960 months (80 years), at least 95% of the months in that span are valid, and each calendar month has at least 27 valid years in 1991-2020.
6. The classes use 1991-2020 valid months and the station's listed latitude; latitude 0 counts as north.
   Annual precipitation is the sum of the 12 calendar-month means.
   The thresholds are project choices, not a published climate classification.
   Each eligible station belongs to the first class, in this order, whose condition it meets.

   | Class | Condition |
   | --- | --- |
   | arid, zero-heavy | annual precipitation below 250 mm, and at least 25% of months have 0 mm |
   | monsoonal | annual precipitation of at least 500 mm, with at least 80% of it in the warm half-year (April-September north of the equator, October-March south of it) |
   | humid | annual precipitation of at least 1,000 mm, and every calendar-month mean at least 50 mm |
   | high latitude | absolute latitude of at least 60 degrees |

7. In each class, take the station with the most valid months in its whole record through December 2024.
   The lowest station ID breaks a tie.
8. If no station is eligible for a class, lower the 960-month span to 720, then to 480 months, for that class only, and record the span used.
   If none is eligible at 480 months, report the class as empty.

**Limits.** Up to five stations show behavior in particular regimes.
They do not estimate how often a behavior occurs.
The rule selects only precipitation and temperature. The De Bilt field `RH` measures daily precipitation, not relative humidity.
`T1b` does not supply the full Penman-Monteith inputs for [#1623](https://github.com/monocongo/climate_indices/issues/1623).
The subset [`T1b/era5-pm`](#era5-meteorology-t1bera5-pm-and-t3era5-pm) ([#1723](https://github.com/monocongo/climate_indices/issues/1723)) supplies radiation, humidity, pressure, and wind.
Station records can contain inhomogeneities, which this rule does not test.

**Acquired.** GHCN-Daily 3.35-upd-2026120218 and the KNMI file, retrieved 2026-12-04 (UTC).
[`selection.json`](../../../intercomparison/inputs/t1b/selection.json) records the selected stations,
[`sources.json`](../../../intercomparison/inputs/t1b/sources.json) the size, SHA-256 and retrieval time of each raw file,
and [`provenance.json`](../../../intercomparison/inputs/t1b/provenance.json) the tier digest, citations and terms.
Every class was filled at the 960-month span.

| Class | Station | First to last valid month | Valid months | Eligible stations |
| --- | --- | --- | --- | --- |
| anchor | De Bilt, KNMI 260 (`KNMI260`) | 1906-01 to 2024-12 | 1,427 | not in a class |
| arid, zero-heavy | Bakersfield AP, `USW00023155` | 1937-10 to 2024-12 | 1,045 | 3 |
| monsoonal | Blagovescensk, `RSM00031510` | 1914-01 to 2019-06 | 1,256 | 6 |
| humid | Sydney (Observatory Hill), `ASN00066062` | 1859-01 to 2020-08 | 1,917 | 67 |
| high latitude | Harnosand, `SW000002361` | 1882-01 to 2024-12 | 1,707 | 21 |

The series are committed in [`inputs/t1b/series/`](../../../intercomparison/inputs/t1b/series/), one CSV per station,
with empty fields for an invalid month.

**Terms.** The maintainer decided at acquisition to commit all five series.
The series are monthly aggregates of the daily files, not original NOAA or KNMI data, and neither institute endorses them.

- GHCN-Daily: no redistribution clause was found in the NCEI metadata record (`gov.noaa.ncdc:C00861`) or in `readme.txt`.
  The CC0-1.0 statement of the NOAA Open Data Dissemination registry covers its own copy, which was not the copy retrieved.
  Cite Menne et al. (2012), [doi:10.1175/JTECH-D-11-00103.1](https://doi.org/10.1175/JTECH-D-11-00103.1),
  and the dataset, [doi:10.7289/V5D21VHZ](https://doi.org/10.7289/V5D21VHZ).
- KNMI: the [KNMI copyright page](https://www.knmi.nl/copyright) places website content under CC0 unless stated otherwise
  and asks for the attribution "bron: KNMI". No licence naming `etmgeg_260` was found.
  KNMI states that the daily series are inhomogeneous and not suitable for trend analysis.

**Rebuild.** The script docstring gives the downloads.
Set `DATA_DIR` to the download directory.
NCEI and KNMI replace their files in place, so a later download may not reproduce the digest;
the committed series are then the pinned copy.

```bash
uv run python intercomparison/t1b_stations.py prepare --ghcnd "$DATA_DIR/ghcnd_all.tar.gz" --knmi "$DATA_DIR/etmgeg_260.zip"
```

This checks the rebuilt series against the tier digest. It does not check the raw download digests in `sources.json`.
To check a retained download against that file, run `shasum -a 256` on the raw file and compare the recorded digest.
To write the series too, add `--out "$DATA_DIR/series"`; that path must not exist.
Wait for `prepare` to succeed before using the output directory. An abrupt stop can leave an incomplete directory.

**Verify.** Run this command with only the five pinned CSV files in `series/`.
It prints the tier digest, `9410e7347c2827a6b266197a2a7d830156a7ef99834d1a59340747f7d15bea1a`:

```bash
(
  cd intercomparison/inputs/t1b/series || exit
  export LC_ALL=C
  shasum -a 256 *.csv | shasum -a 256
)
```

## T2: regional grids

Used, not committed.
Each subset has a provenance record with its source, terms, citation and one digest: [`morocco-chirps3/provenance.json`](../../../intercomparison/inputs/t2/morocco-chirps3/provenance.json) and [`acf-gridmet/provenance.json`](../../../intercomparison/inputs/t2/acf-gridmet/provenance.json).
[`t2_regional.py`](../../../intercomparison/t2_regional.py) checks a copy against them.
The initial digests come from the benchmark and the pilot. The selection rule below is unchanged.
The records quote the terms: CHIRPS3 is licensed CC BY 4.0, and the Earth Engine catalog describes gridMET as public domain.

| Subset | Content | Recorded identity |
| --- | --- | --- |
| `T2/morocco-chirps3` | CHIRPS v3 monthly precipitation, mm, January 1981 through December 2024, 165 by 244 cells, from [xclim issue 2091](https://github.com/Ouranosinc/xclim/issues/2091) | file SHA-256 `19e2f96275233cc88030639e641b2fe09d49937f315b5b1a3e97c819f6d28cea` ([`benchmarks/README.md`](../../../benchmarks/README.md)) |
| `T2/acf-gridmet` | calendar-month sums, mm, of daily gridMET precipitation (`pr`), grass reference ET (`eto`), and alfalfa reference ET (`etr`) from Earth Engine `IDAHO_EPSCOR/GRIDMET`, 1980-2024, on the native 4 km grid, box -85.7, 29.5, -83.3, 35.0 (west, south, east, north) | values digest `acbafbb5b9e6174a7c0c10bae0d0dc9f20e0eeb37ce9ce70c4e4b85e808ead4e` |

The first gridMET digest comes from `daily_input_sha256` in [`pilot-metrics.json`](../earthengine-pilot-results/pilot-metrics.json).
The [pilot script](../../../scripts/earthengine_climate_engine_pilot.py) uses `input_checksum()` to hash the monthly arrays, not the daily arrays.

**Obtain and verify.**

Run these commands from the repository root.
The Morocco file is about 33 MB. The command stores it in `DATA_DIR` outside the checkout.
The gridMET read is about 48 MB. The provider stores it in the git-ignored `intercomparison/cache/earthengine/` directory.

```bash
DATA_DIR=$(mktemp -d "$HOME/t2-regional.XXXXXX")
curl -fL --max-filesize 40000000 --max-time 600 \
  "https://drive.usercontent.google.com/download?id=1Px9dOCoqY7Ro-22Nl4pPKUOpJEb7AHsD&export=download&confirm=t" \
  -o "${DATA_DIR:?mktemp failed}/mar_cli_chirps3_month1_1981_2024c.nc" &&
  uv run python intercomparison/t2_regional.py verify --chirps "${DATA_DIR:?mktemp failed}/mar_cli_chirps3_month1_1981_2024c.nc"
```

`verify --chirps` hashes the file and compares it with `checksum_sha256` in `morocco-chirps3/provenance.json`.
If Google Drive serves a page instead of the file, or the file has changed, the digest differs.

If you do not have a cached read of the pilot box, `verify --gridmet` needs Earth Engine access.
Set `EE_PROJECT` to a Google Cloud project that is registered for Earth Engine.
Authenticate once with `uv run --extra earthengine earthengine authenticate`.

```bash
uv run --extra earthengine python intercomparison/t2_regional.py verify --gridmet
```

It reads the pilot box through `providers.read_gridmet_inputs` and compares the values digest with `acf-gridmet/provenance.json`.
It prints the asset revision, as it was when the read was made, and does not compare it.
The revision moved from 2026-11-11 (the revision the pilot recorded) to 2026-12-03 (the revision at its reproduction) while the values did not change, so a new revision is not evidence of a change.
If the provider finds a cache file, it checks the file's integrity and does not contact Earth Engine.
The verifier still compares the cached values digest with the provenance record.
To check the live collection, move that cache file aside first.
Both commands exit 1 on a mismatch.
Only a `MISMATCH` line means one: any other failure, such as missing Earth Engine access, a cache file that `providers` rejects, or an unreadable record, prints an error and also exits non-zero.

**When Earth Engine no longer matches.**
A read whose values digest differs from the record is not `T2/acf-gridmet`: `verify --gridmet` exits 1, and no study may use that read as the subset.
Results already computed keep the recorded digest and stay valid for the bytes they used.
To adopt a new read, add a dated amendment to this file with the reason, the earlier digest, and the new digest.
In the same commit, update the table above and `checksum_sha256` in the provenance record.
Keep the earlier digest in the amendment so readers can identify inputs used in earlier results.
Earth Engine cannot restore the earlier values, so the earlier subset exists only where a copy that matches its digest is kept (see Durable copies).

**Durable copies.**
Neither subset is committed.
Both are candidate items for the reproducibility archive of [#1641](https://github.com/monocongo/climate_indices/issues/1641), where the terms allow it.
CHIRPS3 is licensed CC BY 4.0.
The Morocco file is a World Bank extract whose own terms were not found, and its metadata names no licence.
Confirm those terms, and credit the extraction and the NCO changes, before archiving it.
The Earth Engine catalog describes gridMET as public domain.
No copy has been published.
Until one is, the Morocco subset is the Google Drive file, and `T2/acf-gridmet` is the Earth Engine collection plus any cached read whose digest matches.

**Selection rule.** Every time step, with missing cells kept.
`T2/morocco-chirps3` is every cell of the file.
`T2/acf-gridmet` is every cell of the smallest native-pixel-aligned window that covers the box (`crop_grid_to_bbox` in the pilot script), so edge cells can extend outside it.
The box is a rectangle around HUC 0313, not the basin polygon.
The Morocco file is the one with the recorded SHA-256; another extraction is a different subset.

**Regimes.** The Morocco grid is the zero-heavy case: 1,428,447 of its values are zero, 16.8% of the values that are not missing.
The gridMET box is a humid region.

**Limits.**

- A study that needs gridMET cells sampled across CONUS regimes, as [#1622](https://github.com/monocongo/climate_indices/issues/1622) does, has no subset here.
- The Morocco file is a Google Drive download linked from the xclim issue and can disappear (see Durable copies).
  In that file, 59.9% of values are missing. Some inland cells have no data.
- The Earth Engine collection is live, so a later read can differ.
  The digest detects that change but cannot restore the earlier values (see When Earth Engine no longer matches).
- The [benchmark](../../../benchmarks/README.md) replaces zeros with 0.01 mm and rolls the grid.
  Neither treatment is part of the tier.

## T3: global CRU TS

CRU TS 4.09 monthly precipitation and FAO-56 Penman-Monteith PET, 0.5 degree cells.
The data are under the Open Government Licence v3 (Harris et al. 2020, <https://doi.org/10.1038/s41597-020-0453-3>).

- `T3/speibase-divisions`: the cells in CONUS divisions 0101, 3405, and 0205, January 1901 through December 2024, committed in `tests/fixture/speibase_cru_ts/` with its own `provenance.json`.
  `uv run scripts/prepare_speibase_cru_ts_inputs.py` rebuilds it from about 765 MB of downloads.
  The script also rewrites the fixtures and their measured statistics.
- `T3/global-sample`: a sample of cells from the global grid, over the same months, listed under **Acquired** below.

**Regimes.** The three divisions are humid (0101), subhumid (3405), and arid (0205).
The global sample covers the five aridity strata below.

**Selection rule.** `T3/speibase-divisions` keeps every cell whose center falls in the three divisions.
`T3/global-sample` is a stratified sample:

1. A cell is eligible when all 1,488 months of precipitation and PET are finite and total 1981-2010 PET is above zero.
2. For stratification only, multiply PET in mm per day by the number of days in each month, leap years included.
   The stored subset keeps the distributed units.
3. The stratum applies the UNEP (1992) aridity thresholds to total 1981-2010 precipitation divided by total 1981-2010 PET.
   The UNEP atlas used Thornthwaite PET and this rule uses Penman-Monteith PET, so these are not the published UNEP classes.
   The strata are hyper-arid below 0.05, arid from 0.05 to below 0.20, semi-arid from 0.20 to below 0.50, dry sub-humid from 0.50 to below 0.65, and humid from 0.65.
4. In each stratum, sort cells in ascending order of the lowercase hexadecimal SHA-256 of the ASCII string `1612:<lat>:<lon>`, using the cell center with two decimals, for example `1612:33.25:-86.75`.
   Longitude runs from -180 to 180.
   Take the first 200, or every cell when the stratum has fewer.

The hash rank is the seed.
It does not depend on a random number generator or its version.

**Limits.**

- Equal counts per stratum over-represent rare classes.
  A global figure needs weights from the eligible cell counts and areas, which the acquisition records for each stratum.
- `T3` holds precipitation and computed PET, not the meteorology behind that PET.
  It cannot serve a study in which each package computes its own PET, such as experiment (b) of [#1621](https://github.com/monocongo/climate_indices/issues/1621) or the Penman-Monteith comparison of [#1623](https://github.com/monocongo/climate_indices/issues/1623).
  The subset [`T3/era5-pm`](#era5-meteorology-t1bera5-pm-and-t3era5-pm) ([#1723](https://github.com/monocongo/climate_indices/issues/1723)) supplies the missing Penman-Monteith inputs for the same cells.
- CRU TS is interpolated from stations.
  Where station support is thin, a cell can carry climatological values, and this rule does not filter such cells.
  The distributed `pre` file also holds a station count (`stn`) for each cell and month, which the tier does not store.

**Acquired.** `T3/global-sample`: CRU TS 4.09 (run 2503051245), retrieved 2026-12-05 (UTC).
[`selection.json`](../../../intercomparison/inputs/t3/selection.json) records the selected cells in rank order and each stratum's eligible cell count and area,
[`sources.json`](../../../intercomparison/inputs/t3/sources.json) the size, SHA-256 and retrieval time of each raw file,
and [`provenance.json`](../../../intercomparison/inputs/t3/provenance.json) the tier content digest, citation and terms.
CRU asks for the attribution "Climatic Research Unit (University of East Anglia) and Met Office".
66,501 cells are eligible, all between 55.75 S and 83.75 N, and every stratum filled its 200 cells.

| Stratum | Eligible cells | Eligible area, million km² | Selected cells |
| --- | --- | --- | --- |
| hyper-arid | 4,364 | 11.57 | 200 |
| arid | 7,156 | 18.55 | 200 |
| semi-arid | 9,768 | 23.04 | 200 |
| dry sub-humid | 5,344 | 10.85 | 200 |
| humid | 39,869 | 80.25 | 200 |

An area is the sum of whole 0.5 degree cells on a sphere of radius 6371.0088 km.
A coastal cell counts in full, so an area is not a land area.
13 of the 200 hyper-arid cells lie north of 80 N in Greenland.
CRU TS 4.09 gives them 1.2 to 4.3 mm of precipitation a year in 1981-2010, against 121 to 218 mm of PET.
The rule keeps them; a study of that stratum should check them.

| File | Raw SHA-256 (`.gz`) |
| --- | --- |
| `cru_ts4.09.1901.2024.pre.dat.nc.gz` (692,801,358 bytes) | `2b0a8dc6a2969c28de8bfa89cfc569d12c706db7417b686837d7dc7c09b70aa5` |
| `cru_ts4.09.1901.2024.pet.dat.nc.gz` (72,360,844 bytes) | `068563688aa559a41ca923ea1769795221bbb750085b743cab243ac6934d8b77` |

**Committed.** Decided by the maintainer on 2026-12-04: the records and the cell list are committed, and the arrays are not.
The Open Government Licence v3 would permit committing them.
The tier content digest is `8472cd2edd3d1be834fd59f2213c034515a8cc9cc057bf72af3f0689b4d52ffb`;
[`t3_global_sample.py`](../../../intercomparison/t3_global_sample.py) defines it.

**Rebuild.** The two downloads are about 765 MB and expand to 7.7 GB, and `prepare` needs about 7 GB of memory.
Set `DATA_DIR` to a directory outside the repository.

```bash
B=https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.09/cruts.2503051245.v4.09
(
  cd "${DATA_DIR:?set DATA_DIR to a directory outside the repository}" || exit
  curl --fail-early -fR -O "$B/pre/cru_ts4.09.1901.2024.pre.dat.nc.gz" -O "$B/pet/cru_ts4.09.1901.2024.pet.dat.nc.gz" || exit
  printf '%s  %s\n' 2b0a8dc6a2969c28de8bfa89cfc569d12c706db7417b686837d7dc7c09b70aa5 cru_ts4.09.1901.2024.pre.dat.nc.gz 068563688aa559a41ca923ea1769795221bbb750085b743cab243ac6934d8b77 cru_ts4.09.1901.2024.pet.dat.nc.gz | shasum -a 256 -c || exit
  gunzip -k cru_ts4.09.1901.2024.pre.dat.nc.gz cru_ts4.09.1901.2024.pet.dat.nc.gz
) &&
uv run python intercomparison/t3_global_sample.py prepare --pre "$DATA_DIR/cru_ts4.09.1901.2024.pre.dat.nc" --pet "$DATA_DIR/cru_ts4.09.1901.2024.pet.dat.nc"
```

The `shasum` line checks the two downloads against the digests in `sources.json` before `gunzip` expands them.
If you reuse existing NetCDF files, check their SHA-256 digests against `decompressed_sha256` in `sources.json` before running `prepare`.
`prepare` checks the selection against `selection.json` and verifies the tier content digest, not the source file digests.
To save the tier, add `--out "$DATA_DIR/tier.nc"` (about 12 MB; the path must not exist, and its filesystem must support hard links).
If CRU stops serving these files, only a retained copy can rebuild the tier.

## T4: nClimGrid CONUS

nClimGrid-Monthly precipitation and mean temperature, January 1981 through December 2024: 469,758 land cells by 528 months.
Used, not committed.
The acquisition facts and notices are in [`nclimgrid-acquisition-and-redistribution.md`](../nclimgrid-acquisition-and-redistribution.md).
NCEI appends to and revises these files in place, and the bucket is unversioned, so a raw-file digest pins one retrieval that can stop being obtainable.
The tier is therefore identified by a content digest as well.
[`provenance.json`](../../../intercomparison/inputs/t4/provenance.json) records it as `checksum_sha256`, and [`sources.json`](../../../intercomparison/inputs/t4/sources.json) records each raw file's endpoint, retrieval time and its basis, size, SHA-256 and S3 CRC32.

| File | Pinned retrieval | Raw SHA-256 |
| --- | --- | --- |
| `nclimgrid_prcp.nc` | 2026-09-22T21:24:54Z (S3 `Date` header); 1,796,927,222 bytes; 1895-01 to 2026-08 | `85118392e6be2321b76472631290916d45e81865866ee0d950fb1ad9b14b9c44` |
| `nclimgrid_tavg.nc` | 2026-10-04T03:33:56Z (browser quarantine stamp of the local copy); 1,524,227,199 bytes; 1895-01 to 2026-08 | `2a737e46bc08967912a320a0bcdd7a4c7fcb9d1ac1371e7fb321d9f0aa8b4d00` |

The tier content digest is `b8f5cad31c4ea3578bdd70d0cf53b7e04183a01a4eb346ef709e52a79c4433ce`.
It is the SHA-256 of the window's time, latitude and longitude coordinates, then `prcp` and `tavg` as little-endian float32 over (time, lat, lon).
The digest uses one canonical NaN for masked and non-finite values.
It does not depend on months outside 1981-2024 or on a NetCDF's chunking and compression.
It hashes decoded values, so a copy that stores the coordinates at another precision, or `-0.0` where another has `0.0`, has a different digest.

**Obtain and verify.**

Run these commands from the repository root.
The downloads use about 3.3 GB of disk space outside the repository.

```bash
BASE=https://noaa-nclimgrid-monthly-pds.s3.amazonaws.com
DATA_DIR=$(mktemp -d "$HOME/nclimgrid-t4.XXXXXX") || exit
curl -fsSI -H 'x-amz-checksum-mode: ENABLED' "$BASE/nclimgrid_prcp.nc"
curl -f "$BASE/nclimgrid_prcp.nc" -o "$DATA_DIR/nclimgrid_prcp.nc"
curl -f "$BASE/nclimgrid_tavg.nc" -o "$DATA_DIR/nclimgrid_tavg.nc"
uv run python intercomparison/t4_nclimgrid.py verify --prcp "$DATA_DIR/nclimgrid_prcp.nc" --tavg "$DATA_DIR/nclimgrid_tavg.nc"
uv run python intercomparison/t4_nclimgrid.py prepare --prcp "$DATA_DIR/nclimgrid_prcp.nc" --tavg "$DATA_DIR/nclimgrid_tavg.nc"
```

`verify` checks each file against the recorded retrievals in `sources.json`.
A new download can pass if it matches a recorded retrieval.
If `verify` reports a mismatch, use `prepare` to check the tier content.
`prepare` checks the grid shape and requires the source units `millimeter` and `degree_Celsius`.
It applies the selection rule below, prints the land-cell and zero counts, and compares the content digest with `provenance.json`.
Both commands exit 1 on a mismatch.
`prepare` neither replaces zeros nor converts units.
To save the tier, add `--out "$DATA_DIR/tier.nc"` to the `prepare` command.
The output filesystem must support hard links and have about 3.5 GB of free space.
`prepare` publishes the completed file only if the digest matches and the path does not exist.
If a forced stop leaves a `.t4-*` directory, remove that run's directory after the process stops.

**Revisions.**
Both pinned objects have been replaced on the endpoint (`nclimgrid_prcp.nc`: live Last-Modified 2026-11-10; `nclimgrid_tavg.nc`: replaced before the 2026-11-12 retrieval of its later copy, while its live Last-Modified is 2026-11-14), so the pinned bytes cannot be downloaded again.
The replacements append two months, 2026-09 and 2026-10 (1582 instead of 1580).
On 2026-12-02 the pinned copies and the local 2026-11 copies gave the same content digest for 1981-2024.
The live objects matched the 2026-11 copies in size and CRC32.
The check did not verify the SHA-256 of the live objects.
On 2026-12-12 NOAA replaced both objects again (`nclimgrid_prcp.nc`: 1,800,318,261 bytes, ETag `e60d702d93352c2156ac2b7fa10c7415`, Last-Modified 2026-12-12 00:43 GMT; `nclimgrid_tavg.nc`: 1,527,014,887 bytes, ETag `44bcd6343c002218f83b1a1de7b64889`, Last-Modified 2026-12-12 00:43 GMT; read by HEAD request on 2026-12-20), so the 2026-11 copies can no longer be downloaded either. Whether the replacements still give the tier content digest has not been checked.
A download is accepted as the tier when `prepare` reports a matching content digest, whatever its raw digest.
If a later revision changes the content digest, use a retained copy that still matches it.
[#1641](https://github.com/monocongo/climate_indices/issues/1641) tracks archiving the pinned bytes.
Changing the tier to use revised data requires a dated amendment in this file.
Retrieval times for the 2026-11 copies and the live-object headers are in `sources.json`.

**Regimes.** The full CONUS land grid.
In the benchmark's 1981-2024 preparation, and in `prepare`, 2,291,008 land-cell months (0.92%) have zero precipitation.

**Selection rule.** Every cell that is finite in the first precipitation time step, 1981-01, and all 528 months.
Temperature uses the same cells.
There is no spatial sample.

**Limits.**

- The prepared file in the [benchmark recipe](../../../benchmarks/README.md) (`benchmarks/cli_multiprocessing.py prepare`) also replaces zeros with 0.01 mm.
  That file is a benchmark input, not the tier.
- A cell that is missing in 1981-01 and finite later is dropped.
- The pinned bytes are already unobtainable from the endpoint (see Revisions).
- The grid has no published soil constants, so a Palmer study on it must choose an AWC source.

## ERA5 meteorology: `T1b/era5-pm` and `T3/era5-pm`

REFIMPL-10 follow-up, [#1723](https://github.com/monocongo/climate_indices/issues/1723).
Status: rule proposed 2026-12-09 and amended 2026-12-10, awaiting the maintainer's approval with this change. `T1b/era5-pm` was retrieved on 2026-12-10 and `T3/era5-pm` from 2026-12-10 to 2026-12-11 (see **Acquired** and the amendment below); both are pinned by a tier content digest, and only the records are committed.
The rule was committed before any request was made and amended once after the first retrieval (see **Amendment** below); no PET or index was computed from these inputs before that amendment.
`T1b` holds precipitation and temperature, and `T3` holds precipitation and computed PET.
Neither holds the radiation, humidity, pressure, and wind that FAO-56 Penman-Monteith needs.
The consumers are [#1623](https://github.com/monocongo/climate_indices/issues/1623), experiment (b) of [#1621](https://github.com/monocongo/climate_indices/issues/1621), and [#1634](https://github.com/monocongo/climate_indices/issues/1634) where its inputs allow.
Both subsets use the locations that the `T1b` and `T3` rules already fixed, so nothing here changes either rule.

**Sources considered.** Read on 2026-12-09.

| Source | What it provides | Checked | Decision |
| --- | --- | --- | --- |
| ERA5 hourly time series (CDS `reanalysis-era5-single-levels-timeseries`) | Hourly, 1940 to present, 0.25 degree atmospheric grid; a request for a point returns the nearest grid point. 23 variables, among them 2 m temperature, 2 m dewpoint, surface pressure, 10 m u and v wind, and surface solar radiation downwards. No wind speed, no daily maximum or minimum temperature. CC-BY-4.0 | dataset page, catalogue record, and request form | chosen |
| ERA5 monthly means (CDS) | Monthly averages of hourly fields, 1940 to present | overview page and the start of the request form; the variable list was not read in full | not used: a monthly mean of the u and v components cannot give a mean wind speed, and no daily extremes are built |
| CRU TS 4.09 (the source of `T3`) | Variables `pre`, `tmp`, `tmx`, `tmn`, `dtr`, `vap`, `cld`, `wet`, `frs`, `pet`; no wind series. Its PET uses a Penman-Monteith formula | CRU data page (v4.10 listing) and the Harris et al. (2020) text; the wind input and the radiation derivation were not found | not used: its PET cannot be rebuilt from published inputs |
| KNMI `etmgeg_260` | De Bilt only. Daily global radiation `Q` (J/cm2), mean wind speed `FG` (0.1 m/s), mean relative humidity `UG` (%), `TN`, `TX`, and sea-level (not station) pressure `PG` | the file header | not used as the tier: one station |
| NASA POWER | not confirmed: the page text read gave no start year, native grid, parameter names, or terms | methodology pages only | not used |

CONUS gridMET and station soil water capacity belong to [#1622](https://github.com/monocongo/climate_indices/issues/1622) and [#1634](https://github.com/monocongo/climate_indices/issues/1634).

**Locations.**

- `T1b/era5-pm`: the five stations of `T1b/stations`.
  The four GHCN-Daily stations use the latitude and longitude in [`selection.json`](../../../intercomparison/inputs/t1b/selection.json).
  De Bilt has none there, so it is requested at 52.10 N, 5.18 E.
  Those coordinates come from memory, not from a KNMI source.
  Any point in the grid cell centred on 52.00 N, 5.25 E returns the same node.
- `T3/era5-pm`: the 1,000 cells of `T3/global-sample`, at their centres.
  Every centre is on a 0.25 degree node of the ERA5 grid.

ERA5 returns the nearest node to each requested point, and the acquisition records the node's latitude and longitude.
The node, not the requested point, is the location of the series.

**Selection rule.** Every location above, and no other.
The extent is the whole of each location's series, so there is nothing to choose and no output takes part in a choice.

**Construction.** This is the tier's own step, as the monthly construction is for `T1b`.

1. Request hourly UTC data from 1940-01-01 00:00 through 2025-01-02 23:00 for `2m_temperature`, `2m_dewpoint_temperature`, `surface_pressure`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, and `surface_solar_radiation_downwards`.
2. A day is a local mean solar day.
   The offset from UTC is `floor(lon / 15 + 0.5)` hours, from the node's longitude.
   A UTC day would split the afternoon maximum at Bakersfield (offset -8 h), where UTC midnight is 16:00 local time.
   Local day *d* holds the hourly stamps 00:00 to 23:00 local time of *d* for the instantaneous variables.
   ERA5 accumulates radiation over the hour that ends at the stamp, so it holds the stamps 01:00 local time of *d* to 00:00 of *d* + 1.
3. Daily values:

   | Name | Definition | Unit |
   | --- | --- | --- |
   | `tmax`, `tmin` | maximum, minimum of the 24 hourly 2 m temperatures | K |
   | `d2m` | mean of the 24 hourly 2 m dewpoints | K |
   | `sp` | mean of the 24 hourly surface pressures | Pa |
   | `ws10` | mean of the 24 hourly values of the square root of u squared plus v squared, at 10 m | m s-1 |
   | `ssrd` | sum of the 24 hourly accumulations | J m-2 |

   Means add the 24 values in time order in float64 and divide by 24.
   Each value is stored as float32.
4. The days are the local dates 1940-01-03 through 2024-12-31 at every location.
   1940-01-01 is incomplete east of Greenwich, and ERA5 has no radiation accumulation for that UTC day, so a local day east of 22.5 E needs it on 1940-01-02.
   Both days are dropped everywhere.
   A missing hour or a value that is not finite in a local day stops the construction with an error, and nothing is filled.
   Hours outside the local days are not read.
5. Units stay as distributed.
   The conversion to degrees Celsius, the 10 m to 2 m wind adjustment, vapour pressures, and net radiation belong to the study configuration.

**Limits.**

- ERA5 is a reanalysis, not an observation.
  A series is the value at the nearest 0.25 degree node, a cell about 28 km tall.
  A coastal station such as Sydney or Harnosand can have a node that is part sea, and a `T3` cell is a 0.5 degree mean in CRU TS.
- The daily maximum and minimum are taken from hourly values, so they understate a thermometer's.
- `sp` is the pressure at the height of the ERA5 surface, not at a station's elevation.
  The request form offers no surface geopotential, so the tier holds no model height.
- The wind is at 10 m.
- The observations that ERA5 assimilates change over time, so a trend or a step in a series is not necessarily climate.
- CRU TS computes the `T3` PET from its own inputs.
  A difference between `T3` PET and a PET computed from these inputs is not a difference between implementations, and #1623 must not read it as one.
- `ssrd` is all-sky downward shortwave radiation.
  The albedo and the longwave terms belong to the study.
  It has a few hourly values just below zero (six at De Bilt, none below -6 J m-2, against a maximum of 3.2 MJ m-2).
  The tier keeps them as distributed; clipping belongs to the study.
- No `T1` division series, no CONUS gridMET sample, and no station soil water capacity.

**Terms.** The dataset page, its catalogue record and its licence file state CC-BY-4.0.
Downloading needs a CDS account that has accepted the licence, and the CDS terms say that the registration, and the licence accepted under it, apply only to the named holder.
The pages read gave no attribution wording and no statement on sharing derived files in a public repository, so what is committed is set under **Committed** below.
Cite Hersbach et al. (2020), [doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803), and the dataset, [doi:10.24381/1cf1ad76](https://doi.org/10.24381/1cf1ad76).
The series are values computed from the hourly data, not Copernicus's original files.

**Amendment, 2026-12-10.** The first retrieval, De Bilt (`KNMI260`), showed that `ssrd` is not finite for the 24 hours of 1940-01-01 and for no other hour; the other five variables are finite throughout.
The rule had started every series on 1940-01-02, whose radiation window reaches back into 1940-01-01 at the locations east of 22.5 E, such as Blagovescensk and Sydney.
The first day is now 1940-01-03.
No PET or index had been computed from these inputs, and nothing else in the rule changed.
That retrieval also confirmed, from the first and last non-zero `ssrd` stamps on the solstices at De Bilt, that ERA5 accumulates radiation over the hour that ends at the stamp: 04:00 to 20:00 UTC on 2018-06-21 and 08:00 to 16:00 UTC on 2003-12-21.

**Clarification, 2026-12-11.** Step 4 says that hours outside the local days are not read.
Their values are not read, but their stamps are: the build also stops if the hourly stamps are not consecutive anywhere in the series, because the position of each local day is counted from the first stamp.
No output changes.

**Acquired.** `T1b/era5-pm`, retrieved 2026-12-10 (UTC) with `cdsapi` 0.7.7, one request for each station and the whole period.
Each answer is a zip of one NetCDF and is 23,896,568 bytes.
[`sources.json`](../../../intercomparison/inputs/era5_pm/t1b/sources.json) records the node, size, SHA-256 and retrieval time of each,
and [`provenance.json`](../../../intercomparison/inputs/era5_pm/t1b/provenance.json) the tier content digest, citation and terms.
The tier content digest is `90e4abb9cc1c97d5c7ac70da9b62d487da5637cbf3988510e06945154c2ea0d6`; [`era5_pm.py`](../../../intercomparison/era5_pm.py) defines it.
Over the 31,045 days the tier is 5 locations by 6 variables, 4.0 MB as a NetCDF.

| Station | Requested (latitude, longitude) | ERA5 node (latitude, longitude) | Raw SHA-256 |
| --- | --- | --- | --- |
| `KNMI260` | 52.1, 5.18 | 52.0, 5.25 | `b08725ee4721cb483515e5615116bd83be1169e0b0bf236dc69c8c1bc1f7bd3c` |
| `USW00023155` | 35.4342, -119.0553 | 35.5, -119.0 | `6be06295f174bfd3e8b1692cadd8971cd832b8fde8afedc9ca05e53ba7a43ff7` |
| `RSM00031510` | 50.25, 127.5 | 50.25, 127.5 | `4592d08695bbb7a3760e3b8bc42adff2af1536510c406ac20ce6573f611df520` |
| `ASN00066062` | -33.8607, 151.205 | -33.75, 151.25 | `bfbc8c604175e4de5ef6ee57851dc393c0f05af7a61ac8d4a9b2d296322316a3` |
| `SW000002361` | 62.6331, 17.9331 | 62.75, 18.0 | `bcaefcd242b451c3c15e356a75f77a0f1cf53121eca9e88f69af370a85dcb317` |

The first retrieval, De Bilt, found that `ssrd` was missing for 1940-01-01 (see the amendment).
Over 1940 to 2024 the mean daily range, `tmax` minus `tmin`, is 6.6 K at the De Bilt node, 11.9 K at Bakersfield, 10.6 K at Blagovescensk, 6.0 K at Harnosand and 4.6 K at Sydney.
The Sydney node also has the strongest mean wind, 5.0 m/s.
That is consistent with a node over or beside the sea, and the rule keeps it.

**Acquired, `T3/era5-pm`.** Retrieved from 2026-12-10 to 2026-12-11 (UTC) with `cdsapi` 0.7.7, one sequential request for each of the 1,000 cell centres and the whole period.
Each answer is a zip of one NetCDF and is 23,896,568 bytes, 23.9 GB in all.
Every node equals its cell centre, so no cell has a node beside its request.
[`sources.json`](../../../intercomparison/inputs/era5_pm/t3/sources.json) keeps one SHA-256 for each file, in the order of [`selection.json`](../../../intercomparison/inputs/t3/selection.json), and the request and the first and last retrieval times;
it has no size or node for each file, because every size is the same and every node is the cell centre.
[`provenance.json`](../../../intercomparison/inputs/era5_pm/t3/provenance.json) holds the tier content digest, citation and terms.
The tier content digest is `f9d77b89ea6daaf5ed8653a1d67f96db994094a0ede3a51dad13f5da877bb424`; [`era5_pm.py`](../../../intercomparison/era5_pm.py) defines it.
It was the same over two runs, and `prepare` exits 0 against the committed record.
Reading all 1,005 retrieved files, the 5 of `T1b` and the 1,000 of `T3`, on 2026-12-11 found that each holds 745,176 hourly stamps from 1940-01-01 00:00 through 2025-01-02 23:00 UTC, that `ssrd` is not finite for exactly the 24 hours of 1940-01-01 and nowhere else, and that the other five variables are finite throughout.
Over the 31,045 days the tier is 1,000 locations by 6 variables, 745 MB as a NetCDF.

One cell, `-33.25:25.75`, could not be downloaded from the request at its centre.
CDS reported the job as successful, and the object store then refused the cached result with `AccessDenied`, on 2026-12-10 and again on 2026-12-11.
The file was retrieved with the same request at latitude -33.26, whose nearest node is the same, -33.25, 25.75.
`sources.json` records this under `deviations`.

**Rebuild.** It needs a CDS account that has accepted the ERA5 licence, and credentials in `~/.cdsapirc`.
Set `DATA_DIR` to a directory outside the repository.
Five answers are about 120 MB.

```bash
uv run --with cdsapi==0.7.7 python intercomparison/era5_pm.py fetch --subset t1b --out "${DATA_DIR:?set DATA_DIR to a directory outside the repository}"
uv run python intercomparison/era5_pm.py prepare --subset t1b --raw "$DATA_DIR"
```

`prepare` checks each node against its request and each unit against the rule, prints the nodes and the content digest, and exits 1 if the digest differs from `provenance.json`.
To save the tier, add `--out "$DATA_DIR/tier.nc"`; to write the file records, add `--record "$DATA_DIR/sources.json"`.
Neither path may exist.
If C3S reissues the data, a later retrieval can differ, and only the retained files rebuild the tier.
The committed `sources.json` files are not the output of `--record`: they add the endpoint, client and request by hand, and the `T3` file condenses the per-file records into one size, one hash for each cell, and the first and last retrieval times.

**Rebuild, `T3/era5-pm`.** It needs the same account and credentials.
The 1,000 requests are sequential, because CDS rejects parallel requests to this dataset, and took 30 to 40 seconds each, about 10 hours of requests.
The raw directory needs 24 GB.

```bash
uv run --with cdsapi==0.7.7 python intercomparison/era5_pm.py fetch --subset t3 --out "${DATA_DIR:?set DATA_DIR to a directory outside the repository}"
uv run python intercomparison/era5_pm.py prepare --subset t3 --raw "$DATA_DIR"
```

`fetch` stops at the first request that fails, and a rerun continues from the files already kept.
`prepare` keeps the whole tier in memory, about 0.75 GB as float32, when it is given `--out`.
`fetch` requests `-33.25:25.75` at latitude -33.26, as the retained file was, because the request at its centre can meet the refused result described above; `prepare` still checks that its node is the cell centre.

**Committed.** Decided by the maintainer on 2026-12-10: for both subsets the records are committed and the tier files are not, as for `T2`, `T3/global-sample` and `T4`.
The tier files are archive candidates for [#1641](https://github.com/monocongo/climate_indices/issues/1641).
