# Benchmark input tiers

REFIMPL-10, [#1612](https://github.com/monocongo/climate_indices/issues/1612).
Status: proposed, awaiting the maintainer's approval.

Every study names its inputs as `<tier>/<subset>`, for example `T1/precip`.
A study records the checksum of each input it reads.

## Rules for all tiers

- A tier holds inputs only.
  Zero replacement, masking, padding, unit conversion, PET estimation, and accumulation belong to the study configuration, not to the tier.
- A selection rule uses raw inputs and station or cell metadata only.
  No index output takes part in a selection.
- T1, the two T2 subsets, `T3/speibase-divisions`, and T4 have already been used to compute index outputs.
  Their rules keep every series or cell in the declared extent, so they leave nothing to choose.
  `T3/speibase-divisions` is a development subset and does not stand for a global sample.
- A change to a selection rule after its data are acquired needs a dated amendment in this file that states the reason.

| Subset | State | Committed | Acquisition owner |
| --- | --- | --- | --- |
| `T0` | not built | generator only | REFIMPL-11, [#1613](https://github.com/monocongo/climate_indices/issues/1613) |
| `T1/precip`, `T1/pet`, `T1/temp`, `T1/awc` | pinned | yes | this ticket |
| `T1b/stations` | to acquire | decided by licence | follow-up, not yet filed |
| `T2/morocco-chirps3`, `T2/acf-gridmet` | digests recorded, no provenance record | no | follow-up, not yet filed |
| `T3/speibase-divisions` | pinned | yes | existing fixture |
| `T3/global-sample` | to acquire | decided at acquisition | follow-up, not yet filed |
| `T4/nclimgrid` | benchmark retrieval recorded, no provenance record | no | follow-up, not yet filed |

## T0: synthetic series

Series with known distributions, and stress cases.
The generator does not exist yet, so T0 has no files and no checksum.

**Selection rule.** The set is every case and seed that the REFIMPL-11 pre-registration lists.
They are fixed before any comparator runs on them, and no case is dropped after its results are seen.
The C5 stress cases in [`protocol.md`](protocol.md) are the minimum content.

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
A study that uses fewer names the divisions and months, and fixes that list in its pre-registration.

**Regimes.** Mean annual precipitation ranges from 5.2 to 108.8 inches.
Of the 528,384 division-months, 1,617 (0.31%) are zero, in 115 divisions.
Division 0205 has the most, 241.
AWC ranges from 4 to 11 inches.

**Limits.**

- Each series is an area average over a division, not a station or a grid cell, so T1 says little about zero-heavy series.
- T1 has one region, one time step, and one record length.
  Longer accumulation scales come from the same monthly series.
- `T1/temp` uses a legacy object dtype that mixes numbers and strings.
  Read each element as `float(str(value).split()[0])`.
- The sources of `T1/pet` and `T1/temp`, and the retrieval date of all four subsets, were not recorded.
- No script rebuilds T1 from the NCEI files.
  The committed bytes are the input.

The NCEI index values in `tests/fixture/nclimdiv/` and `tests/fixture/ncei_spi/` are provider outputs for the same divisions.
They are comparison targets, not inputs, and each has its own provenance record.
The `pdsi.npy`, `phdi.npy`, `pmdi.npy`, `zindex.npy`, `sc*.npy`, and coefficient arrays beside the T1 inputs are also outputs.

**Verify.**

```bash
uv run pytest tests/test_input_tiers.py
```

Without Python, from the repository root, this prints the tier digest in `provenance.json`:

```bash
git ls-files -- 'tests/fixture/palmer/*/precips.npy' 'tests/fixture/palmer/*/pet.npy' 'tests/fixture/palmer/*/temps.npy' tests/fixture/palmer_awc.json \
  | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256
```

## T1b: long station records

A small set of monthly station records that span regimes which area averages hide.
Nothing is acquired yet.
The licence and the redistribution terms are recorded at acquisition, for each station source.
A series is committed only where those terms allow it.

**Selection rule.**

1. The anchor is De Bilt (KNMI station 260), chosen by name because `spei` and `pyet` examples use KNMI data.
2. The other four stations come from NCEI GHCN-Daily, using `PRCP`, `TMAX`, and `TMIN`.
   A day with a quality flag counts as missing.
   A month is valid with no missing `PRCP` day and at most 3 missing days each of `TMAX` and `TMIN`.
3. A station is eligible when the span from its first to its last valid month is at least 80 years, at least 95% of the months in that span are valid, and each calendar month has at least 27 valid years in 1991-2020.
4. The classes use 1991-2020 valid months.
   Annual precipitation is the sum of the 12 calendar-month means.
   The thresholds are project choices, not a published climate classification.
   They are filled in this order, and a station fills one class only.

   | Class | Condition |
   | --- | --- |
   | arid, zero-heavy | annual precipitation below 250 mm, and at least 25% of months have 0 mm |
   | monsoonal | annual precipitation of at least 500 mm, with at least 80% of it in the warm half-year (April-September north of the equator, October-March south of it) |
   | humid | annual precipitation of at least 1,000 mm, and every calendar-month mean at least 50 mm |
   | high latitude | absolute latitude of at least 60 degrees |

5. In each class, take the station with the most valid months.
   The lowest station ID breaks a tie.
6. If no station is eligible for a class, lower the 80-year span to 60 years, then to 40 years, for that class only, and record the span used.
   If none is eligible at 40 years, report the class as empty.

**Limits.** Five stations show behavior in particular regimes.
They do not estimate how often a behavior occurs.
Station records can contain inhomogeneities, which this rule does not test.

## T2: regional grids

Used, not committed.
Neither subset has a `provenance.json` yet, and the CHIRPS and gridMET terms are recorded at acquisition.

| Subset | Content | Recorded identity |
| --- | --- | --- |
| `T2/morocco-chirps3` | CHIRPS v3 monthly precipitation, mm, January 1981 through December 2024, 165 by 244 cells, from [xclim issue 2091](https://github.com/Ouranosinc/xclim/issues/2091) | file SHA-256 `19e2f96275233cc88030639e641b2fe09d49937f315b5b1a3e97c819f6d28cea` ([`benchmarks/README.md`](../../../benchmarks/README.md)) |
| `T2/acf-gridmet` | gridMET daily precipitation and reference ET on the native 4 km grid, box -85.7, 29.5, -83.3, 35.0 (west, south, east, north), input years 1980-2024, from Earth Engine `IDAHO_EPSCOR/GRIDMET` | `daily_input_sha256` and `daily_revision` in [`pilot-metrics.json`](../earthengine-pilot-results/pilot-metrics.json) |

**Selection rule.** Every cell and every time step in the stated file or box, with missing cells kept.
The box is a rectangle around HUC 0313, not the basin polygon.
The Morocco file is the one with the recorded SHA-256; another extraction is a different subset.

**Limits.**

- The Morocco file is a Google Drive download linked from the xclim issue and can disappear.
  In that file, 59.9% of values are missing (the ocean mask).
- The Earth Engine collection is live, so a later read can differ.
  The digest detects that change but cannot restore the earlier values.
- The [benchmark](../../../benchmarks/README.md) replaces zeros with 0.01 mm and rolls the grid.
  Neither treatment is part of the tier.

## T3: global CRU TS

CRU TS 4.09 monthly precipitation and FAO-56 Penman-Monteith PET, 0.5 degree cells.
The data are under the Open Government Licence v3 (Harris et al. 2020, <https://doi.org/10.1038/s41597-020-0453-3>).

- `T3/speibase-divisions`: the cells in CONUS divisions 0101, 3405, and 0205, January 1901 through December 2024, committed in `tests/fixture/speibase_cru_ts/` with its own `provenance.json`.
  `uv run scripts/prepare_speibase_cru_ts_inputs.py` rebuilds it from about 765 MB of downloads.
  The script also rewrites the fixtures and their measured statistics.
- `T3/global-sample`: to acquire, over the same months.

**Selection rule.** `T3/speibase-divisions` keeps every cell whose center falls in the three divisions.
`T3/global-sample` is a stratified sample:

1. A cell is eligible when all 1,488 months of precipitation and PET are finite and total 1981-2010 PET is above zero.
2. Convert PET from mm per day to mm per month with the number of days in each month.
3. The stratum is the UNEP aridity class of total 1981-2010 precipitation divided by total 1981-2010 PET: hyper-arid below 0.05, arid from 0.05 to below 0.20, semi-arid from 0.20 to below 0.50, dry sub-humid from 0.50 to below 0.65, and humid from 0.65.
4. In each stratum, rank cells by the hexadecimal SHA-256 of the ASCII string `1612:<lat>:<lon>`, using the cell center with two decimals, for example `1612:33.25:-86.75`.
   Longitude runs from -180 to 180.
   Take the first 200, or every cell when the stratum has fewer.

The hash rank is the seed.
It does not depend on a random number generator or its version.

**Limits.**

- Equal counts per stratum over-represent rare classes.
  A global figure needs weights from the eligible cell counts and areas, which the acquisition records for each stratum.
- CRU TS is interpolated from stations.
  Where station support is thin, a cell can carry climatological values, and this rule does not filter such cells.

## T4: nClimGrid CONUS

nClimGrid-Monthly precipitation and mean temperature, January 1981 through December 2024: 469,758 land cells by 528 months.
Used, not committed.
The acquisition facts and notices are in [`nclimgrid-acquisition-and-redistribution.md`](../nclimgrid-acquisition-and-redistribution.md).
NCEI appends to and revises these files, so a retrieval is pinned by its digest.

| File | Recorded identity |
| --- | --- |
| `nclimgrid_prcp.nc`, as downloaded | SHA-256 `85118392e6be2321b76472631290916d45e81865866ee0d950fb1ad9b14b9c44`, with the endpoint and retrieval time in [`nclimgrid_fixture_provenance.txt`](../../../benchmarks/results/nclimgrid_fixture_provenance.txt) |
| `nclimgrid_tavg.nc` | temperature SHA-256 in [`rust_vs_python_nclimgrid.txt`](../../../benchmarks/results/rust_vs_python_nclimgrid.txt); its endpoint and retrieval time are not recorded there |

**Selection rule.** Every cell that is finite in the first precipitation time step, 1981-01, and all 528 months.
There is no spatial sample.

**Limits.**

- The prepared file in the [benchmark recipe](../../../benchmarks/README.md) (`benchmarks/cli_multiprocessing.py prepare`) also replaces zeros with 0.01 mm.
  That file is a benchmark input, not the tier.
- A cell that is missing in 1981-01 and finite later is dropped.
- The recorded bytes can be unobtainable after NCEI revises the object.
- The grid has no published soil constants, so a Palmer study on it must choose an AWC source.
