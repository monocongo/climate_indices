# The standard Palmer path on NCEI's own inputs

**Ticket:** [#1644](https://github.com/monocongo/climate_indices/issues/1644) (Paper B), for [#1626](https://github.com/monocongo/climate_indices/issues/1626). Follows the registered comparison of REFIMPL-31 ([`palmer-comparison.md`](palmer-comparison.md)) and changes none of its results or verdicts.
**Status:** post hoc. The 2026-12-23 audit of the paper had already compared the library with the files used here, so the outcome was known when the rule was written. The rule, the digests and the code were committed before the recorded runs, and every result is reported.
**Runs:** 2026-12-24, clean tree, macOS 27.3.1 arm64, Python 3.14.7, NumPy 2.4.6, GNU Fortran 16.2.0. Each record names its commit.

| Study | Code | Record |
| --- | --- | --- |
| Library on NCEI's inputs | `intercomparison/studies/palmer-matched-inputs/matched.py` | `results/matched.json` |
| NCEI's two programs on the same inputs | `ncei_programs.py` | `results/ncei-programs.json` |
| Calibration period alone | `calibration.py` | `results/calibration.json` |
| Causes of the `JonKing93/pdsi` difference | `intercomparison/studies/palmer-jonking93-variants/variants.py` | `results/variants.json` |

## 1. Question and answer

**Question.** The registered comparison gives the library inputs that differ from the ones behind nClimDiv: PE from heat-index constants dated 1998, and a record that stops in December 2022. How much of the difference from the product comes from those inputs?

**Answer.** All of it. Given NCEI's inputs, the library gives the product's PDSI, PHDI, PMDI and Z-Index within 0.0051, the rounding of the published values, in all 528,384 division-months of 1895-2022. To November 2026 (544,552 months) 137 PDSI and 3 PHDI months differ, all in the last 24 months of the record, and PMDI and Z differ in none.

**What it is not.** It is not independent validation: the library follows NCEI's public program, and the PE agrees with NCEI's by construction. It tests the water balance, the weighting and the recursion *given NCEI's inputs*.

## 2. Rule

1. Constants: NCEI's `soilconstdiv.` (listed 2024-01-22), whole and unedited. No other constants are tried.
2. PE: the formula of NCEI's `pdi_v2.f90`, with Gregorian leap years, stored without rounding in its own file. `tests/fixture/palmer/*/pet.npy` is not changed.
3. Temperature, precipitation and the four indices: the nClimDiv files stamped 2026-12-07, January 1895 to November 2026. Calibration period 1931-1990.
4. Three periods: 1895-2022, as in the paper; the whole record; the whole record without its last 24 months.
5. The result is reported whatever it is.

A month agrees when the library is within 0.0051 of the product: half of the last published decimal, with an allowance for the binary representation of a two-decimal value.

## 3. Sources

| File | Date | SHA-256 | Manifest id |
| --- | --- | --- | --- |
| `soilconstdiv.` | 2024-01-22 | `3dfbb275…` | `ncei-soilconstdiv-2024` |
| `soilcnst.asc` (only for the rows with the 1998 constants) | 1998-01-12 | `40fc3a55…` | `ncei-soilcnst-asc` |
| `tmpcdv`, `pcpndv`, `pdsidv`, `phdidv`, `pmdidv`, `zndxdv` | 2026-12-07 | in `INPUTS` of `matched.py` | `ncei-nclimdiv-20261207` |
| `pdi_v2.f90` | 2024-01-22 | `57c4842b…` | `ncei-pdi-v2` |
| `pdi.f` | 2013-04-03 | `e0c58ccb…` | `ncei-pdi-f` |

None is stored in the repository. The live nClimDiv files change every month and the directory that listed `pdi_v2.f90` now returns 404, so the scripts take a directory (`--inputs`) and refuse a file with another digest. The nClimDiv files are public domain and belong in the reproducibility bundle ([#1641](https://github.com/monocongo/climate_indices/issues/1641)). No licence statement was found for the constants files and the two programs, so the bundle gives their addresses and digests, as the [inventory](reproducibility.md#artifact-inventory) does.

## 4. Results

### 4.1 From the registered inputs to NCEI's

PDSI, 1895-2022. Each row adds one change to the row above.

| Inputs | Months over 0.05 | Months over 1 | Largest difference | Median division MAE |
| --- | --- | --- | --- | --- |
| Registered: 1998 constants, record to December 2022 | 72,674 | 3,536 | 7.63 | 0.033 |
| 2024 constants | 904 | 524 | 6.02 | 0.0030 |
| and the 2026 temperature and precipitation | 606 | 509 | 6.02 | 0.0026 |
| and the record to December 2023 | 8 | 8 | 4.04 | 0.0025 |
| and the record to November 2026 | 0 | 0 | 0.0050 | 0.0025 |

- The constants alone remove 98.8% of the months over 0.05. The registered comparison left the source of its difference open; the constants are most of it.
- The record end matters because the indices of months still undecided when a record ends depend on later data. The product had those data, and the registered inputs did not.
- The first row reproduces the registered comparison: 86.2% of months within 0.05, a pooled median of 0.0127, a largest difference of 7.6.
- Before 2021 no month differs by more than 0.05 once the constants and the revised series are NCEI's.
- Agreement means within 0.0051. In 36 PDSI, 43 PHDI, 51 PMDI and 28 Z months of 1895-2022 the difference is more than half a hundredth, by at most 0.000005: the library's value lies just past a rounding boundary and rounds to the next hundredth.
- The rows with the 1998 constants keep `pdi.f`'s Julian leap rule for February 1900, because that is how the registered PE was made.

### 4.2 After 2022

The library and the product differ in 137 PDSI months of 50 divisions (largest 5.36) and 3 PHDI months (largest 0.39). NCEI's program overwrites some resolved months at the end of a record with the discarded value of the established spell; the library does not, by decision ([ADR-0030](../../adr/0030-palmer-end-of-record-flush.md)). The product's PMDI follows the library's rule in every month.

These values are temporary. With the inputs held fixed, NCEI's later program was run on a record cut in December 2022 and on the whole record. On the cut record it differs from the library in 185 PDSI months (49 divisions, up to 3.70) and 20 PHDI months. On the whole record every one of them is within 0.01 of the library's value on the cut record, and none keeps the overwritten one.

### 4.3 Which rules the product follows

The published Z-Index has two decimals, so a recursion fed with it cannot match exactly; a month agrees here within 0.025.

- The `pdi.f` recursion on the published Z gives the published PDSI in 99.7% of months, the Wells recursion in 94.6%.
- Where the two recursions differ on NCEI's inputs (33,635 months), the product is nearer the `pdi.f` recursion in 96.6%, and is within 0.0051 of it in all.
- Keeping the dry candidate X2 at zero when X1 establishes a spell, or recomputing it, changes the PDSI by more than 0.005 in 181 months. The product is within 0.0051 of the first in 181 and of the second in 10, so 171 of them separate the two rules.

### 4.4 NCEI's programs

- **`pdi_v2.f90`**, compiled unchanged, gives the product within 0.01 in all 544,552 months for the four indices. Its control files are not public and were rebuilt from the statements that read them. Reversing the order of the divisions changes no output: line 273, inside the loop over divisions, sets `PPR`, `PX1`, `PX2` and `PX3` to zero, which `pdi.f` does not do. It is numerically equivalent to the operational processing for these divisions. NCEI has not said that it is the operational program.
- **`pdi.f`** with the 2024 constants: in the 10,488 PDSI months of 1895-2022 where one process for all divisions and one process per division differ, the product has the per-division value in all and the one-process value in none. The product does not show the carry-over between divisions ([`pdi-f-fidelity.md`](pdi-f-fidelity.md#44-the-two-pdif-builds-and-the-many-division-process)).

### 4.5 The calibration period alone

The gridded demonstration ([`gridded-palmer-conus.md`](gridded-palmer-conus.md)) calibrates on 1981-2024 and differs from nClimDiv by a median of 0.55 PDSI units. `calibration.py` runs the library on the divisions with NCEI's inputs and changes only the calibration period to 1981-2024. The months compared are those of the grid, 1981-2022.

- The mean difference per division follows the grid's: r = 0.996, slope 1.00 across 344 divisions. The median absolute mean difference is 0.49 against the grid's 0.48, and 0.04 is left after subtracting it.
- The largest mean differences fall in the same divisions of South Dakota, North Dakota, Nebraska and Minnesota.
- The median of the divisions' median absolute differences is 0.37 against the grid's 0.55. The calibration period accounts for the bias of the grid, not for all of its month-to-month difference.

### 4.6 `JonKing93/pdsi`

Three rules of the package differ from the library's. Each variant removes one, and the one-run variant also the start-up; PDSI against the library on the registered inputs:

| Variant | Own recursion: median MAE | Library recursion: median MAE | Largest difference (library recursion) |
| --- | --- | --- | --- |
| As published | 0.083 | 0.055 | 38.3 |
| Loss from the under layer floored at zero, as its soil-moisture change is | 0.055 | 0.025 | 8.2 |
| Demand-to-supply ratio per calendar month, not one per site | 0.065 | 0.037 | 38.1 |
| Calibration years taken from one continuous run | 0.074 | 0.048 | 38.3 |
| All three | 0.030 | 0.000 | 3.7 |

The one-run variant also starts with the soil full, in place of the package's ten-year spin-up on mean climate, so its row does not separate the two. With all three and the library's recursion the typical difference vanishes, but 3,170 months (0.6%) still differ by more than 0.05. Those were not traced. On NCEI's inputs its PDSI falls in the product's category in 93.5% of months in the median division as published and in 97.4% with all three.

## 5. What this does not show

- That NCEI runs `pdi_v2.f90`, or either program, in production.
- That Palmer's method is right, or that the inputs are.
- Anything about duration factors other than Palmer's, or about divisions outside the 344.
- When or why NCEI changed the constants. No NCEI document found dates the change or states the base period.

## 6. Rerun on v3.4.1, 2026-12-26

Amendment of 2026-12-26. The four studies were run again at the release tag `v3.4.1` (`e27bcd9a876d152bc6275bd92c6f976d0b40edc4`), with a clean tree, on the platform and compiler named at the top. Each record differs from the one above in two fields, the commit and the digest of `uv.lock`, so every number in this report stands. For 1895-2022 no month of the four indices differs from the product by more than 0.0051. To November 2026, 137 PDSI and 3 PHDI months differ.

The inputs are the same archived files, with the digests of section 3: the nClimDiv files stamped 2026-12-07, and the constants files and programs. NCEI's `procdate.txt` still gave that date on the day of the rerun. NCEI replaces the nClimDiv files every month, and this study stays on this release.

The rerun shows that a released version gives the recorded numbers. It adds no evidence about the agreement itself. The new records are beside the originals, with `-v3.4.1` in their names; the paper reads the originals. The commands are in the [command sheet](reproducibility.md#all-palmer-studies-at-one-release-tag).
