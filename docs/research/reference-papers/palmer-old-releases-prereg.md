# Pre-registration: the standard Palmer indices of three earlier releases

Issue: [#2047](https://github.com/monocongo/climate_indices/issues/2047). The notice to users ([#2039](https://github.com/monocongo/climate_indices/issues/2039)) promises this comparison.
Protocol: [`protocol.md`](protocol.md) version 1.1.0.
Tag: `prereg/2047-1`, on commit `212069dc`, 2027-01-01.
**Status: registered.** The text above the [amendments](#amendments) is that of the tag, except this status and the tag line.

The maintainer of `climate_indices` wrote the protocol and runs the study.

## Question

How far do the PDSI, PHDI, PMDI and Z-Index of releases 1.0.13, 2.4.0 and 3.2.0 differ from those of release 3.4.1 on the same inputs? How far does the unit error of the 1.x command line move them?

The study measures differences and names known faults. A difference does not show that 3.4.1 is right. The evidence for 3.4.1 is its comparison with NCEI's product.

## What was already known

This pre-registration is not blind.

| Known | Source |
| --- | --- |
| Release 1.0.9 was run once, for the notice: `pdsi()` returned 1,524 months for 1,536. No other release before 3.0.0 was run, and no values were compared | #2039 |
| Releases 1.0.10 to 1.0.13 have the same `palmer.py`, byte for byte, so 1.0.13 stands for them | #2039 |
| Releases 3.0.0 to 3.2.0 have faults at the end of a record | #1663, #1665, #1666 |
| **The 3.2.0 result on the full record is largely known.** When the end-of-record faults were corrected, the committed outputs for these same inputs changed in 177 PDSI months (51 divisions), 24 PHDI months (14 divisions) and 858 PMDI months (262 divisions), by up to 5.54 for PMDI. All of them are in 2021 or 2022, and 168 of the 177 PDSI months are in 2022 | [ADR-0030](../../adr/0030-palmer-end-of-record-flush.md); [`pdi-f-fidelity.md`](pdi-f-fidelity.md), sections 4.2 and 4.3 |
| Release 3.4.1 reproduces the committed `pdsi`, `phdi`, `pmdi` and `zindex` arrays within 2.8e-5. Its longest run of undecided months on these inputs is 30 (division 3606) | run of 3.4.1 from PyPI while this file was drafted |
| The counts of E3 and the magnitudes of E4 at the limit of 0.005. Commit `394c23fa` has the PDSI source of 3.2.0, apart from import paths and one equal expression. Its stored outputs differ from the 3.4.1 run by more than 0.005 in 177 PDSI, 24 PHDI and 856 PMDI months. The month closest to the limit is a PMDI month at 0.00505 | stored outputs of that commit, and the K factors and potential loss of 3.4.1 from PyPI, computed while this file was drafted |
| The source of the three earlier releases, which the [expectations](#expectations) rest on | read from the PyPI archives, not run |

## Inputs

- **Population:** the 344 US climate divisions of `tests/fixture/palmer`, all of them. `n_units` = 344.
- **Arrays:** `precips.npy` and `pet.npy` (inches, `float64`, January 1895 to December 2022, 1,536 months) and `tests/fixture/palmer_awc.json` (inches, total capacity, 4 to 11). No value is missing or negative.
- **Calibration period:** 1931 to 1990.
- Every release gets the same arrays. The results record the SHA-256 of each file.
- `pet.npy` is the PE of NCEI's `pdi.f`, not an nClimDiv product, so no number here measures agreement with NCEI.

## Releases and environments

| Release | Python | NumPy | Archive on PyPI | SHA-256 |
| --- | --- | --- | --- | --- |
| 1.0.13 | 3.10 | 1.23.5 (Numba 0.56.4) | `py2.py3-none-any.whl` | `83fb5f70f2cbc9469d4975589569343810b440123fc0e2187685f334d4ad3efb` |
| 2.4.0 | 3.12 | 2.4.4 | `py3-none-any.whl` | `19b47d76b2b1024cf7ca41b8a9a6d894b95928a6ceaced7f4cfa57f75c78b893` |
| 3.2.0 | 3.12 | 2.5.4 | `cp311-abi3-manylinux_2_28_x86_64.whl` | `c5a096d21d0cd802e4fae1dc14e0c0947dd1d72954b0088bad4d3d99d16a59c4` |
| 3.4.1 | 3.12 | 2.5.5 | `cp311-abi3-manylinux_2_28_x86_64.whl` | `372c854f5be22f5a3936b54db29f6483651e128c0e9d2ea0f841d0d02e803eae` |

- Each release has its own environment and its own hashed lock file. Dependencies are the newest that PyPI offered on the day of the release (`uv pip compile --exclude-newer`, the day after the upload). Release 1.0.13 sets no upper limits on NumPy or Numba, so a lock resolved today would not represent what its users had.
- Release 3.4.1 is also installed from PyPI. The checkout is not imported.
- NumPy's floating-point error policy stays at its default. Releases 3.2.0 and 3.4.1 use their Rust kernels only when every policy is `ignore`, so the default call runs the Python path.
- Each lock file allows one archive of `climate-indices`, the one in the table, and `uv` refuses any other.
- Each run records the platform, the exact Python version, the installed versions, the archive digest, and the checksums of the lock file and the inputs. Scoring stops if the inputs, lock files or worker of a run are not those of the checkout that scores it.
- Of the protocol's C6 fields, the period label is the calendar month, no output bound applies, and the C4 zero-handling inputs do not apply to the Palmer indices.

## Entry points, read from source

| Release | Call | Returns |
| --- | --- | --- |
| 1.0.13 | `climate_indices.palmer.pdsi(precip_time_series, pet_time_series, awc, data_start_year, calibration_start_year, calibration_end_year)` | PDSI, PHDI, PMDI, Z-Index |
| 2.4.0 | `climate_indices.palmer.pdsi(precips, pet, awc, data_start_year, calibration_year_initial, calibration_year_final, fitting_params=None)` | PDSI, PHDI, PMDI, Z-Index, parameters |
| 3.2.0 | the same, with `spatial_time_major=False` | the same |
| 3.4.1 | `climate_indices.drought.palmer.pdsi(...)`, the arguments of 3.2.0 | the same |

All four releases return all four indices. Every call is for one division, with `data_start_year=1895`.

## Runs

| Run | Release and function | Input |
| --- | --- | --- |
| R1 | 1.0.13 `pdsi()` | inches |
| R2 | 2.4.0 `pdsi()` | inches |
| R3 | 3.2.0 `pdsi()` | inches |
| Ref | 3.4.1 `pdsi()` | inches |
| Ref-2021 | 3.4.1 `pdsi()` | inches, record cut after December 2021 |
| U-mm | 1.0.13 `indices.scpdsi()` | precipitation and PET multiplied by 25.4, capacity in inches |
| U-in | 1.0.13 `indices.scpdsi()` | inches |

### The unit error (U-mm and U-in)

The command line of 1.0.13 converts inputs labelled in inches (`__main__.py`, lines 775-776 and 803-804):

```python
                # inches to mm conversion (1 inch == 25.4 mm)
                dataset[precip_var_name].values *= 25.4
```

```python
                # inches to mm conversion (1 inch == 25.4 mm)
                dataset[pet_var_name].values *= 25.4
```

It reads the capacity without converting it, and `_palmers()` (line 1162) passes all three to `indices.scpdsi()`, whose documentation asks for inches:

```python
def _palmers(precips, pet_mm, awc, parameters):

    return indices.scpdsi(precip_time_series=precips,
                          pet_time_series=pet_mm,
                          awc=awc,
```

The run uses `indices.scpdsi()` because that is what the command line called.

**Only one of the four standard indices comes out of that function.** `scpdsi()` returns scPDSI, PDSI, PHDI, PMDI and Z-Index (`palmer.py`, lines 2308-2323). The PDSI is copied before self-calibration (line 2311). The Z-Index is then rescaled (line 2314), and the PHDI and PMDI are computed again from the rescaled Z-Index (line 2321). So three of the four series that the command line wrote under the standard names are not the standard indices, even with correct units.

For that reason:

- **The effect of the unit error** is U-mm against U-in, for all four series. The release and the function are the same, so only the units differ. The PDSI is the one standard index among them.
- **What a user sees on recomputing** is U-mm against Ref. For the PDSI it holds the unit error and the differences between 1.0.13 and 3.4.1 together. For the PHDI, PMDI and Z-Index it also holds self-calibration.
- The report gives both PDSI numbers, and calls only the first the effect of the unit error.
- **scPDSI** is not reported.

The command line held its inputs and outputs partly in `float32`. The runs here use `float64`.

## Rungs

R1, R2 and R3 against Ref or Ref-2021 are at P1 of the [Palmer ladder](protocol.md#palmer-ladder): the same precipitation, PET, capacity and calibration period. Initial state, K form and recursion rules are those of each release, so a difference is a residual with those axes unaligned. The two comparisons with U-mm are at no rung, because its inputs differ on purpose.

## Months compared

`pdsi()` of 1.0.13 removes the last 12 months of a record of whole years (`palmer.py`, lines 2364 and 2397-2398).

1. **Main window: January 1895 to December 2021** (1,524 months). Every release returns it. The main table uses it.
2. **Full record: January 1895 to December 2022** (1,536 months), for 2.4.0, 3.2.0 and the unit runs. The known faults of 3.0.0 to 3.2.0 are at the end of a record, so the main window alone would hide most of them.
3. **R1 against Ref-2021**, over the main window. For 1.0.13 the record ends in December 2021, so its last months are provisional, while Ref has seen 2022. This comparison removes that cause. Both recursions then end in December 2021: 1.0.13 receives the 2022 inputs, but it cuts the Z-Index before the recursion (lines 2397-2401), and no Z-Index value before 2022 depends on them.

The 12 months that 1.0.13 does not return are reported as missing, never as differences.

**Alignment, confirmed before any scoring.** R1 must have 1,524 values in every division that completed. In each of these divisions, the median absolute difference between its Z-Index and that of Ref must be smaller at lag 0 than at every other lag from -12 to 12 months. If a completed division fails the lag check, the scoring stops. Another length stops the scoring of 1.0.13, as the [failure table](#failures) says. A division that failed to run, or returned no finite Z-Index value, is reported and does not stop the scoring. Each scoring repeats the check, so a division that completes in a later run is checked then.

## Measures

For each index, release and window. A difference is the earlier release minus 3.4.1.

1. Months with an absolute difference above 0.005, above 0.05 and above 1: count, share, and number of divisions.
2. The largest absolute difference, with its division and month.
3. Median MAE: the mean absolute difference per division, then the median of the 344, with the 5th and 95th percentiles and the bootstrap interval of the protocol (seed 2047, row 4). Neighbouring divisions are correlated, so the interval understates uncertainty.
4. The share of months in the same category, for PDSI, PHDI and PMDI.
5. For PDSI, the months that enter and the months that leave "PDSI at or below -2", as two counts.
6. Months that are finite in only one of the two series, and in neither.

The shares of measures 1 and 4 are also computed per division and summarized like the MAE: median, 5th and 95th percentiles, and bootstrap interval, with row 6 for the shares above a limit and row 7 for the category share. E5 and E6 use these medians.

- **Categories:** Palmer's edges, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4. A value on an edge belongs to the class farther from zero, so -2.0 is a moderate drought. `intercomparison/metrics.py` has no such rule, so the scoring script has its own classifier, with a test at every edge. The [REFIMPL-31 study](palmer-comparison-prereg.md#class-edges-and-stages) used another rule, so its category shares are not directly comparable. The protocol's own rule differs at the wet edges: there, +0.5 is in the class nearer to zero.
- **Z-Index:** the category share is *not applicable*. These edges are not for the Z-Index, and the repository defines none for it.
- **Limits** use the protocol's tolerance rule, `error <= limit * (1 + 1e-9)`. Category edges do not.
- Counts pool the divisions. No significance test is made.

## Expectations

Written before any earlier release was run. *Equal* means within 0.005 in every month of all 344 divisions. That is half of the last digit of a two-decimal value, and the upper limit of the class *below reporting precision* in [`protocol.md`](protocol.md#difference-classes). The largest difference is reported for every pair, so a smaller one is still visible.

A tiny difference in the Z-Index can move the recursion to another spell, and then the PDSI differs by much more than 0.005 ([`pdi-f-fidelity.md`](pdi-f-fidelity.md), section 4.4). Such a month counts as a difference.

| ID | Expectation | Reason |
| --- | --- | --- |
| E1 | The Z-Index of 2.4.0 and 3.2.0 equals that of 3.4.1 | The water balance, coefficients and K factors read the same for a capacity of at least 1 inch and a complete record |
| E2 | 2.4.0 equals 3.2.0 in all four indices, on the full record | Both follow `pdi.f` with the same end-of-record rules |
| E3 | On the full record, 3.2.0 differs from 3.4.1 by more than 0.005 in 177 PDSI, 24 PHDI and 856 PMDI months | A replication. `pdi-f-fidelity.md` counted 177, 24 and 858 with a limit of 1e-6, on the commits before and after the corrections. The counts here use the stored outputs of commit `394c23fa`, before the corrections, and those of 3.4.1. Two PMDI months are below 0.005 |
| E4 | The Z-Index of 1.0.13 is higher than that of 3.4.1 in all 74 known months of 49 divisions, by more than 0.005 in exactly 73 of them, and differs by more than 0.005 in no other month | When a calendar month has no potential loss in the whole calibration period, 1.0.13 sets the loss coefficient to 1 and 3.4.1 sets it to 0. The 74 are the months with PET above zero in a calendar month whose PET is zero in all of 1931 to 1990, counted from `pet.npy` alone. The expected difference is K times the potential loss, both from 3.4.1: 0.0044 in the smallest month, 0.0081 in the next, and 0.11 at the median |
| E5 | The PDSI of 1.0.13 differs from 3.4.1 by more than 0.05 in at least one month of more than half the divisions, but in fewer than 5% of the months of the median division | E4 carries into later months. Also, when one incipient spell becomes established, 1.0.13 keeps the opposite incipient index and 3.4.1 sets it to zero. The two limits are a judgement, not a calculation |
| E6 | With the unit error, more than 25% of the months of the median division are in another PDSI category (U-mm against Ref, full record), and the median MAE is larger than for any release run in inches | This comparison holds the release differences too, which E5 expects to be small. The soil holds about 25 times too little water relative to the precipitation, and the monthly weights change as described below. The limit is a judgement |

**Why the unit error may do more than rescale.** The method normalizes its weights, which suggests that a change of units cancels out. It does not cancel. Palmer's K' is `1.5 log10((T + 2.8) / D) + 0.5`, where `D` is the mean absolute departure in inches. With `D` in millimetres, K' is negative when `D` is above about `2.15 (T + 2.8)`, which is about 9 mm (0.36 inch) for `T` = 1.5. If all twelve months are negative, the normalization makes the weights positive again, but gives the largest weights to the wrong months. If the signs are mixed, some months get a negative weight and a wet month counts as dry. If the weighted sum is near zero, the values can be very large. The report therefore gives the share of months whose Z-Index has opposite signs in U-mm and U-in. No limit is set for it.

An expectation that fails is reported in the same table as those that hold.

## Failures

| Event | What is recorded, and what follows |
| --- | --- |
| A release cannot be installed from its lock | The command, the error and the platform. The release is reported as *not run*. Another Python or dependency version is an amendment |
| An import or a call raises an error | The division, the exception type and the message. The other divisions still run. The release is reported with the number of divisions that completed, and its medians are over those |
| A release returns missing or infinite values | The count of each, per index and division. They are left out of the differences and reported by measure 6. An expectation that needs a missing value gets no verdict |
| An array has an unexpected length | The length. Scoring of that release stops until an amendment explains the alignment |
| Release 3.4.1 fails in any division, returns a missing value, or differs from the committed outputs by more than 0.005 | The study stops |

No division is excluded in advance. Release 2.4.0 has room for 40 undecided months and raises an error beyond that. The longest run in 3.4.1 is 30, so no failure is expected.

No release is patched. Warnings are kept in the log.

## Exploratory

Everything not listed above, including the cause of any single difference, regional patterns, and differences by distance from the end of the record.

## Code and procedure

Files in `intercomparison/studies/palmer-old-releases/`: one lock file per release, `worker.py`, which imports only NumPy and the release under test, `study.py`, which builds the environments and scores the runs, and the results. `tests/test_palmer_old_releases_study.py` tests the scoring and checks the lock files against this file; a test of the committed results is added with them. The lock files are for Linux on x86-64.

One command per release repeats its run from a clean checkout, and one scores them:

```bash
STUDY=intercomparison/studies/palmer-old-releases/study.py
uv run python $STUDY run 3.4.1
uv run python $STUDY run 1.0.13
uv run python $STUDY run 2.4.0
uv run python $STUDY run 3.2.0
uv run python $STUDY score
```

1. This file, the lock files and the scripts are merged. Before the tag, the scripts are tested with release 3.4.1 and synthetic arrays only. The lock files are resolved but the earlier releases are not installed or imported.
2. The maintainer creates and pushes the annotated tag `prereg/2047-1` on that commit of `main`, with the date in its message.
3. The runs are made from that commit or a descendant. `study.py` refuses an earlier release when the tag is absent or the tree is modified. The results cite the tag and its commit.
4. Anything changed after the tag is an amendment: dated, listed with its reason, and marked *post hoc* where it affects a number.
5. Failed expectations go to the discrepancy ledger ([#1626](https://github.com/monocongo/climate_indices/issues/1626)).

The report is `palmer-old-releases.md`. It does not edit `paper/palmer/`, `reproducibility.md` or #2039. When it is merged, the text of an edit to #2039 is proposed to the maintainer.

## Amendments

### Amendment 1, 2027-01-01: Python 3.9 for release 1.0.13

Approved by the maintainer after the registered runs and before any real input was given to 1.0.13 on Python 3.9. **Every number from it is *post hoc*.**

- **Why.** In the registered runs, U-mm and U-in failed in all 344 divisions. On Python 3.10, Numba 0.56.4 cannot compile a function that `indices.scpdsi()` needs (`ValueError: Failed in object mode pipeline (step: object mode frontend)`). Release 1.0.13 declares support for Python 3.7 to 3.10.
- **What changes.** The Python of 1.0.13, from 3.10 to 3.9. The lock file, the archive, the inputs, the calls, the measures and the expectations stay the same.
- **What was known.** The scores of the registered runs, so also all results in inches except U-in. On Python 3.9 the function had run only on made-up data, to see that it returns finite series of the expected length. No value was looked at.
- **Record.** It has no tag of its own. Commit `2b1dc41e` holds it, and was pushed before the runs. The runs cite the commit that they ran from, `98c5f93e`. They were scored again from `65461940`, after a review, to add this amendment to the result file. Every score stayed the same.
- **Runs.** All releases run again in a separate work directory. R1 on Python 3.9 is a check: it should equal the registered R1.
- **Results.** They are in `results/results-amendment-1.json`. The registered scores in `results/results.json` stay, with E6 without a verdict. The E6 verdict of this amendment is reported beside it as *post hoc*.
- **First attempt.** It stopped when `worker.py` saved R1, because `zip(..., strict=True)` does not exist in Python 3.9. Nothing was saved or looked at, and U-mm and U-in had not started. The line was replaced by one with the same effect, and tested on 3.9 with made-up data. The registered scores cite the earlier `worker.py`, so they repeat from the tag.

The runs repeat with `study.py --amendment-1 run <release>` and `study.py --amendment-1 score`.
