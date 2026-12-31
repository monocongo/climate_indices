# Palmer worked examples

**Ticket:** [#2048](https://github.com/monocongo/climate_indices/issues/2048) (Paper B). Small results that a reader can check by hand.
**Status:** post hoc. The values were known before this record was written.
**Release:** `climate_indices` 3.4.1 from PyPI. No earlier release was run.
**Record:** [`palmer-worked-examples.json`](palmer-worked-examples.json), written from the repository root by

```bash
uv run --isolated --no-project --python 3.13 --with climate-indices==3.4.1 \
    python intercomparison/studies/palmer-worked-examples/worked_examples.py
```

The command takes the newest NumPy, SciPy and xarray that it finds. On 2026-12-31 it gave the same values with NumPy 2.6.0, SciPy 1.18.1 and xarray 2026.12.0 as with the lowest supported versions on Python 3.11 (NumPy 1.26.0, SciPy 1.15.3, xarray 2025.6.1). Only the `python`, `numpy`, `created` and `record_id` fields differed.

`tests/test_palmer_worked_examples.py` computes the values again with the current source and compares them with the record.

## 1. The end-of-record overwrite

When Z leaves it open whether a spell has ended, the recursion holds the month back and settles it later. At the end of the record it writes the months still open. Before release 3.3.0 the library, like NCEI's `pdi.f`, took the number of months to write from a count that was never reset (`k8max`), so it could write again to a month that a finished spell had already settled ([#1665](https://github.com/monocongo/climate_indices/issues/1665), ADR-0030).

Six months are enough to show it. Six months of Z = 0 come first; they complete the year and leave the recursion at zero.

| Month | Z | PDSI before the final write | PDSI after it, old rule | PDSI in 3.4.1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | -2.0 | -0.666667 | -0.666667 | -0.666667 |
| 2 | -1.0 | -0.931333 | -0.931333 | -0.931333 |
| 3 | -1.3 | -1.268739 | -1.268739 | -1.268739 |
| 4 | -2.0 | -1.804726 | -1.804726 | -1.804726 |
| 5 | 3.0 | 1.000000 | **-0.618839** | 1.000000 |
| 6 | 3.0 | 1.897000 | 1.897000 | 1.897000 |

- **By hand.** The recursion is X = 0.897 X(previous) + Z/3. Month 5 has two candidates: the drought continues, 0.897 × (-1.804726) + 1 = -0.618839, or a wet spell starts from zero, 0 + 3/3 = 1. Month 6 adds to the wet candidate: 0.897 × 1 + 1 = 1.897.
- **What happens.** In month 5 the drought is not certain to have ended, so the month is held back with the drought value. Month 6 ends the drought and establishes the wet spell, which settles month 5 as wet, 1.0. No month is open when the record ends. The old count still says one, so the old rule writes month 5 again with the drought value it held while it was open.
- **How the old rule was run.** Mechanism F of `scripts/palmer_pdi_tools.py` puts the count back into a copy of the 3.4.1 source in memory. It restores this rule alone: each month keeps its own PMDI, which releases before 3.3.0 did not do ([#1666](https://github.com/monocongo/climate_indices/issues/1666)). The table therefore gives PDSI only.
- **Tests of the same sequence.** `test_a_resolved_month_keeps_its_value_when_nothing_is_pending_at_the_end` in `tests/test_palmer_duration_factors.py`, and `finish_up_leaves_months_of_a_resolved_spell_alone` in the Rust crate.

## 2. A saved provenance record

The `provenance` entry of the JSON is the record of the PDSI of division 0101, 1895 to 2022, calibrated on 1931-1990. The xarray interface computed the indices, they were written to a NetCDF file, and the record was read from the reopened file. The NetCDF file is not kept.

| Fields | Where they come from |
| --- | --- |
| `schema`, `schema_version`, `created`, `operation`, `software`, `backend`, `parameters`, `inputs`, `record_id` | The library always writes them. For each xarray input it describes the role, name, dimensions, shape, type, coordinate range and attributes, says whether the array is in Dask chunks (`chunked`), and lists the records of earlier steps (`upstream`, empty here). For a single number, here the available water capacity, it gives the role, the type and the value. |
| `identifiers` (DOI, dataset identifier, version) and `checksum` of an input | They exist only because the user gave them through `with_source`. The library copies them. It never computes the checksum and does not compare it with the data. |
| `source` of an input | The user's `uri`; without one, xarray's own note of the file that the data was opened from. A local path is reduced to its file name. A remote URL is kept without user information, query and fragment. |

- The table covers the fields of this record. An input can also have `dataset_attributes`: global attributes of its dataset, given through `with_source` or by the command line.
- `backend` says whether the Rust extension is available. It does not say which kernel ran.
- The script gave each series the identifier and version of the committed fixture, and a SHA-256 that it computed itself. It gave no DOI, and no nClimDiv version, because the fixture's own record (`tests/fixture/palmer/provenance.json`) states neither.
- `created` and `record_id` change with every run, so the test does not compare them with a new run. It checks that `record_id` is the digest of the stored record.

`tests/test_provenance.py` covers the round trip through NetCDF and Zarr in general.

## 3. Zeros in the calibration period

K′, the first form of the weight, divides by the moisture supply (precipitation plus loss) and by the mean absolute departure of each calendar month. Neither is zero in any of the 4,128 calendar months of the 344 divisions, 1931-1990. The final weight also divides by the sum over the 12 months of mean departure times K′, which this check does not cover.

| Quantity, by calendar month and division | Zeros | Smallest |
| --- | ---: | --- |
| Moisture supply, 60-year sum | 0 | 5.4864 in |
| Mean absolute departure | 0 | 0.0939 in |
| Precipitation, 60-year sum | 0 | 1.03 in (division 0404, July) |

This holds for these divisions. A drier grid cell can have a zero.

## 4. Two counts on Palmer's own tables

They are recorded with the other results on those tables, in the [fixture README](../../../tests/fixture/palmer_literature/README.md), and tested in `tests/test_palmer_literature.py`:

- how the 151 central Iowa months outside 0.02 are spread: 12 runs, five of which hold 126 months;
- the months of Table 4 that exceed the first P-hat bound: 8 of 36.

Every count of this ticket agrees with the value found on 2026-12-31 before it was recorded.
