# Input Data Requirements

This page is the contract for values passed to `climate_indices`: which inputs
each index needs, the units and time axis it expects, and which checks the
library performs versus which the caller must guarantee. The NumPy, typed, and
xarray APIs share the same numerics and the same expectations; they differ in
how much of the contract is inferred and validated for you.

## Variables, units, and temporal layout

| Index | Required values | Units | Time axis |
|---|---|---|---|
| SPI (`spi`) | Precipitation | Any consistent units (the index is scale-invariant); millimeters conventional | Monthly or daily |
| SPEI (`spei`) | Precipitation and PET | Both in millimeters (the implementation adds a fixed 1000 mm offset to `precipitation - PET`, so matching non-millimeter units are not equivalent) | Monthly or daily |
| Thornthwaite PET (`pet_thornthwaite`) | Mean temperature, latitude | Degrees Celsius, degrees north | Monthly |
| Hargreaves PET (`pet_hargreaves`) | Daily minimum and maximum temperature, latitude | Degrees Celsius, degrees north | Daily |
| EDDI (`eddi`) | PET | Any consistent units (values are ranked); millimeters conventional | Monthly or daily |
| PNP (`percentage_of_normal`) | Precipitation | Same units throughout (the index is a ratio) | Monthly or daily |
| PCI (`pci`) | Rainfall for one calendar year | Millimeters | Daily, single year |
| Palmer (`palmer.pdsi` and related) | Precipitation, PET, available water capacity | Inches in the NumPy API | Monthly, 12 values per year; PDSI has an xarray adapter, scPDSI remains NumPy/CLI |

The NumPy API consumes the supplied values without converting units. Some
xarray adapters convert recognized CF unit declarations; follow the individual
index guides rather than assuming all adapters do so. Editing an attribute is
not itself a conversion. The command line normalizes recognized precipitation,
PET, and temperature units, including conversion to inches for Palmer, and
rejects unrecognized declarations.

## Time axis

- Monthly series must contain complete, chronological months and begin in
  January. The xarray API and the command line reject a start in another month,
  skipped months, and duplicate timestamps; the xarray API also rejects
  unsupported frequencies. The NumPy API assumes this layout positionally. If a
  record starts later in the year or skips months, add the absent months as
  missing values.
- Daily series must begin on January 1 and step one calendar day at a time.
  The NumPy API expects the internal 366-day layout; `utils.transform_to_366day`
  converts Gregorian daily arrays to that layout, requiring every year but the
  last to be complete and padding a partial final year with NaN. The xarray API
  accepts ordinary Gregorian coordinates and also accepts a partial final year.
- Hourly series must begin at 00:00 on January 1 and step one hour at a time.
  The NumPy API expects the internal 8784-slot layout, which
  `utils.CalendarPlan.from_year_span(..., steps_per_day=24).to_all_leap` produces
  from a Gregorian hourly array. Only the empirical distribution standardizes
  hourly data; the xarray API infers the cadence and restores the Gregorian axis.
- Supported calendars are `standard`, `gregorian`, and
  `proleptic_gregorian` `datetime64` coordinates. `cftime` calendars are
  rejected; see `docs/adr/0004-xarray-calendar-semantics.md`.
- The xarray API infers `data_start_year`, periodicity, and the calibration
  period from the `time` coordinate, which needs at least three timestamps to
  infer periodicity. Pass the arguments explicitly to override inference, and
  always pass them with the NumPy API.
- The first `scale - 1` outputs of an index are NaN because no full window
  exists before them. That is expected, not a sign of invalid input.

## Calibration period

- The calibration period is the baseline the index is fitted or ranked
  against, and it must fall inside the input's year coverage. A window the
  record does not cover is clamped by the gamma, Pearson Type III, log-logistic,
  GEV and beta fits, the empirical ranking and SPAI, and by the count of a
  boundary mass that supplied gamma or beta `alpha` and `beta` leave out. Each
  emits `CalibrationPeriodClampedWarning`, and the xarray result's
  `calibration_year_initial` and `calibration_year_final` attributes name the
  years used.
- Distribution fitting can emit `ShortCalibrationWarning` for periods shorter
  than 30 years. It can also warn about fitting reliability when more than 20%
  of the calibration values are missing.
- When no calibration period is given, the xarray API uses the full input range.
- For a single in-memory xarray series with NaNs, `spi()`, `spei()`,
  `standardized_index()`, `energy.srepi()`, `energy.standardized_demand_index()`,
  and `energy.srli()` raise `InsufficientDataError` if the calibration period
  contains fewer than 30 years' worth of non-NaN observations. This check also
  applies to the empirical distribution for functions that accept it.
  It does not reject a complete input shorter than 30 years. PNP, EDDI, SPAI,
  and the flood indices skip this check.
- The check does not run when `fitting_params` supplies the whole fit, because
  nothing is fitted then: a short later record with gaps is standardized with the
  saved parameters. A partial set keeps the check. So does a Pearson Type III set
  with any calendar step that has no usable fit, such as an always-dry July,
  because `spi()` and `standardized_index()` can discard that set and fit the
  record to gamma; `spei()` never does, but follows the same rule
  ([issue #2099](https://github.com/monocongo/climate_indices/issues/2099)).
- That effective-year check reads input values and samples a single series, so
  it does not run on gridded (more than one dimension) or Dask-backed inputs:
  neither path enforces a per-cell 30-year non-NaN minimum, and a grid whose
  cells are sparse inside the calibration window may proceed into fitting
  without raising `InsufficientDataError`.
- Daily single-series sufficiency is measured on Gregorian observations with
  a 365-day divisor, while fitting uses 366-slot years with synthetic February
  29 values. This is not a per-calendar-slot minimum of observed samples. In
  a complete 30-year window, 22 to 24 of the 30 February 29 values (73% to 80%)
  are interpolated; the count is 24 only when the window spans a non-leap
  century year such as 1900. A missing leap-day observation is not
  interpolated: it leaves one fewer observed value. None of this warns. A
  Calibration Period with no observed February 29 at all makes the same
  single-series check emit a `ClimateIndicesWarning`, unless a complete
  `fitting_params` set is supplied or a positive `pool_window_days` holds
  February 29 out of an hourly empirical sample
  ([issue #760](https://github.com/monocongo/climate_indices/issues/760)).
- Pearson fitting requires at least four non-zero values in every calendar
  period. A period that falls short, or whose L-moment fit fails, gets zeroed
  parameters instead of raising: on the default normal output scale its zero
  values come out at the -3.09 lower bound and its non-zero values come out
  NaN, and the fit logs a failure-count warning (a high-failure-rate warning
  when more than 80% of the fits fail). SPI and the default
  `standardized_index()` enable gamma fallback only when a Pearson fit raises
  a fitting error or its transform loses more than half of the input's valid
  values. The decision applies to the whole input block, not each calendar
  period or cell: failed periods count only through the NaN values they add,
  so a mostly-zero record whose periods all fail can still return Pearson
  output pinned at -3.09. SPEI substitutes the same zeroed parameters and does
  not enable that fallback. Use gamma for strongly zero-inflated
  precipitation, and inspect output and fit diagnostics.
- SPI, SPEI, SPAI, `standardized_index()`, EDDI, Palmer, and
  `percentage_of_normal()` reject a reversed Calibration Period with
  `CalibrationPeriodError`. Distribution fits, the empirical
  ranking and the count of a missing gamma or beta boundary mass clamp a
  non-reversed window the record does not cover; EDDI, Palmer,
  and `percentage_of_normal()` reject uncovered windows with
  `CalibrationPeriodError`. On Dask-backed input Palmer raises either error at
  compute, and the others raise theirs at the call, unless a per-cell grid has no
  cells to run on. Supplied fitting parameters do not bypass the reversed-window
  check. The flood-family EDI and Flood Index instead raise
  `InvalidArgumentError` for reversed or uncovered windows and require at least
  two complete calibration years (`flood.edi()` pads a partial final year to
  366 days on xarray input, so that padded year counts). On Dask-backed input,
  `flood.edi()` and `flood.flood_index()` raise that `InvalidArgumentError` at
  the call whenever the grid has cells the kernel would run on (and before
  value-level PE checks when both faults are present). See the
  [migration guide](deprecations/api-changes.md)
  for changes from 2.4.0.

## Missing values and zeros

- NaN marks missing data and propagates through affected timescale windows.
  Daily xarray calendar conversion does synthesize a non-leap February 29
  by interpolation; these are calendar slots, not new observed samples.
  Calibration estimation omits NaNs rather than consuming them — `percentage_of_normal` averages each calendar
  step with `np.nanmean`, so a NaN inside the calibration period does not block
  the normal, non-NaN cells can still receive finite percentages from the
  remaining values, and the NaN cell's own output stays NaN.
- A gamma fit on a plain array emits `RuntimeWarning: Mean of empty slice` when a
  calendar step of a cell has no positive value in the Calibration Period. A
  `MaskedArray` input warns nothing and returns masked parameters instead. See
  [Masked grids](#masked-grids).
- Zero precipitation is data, meaning a dry period, not a missing value, and is
  preserved. Zero-inflated series are a distribution-fitting concern, not a
  data-cleaning one.
- SPI, SPEI, SPAI, Palmer, and, by default, `standardized_index()` clip negative
  precipitation to zero with a warning; EDDI does the same for PET.
  `percentage_of_normal` and PCI use their supplied rainfall values unmodified,
  so fix sign conventions upstream instead of relying on a clip.
  The clip also applies to a missing value that is still stored as a negative
  number: see [Finite missing-value codes](#finite-missing-value-codes).
- Dask-backed xarray input to the index adapters must keep the full `time`
  dimension in a single chunk; spatial chunks remain free to parallelize.
  Those adapters never rechunk implicitly and raise
  `CoordinateValidationError` with the exact fix
  (`data = data.chunk({"time": -1})`) when `time` is split. The PET
  adapters (`pet_thornthwaite`, `pet_hargreaves`) are the exception: they
  pass `allow_rechunk=True` and silently consolidate a split `time`
  dimension, with a potentially large memory cost.
- `pci` is a separate case: its xarray wrapper passes the input values
  directly to `indices.pci` without the chunk validation, so a split `time`
  dimension is not rejected and accessing `.values` may eagerly materialize
  the rainfall data.

### Finite missing-value codes

Some files store a missing day as an ordinary number that is not the declared fill
value, so it survives decoding. In the preliminary NOAA nClimGrid-Daily file for
July 2026, five days hold `-999.9921875` mm in 469,758 cells each, while the
variable declares a NaN fill value and a valid range of 0 to 2,000 mm. An index that
clips negative precipitation, such as SPI or SPEI, then changes the code to zero, so
the missing day counts as a day with no rain in every window that contains it. For
SPEI, that day's water balance becomes `0 - PET`, a deficit that was never observed.
`percentage_of_normal` and PCI do not clip, so there the negative number goes into
the result. A code inside the Calibration Period also changes the fit or the normal,
and so the results in other years.

Mask values outside the provider's valid range before you call an index:

```{doctest}
>>> import xarray as xr
>>> from climate_indices.compute import sum_to_scale
>>> prcp = xr.DataArray([0.0, 5.0, -999.9921875, float("nan"), 0.0, 0.0], dims="time")
>>> clean = prcp.where((prcp >= 0.0) & (prcp <= 2000.0))
>>> clean.values.tolist()
[0.0, 5.0, nan, nan, 0.0, 0.0]
```

The zeros and the 5 mm day survive, and both missing days are NaN. A trailing
two-day window that contains a masked day stays missing, and a window of two dry
days sums to zero. With the code clipped to zero instead, the window of 5 mm and
the missing day reports 5 mm:

```{doctest}
>>> sum_to_scale(clean.values, 2).tolist()
[nan, 5.0, nan, nan, nan, 0.0]
>>> sum_to_scale(prcp.clip(min=0.0).values, 2).tolist()
[nan, 5.0, 5.0, nan, nan, 0.0]
```

- A check for finite values does not find the code, because `-999.9921875` is
  finite. Neither does the declared fill value, which is NaN here.
- Take the bounds from the provider, such as the variable's `valid_range` or
  `valid_min` and `valid_max`, and convert them to the units of the decoded data
  first. The 2,000 mm limit above belongs to this product, not to precipitation in
  general.
- A complete time axis does not show the problem. Count the valid cells for each
  timestep: a day with none is a missing day.
- When you sum masked daily values to months, pass `skipna=False`:
  `.resample(time="MS").sum(skipna=False)`. By default xarray skips NaN, so the
  masked days count as dry days again, and a month with no valid day sums to zero.
- `pci()` and `pdsi()` do more than return NaN for the windows that contain a NaN.
  `pci()` raises `InvalidArgumentError` for a year with some NaN days. `pdsi()`
  returns NaN from the first NaN month onward. If that month is before the end of
  the Calibration Period, `pdsi()` raises `ConvergenceError` for a single location, or
  returns NaN for the whole record of that cell in a grid.

## Masked grids

A gridded gamma fit (`spi()`, `fit_diagnostics()`) can emit
`RuntimeWarning: Mean of empty slice` for a cell with no data in the Calibration
Period, such as an ocean cell or one outside a land mask. The cell's results are
NaN and the warning is expected. It depends on the calendar step and on the array
the fit receives, not on the chunking alone: a step with no positive value warns
whenever that array holds at least one value that is not NaN, so a cell with data
only outside the Calibration Period warns even when it is fit on its own, and a
block that mixes missing and valid cells warns. A `MaskedArray` block is the
exception, because its masked reductions warn nothing. An input or Dask chunk
whose every value is missing returns NaN without the warning, so the same grid
can warn under one chunking and not under another.
To silence it, install a filter once, before you compute:

```python
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
```

- The same warning marks a cell whose calendar step has no positive value, such as
  a desert month that is always zero. The filter hides that case too.
- Thornthwaite PET (`pet()`, `pet_thornthwaite()`) emits the same message, and
  there a calendar month with no data makes that cell's whole PET output NaN, not
  only that month. The filter hides that signal too.
- The filter is process-wide, so it also hides this warning from your own code.
- The filter also preempts a warnings-as-errors setting, so the promotion to an
  exception that the [native dispatch contract](architecture.md#optional-rust-backend)
  preserves no longer happens.
- Do not scope it with `warnings.catch_warnings()` around a threaded Dask run.
  That context manager saves and restores process-wide state, so concurrent
  threads can lose or leak the filter.
- A Dask-backed result warns when it is computed, not when it is built. Process
  and distributed workers need the filter installed in each worker.

## Multiple variables and grids

- Paired inputs (SPEI precipitation and PET, Hargreaves minimum and maximum
  temperature) must share coordinates. The xarray API aligns them with an inner
  join; an empty intersection raises `CoordinateValidationError`. The generic
  SPEI adapter warns with `InputAlignmentWarning` only when the primary
  precipitation input loses timesteps, so extra PET timesteps are dropped
  silently. The Hargreaves and Penman-Monteith adapters warn when either
  temperature input, or a Penman-Monteith time-series input, loses timesteps.
  Only time is trimmed: for SPEI, Hargreaves, and Penman-Monteith, a shared
  cell dimension with differing coordinates raises
  `CoordinateValidationError` instead of being intersected.
- When the inputs must match exactly, align them before calculation with
  `xr.align(..., join="exact")`, which raises instead of intersecting. The
  end-to-end sample does this in `scripts/prepare_e2e_inputs.py`.
- Regridding, reprojection, and resampling happen outside the library. Inputs
  on different grids, calendars, or periods are not reconciled for you.

## What is validated where

| Check | NumPy / typed API | xarray API | CLI |
|---|---|---|---|
| Time coordinate completeness, periodicity, and start month | Caller | Enforced | Enforced for monthly and daily input |
| Timesteps at least `scale` | Not enforced | Enforced | Not enforced |
| Calibration length and missing-data warnings | Warned | Warned | Warned |
| Calibration non-NaN sample size | Caller | Index-specific for in-memory 1-D input with NaNs (see [Calibration period](#calibration-period)) | Caller |
| Calibration years inside data coverage | Partial (see note) | Partial (see note) | Partial (see note) |
| Multi-variable alignment | Caller, by array size | Inner join with warning | Caller |
| Units | Caller | Index-specific CF conversion | Converted and validated |
| Latitude range | Enforced | Enforced | Enforced |
| Dask `time` chunk | Not applicable | Enforced, except the PET adapters and `pci` | Not applicable |

The coverage checks are index-specific: EDDI, Palmer, and percentage of normal
reject uncovered windows. Distribution fits, the empirical ranking and the count
of a missing gamma or beta boundary mass clamp them and emit
`CalibrationPeriodClampedWarning`. Indices that accept a Calibration
Period reject reversed windows; exception classes differ as described above.

## See also

- `docs/xarray_compatibility.md` for coverage and stability status of the xarray APIs.
- {doc}`xarray_migration` for moving a workflow from NumPy to xarray.
- `docs/adr/0003-dask-time-dimension-single-chunk.md` and
  `docs/adr/0004-xarray-calendar-semantics.md` for chunking and calendar
  decisions.
- {doc}`troubleshooting` for symptoms and fixes.
- `notebooks/zarr_dask_spi_spei.ipynb` with
  `scripts/prepare_e2e_inputs.py` for a worked preparation and computation
  example.
