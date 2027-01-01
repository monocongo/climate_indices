# API Changes

This page records feature-level deprecation and migration notes, including
breaking changes that ship without a deprecation period.

## Deprecations

### CF range helpers (deprecated in 3.4.0)

**What a user sees:** `standardized_output_bounds()` and `spi_output_attributes()` in
`climate_indices.cf_metadata_registry` emit `ClimateIndicesDeprecationWarning` on every
call. They return the same values as in 3.3.0, and both are removed in 4.0.0. Neither was
documented, and the library no longer calls them.

**How to detect it:** search your code for either name, or run pytest with
`-W error::climate_indices.exceptions.ClimateIndicesDeprecationWarning`.

**What to change:** for the bounds, use
`declared_range(output_scale_key("spi", output_scale))` from the same module; it returns
the same `valid_min` and `valid_max`. `spi_output_attributes()` also returned
`zero_handling`, which is the value you pass in, and `references`.
`CF_METADATA["spi"]["references"]` holds the same text for `classic` zero handling. The
text for `center_of_mass` and `mean_zero` adds a citation and has no other public
replacement; `spi()` writes it on its `DataArray` output.

### Drought module paths (deprecated in 3.3.0)

**What a user sees:** the drought implementation modules now live under
`climate_indices.drought`.
Starting in 3.3.0, imports from `climate_indices.indices`, `climate_indices.palmer`,
`climate_indices.eto`, and `climate_indices.pm_eto` emit
`ClimateIndicesDeprecationWarning`.
These four paths remain identity aliases until their removal in 4.0.0.
A fifth, `climate_indices.self_calibration`, was removed with its module; see
[Rewritten self-calibrating Palmer index](#rewritten-self-calibrating-palmer-index-after-341).

Old and new imports resolve to the same module, so monkeypatches affect both paths.
Old pickle records that name these public paths can still resolve during this period.
This move changes no numerical behavior or function signature.

Newly written results also name the canonical implementation modules in their
provenance record, for example `climate_indices.drought.indices.spi`;
records already written keep the paths they stored.
See {doc}`the provenance guide </provenance>`.

The old private paths `climate_indices._palmer_common`,
`climate_indices._palmer_duration`, `climate_indices._palmer_pdi`, and
`climate_indices._palmer_wells` have no aliases and now fail to import.
Their implementations moved under `climate_indices.drought`, but they remain private.

**How to detect it:** search imports, string-based patch targets, plugin configuration,
and stored module names for the old paths.
To expose deprecation warnings during a Python run, use:

```bash
python -W default::DeprecationWarning your_script.py
```

**What to change:** use the canonical implementation paths for NumPy-only calls.
Keep shared core imports separate:

```python
from climate_indices import compute
from climate_indices.drought import indices, palmer
from climate_indices.drought.pm_eto import HumidityInputs, RadiationInputs
```

For the typed NumPy/DataArray API, use the drought facade:

```python
from climate_indices import drought

# These are the same function objects as climate_indices.spi, climate_indices.spei, etc.
spi = drought.spi
spei = drought.spei
```

Existing root imports such as `from climate_indices import spi` remain supported
without a migration warning.
The facade also exposes SPAI, PDSI, EDDI, PNP, PCI, all three `pet_*` functions,
`standardized_index`, `fit_diagnostics`, `HumidityInputs`, and `RadiationInputs`.
KBDI stays in `fire`; EDI stays in `flood`.
For private Palmer imports, use public Palmer functions where possible.
See [ADR-0027](../adr/0027-drought-namespace-and-module-migration.md) for the complete move table and alias contract.

### PNP `calibration_start_year`/`calibration_end_year` (deprecated in 3.0.0)

`percentage_of_normal` used `calibration_start_year`/`calibration_end_year`
while every other Python index API used
`calibration_year_initial`/`calibration_year_final`. The canonical spelling is now
`calibration_year_initial`/`calibration_year_final` for the whole Python API.
Existing calls using the old names keep working and emit
`ClimateIndicesDeprecationWarning`; the aliases are removed in 4.0.0. The CLI
keeps `--calibration_start_year`/`--calibration_end_year` and adds
`--calibration_year_initial`/`--calibration_year_final` aliases. PNP xarray
outputs retain the existing `calibration_start_year`/`calibration_end_year`
attributes alongside the canonical names; their history entry still records the
timescale, not calibration years. No numerical behavior changes.

## Rewritten self-calibrating Palmer index (after 3.4.1)

**What a user sees:** `climate_indices.drought.palmer.scpdsi()` gives different values.
Its self-calibrating part was written again from Wells et al. (2004) and Palmer (1965)
([#1765](https://github.com/monocongo/climate_indices/issues/1765)). On the 344 U.S.
climate divisions the scPDSI differs from that of v3.4.1 by 0.10 in the median month and
by 1.38 at the 95th percentile, and 23% of the months change class. The
[record of the differences](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/scpdsi-cleanroom-differences.md)
names the causes. `pdsi()` does not change: on the same divisions, with calibration
1931-1990, its outputs and parameters are bit-identical before and after, with NumPy and with
the Rust extension.

- `rescale_passes` in the returned parameters is 1; it was 3.
- `scpdsi()` still raises `ConvergenceError` for a location that it cannot calibrate. That
  includes a calibration period without 12 consecutive months of data, which raised
  `InsufficientDataError` before.
- Some locations that raised `ConvergenceError` or `InsufficientDataError` now give values
  with a `ClimateIndicesWarning`, which says what `scpdsi()` used in place of the step that
  the data do not support. One case is a side, wet or dry, with no usable duration factors;
  another is a calibration period too short for the longest of the ten intervals (48 months).
- A calibration period shorter than 25 years gives a `ShortCalibrationWarning`. Wells et al.
  (2004) used stations with at least 25 complete years.
- A location where K-prime is zero or negative in a calendar month now raises
  `ConvergenceError`; before, `scpdsi()` returned values whose anomalies had the wrong sign in
  that month. It needs a mean absolute departure of at least 8.2 inches (208 mm), which
  sharp monsoon climates can reach.
- A month missing outside the calibration period is NaN, and the next month starts with no
  spell. Before, the recursion continued across it.
- The module `climate_indices.drought.self_calibration` and its deprecated alias
  `climate_indices.self_calibration` are removed.

**How to detect it:** search your code for `scpdsi(` and for `self_calibration`.

**What to change:** compute stored scPDSI series again, and do not join values from the two
implementations in one series. For the duration factors of a location, use the parameters
that `scpdsi()` returns (`wetm`, `wetb`, `drym`, `dryb`). The removed module has no other
public replacement. To reproduce earlier values, use `climate_indices` 3.4.1.

## Importing the package no longer configures logging (after 3.4.1)

**What a user sees:** `import climate_indices` leaves the root logger's handlers and level,
the `logging` logger class, and the `structlog` configuration as the application set them
([#2022](https://github.com/monocongo/climate_indices/issues/2022)). Through 3.4.1, the import
replaced the root handlers with one on standard error and set the root level to INFO.

- A script that configures no logging no longer prints the library's INFO events. Python's
  default shows warnings and errors only.
- `CLIMATE_INDICES_LOG_LEVEL` has an effect in a script only when it calls
  `configure_logging()`. The command line still reads it at startup.
- The first `configure_logging()` call keeps the handlers that the application added before
  the import, and writes to the `sys.stderr` that is current at the call
  ([#2024](https://github.com/monocongo/climate_indices/issues/2024)).

The change affects logging only; it does not touch any index calculation.

**How to detect it:** look for scripts that read the library's log output, or that set
`CLIMATE_INDICES_LOG_LEVEL`, and do not call `configure_logging()`.

**What to change:** call `climate_indices.configure_logging()` once at startup to get the
earlier output. An application with its own console handler can instead set the level that it
wants, for example `logging.getLogger("climate_indices").setLevel(logging.INFO)`;
`logging.basicConfig()` alone leaves the root level at WARNING. With both its own handler and
the call, an event that both handlers accept appears twice.

## Pearson zero-mass correction in 3.3.0

The correction applies to the Python library and to `pearson::pearson_parameters`
in the bundled Rust implementation (#1562).

Pearson Type III fitting now excludes exact zeros from the continuous L-moment
sample. The Probability of Zero still uses all non-missing Calibration Period
values. Previously, zeros entered the continuous fit and the transform added
their probability again. This biased non-zero SPI values toward wet conditions.

Refitting data with calibration zeros changes Pearson SPI and
`standardized_index()` output under every `zero_handling` mode. Fits without
zeros and supplied `fitting_params` retain their behavior. Recompute saved
Pearson parameters to use the correction. A constant non-zero sample now fails
the continuous fit, even if zeros are present. The existing failure and
gamma-fallback rules apply; the minimum remains four non-zero values.

SPEI is effectively unaffected: its input is offset by 1000 mm before fitting, so an
exact zero offset needs a contrived precipitation/PET pair (ADR-0015). Where one does
occur, the same correction applies to the Pearson fit. Gamma fitting and the
zero/trace transform rules do not change.

One consequence is worth knowing when reading a corrected fit. A non-zero calibration
value at or below the fitted lower support limit is still pinned to the support
boundary, as the support-limit mask did before this correction (ADR-0015). On the
normal scale the boundary CDF sentinel is 0.0005; on the probability scales it is 0.
Excluding the zeros can place that limit above the smallest non-zero value where the
zero-inclusive fit put it below zero, so a small non-zero value can score close to a
zero. Only values below 0.0005 are zero or trace values, so `center_of_mass` and
`mean_zero` move the zeros and trace values but not the boundary-pinned non-zero
values; do not read their differing scores as equivalent. The Kolmogorov-Smirnov fit
diagnostics test the whole fit, so they may warn about a poor fit but do not detect
this case; the mask's precedence is unchanged.

SPAI is the exception. Its pooled Pearson option has no probability of zero, so
it fits every pooled anomaly value, exact zeros included, and is unchanged by
this correction. See the SPAI section of
{doc}`the algorithm reference </algorithm-reference>`.

## Fitted-parameter units in 3.3.0

`fit_diagnostics()` on an xarray input (#1650) now labels the fitted parameters that
carry the sample's physical units with those units. Previously every fitted parameter
had `units = "1"`.

| Variable | `units` before | `units` now |
| --- | --- | --- |
| `beta`, `loc`, `scale` | `"1"` | the input's `units` string; absent when the input has none |
| `alpha`, `skew`, `prob_zero` | `"1"` | `"1"` (unchanged) |

The input string is reused unchanged for both `aggregation="sum"` and `"mean"`, so for a
rate input (`"mm/day"`) a `sum` fit is an unweighted sum of the rate samples, not a
time-integrated window total. Only metadata changes; fitted
values are identical. Code that assumed `units == "1"` on `beta`, `loc`, or `scale`
should read `attrs.get("units")` instead. Unit conversion is out of scope.

## Upgrade considerations for 3.4.1

If your available water capacity (AWC) data has masked cells or negative
values, such as a -9999 missing code, recompute the `pdsi()` and `scpdsi()`
output that you saved from an earlier version. Those cells held numbers and are
now NaN. For a single location, catch `ConvergenceError`. The call raises it,
except on Dask input, where `compute()` does.

If you passed calibration years or a `data_start_year` in a narrow NumPy
integer type and saw a `RuntimeWarning` that starts with
`overflow encountered in scalar`, recompute the output of every call that gave
the warning. If you hide warnings, recompute the output of every call with such
years.

If your code handles errors from Dask's `compute()`, include the index call
in the same `try` block. On Dask input, `eddi()` and `percentage_of_normal()`
now raise `CalibrationPeriodError` at the call when the record does not cover
the requested years. With Dask weather inputs, `kbdi()` also checks an
in-memory `mean_annual_precipitation`, scalar or array, at the call.

If a single xarray series now raises `InsufficientDataError`, check that
`data_start_year` identifies the first year of your data and that the
Calibration Period contains 30 years of observations. This check also
applies when a custom `xarray_adapter` function takes its calibration years
by position or uses default years.

If your code reads the calibration-year attributes of xarray `fit_diagnostics()`
output, expect the years that the diagnostics read. When the record does not
cover the requested Calibration Period, they differ from the requested years.

When resuming a fire-weather or Antecedent Precipitation Index calculation,
pass the saved `trailing_gap_days` count as an integer. A boolean now raises
`InvalidArgumentError`. Also check scalar weather inputs before calling
`kbdi()`, `cffwis()` or an FFMC, DMC or DC function with an empty time axis.
Negative precipitation and infinite values now raise `InvalidArgumentError`
even when there are no days to process.

## Upgrade considerations for 3.4.0

Version 3.4.0 deprecates two undocumented names (see
[CF range helpers](#cf-range-helpers-deprecated-in-340)) and changes some
results, output attributes, and error behavior.

### Refit Pearson Type III parameters (3.4.0)

**What a user sees:** SPI, SPEI and SPAI values fitted to Pearson Type III differ from
3.3.0, because the gamma shape now solves its incomplete-beta relation.
Zeros and traces also score higher in calendar steps whose probability of zero is above 0
and whose fitted distribution has mass below zero.

**How to detect it:** look for saved Pearson `fitting_params`, or stored values that a
later run compares with new ones.

**What to change:** fit the parameters again and recompute the stored values.
The changelog lists the size of each change.

### Calls that now raise or compute (3.4.0)

**What a user sees:**

- A `compute` function given a periodicity that is not a `Periodicity` member raises
  `PeriodicityError`, also where 3.3.0 accepted it.
- `pdsi()` raises `ConvergenceError` for a single series that it cannot calibrate, and
  returns NaN for such a cell in a spatial block, where 3.3.0 returned zeros or partly
  finite output.
- A NumPy or scalar secondary input now reaches the kernel under Dask and `apply_ufunc`.
  A custom `xarray_adapter` function that ran with its default value there now receives
  your value.

**What to change:** pass `Periodicity.monthly` or `Periodicity.daily`.
`Periodicity.hourly` standardizes only with `Distribution.empirical`; the gamma and Pearson
transforms raise `InvalidArgumentError` for it.

`pdsi()` needs complete precipitation and PET from the start of the record, not only from
the start of the Calibration Period, through the end of that period. End the Calibration
Period at the last complete year. Calibration also fails if a K factor is not finite, for
example where a calendar month has zero departure. Handle `ConvergenceError` for a single
series and NaN for a cell in a block. A single series whose precipitation is entirely
missing does not raise: `pdsi()` returns NaN outputs, so check them for NaN too. A missing
month after the Calibration Period makes that month and every later month NaN; a single
series gives no warning.

### Output range metadata

Computed xarray outputs, including those that the KBDI CLI writes, omit the input
variable's `valid_min`, `valid_max`, `valid_range`, and `actual_range` attributes.
These attributes describe the input values and can cause CF readers to mask valid index values.
This change does not alter the index values or coordinate attributes.

To declare an output range in a custom `xarray_adapter` registration, use `cf_metadata`.
A `valid_min`, `valid_max` or `valid_range` there replaces the default range for SPI, SPEI and SPAI.
The decorator does not merge the caller's range with the default range.

Each output range is now declared once, so the CLI and the xarray functions agree.
The attribute changes, none of which alters index values:

- The CLI no longer writes `valid_min: -10` and `valid_max: 10` on the PDSI, PHDI, PMDI and Z-index outputs.
  NCEI's own values reach 13.79 (PDSI, PHDI, PMDI) and 19.74 (Z-index), and a reader that honours
  `valid_max` would mask them.
- The CLI no longer writes `valid_max: 10000` on the Thornthwaite PET output.
  It keeps `valid_min: 0`, and `pet_thornthwaite` in Python now writes the same.
- The `spei` function in Python now writes the standardized bounds that the CLI already wrote:
  `valid_min: -3.09` and `valid_max: 3.09`, or 0 to 1 and -1 to 1 for the probability and bounded output scales.
- PNP no longer declares `valid_min: 0` in the CLI or Python. The kernel can return negative ratios from signed precipitation.
- CLI `--pack` writes bounds in storage units for packed variables. For example, a probability's `valid_max` is `10000` with a `scale_factor` of `0.0001`.

If you pack xarray outputs yourself, convert bounds to the stored type and units or remove them before writing.
A reader that applies decoded bounds to stored values can mask valid data.

`standardized_output_bounds` and `spi_output_attributes` still return their 3.3.0 values, with a
deprecation warning; see [CF range helpers](#cf-range-helpers-deprecated-in-340).

## Upgrade considerations for 3.2.0

Version 3.2.0 removes no public API and needs no function-call migration.
Three changes can affect enum introspection, package metadata, or numerical results.

### New `Distribution` members (3.2.0)

**What a user sees:** `Distribution` gains `t_location_scale` and `normal`.
Only `spai()` accepts them. `spi()`, `spei()`, and `standardized_index()` reject them
with `InvalidArgumentError`.

**How to detect it:** look for code that loops over `Distribution`, builds a menu from
it, or matches its members exhaustively.

**What to change:** filter to the members the called index supports.
Code that names a member directly is unaffected.

### Package license metadata (3.2.0)

**What a user sees:** the wheel and sdist metadata declare the SPDX expression
`BSD-3-Clause AND BSL-1.0` in `License-Expression` and list `LICENSE`,
`THIRD_PARTY_NOTICES.md`, and `docs/licensing.md` as `License-File` entries.
The `License :: OSI Approved :: BSD License` classifier is removed.
The licensing terms do not change.

**How to detect it:** check compliance or inventory tooling that reads the
license classifier or expects a single `LICENSE` file.

**What to change:** read `License-Expression` and `License-File` instead.
Building from the sdist now requires `hatchling>=1.27.0`.

### Native results and the CLI worker pool (3.2.0)

A command-line run under an all-ignore NumPy error policy now permits the optional
Rust kernels in its worker processes, so eligible calls can reach them. A missing
extension, a filter that promotes `RuntimeWarning` (or a superclass) to an error, or
context-aware warnings still keep the Python path. A one-dimensional series keeps
`np.convolve` for trailing sums. Default callers and default outputs are unchanged, and the parity contract
remains `rtol = atol = 1e-10`. Use tolerance-based comparisons across backends.
See {doc}`the numerical contract </rust-numerical-contract>`.

See the {doc}`3.2.0 release notes </release-notes-3.2.0>` for the complete upgrade summary.

## Upgrade considerations for 3.1.1

### Python 3.10 support removed (3.1.1)

**What a user sees:** Python 3.10 cannot install 3.1.1 because its
`Requires-Python` constraint is `>=3.11,<3.15`.
An unpinned install can select an older compatible package instead.

**How to detect it:** check `python --version` and the installed package version.
Check deployment images, environment files, and CI jobs for Python 3.10.

**What to change:** upgrade to Python 3.11–3.14 before installing 3.1.1.
If Python 3.10 is required, pin `climate-indices==3.1.0`.

### Output Provenance attributes (3.1.1)

**What a user sees:** xarray and CLI outputs gain `climate_indices_git_commit`,
`climate_indices_provenance_schema_version`, and `climate_indices_provenance` attributes.
Compound Dataset routes are an exception to per-variable storage: they store the record only at Dataset level.
`read_provenance()` accepts a DataArray or Dataset and reads its own attributes.
Use `read_provenance(result)` for these routes, not `read_provenance(result[variable])`.
Existing calculation attributes and the `history` format remain unchanged.

**How to detect it:** inspect output attributes or use
`climate_indices.provenance.read_provenance()`.

**What to change:** update exact attribute comparisons and metadata allowlists
if they reject the new attributes. No numerical or function-call migration is required.
Use `with_source()` when input source identifiers or Dataset attributes must accompany a calculation.
The record does not identify the kernel that ran or guarantee identical results.
The record removes recognized credentials and reduces recognized absolute paths to their file names.
File names can remain. Sanitization does not guarantee anonymity.
Review free-text metadata before sharing outputs.
See {doc}`Dataset provenance </provenance>` for route-specific contents and size limits.

### Pearson fallback errors (3.1.1)

**What a user sees:** post-fit transform and loss-measurement errors propagate
instead of triggering gamma fallback.
Fallback remains available for fit-resolution failures and excessive loss of valid values.

**How to detect it:** check calls that request Pearson fitting with gamma fallback
and previously completed after a post-fit error.

**What to change:** investigate the reported error instead of depending on a gamma retry.
Handle the reported exception where the application can recover.

### Native results and imports (3.1.1)

Additional eligible float64 operations now use the optional Rust backend.
The parity contract remains `rtol = atol = 1e-10`, with matching missing-value positions.
Complete-input KBDI does not promise bitwise identity.
Use tolerance-based comparisons rather than exact comparisons across backends.
See {doc}`the numerical contract </rust-numerical-contract>` for the supported conditions.

Existing enum imports remain valid, including `indices.Distribution` and `compute.Periodicity`.
The shared `climate_indices.vocabulary` definitions preserve object identity and enum pickle compatibility.
No import migration is required.

See the {doc}`3.1.1 release notes </release-notes-3.1.1>` for the complete upgrade summary.

## DataArray index API promotion (3.1.0)

The DataArray index APIs and public `xarray_adapter` interface become Stable.
They introduce no breaking interface changes in minor versions.
This includes index and diagnostic functions that accept DataArrays and return Datasets.
The promotion changes no signatures, return types, numerical algorithms, or calendar rules.
Energy DataArray transforms no longer emit `BetaFeatureWarning`.

`BetaFeatureWarning` remains public in both `climate_indices` and
`climate_indices.exceptions`. Existing imports and warning filters keep working.
The compound Dataset routes and eager event catalogs remain Beta and continue to emit it.
The proposed warning-class removal in #1061 does not apply to this scoped promotion;
there is no public-name removal to migrate.
See [ADR-0012](../adr/0012-xarray-api-stays-beta-through-3.0.0.md) for the decision.
The [compatibility matrix](../xarray_compatibility.md) lists route-specific constraints.
The [xarray migration guide](../xarray_migration.md) gives NumPy-to-DataArray examples.

## Behavior changes in 3.1.0

3.1.0 removes no public name. Two narrow behavior changes can reject calls that
3.0.0 accepted.

### NumPy blocks with 8784 values on the first cell axis (3.1.0)

**What a user sees:** a gridded NumPy array whose first cell axis has exactly
8784 values now raises a shape-validation error that names
`spatial_time_major=True`. 8784 is the hourly period length, so such a block is
ambiguous with a `(years, periods, *cells)` array, as lengths 12 and 366 already
are.

**How to detect it:** look for `(time, 8784, ...)` NumPy inputs to the index
functions.

**What to change:** pass `spatial_time_major=True`, or reorder the cell axes.

### Unknown xarray adapter keywords raise `TypeError` (3.1.0)

**What a user sees:** a function wrapped with `@xarray_adapter()` raises
`TypeError` for an unknown keyword argument. 3.0.0 discarded the keyword silently,
so the result ignored the caller's intended setting.

**How to detect it:** run the calls; the error names the unknown keyword.

**What to change:** correct or remove the keyword. A wrapped function with an
explicit `**kwargs` parameter still receives its extra keywords.

## Breaking changes in 3.0.0

3.0.0 ships seven breaking changes that users hit without a deprecation period.
Each one below states what a user sees, how to detect it, and what to change.

### `compute.scale_values` removed (3.0.0)

**What a user sees:** `from climate_indices.compute import scale_values` or
`compute.scale_values(...)` now raises `ImportError`/`AttributeError`.

**How to detect it:** grep for `scale_values` in code that imports from
`climate_indices.compute`.

**What to change:** call
`compute.prepare_scaled(values, scale, periodicity)` instead. `scale_values` was
a thin pass-through over `prepare_scaled`, which owns the shared preparation
pipeline.

### Daily xarray calendar alignment (3.0.0)

**What a user sees:** {func}`~climate_indices.typed_public_api.spi`,
{func}`~climate_indices.typed_public_api.spei`,
{func}`~climate_indices.typed_public_api.eddi`,
{func}`~climate_indices.typed_public_api.percentage_of_normal`, and
{func}`climate_indices.xarray_adapter.pet_hargreaves` may return **different,
corrected** daily values for any input spanning a non-leap year. Before 3.0.0
the adapter passed daily Gregorian values straight into the NumPy core's
366-day-per-year layout, silently shifting every value after February 28. Inputs
on a supported Gregorian calendar (`standard`, `gregorian`, or
`proleptic_gregorian`) whose daily coordinates begin on January 1 still succeed
— with different numbers, and no error raised. Inputs that previously succeeded
on an unsupported calendar, with daily coordinates that do not begin on
January 1, or with monthly coordinates that do not begin in January, now raise
`CoordinateValidationError` instead of being silently misinterpreted. The NumPy
array API is unaffected.

**How to detect it:** rerun any daily xarray calculation whose time coordinate
spans a non-leap year and compare against a cached result. A run that completes
with shifted numbers is this change; a run that now raises is the new
calendar-origin validation.

**What to change:** nothing is required for supported calendars — the
corrected values are the fix. Confirm the time coordinate uses `standard`,
`gregorian`, or `proleptic_gregorian` and that daily input begins on January 1
(monthly input begins in January), then recompute. See the calendar-alignment
warning and the "Unsupported calendar or calendar origin" pitfall in {doc}`the
xarray migration guide </xarray_migration>`, and
[ADR-0004](../adr/0004-xarray-calendar-semantics.md) for the calendar
semantics behind the correction.

### NumPy gridded input shape guard (3.0.0)

**What a user sees:** {func}`climate_indices.drought.indices.spi`,
{func}`climate_indices.drought.indices.spei`, and
{func}`climate_indices.compute.prepare_scaled` now read a
three-or-more-dimensional NumPy array as a time-major `(time, *cells)` block.
One shape cannot be told apart from a `(years, periods, *cells)` array — a block
whose first cell axis is a calendar period length — and is rejected unless
declared:

```text
Invalid shape of input array: ... -- a (time, *cells) block whose first cell
axis is a calendar period length is ambiguous with a (years, periods, *cells)
array; declare it with spatial_time_major=True
```

The behavior it replaces is not uniform: in 2.4.0 `indices.spei` flattened a
3-D input into one series and returned numbers from the wrong layout, while
`indices.spi` already rejected any 3-D input with a generic shape error, and
`compute.prepare_scaled` did not exist. 3.0.0 rejects the ambiguous shape for
all three, and `indices.spi` accepts declared blocks it used to reject.

Two further NumPy entry points pin their dimension errors to
{class}`DataShapeError <climate_indices.exceptions.DataShapeError>` rather than
to `ValueError`: {func}`climate_indices.drought.indices.eddi` and
{func}`climate_indices.drought.indices.percentage_of_normal` reject **every** undeclared
three-or-more-dimensional input, not only the ambiguous shape. `indices.eddi`
already raised `DataShapeError` in 2.4.0, so only its declared-block acceptance
path is new. `indices.percentage_of_normal` did not: it reached `np.convolve`
with the 3-D array and failed there with numpy's
`ValueError: object too deep for desired array`. In 3.0.0 that call raises
`DataShapeError` instead, carrying `expected_shape` and `actual_shape`, so a
handler catching `ValueError` around it no longer matches.

**How to detect it:** the run raises `ValueError` naming the shape. Callers
moving from `indices.spei` see an error where a flattened result used to come
back; callers moving from `indices.spi` see a shape-specific error and a
declared-block path instead of the generic 1-D/2-D rejection.
`indices.eddi` and `indices.percentage_of_normal` raise `DataShapeError` — a
`ClimateIndicesError`, and not a `ValueError` — for any undeclared 3-D input.

**What to change:** reorder the cell axes so the first one is not a calendar
period length, or pass `spatial_time_major=True` when the array really is a
time-major `(time, *cells)` block. The keyword exists on `indices.spi`,
`indices.spei`, `compute.prepare_scaled`, `indices.eddi`,
`indices.percentage_of_normal`, `indices.pet`, and `palmer.pdsi`; the
package-root `spi()` and `spei()` wrappers accept it and pass it through to
those functions. The xarray adapter declares the keyword for every block it
packs, so only direct NumPy callers are affected. Where a `ValueError` handler
has to keep working across the upgrade, catch `DataShapeError` as well. See
[ADR-0009](../adr/0009-spatial-block-declaration.md).

### PCI February correction (3.0.0)

**What a user sees:** {func}`~climate_indices.typed_public_api.pci` returns
different values. The cumulative day-of-year month-end boundaries had February
written as a month length (28 or 29) instead of its cumulative index: the
February slice was empty, and March absorbed February while starting three days
early in a non-leap year (two in a leap year), re-counting those late-January
days. The direction of the change depends on the rainfall distribution — for
uniform 1 mm/day rainfall the value moves from `9.754549` to `8.337066` for a
366-day input and `8.340026` for a 365-day input, and a series with rain only on
January 29–31 moves from `50.0` to `100.0`.

**How to detect it:** compare a recomputed `pci()` value against a cached one.
Any 365- or 366-day input can move: the total changes when any of the final
three January days (final two in a leap year) is non-zero, or when February and
March both carry rainfall. A February-only check is not enough.

**What to change:** recompute PCI values, and recalibrate any downstream
thresholds tuned against the previous values. The fix landed in
[#846](https://github.com/monocongo/climate_indices/pull/846).

### Periodicity validation type (3.0.0)

**What a user sees:** the periodicity check shared by
{func}`climate_indices.compute.prepare_scaled`,
`compute.transform_fitted_gamma`, `compute.transform_fitted_pearson`,
`compute.gamma_parameters`, and `compute.reshape_values` now raises
{class}`PeriodicityError <climate_indices.exceptions.PeriodicityError>` where
those paths previously raised a bare `ValueError` for an invalid periodicity
argument. Error messages are unchanged. The same change lands on
{func}`climate_indices.drought.indices.spi`, {func}`climate_indices.drought.indices.spei`, and
the other index functions, which previously raised the parent
`InvalidArgumentError` instead of the specialization.

**How to detect it:** look for `except ValueError` around a call that passes a
`periodicity` argument. A run that used to handle the error locally now
propagates it instead, since `PeriodicityError` derives from
`InvalidArgumentError`, not from `ValueError`.

**What to change:** catch `PeriodicityError` — or its parent
`InvalidArgumentError`, the type the troubleshooting guide documents for
`Invalid periodicity argument` — imported from `climate_indices.exceptions`.
Where a `ValueError` handler has to keep working across the upgrade, catch both.
The exception's `valid_values` attribute reads
`"Periodicity.monthly, Periodicity.daily"`; the message text is unchanged. Sub-daily
standardization then added `Periodicity.hourly`, so both the attribute and the
message's supported-values list name three members now; a check written against the
exact string must accept the third value.

A related but non-breaking change: a missing required named dimension (for
example a time dimension absent from an xarray input) now raises
{class}`DimensionMismatchError <climate_indices.exceptions.DimensionMismatchError>`
instead of `CoordinateValidationError`. `DimensionMismatchError` derives from
`CoordinateValidationError`, so existing handlers keep catching it.

### Gamma probability of zero from the calibration period (3.0.0)

**What a user sees:** gamma {func}`~climate_indices.typed_public_api.spi`,
`indices.standardized_index()`, {func}`~climate_indices.typed_public_api.spei`,
and `compute.transform_fitted_gamma()` can return different values. The gamma
probability of zero, the mass placed below the fitted distribution, was the
zero count over every year of the record, with missing years counted in the
denominator, while `alpha` and `beta` came from the calibration period. It is
now the calibration period's zero count over its non-missing values, as the
Pearson Type III fit already computed it. A gamma `fitting_params` dictionary
may supply it as `prob_zero`, and `compute.transform_fitted_gamma()` takes it
as `probabilities_of_zero`; either must lie in `[0, 1]`, with NaN for a step
whose zero mass is undefined. `fit_diagnostics()` reports the same value for
gamma and returns it in `parameters`.

**How to detect it:** a full-record calibration of complete years, at scale 1,
with no missing value and no `prob_zero` key is bit-identical. Outside those
conditions an output moves when:

- its input holds a zero (for SPEI, an exact zero in the offset P − PET series)
  at a calendar step whose calibration zero fraction differs from the whole
  record's. That happens when the calibration period is shorter than the
  record, or holds a missing value, which includes the NaN padding of a record
  that ends partway through a year and the leading `scale − 1` values of a
  scaled series. Every value at that step moves, not only its zeros;
- a gamma `fitting_params` already carried `prob_zero` or
  `probabilities_of_zero`. Gamma ignored the key, which now sets the zero mass,
  so every value can move even without zeros;
- a step has no calibration data. Its zeros are now NaN rather than an extreme
  drought.

SPI whose Pearson Type III fit falls back to gamma moves the same way, and a
direct `compute.transform_fitted_gamma()` call now reads a masked entry as
missing.

**What to change:** recompute affected outputs. To reproduce a previous gamma
result, pass the zero fraction of the scaled values over every year of the
record, the NaN-padded final year included, as `fitting_params["prob_zero"]`
(or as `probabilities_of_zero` to `compute.transform_fitted_gamma()`), and
drop a `prob_zero` key that the previous release ignored. To keep a reused
gamma fit's zero mass fixed across datasets, save the calibration period's zero
fraction as `prob_zero` alongside `alpha` and `beta`, as `fit_diagnostics()`
returns it. See
[ADR-0015](../adr/0015-zero-handling-in-standardized-indices.md).

### Calibration Period windows the record cannot represent (3.0.0)

**What a user sees:** a calibration window whose first year is after its last
(for example `calibration_year_initial=2010, calibration_year_final=2000`) now
raises `CalibrationPeriodError` from every index. So does
{func}`climate_indices.drought.indices.percentage_of_normal` for any window its record
does not cover: one that starts before the data, ends after the last year the
data reaches, or starts after the data. `CalibrationPeriodError` is both an
`InvalidArgumentError` and a `ValueError`, so a handler for either still catches
it. Through 3.4.1, one case differs: for a reversed window on a 1-D in-memory
`DataArray` containing NaNs (for `spei`, NaNs in the precipitation), `spi`,
`spei`, `standardized_index` and the standardized energy indices raise
`InsufficientDataError`, which is neither. Later releases raise
`CalibrationPeriodError` there too. They also raise it at the call when a fitted
index gets Dask-backed input; through 3.4.1, that error came at `compute()`.
Before 3.0.0, a reversed window gave all-NaN from the fitted indices (or, when it
ended before the record, a fit on some other rows of it), and
`percentage_of_normal` gave all-NaN for a reversed window or one that starts
after the record, or averaged only the years that exist for one that ends past
the data. Its window is now measured in years rather than 12 steps per year, so
a window longer than a daily record is rejected, and a window ending in the
record's partial final year is accepted.

The window is now checked before anything else can return early. An all-missing
input with a reversed window raises from `spi`, `spei`, `standardized_index`,
`eddi` and `percentage_of_normal`, where it used to come back as missing values;
`eddi` and `percentage_of_normal` also reject a window the record does not cover.
A window that passes still returns the missing input unchanged. Palmer,
`fit_diagnostics` and the flood indices already checked it. `spi`, `spei` and
`standardized_index` also reject a reversed window when a complete
`fitting_params` set is supplied, where the supplied parameters used to skip the
check and transform the values anyway.

**How to detect it:** look for `percentage_of_normal` calls with a fixed window,
such as 1981-2010, on records that may end earlier, and for code that expects
all-NaN output instead of an exception from a reversed or uncovered window.
The logged `calculation_failed` event for `percentage_of_normal` now carries
`error_type="CalibrationPeriodError"`.

**What to change:** pass a window the record covers, for example
`min(calibration_year_final, last_data_year)`. A reversed window is a swapped
argument pair. The fitted indices (`spi`, `spei`, `standardized_index`,
`fit_diagnostics`) keep clamping a window that is not reversed to the record, so
no change is needed there. A window the record covers returns the same numbers.

## `spi` console script (removed in 3.0.0)

The `spi` console script (`climate_indices.__spi__:main`) is removed in 3.0.0
(#919). Its deprecation warning was added during the 3.0.0 cycle and shipped in
no release, so no released version warned before the removal: 2.4.0 is the last
release that ships the script, and it emits no warning when the script is run.
From 3.0.0 on the `climate_indices.__spi__` module is gone, so imports of it and
invocations of the `spi` command raise the usual import and shell errors.

Use `climate_indices --index spi` instead, with two caveats:

- The `--save_params` and `--load_params` options, which cache fitted SPI
  distribution parameters in a NetCDF file, are retired along with the script
  rather than migrated to `climate_indices` (#957). Fitting parameters remain
  available at the library level: fit the scaled values once with
  `compute.gamma_parameters()` or `compute.pearson_parameters()`, then pass
  the parameters as a dict — `{"alpha": ..., "beta": ...}` for gamma,
  `{"prob_zero": ..., "loc": ..., "scale": ..., "skew": ...}` for Pearson —
  as the `fitting_params` argument of `indices.spi()`. The SPI
  section of the documentation index shows the gridded workflow. For SPEI, fit
  the series SPEI itself prepares -- precipitation clipped at zero, minus PET,
  plus the 1000 mm offset, then scaled -- and pass those parameters to
  `indices.spei()`; the SPI workflow's precipitation series fits a different
  distribution and its parameters are accepted without validation.
- For multi-scale runs, `climate_indices --index spi` reopens and stages the
  precipitation input once per scale, while the `spi` script stages it once
  for all scales. Large multi-scale batches may therefore need more time and
  memory after migrating.
