# Choose a distribution and calibration period

Goal: pick a distribution and calibration period deliberately, and read back what
a run was parameterized with. SPI and SPEI are fitted against a distribution over
a calibration period; `eddi`, `percentage_of_normal`, and the Palmer indices are
ranked or fitted over one too, while PET and PCI take no calibration period. The
choices come from the caller, and few of them are validated: no index rejects an
unrepresentative baseline, and SPI and SPEI silently widen a calibration request
that falls outside the record. What each index measures is in {doc}`algorithms`;
the value contract is in {doc}`data_requirements`.

## Prerequisites

- Input that satisfies {doc}`data_requirements`: complete chronological months, the
  366-day daily layout or Gregorian coordinates, declared units, and the missing
  values marked.
- The years the input covers and the number of valid observations in the
  calibration period. See [Calibration period](data_requirements.md#calibration-period)
  for the xarray functions that check for 30 years of non-NaN data.
- For a gridded fit, a sense of how zero-inflated the precipitation is.

## Choose the distribution

SPI and SPEI take a `distribution` argument. The command line has no distribution
option: for every requested scale it writes one SPI result per distribution `spi()`
accepts (gamma and Pearson Type III) and one SPEI result per distribution `spei()`
accepts (gamma, Pearson Type III, log-logistic and gev).
Each requested Timescale requires four SPEI fits.

- Use `indices.Distribution.gamma` as the starting point: it is the choice
  recommended by McKee et al. (1993), estimates few parameters, and is the right
  fit for strongly zero-inflated precipitation.
- Use `indices.Distribution.pearson` for highly skewed data, or when a gamma fit
  is poor by the Kolmogorov-Smirnov check (p < 0.05). It has more parameters and
  needs more data for a stable estimate.
- Use `indices.Distribution.loglogistic` for SPEI when you want the distribution
  that SPEIbase and the R `SPEI` package standardize with. It fits Hosking's
  generalized logistic with unbiased-PWM L-moments. It is SPEI-only: on `spi()`
  and `standardized_index()` a non-negative series has a physical zero mass that
  the log-logistic path does not place, so those surfaces reject it
  ([ADR-0016](adr/0016-log-logistic-distribution-for-spei.md)). SPEI's `P - PET`
  series is offset and has no physical zero mass, so it accepts the fit directly.
- Use `indices.Distribution.gev` for SPEI when you want to test whether a
  generalized extreme value fits the `P - PET` series better than the log-logistic
  or gamma; it is a candidate for the distribution-suitability tools of
  [ADR-0028](adr/0028-distribution-suitability-contracts.md), not a default. It
  fits Hosking's GEV by L-moments, and its shape is Hosking's `k`, which is SciPy's
  `genextreme` `c`: positive for a distribution bounded above, negative for a
  heavy upper tail. A value beyond the finite end of the fitted support scores
  the extreme index (it is clipped at the usual limit). A calendar step whose
  L-moments are invalid for a GEV, such as a sample of fewer than four values or an
  L-skewness of magnitude 1 or more, is missing, with no gamma fallback. It is
  SPEI-only for the same reason as the log-logistic: `spi()` and
  `standardized_index()` reject it.
- Use `indices.Distribution.empirical` on `standardized_index()` when the record is
  long enough to rank against, or the series is signed. It fits nothing: a value's
  probability is its plotting position `(1 + k) / (n + 2)` among the `n` valid
  calibration values at its calendar step, `k` of them at or below it, the convention
  of the SEI R package. Allen & Otero (2023) recommend it above roughly 100
  observations. A step with fewer than ten valid calibration values is missing. For
  daily data with NaN at 29 February of non-leap years, that includes 29 February
  unless the calibration period spans ten leap years; `utils.transform_to_366day`
  fills the day instead. No value scores beyond the calibration range. It has no zero mass, so
  `zero_handling` does not apply, and no `fitting_params`. Pass `clip_negatives=False`
  to keep a signed series such as residual load; gamma and Pearson Type III reject
  negatives under that setting rather than clip them (ADR-0019).
- Use `indices.Distribution.beta` on `standardized_index()` for a series bounded by
  `[0, 1]`, such as a wind or PV capacity factor, with
  `aggregation="mean"` so a window stays inside the support. It fits the interior
  values by the method of moments and treats the exact 0s and 1s as point masses at
  the boundaries, so a value outside `[0, 1]` is an error rather than something to
  clip ([ADR-0024](adr/0024-beta-distribution-for-bounded-series.md)). Only
  `standardized_index()` accepts it, and no independent beta implementation is
  available to validate the fit against, so treat its evidence as specification and
  regression until one is matched.

The fallout of an unstable Pearson fit differs by index: SPI falls back to gamma
for that fit, while SPEI does not fall back at all, so check the Pearson fit
before committing to it there. {doc}`data_requirements` has the error contract
for each path. On gridded input the SPI fallback is per spatial block, so a block
whose fit fails is standardized with gamma while its neighbours use Pearson — see
[ADR-0009](adr/0009-spatial-block-declaration.md). {doc}`checking-distribution-fit`
is the full choice workflow: relative comparison with `compare_distributions`,
goodness of fit, category impact, seasonal uniformity and reference agreement,
with a [worked notebook](https://github.com/monocongo/climate_indices/blob/main/notebooks/check_distribution_suitability.ipynb).
A KS p-value below 0.05 flags a fit to inspect, not a calibrated test on
independently held-out data.

:::{note}
**Finite-sample variance: Pearson Type III vs. Gamma.** Even under a fixed
60-year Calibration Period, estimating three parameters with L-moments leaves
more finite-sample spread in the standardized series than fitting the
two-parameter Gamma distribution. In Spade, de Beurs, and Shafer (2020,
[doi:10.1175/JAMC-D-19-0272.1](https://doi.org/10.1175/JAMC-D-19-0272.1),
main text and Appendix A), across the 344 U.S. climate divisions over a fixed
1931–1990 Calibration Period (September SPI-3 and SPI-6), Pearson Type III
left roughly 63% of divisions with sample standard deviation outside
`[0.99, 1.01]` (218 of 344 for SPI-3 and 216 of 344 for SPI-6), compared with
12 of 344 (3.5%) under maximum-likelihood Gamma. On this library's committed
344-division fixture (`tests/fixture/palmer`) over the same 1931–1990 window, the
sample standard deviation of the September values behaves alike:
`indices.Distribution.pearson` (L-moments) leaves ~64% of divisions outside
`[0.99, 1.01]` (`p05–p95` `[0.971, 1.027]` for SPI-3 and `[0.974, 1.026]` for
SPI-6), versus 13 of 344 (~3.8%) at either Timescale under
`indices.Distribution.gamma` (Thom, 1958). Those shares hold for 60 years only. A
gamma fit puts the sample standard deviation near `sqrt(n / (n - 1))` for `n`
years, 1.008 at 60 and 1.017 at 30, so on a 30-year window most divisions fall
outside `[0.99, 1.01]` under either distribution. What stays smaller under gamma is
the spread between divisions: for SPI-3 over 1961–1990 on the same fixture,
`p05–p95` is `[1.017, 1.018]` under gamma and `[0.962, 1.037]` under Pearson Type
III. Prefer `indices.Distribution.gamma` when a uniform standard deviation across
locations is the priority; keep `indices.Distribution.pearson` when matching
NOAA/NCEI's Pearson Type III convention, and account for that wider finite-sample
spread.
:::

To standardize new data against a fit computed once — a projection run, or a rerun
that must not refit — compute the parameters and pass them as `fitting_params`
(gamma: `alpha`, `beta`, `prob_zero`; Pearson: `prob_zero`, `loc`, `scale`, `skew`;
beta: `alpha`, `beta`, `prob_zero`, `prob_one`).
{doc}`workflow-examples` has the fit-and-reuse example and the scale-matching
caveat. Two limits apply. Gamma `alpha` and `beta` fix the continuous part of the
distribution only; the zero mass is counted from the values each call receives
unless the saved `fitting_params` also carries `prob_zero` (or the deprecated
`probabilities_of_zero`), which then sets the mass too and makes the gamma set
complete (ADR-0015). Without it, a call whose record does not cover the
calibration period, as in most projection runs, counts the mass over other years
and emits `CalibrationPeriodClampedWarning`. And per-cell parameter arrays align
only for input with three or more dimensions: time-major input on the NumPy API, or
an xarray call to `spi()`, `spei()`, or `fit_diagnostics()` that keeps each cell
dimension in one chunk, in memory or Dask-backed. The xarray adapter passes one
`fitting_params` value to every Dask block, so a run that splits the cells should
reuse period-only parameters, or let each block fit. The xarray
`standardized_index()` and any 2-D `(time, station)` DataArray are standardized one
cell at a time with that same value, so select each cell's parameters and make one
call per cell.

## Choose a zero-handling mode

SPI and `standardized_index()` take a `zero_handling` argument that places the
probability mass of exact zero accumulations when the fit is transformed; SPEI
does not, because its `P − PET` series has no physical zero mass (ADR-0015).

- `"classic"` (the default) scores a zero at `Φ⁻¹(p0)`, the top of the zero mass.
  It matches NOAA/NCEI and SPEIbase output, so keep it whenever results are
  compared with those products. For Pearson Type III the zero mass in every mode
  also holds any fitted probability below zero, `p0 + (1 − p0)·F(0)`.
- Where zeros are common — arid cells, dry seasons, daily and short-timescale SPI
  — `p0` can exceed 0.5, and a completely dry period then scores `SPI ≥ 0`. Use
  `"center_of_mass"` or `"mean_zero"` there. `"center_of_mass"` (Stagge et al.,
  2015) scores a zero at the centre of the mass, giving an ideal probability-scale
  mean of 0.5; `"mean_zero"` (Allen & Otero, 2024) gives the conditional mean of
  the mass, an ideal normal-scale mean of 0.

Both non-classic modes move the zero mass only. For Pearson Type III a positive
trace value below 0.0005 shares a zero's position where `0 < p0 < 1`, so it moves
too. The beta distribution applies the mode to both of its boundary masses, placing
a one at the mirror of a zero's position about 1/2; its own point-mass contract is in
[ADR-0024](adr/0024-beta-distribution-for-bounded-series.md). The formulas and their
edge cases are in {doc}`algorithm-reference`.

## Choose an aggregation

`standardized_index()` takes a keyword-only `aggregation` that decides whether each
window of `scale` time steps is accumulated before the fit — the default, and what
`spi()` and `spei()` always do — or averaged over it (ADR-0019). A mean is the window
sum divided by `scale`, so a window holding a missing value is missing either way, and
the default leaves every existing result unchanged.

- `"sum"` (the default) accumulates the window. It is what SPI and SPEI mean, and it is
  the right choice for a series whose accumulated value is what carries the information.
- Use `"mean"` when the series is bounded and a value means something other than an
  accumulation: a capacity factor averaged over a week stays in [0, 1], where its sum
  does not. Keeping the value in the series' own range also keeps it fittable by a
  distribution whose support is that range, such as beta.

Where standardization is rank-based, the choice does not change the result at all: a sum
is its mean multiplied by `scale`, so the ranked probabilities are identical. Choose on
what the accumulated value is meant to represent. `standardized_index()` and
`indices.fit_diagnostics()` expose the argument on the NumPy path; the xarray adapter and
the CLI carry the default. Diagnostics taken with one aggregation describe a fit for that
aggregation, so reuse the same one when passing the parameters back.

## Choose the calibration period

- 30 years is the documented minimum. On the NumPy path a shorter period emits
  `ShortCalibrationWarning`, and more than 20% missing values inside the period
  warns about fitting reliability. A single-series in-memory xarray input that
  contains missing values is checked against the same threshold and raises
  `InsufficientDataError` when the window falls short, unless `fitting_params`
  supplies the whole fit. A window the record
  does not cover is fitted on the years it does cover, or on the whole record,
  with a `CalibrationPeriodClampedWarning`, and the check reads those years.
  Gridded in-memory inputs and Dask-backed inputs skip
  that check, so confirm your own coverage there. {doc}`data_requirements` is
  the full contract.
- The period must fall inside the input's year coverage. Matching it there is the
  caller's responsibility for SPI and SPEI: a request outside the record is
  clamped as described above, with a warning and not an error, and the result
  metadata records the years the fit used rather than the years you asked for.
  Gamma `alpha` and `beta` supplied without `prob_zero` are not refitted, but the
  zero mass is counted over the clamped years, with the same warning, and the
  metadata records those years. `standardized_index()` does the same for a beta
  `prob_zero` or `prob_one` that is left out.
  With a complete `fitting_params` set nothing is fitted, and the metadata keeps
  your request. `fit_diagnostics()` differs: it scores the supplied parameters on
  the record's values, so its metadata still holds the years it read, and no
  warning says that they changed. The exception for both is a complete Pearson
  Type III set that is unusable for most values: it falls back to a gamma fit,
  which emits the warning. `eddi` and `percentage_of_normal` raise `CalibrationPeriodError`
  instead of clamping.
- On the command line, `--calibration_start_year` and `--calibration_end_year`
  set the period. SPI, SPEI, PNP and the Palmer indices require both; EDI, the
  Flood Index and the standardized energy indices infer an omitted year from the
  input (see the [command-line reference](reference.md#command-line-interface)).
  The xarray API infers both from the `time` coordinate
  when they are omitted, and records inferred years in the result either way;
  pass them explicitly in anything published or compared, so the baseline is
  visible in the call itself and does not move with the coordinate values.
- Prefer a WMO-recommended normal period (for example 1991-2020), avoid periods
  with major gaps, and revisit the baseline when the climate record moves on. The
  selection guidance behind these rules is in {doc}`algorithms`. The
  [notebook](https://github.com/monocongo/climate_indices/blob/main/notebooks/zarr_dask_spi_spei.ipynb)
  works through a full run that passes an explicit 1981-2010 period.

:::{warning}
**Operational updates and sliding-window drift.** On the xarray API, omitting
`calibration_year_initial` and `calibration_year_final` invokes
`_infer_calibration_period()`, which spans the full `time` coordinate of the
input. In recurring operational updates that append new months or years to an
archive, that inferred Calibration Period takes in the new values on every run, even
while the inferred years stay the same, and shifts historical standardized values
retroactively. Spade, de Beurs, and Shafer
(2020, *J. Appl. Meteor. Climatol.*, **59**, 1469–1480,
[doi:10.1175/JAMC-D-19-0272.1](https://doi.org/10.1175/JAMC-D-19-0272.1)) showed
that NOAA/NCEI's operational `nClimDiv` SPI dataset developed widespread
regional drought over- and underestimation over its documented 1931–1990
Calibration Period because the operational pipeline calibrated over a sliding
full period of record (1895–2019 in their study) rather than a fixed window.
:::

For recurring operational pipelines, lock the Calibration Period and fail fast
if it drifts:

- **Lock the Calibration Period explicitly or with complete `fitting_params`.**
  When the archive continues to cover the Calibration Period, pass
  `calibration_year_initial` and `calibration_year_final` on every xarray call
  (and `--calibration_start_year` / `--calibration_end_year` on the CLI, which
  rejects missing flags before opening inputs for SPI, SPEI, PNP, and the
  Palmer indices). When operational updates run on a shorter rolling window or
  projection record that no longer covers the Calibration Period, fit once over
  the fixed window — for example with `fit_diagnostics()` — and pass the
  complete `fitting_params` mapping (`alpha`, `beta`, and `prob_zero` for gamma;
  `prob_zero`, `loc`, `scale`, and `skew` for Pearson Type III) alongside the
  same Timescale so later calls neither refit nor recount boundary masses (see
  {doc}`workflow-examples`). `fit_diagnostics()` fits those two families only. For
  the others, fit the scaled series with `loglogistic_parameters()`,
  `gev_parameters()`, or `beta_parameters()` from `climate_indices.compute`, and
  pass `loc`, `scale`, and `shape`, or for beta `alpha`, `beta`, `prob_zero`, and
  `prob_one`.
  Save the parameters of the family that `distribution_used` reports, and pass
  that distribution when you reuse them: a Pearson Type III fit that fell back to
  gamma leaves `loc`, `scale`, and `skew` NaN, and passing those makes a later
  call refit on its own record or, where at least half of its valid values are
  zeros, can return NaN for the rest without a warning. The fallback is decided
  per fitted block, so a
  chunked fit can report both families, and so can `(time, station)` input, where
  each station is its own block. One call takes one distribution, so save the
  block boundaries too, then load each block into memory and standardize it in its
  own call with that block's family and parameters. For SPEI, fit the series that
  `spei()` standardizes, `precip.clip(min=0) - pet + 1000` with both inputs in
  millimeters. `spei()` itself never falls back to gamma, so where a Pearson Type
  III fit of that series reports `gamma`, the saved gamma parameters do not
  reproduce a direct Pearson Type III `spei()` call, and there are no Pearson
  parameters to save: keep the Calibration Period in the record and let `spei()`
  fit there. Otherwise, pass the original precipitation and PET to `spei()` with
  the saved parameters. Saved parameters do not relax the calendar rules: each later
  record must still begin in January (on January 1 for daily input), and its
  first `scale - 1` steps are NaN, so start it early enough to cover that warm-up.
  Per-cell `fitting_params` arrays align only on the calls named under
  [Choose the distribution](#choose-the-distribution). For
  `(time, station)` input, make one call per station with that station's family and
  parameters, and do not pass full-grid parameter arrays into an xarray call whose
  spatial cell dimensions are chunked across Dask blocks. An in-memory xarray call
  on a single series that contains a NaN still applies the 30-year check described
  above, even when saved parameters leave nothing to fit, so a 2011–2020 station
  record with one missing month raises `InsufficientDataError`. For such a record,
  pass the series Dask-backed with time in one chunk (`series.chunk(time=-1)`), or
  use the NumPy API.
- **Treat `CalibrationPeriodClampedWarning` as an error.** SPI, SPEI, and
  `standardized_index()` clamp an uncovered Calibration Period with a warning
  rather than raising (see
  [CalibrationPeriodClampedWarning](troubleshooting.md#calibrationperiodclampedwarning)).
  In production Python code, register
  `warnings.filterwarnings("error", category=CalibrationPeriodClampedWarning)`
  after importing `CalibrationPeriodClampedWarning` from
  `climate_indices.exceptions`. With `pytest`, pass
  `-W error::climate_indices.exceptions.CalibrationPeriodClampedWarning`, or list
  the same filter without the `-W` under `filterwarnings` in `pyproject.toml`. Do not
  rely on `python -W error::climate_indices.exceptions.CalibrationPeriodClampedWarning`
  at interpreter startup: CPython evaluates `-W` and `PYTHONWARNINGS` before
  `site` adds installed packages to `sys.path`, so third-party warning classes
  are ignored with an invalid-module message. A Dask-backed result warns when it is
  computed, not when it is built, so keep the filter active there. Worker processes,
  under `scheduler="processes"` or on a distributed cluster, do not inherit a filter
  registered only in the caller. The command line has no option to promote the
  warning: it clamps, writes its output, and exits normally. In both cases, check
  the recorded years, as below.
- **Verify effective calibration years in Output Provenance (at fit time and on
  output).** Call `read_provenance()` from `climate_indices.provenance` (see
  {doc}`provenance`) and assert that
  `record["parameters"]["calibration_year_initial"]` and
  `record["parameters"]["calibration_year_final"]` match the intended
  Calibration Period. Output Provenance persists when outputs are written to
  NetCDF or Zarr. The NumPy API returns no Output Provenance, so store the years
  with its results yourself. When a call fits parameters, it records the effective years
  the fit actually used; when a call reuses a complete `fitting_params` set,
  fitting is skipped and Output Provenance records only the requested years
  passed to that call. A complete Pearson Type III set that is unusable for most
  values is refitted with gamma, and the record still names the requested years, so
  only the clamping warning shows that other years were used. Therefore, always
  check the originating calibration years
  on a parameter array of the fit output itself (for example,
  `read_provenance(fit["alpha"])` under error-escalated
  `CalibrationPeriodClampedWarning`) and store that originating Calibration
  Period, Timescale, and distribution alongside your saved `fitting_params` artifact
  so reuse jobs verify the artifact's origin rather than relying solely on the requested
  years.

## Verify the choices

Fit a sample of your data and read the warnings and the result metadata back:

```python
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from climate_indices import spi
from climate_indices.drought.indices import Distribution

rng = np.random.default_rng(42)
precip = xr.DataArray(
    rng.gamma(shape=2.0, scale=15.0, size=40 * 12),
    coords={"time": pd.date_range("1981-01-01", periods=40 * 12, freq="MS")},
    dims=["time"],
    attrs={"units": "mm"},
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = spi(
        values=precip,
        scale=3,
        distribution=Distribution.gamma,
        calibration_year_initial=1981,
        calibration_year_final=2010,
    )

print([f"{warning.category.__name__}: {warning.message}" for warning in caught])
print(result.attrs["distribution"], result.attrs["calibration_year_initial"])

# The recorded years are the ones the fit used. They differ from the requested
# ones when the record does not cover the request.
years = precip["time"].dt.year
print("coverage:", int(years[0]), int(years[-1]))
```

A `GoodnessOfFitWarning` or `ShortCalibrationWarning` here is a fit report, not a
failure — decide whether the period or distribution should change. Under
`scheduler="processes"` those warnings are raised in the workers, so they appear
on the workers' stderr rather than in `caught` ({doc}`performance` explains the
scheduler choice). The result records `distribution` and the
calibration years the fit used, alongside `scale` and `climate_indices_version`.

### Lock and verify an operational Calibration Period

Combine `warnings.filterwarnings`, `read_provenance()`, and saved
`fitting_params` to enforce a fixed Calibration Period across operational
updates:

```{doctest} choosing-parameters-operational
>>> import warnings
>>> import numpy as np
>>> import pandas as pd
>>> import xarray as xr
>>> from climate_indices import fit_diagnostics, spi
>>> from climate_indices.drought.indices import Distribution
>>> from climate_indices.exceptions import CalibrationPeriodClampedWarning
>>> from climate_indices.provenance import read_provenance
>>>
>>> rng = np.random.default_rng(42)
>>> raw = rng.gamma(shape=2.0, scale=15.0, size=40 * 12)
>>> # Include dry spells so 3-month sums contain exact zeros (prob_zero > 0).
>>> for year in range(0, 40, 4):
...     raw[year * 12 : year * 12 + 3] = 0.0
>>> precip = xr.DataArray(
...     raw,
...     coords={"time": pd.date_range("1981-01-01", periods=40 * 12, freq="MS")},
...     dims=["time"],
...     attrs={"units": "mm"},
... )
>>>
>>> # 1. Lock an explicit Calibration Period and verify both provenance and values
>>> #    against an independent fit restricted to 1981–2010.
>>> locked = spi(
...     precip,
...     scale=3,
...     distribution=Distribution.gamma,
...     calibration_year_initial=1981,
...     calibration_year_final=2010,
... )
>>> prov = read_provenance(locked)
>>> (prov["parameters"]["calibration_year_initial"], prov["parameters"]["calibration_year_final"])
(1981, 2010)
>>> baseline_only = spi(
...     precip.sel(time=slice("1981-01-01", "2010-12-01")),
...     scale=3,
...     distribution=Distribution.gamma,
...     calibration_year_initial=1981,
...     calibration_year_final=2010,
... )
>>> bool(np.allclose(locked.sel(time=slice("1981-01-01", "2010-12-01")), baseline_only, equal_nan=True))
True
>>>
>>> # 2. Fail fast if a requested Calibration Period is not covered by the record.
>>> with warnings.catch_warnings():
...     warnings.filterwarnings("error", category=CalibrationPeriodClampedWarning)
...     try:
...         spi(
...             precip,
...             scale=3,
...             distribution=Distribution.gamma,
...             calibration_year_initial=1970,
...             calibration_year_final=2010,
...         )
...     except CalibrationPeriodClampedWarning:
...         print("clamping blocked")
clamping blocked
>>>
>>> # 3. Fit once under error-escalated clamping, verify the fit's own calibration
>>> #    years and nonzero prob_zero, and reuse complete fitting_params later.
>>> with warnings.catch_warnings():
...     warnings.filterwarnings("error", category=CalibrationPeriodClampedWarning)
...     fit = fit_diagnostics(
...         precip,
...         scale=3,
...         distribution=Distribution.gamma,
...         calibration_year_initial=1981,
...         calibration_year_final=2010,
...     )
>>> fit_prov = read_provenance(fit["alpha"])
>>> fit_window = (
...     fit_prov["parameters"]["calibration_year_initial"],
...     fit_prov["parameters"]["calibration_year_final"],
... )
>>> fit_window
(1981, 2010)
>>> bool((fit["prob_zero"] > 0).any())
True
>>> saved_artifact = {
...     "calibration_window": fit_window,
...     "scale": 3,
...     "distribution": str(fit["distribution_used"].item()),
...     "fitting_params": {
...         "alpha": fit["alpha"].values,
...         "beta": fit["beta"].values,
...         "prob_zero": fit["prob_zero"].values,
...     },
... }
>>> later = precip.sel(time=slice("2011-01-01", "2020-12-01"))
>>> assert saved_artifact["calibration_window"] == (1981, 2010)
>>> with warnings.catch_warnings():
...     warnings.filterwarnings("error", category=CalibrationPeriodClampedWarning)
...     updated = spi(
...         later,
...         scale=saved_artifact["scale"],
...         distribution=Distribution(saved_artifact["distribution"]),
...         calibration_year_initial=saved_artifact["calibration_window"][0],
...         calibration_year_final=saved_artifact["calibration_window"][1],
...         fitting_params=saved_artifact["fitting_params"],
...     )
>>> updated_prov = read_provenance(updated)
>>> (
...     updated_prov["parameters"]["calibration_year_initial"],
...     updated_prov["parameters"]["calibration_year_final"],
... )
(1981, 2010)
>>> # Compare after the 2-month warmup of the 3-month Timescale.
>>> bool(
...     np.allclose(
...         updated.isel(time=slice(2, None)).values,
...         locked.sel(time=slice("2011-03-01", "2020-12-01")).values,
...     )
... )
True
```
