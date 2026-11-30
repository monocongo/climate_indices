# xclim adapter

SPI, SPEI and PET through `xclim` 1.0.0, pinned by `uv.lock` in this directory
(REFIMPL-12, [#1614](https://github.com/monocongo/climate_indices/issues/1614)).
The pin is the one of `comparators.lock.yaml`. The `xclim` 0.62.0 pin in `tests/fixture/energy_cpc/` belongs
to that wind-profile comparison and is separate.

```bash
uv run --locked --project intercomparison/adapters/xclim python intercomparison/adapters/xclim/adapter.py run <request.json> <out_dir>
```

The contract is that of the [harness](../../README.md). [`mapping.py`](mapping.py) turns the request's positions into
arguments and into the effective method; `adapter.py` calls xclim.

## Requests

| Request index | Inputs | Required positions | Output |
| --- | --- | --- | --- |
| spi | precip | scale, distribution, estimator, calibration_period | spi |
| spei | precip, pet (same declared units) | scale, distribution, estimator, calibration_period | spei |
| pet | named after xclim arguments (tasmin, tasmax, tas, hurs, rsds, rsus, rlds, rlus, sfcWind, pr), each with units | pet_method, latitude | pet, mm per time step |

## Method positions to xclim arguments

The rows are `mapping.MAPPING`, and a test keeps them identical. The first column is an axis id of
`method_spec.schema.json`, plus the adapter's own `scale` and PET positions. An **argument** row is selected by the
position. A **fixed** row is one xclim cannot honour: the effective method states what xclim does whatever was
requested, and the driver records a `method:` warning when the two differ.

| Position | Status | xclim argument | Note |
| --- | --- | --- | --- |
| `accumulation` | fixed | none | rolling mean over `window`; a missing value propagates |
| `scale` | argument | window | months |
| `calendar_grouping` | fixed | none | calendar month, because the adapter passes freq='MS' |
| `calibration_period` | argument | cal_start, cal_end | xclim slices silently; the window it applied is reported |
| `distribution` | argument | dist | gamma, fisk, lognorm, genextreme |
| `estimator` | argument | method | thom_closed_form (gamma APP), app, ml |
| `location_offset` | argument | fitkwargs floc | fixed_0 passes floc=0; gamma, fisk and lognorm then fit only values above 0 |
| `zero_handling` | argument | prob_zero_interpolation, plotting_position_zero | SPI only; SPEI is never zero-inflated |
| `plotting_position` | fixed | none | parametric fit; the zero position is under zero_handling |
| `inverse_normal` | fixed | none | scipy norm ppf |
| `output_bound` | fixed | none | clipped to +-8.21 |
| `missing_data_minimum_sample` | fixed | none | NaN propagates through the window; the fit needs 2 values, for SPI 2 nonzero values |
| `fit_failure` | fixed | none | a NaN parameter gives NaN, silently; SPI still scores zeros |
| `pet_method` | argument | method | BR65, HG85, TW48, MB05, FAO_PM98, DA02 or the long names |
| `latitude` | argument | lat | degrees north |
| `peta` | argument | peta | MB05 only; xclim's default is reported when absent |
| `petb` | argument | petb | MB05 only; xclim's default is reported when absent |

`zero_handling` tokens, as `prob_zero_interpolation` / `plotting_position_zero`:

| Token | Arguments | A zero scores the inverse normal of |
| --- | --- | --- |
| mass_n0_over_n (default) | upper / ecdf | n0 / n |
| mass_n0_over_n_plus_1 | upper / weibull | n0 / (n + 1) |
| midrank_n0_over_n | center / ecdf | the midpoint of the zero ranks: (n0 + 1) / (2n) |
| midrank_n0_over_n_plus_1 | center / weibull | (n0 + 1) / (2(n + 1)) |

`midrank` is the midpoint of the zero ranks, which is not the library's `center_of_mass` (p0 / 2).

`location_offset` defaults to what xclim needs or does: `fixed_0` for APP, which requires `floc`, and `fitted` for ML.
An estimator, distribution or location with no xclim equivalent is an error.

Not exposed, because JSON cannot name it, the pinned environment lacks it, or no study needs it: PWM and any
distribution object (`lmoments3` is not in the lock), a float or `(alpha, beta)` pair for the zero arguments, `params`
from an earlier fit, `**indexer`, a nonzero `floc`, `fscale` or another fixed fit parameter, and weekly or daily SPI
and SPEI.

The effective `calibration_period` is the first and last time step of the slice xclim passed to the fit, from the output's
attributes; NaN steps are inside it. It reads `YYYY/YYYY` when the slice covers whole years and
`YYYY-MM/YYYY-MM` otherwise, so the driver warns when the record cuts a requested year short.

## What xclim does silently

The adapter records warnings for the silent behaviors below and rejects inputs where xclim's result would be misleading.

- **SPEI with the location fixed at 0** (every APP request). Without zero inflation, gamma, fisk and lognorm fit only
  water budgets above 0, and a budget of 0 or less has a cumulative probability of 0. Observed on synthetic signed budgets: every
  such month scored -8.21 for fisk APP, gamma APP and fisk ML; gamma ML and lognorm ML cannot fit a budget of 0 or
  less, so the adapter refuses those requests, and fisk ML is refused when a calendar month has no budget above 0.
  The -8.21 warning counts every step of the record with a budget of 0 or less. genextreme ML scored none of them
  -8.21 and gets no -8.21 warning, but its fit is unit-dependent (below).
- **A constant calendar month under ML.** xclim fits each calendar month separately, and a month whose calibration
  values are all equal has no unique maximizer. The adapter refuses the request and names the months; SPI fits its
  nonzero values and SPEI its water budgets. A month that is constant at or below 0 with the location fixed at 0 is
  refused or noted by the checks above instead, which name the real cause.
- **SPI months without a fit.** With fewer than 2 nonzero calibration values the parameters are NaN, so nonzero steps
  are NaN, but a zero is still scored from the zero mass. Observed for a calendar month that is all zero in
  calibration: +8.21 with `mass_n0_over_n`, +1.34 with `mass_n0_over_n_plus_1`, +0.13 with `midrank_n0_over_n`. A
  month with no finite calibration value has no zero mass either: every step is NaN. SPEI months with fewer than 2
  finite calibration values are also NaN; the adapter names both cases.
- **ML with a fitted location depends on the unit of the input.** Observed on synthetic series, the largest change in
  the index between values `x` and `25.4 x` (inches against millimetres): gamma 3.2, fisk (SPEI) 3.8, lognorm 0.003,
  genextreme 0.000008. APP, and gamma ML with the location fixed at 0, changed by 3e-14. Genextreme ML with the
  location fixed at 0 is also unit-dependent: observed up to 1.2 on a noisy series.

## Units and calendar

- **SPI and SPEI** take monthly totals labelled `YYYY-MM`. They go in under the unit label `mm/d`, whatever unit the
  request declares, so xclim neither resamples nor converts: the fit sees the declared numbers. APP and gamma ML with
  `floc=0` are unchanged by a constant factor; ML with a fitted location is not (above). Genextreme ML with a fixed location is also unit-dependent: observed up to 1.2 between x and 25.4x on a noisy series. Converting totals to true rates
  would divide each month by its own length before the rolling mean, which reweights the months in a window and each
  leap February. SPEI's water budget is `precip - pet`, so those two must declare the same units. A declared unit
  other than `mm`, `cm`, `mm/month`, `inch`, `in` or `kg m-2` is recorded as a warning.
- **PET** inputs keep their declared units and xclim converts them. The output is a mass flux; the adapter multiplies it
  by the length of each step (`rate2amount`, `hydro` context) to give mm per step. Labels are `YYYY-MM-DD` for daily
  input and `YYYY-MM` for monthly; TW48 and DA02 return months even from daily input, so their labels are `YYYY-MM` in
  both cases. The adapter warns when a daily
  series holds part of a month, which they report as a whole month. A request needs at least 3 output steps (months
  for TW48 and DA02, input steps otherwise), because xclim infers their frequency; fewer are refused.
- **`pr` for DA02**, the one method that reads it (the others ignore it, whatever its unit). The adapter keeps the
  declared unit, as for every PET input, and xclim converts it to mm/month with a fixed month of 30.4375 days. A unit
  per month (`mm/month`, `kg m-2 month-1`) passes through unscaled, so a monthly total is declared `mm/month`. Any
  other rate (`mm/d`, `kg m-2 s-1`) is scaled by 30.4375 days whatever the length of the month, daily or monthly
  input alike, and the adapter records a warning. Observed at 40°N on a monthly series of true daily-mean rates: up to
  0.5% against the same totals in `mm/month`, February 0.3% low; the effect grows as `0.0123 P` nears the temperature
  range. A unit that is not a rate, such as `mm`, is refused, where xclim 1.0.0 raises its own validation error. The
  adapter cannot tell monthly totals mislabelled as `mm/d`: xclim then gives a PET of 0.
- **Daily-only PET methods.** On monthly input xclim 1.0.0 raises nothing. Observed at 40°N: HG85 and MB05 return 0;
  BR65 keeps only its temperature terms (0 for 10 and 22°C, 2.47 mm for 20 and 35°C, as the month's total); FAO_PM98
  returns the value of one day for the whole month. The adapter refuses monthly input for these four.
- **TW48** differs from the textbook formula and from `climate_indices` in two ways that change values. Its monthly
  amount has no days/30 factor (it scales by day length only), and it sums the heat index per calendar year of the
  input, not over a climatology. The adapter warns when the input is not made of whole years. A missing value in a
  calendar year changes the heat index for every step of that year, because the heat index is summed per year; the
  adapter warns when `tas`, or `tasmin` and `tasmax` when `tas` is absent, holds a missing value. No other input can
  change a TW48 result.

## Fixtures

`fixtures/<case>/` holds a request, its synthetic input series and, in `expected/`, what the pinned adapter wrote.
`tests/test_intercomparison_xclim_adapter.py` checks the frozen values in CI without xclim: gamma SPI against a hand
computation (APP) and `scipy.stats.gamma.fit` (ML), APP also against `climate_indices`, PET against `climate_indices`,
and fisk SPEI only for the order of its water budget within each calendar month (its fisk parameters have no
independent reference). Every gamma APP case, SPEI included, is also compared step by step with Thom's estimate
computed without xclim. The frozen warnings and effective methods are compared with what `mapping.py` gives for the
request and its record; the applied calibration window is derived from the record, not copied from the request.

| Case | What it freezes |
| --- | --- |
| `spi_gamma_app`, `spi_gamma_ml`, `spei_fisk_ml` | the documented route, ML with the location fixed and fitted |
| `spi_gamma_app_dry_season` | June to August are 0 every year: August has no fit, its zeros score +8.21, and the SPI no-fit warning |
| `spi_gamma_app_midyear` | a record from July 2001 to June 2011 against `2001/2011`: the applied window is `2001-07/2011-06` and the driver warns |
| `spei_gamma_app_zero_budget` | water budgets of +0.0, -0.0 and +-0.9 whose three-month means are 0, +-0.3 and +-3.7e-17: exactly the means of 0 or less score -8.21 and are counted in the `floc=0` warning, while +3.7e-17 is fitted |
| `pet_tw48`, `pet_hg85` | monthly TW48 over a leap February, daily HG85 |
| `pet_da02_monthly_rate` | DA02 with `pr` in `mm/d`: the 30.4375-day warning, and the ratio of two years that differ only in `pr` |

Where this directory's `.venv` exists, the tests also rerun the adapter and compare. To regenerate the expected outputs
(wall time and platform change on every run):

```bash
for case in intercomparison/adapters/xclim/fixtures/*; do
  uv run --locked --project intercomparison/adapters/xclim python intercomparison/adapters/xclim/adapter.py run "$case/request.json" "$case/expected"
done
```

## The value computed by hand

The call is the one of xclim's docstring example for `standardized_precipitation_index` (`freq="MS"`, `window=3`,
`dist="gamma"`) on the route the same docstring gives for reproducing `climate_indices` (`method="APP"`,
`fitkwargs={"floc": 0}`), over `fixtures/spi_gamma_app`. For August, calibrated on its ten Augusts (two all-zero
windows, p0 = 0.2), Thom's estimate gives A = 0.061773, alpha = 8.257499 and beta = 5.239681. For August 2007 (a
three-month mean of 56.6667), Phi^-1(p0 + (1 - p0) G(x)) = 1.071811828049942; for the all-zero August 2003,
Phi^-1(p0) = -0.8416212335729143. The frozen xclim values agree within 1e-12.

**First result on the documented reproduction claim.** On that fixture, `climate_indices` and xclim with `APP` and
`floc=0` are both finite in the same 118 months and differ by at most 1.1e-14. No value reaches the library's
bound of 3.09 (largest 2.59). The [slice](../../studies/refimpl-08-slice/manifest.json) on division 0101 has one
month beyond that bound, where the two differ because the library clips at 3.09 and xclim's bound is 8.21.

## The docstring example as written

Run once on 2026-11-28, on macOS arm64. Its own inputs cannot give a number to reproduce: the calibration window,
1990-05-01 to 1990-08-31, holds at most one three-month value per calendar month, and a fit needs two. All 157,248
values of `spi_3` are NaN, so are all fitted parameters, and `spi_3` equals `spi_3_fitted`.

- Data: `nrcan_canada_daily_pr_1990.nc`, from
  `https://raw.githubusercontent.com/Ouranosinc/xclim-testdata/v2025.4.29/data/NRCANdaily/nrcan_canada_daily_pr_1990.nc`
  (the test-data release xclim 1.0.0 names), SHA-256
  `144479ec7a976cfecb6a10762d128a771356093d72caf5f075508ee86d25a1b0`. The file states that its redistribution policy is
  unknown, so it is not committed.
- The file is HDF5, which this environment cannot read. A NetCDF3 copy was written with xarray in the repository
  environment (`to_netcdf(..., format="NETCDF3_64BIT", engine="scipy")`), after checking that `pr` read back equal.
- Command: `uv run --locked --project intercomparison/adapters/xclim python intercomparison/adapters/xclim/docstring_example.py <netcdf3 copy>`
