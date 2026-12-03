# standard_precip adapter

SPI and SPEI through `standard_precip` 2.0.0 (PyPI `standard-precip`, with `lmoments3` 1.0.8 for the L-moment fits),
pinned by `uv.lock` in this directory
(REFIMPL-14, [#1616](https://github.com/monocongo/climate_indices/issues/1616)).

```bash
uv run --locked --project intercomparison/adapters/standard_precip python intercomparison/adapters/standard_precip/adapter.py run <request.json> <out_dir>
```

The contract is that of the [harness](../../README.md). [`mapping.py`](mapping.py) turns the request's positions into
arguments and into the effective method; `adapter.py` calls `SPI().calculate` and `SPEI().calculate`.

## Requests

| Request index | Inputs | Required positions | Output |
| --- | --- | --- | --- |
| spi | precip | scale, distribution, estimator | spi |
| spei | precip, pet (same declared units) | scale, distribution, estimator | spei |

Use consecutive months. For SPEI, declare the same nonempty unit string for precipitation and PET.
The adapter does not interpret the units. For `spei` the adapter passes `precip - pet`
as the one column `SPEI().calculate` takes: standard_precip does not compute PET, and its SPEI is "computed exactly like
SPI" on that balance (its docstring). That docstring calls gamma and Pearson III distributions of positive support,
inappropriate for a balance that takes negative values (true of this gamma; a fitted Pearson III can have support below 0),
and recommends `log_logistic` with `ub_pwm`; the adapter runs them anyway and records that as a result warning. `calibration_period` is optional; without it the whole record is the baseline.

## Method positions to standard_precip arguments

The rows are `mapping.MAPPING`, and a test keeps them identical. The first column is an axis id of
`method_spec.schema.json`, plus the adapter's own `scale`. An **argument** row is selected by the position. A **fixed**
row is one standard_precip cannot honour: the effective method states what standard_precip does whatever was requested,
and the driver records a `method:` warning when the two differ.

| Position | Status | standard_precip argument | Note |
| --- | --- | --- | --- |
| `accumulation` | fixed | scale | rolling sum over `scale` rows; a missing value in the window gives NaN |
| `scale` | argument | scale | months |
| `calendar_grouping` | fixed | freq | calendar month, because the adapter passes freq='M' |
| `calibration_period` | argument | baseline_start, baseline_end | whole years, inclusive, optional (default the whole record); every row is standardised against the fit |
| `distribution` | argument | dist_type | gamma (gam), pearson3 (pe3), log_logistic (glo) |
| `estimator` | argument | fit_type | ub_pwm (lmom, Hosking's L-moments), ml (mle, gamma only) |
| `location_offset` | fixed | none | gamma: fixed_0; pearson3 and log_logistic: fitted |
| `zero_handling` | fixed | none | zeros leave the fit of gamma and pearson3, which score n0 / n + (1 - n0 / n) F(0) with F the fitted CDF (F(0) is 0 for gamma, positive for a pearson3 fit with support below 0); log_logistic: no zero mass |
| `plotting_position` | fixed | none | parametric fit |
| `inverse_normal` | fixed | none | scipy norm ppf |
| `output_bound` | fixed | none | the CDF is clipped to [1e-16, 1 - 1e-16]: -8.222 and +8.210; lmoments3's log_logistic declares unbounded support, but its CDF is NaN beyond the fitted bound, so such a value is NaN, not clipped |
| `missing_data_minimum_sample` | fixed | none | rows with a missing value leave the fit; a fit needs 4 values, counted after zeros leave |
| `fit_failure` | fixed | none | a group that cannot be fitted is NaN, with one warning per column |

Only four (distribution, estimator) pairs are accepted: gamma with `ub_pwm` or `ml`, and `pearson3` and `log_logistic`
with `ub_pwm`. The package registers more distributions, and a maximum-likelihood fit for each but Wakeby, but these are the ones
this adapter has run; any other pair is refused, not guessed at. A request for `thom_closed_form`, which
standard_precip does not have (its gamma L-moment fit is Hosking's rational approximation from L1 and L2), is refused
too. The tokens `ml` and `gamma` are those of the `xclim` adapter. `ub_pwm`, `pearson3` and `log_logistic` are new here,
chosen from the aligned configurations of `method-matrix.json` (`spi-gamma-lmoments`, `spi-pearson-lmoments`,
`spei-glo-pwm`), which pair standard_precip's `lmom` fits with R `SPEI`'s unbiased-PWM fits; the R adapter of
[#1615](https://github.com/monocongo/climate_indices/issues/1615) chooses its own tokens, and reconciling the vocabularies
is left to the first study that runs them together ([`harness-design.md`](../../../docs/research/reference-papers/harness-design.md), section 3).
`log_logistic` is Hosking's generalized logistic as `lmoments3` fits it by L-moments, which for a negative shape is the
three-parameter log-logistic that the other adapters call `fisk`, fitted by maximum likelihood. The package's own `mle` fit
for `glo` is scipy's `genlogistic`, which the method matrix records as a different family, so that pair is refused.

The requested `calibration_period` must use positive years. The effective period covers only the record within those years.
The adapter reports month boundaries when the period does not cover whole years. It rejects a period without data rows.
Above `scale` 1, standard_precip checks the spacing and pandas emits a `FutureWarning` about `infer_freq`.
The adapter records that warning in the result.

Two outcomes are silent in standard_precip and are warned about here. A step whose accumulation is finite and whose index is
NaN, either in a calendar month the package could not fit (it warns once per column) or, for `log_logistic`, outside the
support of the fit (it does not warn), is counted in a result warning. And `log_logistic` is the one distribution whose
index is not bounded by the CDF clip: lmoments3's generalized logistic declares unbounded support, but its CDF is NaN
beyond the bound of the fit, so such a value is NaN, not -8.222 or +8.210 (the effective `output_bound` says so). A zero's
mixed-CDF probability is n0 / n, so its index is the inverse-normal Φ⁻¹(n0 / n), for gamma only: the zeros
leave the fit, but the mixed CDF adds F(0) of the fit to the mass, which is 0 for gamma and positive for a Pearson III
fitted with support below 0 (a zero then scores about -0.83, not -0.97, for six accumulations 0, 20, ..., 100 with
one zero), so the effective `zero_handling` of `pearson3` is `mass_n0_over_n_plus_fitted_cdf_at_zero`.

## Fixtures

Each case is a request, its input CSVs, and the output the pinned adapter wrote. Inputs are synthetic:
`numpy.random.default_rng(seed).gamma(2.0, 30.0, 300).round(1)` mm for January 1990 to December 2014, and PET
`round(60 + 40 sin(2π (month − 4) / 12), 1)`. The zero windows are June to August set to 0 in the years named, and the
gap is 1998-05 set to NaN.

| Case | What it shows |
| --- | --- |
| `spi_gamma_ml_zero_windows` | seed 11; gamma maximum likelihood, June to August zero in the 1st, 4th, 8th and 12th years and a gap: four all-zero August windows scored as a mass, and a gap that drops three windows. Checked against a scipy fit |
| `spi_gamma_ub_pwm_baseline` | seed 13; gamma L-moments with `calibration_period: 1995/2009`: the fit uses 15 of the 25 years, and every row is standardised against it |
| `spi_pearson3_ub_pwm` | seed 14; Pearson III L-moments, June to August zero in the 3rd and 10th years |
| `spei_log_logistic_ub_pwm` | seed 12; SPEI-3 on `precip - pet` with `log_logistic` L-moments, the package's own recommendation for SPEI |

Where this directory's `.venv` exists, the tests also rerun the adapter and compare. To regenerate the expected outputs
(wall time and platform change on every run):

```bash
for case in intercomparison/adapters/standard_precip/fixtures/*; do
  uv run --locked --project intercomparison/adapters/standard_precip python intercomparison/adapters/standard_precip/adapter.py run "$case/request.json" "$case/expected"
done
```

The offline tests check the gamma maximum-likelihood case against `scipy.stats.gamma.fit(..., floc=0)` per calendar
month, written without standard_precip, including the exact score of the zero windows. The L-moment cases are checked
against invariants: the index orders each calendar month by its accumulation, the NaN pattern is that of the accumulation,
and the values stay inside the CDF clip. The baseline case also checks that the L-moment gamma is the one fitted on the
baseline years: it lies within 0.5 of a maximum-likelihood gamma fitted on 1995 to 2009 (observed 0.28; the two estimators
differ in the tails), and closer to it (mean 0.068) than to the same fit on the whole record, a year shorter, a year later
or the first 15 years (0.091 to 0.161). The offline tests do not recompute the `lmoments3` fits.
A live test checks the Pearson III zero score against a symmetric case with a known fitted cumulative probability.

## The documentation example

The README of standard-precip 2.0.0 shows `spi.calculate(rainfall_data, "date", "TotalPrecipitation",
baseline_start=1961, baseline_end=1990)` with the defaults of `calculate` (`freq="M"`, `scale=1`, `fit_type="lmom"`,
`dist_type="gam"`) on a frame it does not ship. [`doc_example.py`](doc_example.py) builds that frame from the monthly De
Bilt totals of spei's example notebook (data, tag and checksum in the [spei adapter's README](../vonk_spei/README.md#the-documentation-example)),
repeats the call as written, and runs the adapter on the same series (`scale: 1`, `distribution: gamma`,
`estimator: ub_pwm`, `calibration_period: 1961/1990`). It does the same for the notebook's own call (`scale=3`,
`fit_type="mle"`, `dist_type="gam"`).

- Command: `uv run --locked --project intercomparison/adapters/standard_precip python intercomparison/adapters/standard_precip/doc_example.py <DEBILT.csv>`
- Run on 2026-12-02, macOS arm64, Python 3.12.13, 791 monthly totals:

| Call | Finite values | Same NaN pattern | Maximum absolute difference |
| --- | --- | --- | --- |
| README, as written | 791 | yes | 0.0 |
| notebook, `fit_type="mle"`, `scale=3` | 789 | yes | 0.0 |

How this compares with `spei` on the same series (the notebook's comparison) is in the
[spei adapter's README](../vonk_spei/README.md#the-documentation-example).

## The slice

The slice request names `thom_closed_form` for the estimator, so this adapter refuses it and is not one of the slice's
implementations. [`slice_ml.py`](slice_ml.py) runs the slice's input (gamma SPI-3, division 0101, 1,536 months) with the
aligned configuration `spi-gamma-ml` of `method-matrix.json` (gamma, maximum likelihood, location 0, zeros leaving the fit)
through this adapter and `xclim`:

- Command: `uv run python intercomparison/adapters/standard_precip/slice_ml.py <work_dir>` (repository environment).
- Run on 2026-12-02: both series are finite in the same 1,534 months and differ by at most 2.5e-14 (mean 4.5e-15).
  xclim's only `method:` warning is the accumulation (it rolls a mean), as in the slice; this adapter has none.

The agreement is not independence: both fit with scipy's `gamma.fit(floc=0)` (`method-matrix.md`, "No independent triple").

## Environment

`uv.lock` resolves `numpy` 2.5.5, `scipy` 1.18.1, `pandas` 3.1.2, `matplotlib` 3.11.2 and `lmoments3` 1.0.8. The survey of
[`comparators.lock.yaml`](../../../docs/research/reference-papers/comparators.lock.yaml) resolved the same except `pandas`
3.1.1; the adapter's pin is this lock. The sdist SHA-256 is the one in that file. The first run builds `.venv` here
(Python 3.12, network needed).
