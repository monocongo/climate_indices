# spei (Vonk) adapter

SPI and SPEI through `spei` 0.8.3 (Martin Vonk, PyPI `spei`), pinned by `uv.lock` in this directory
(REFIMPL-14, [#1616](https://github.com/monocongo/climate_indices/issues/1616)). The directory is `vonk_spei` so that
it cannot shadow the `spei` import; the comparator is named `spei` in results and manifests, as in
`method-matrix.json`. The R package of the same name is the `r_spei` adapter.

```bash
uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/adapter.py run <request.json> <out_dir>
```

The contract is that of the [harness](../../README.md). [`mapping.py`](mapping.py) turns the request's positions into
arguments and into the effective method; `adapter.py` calls `spei.spi` and `spei.spei`, which are the documented entry
points. The `SI` class, which also offers the method of moments, the window mean and a normal-scores transform, is not
used.

## Requests

| Request index | Inputs | Required positions | Output |
| --- | --- | --- | --- |
| spi | precip | scale, distribution | spi |
| spei | precip, pet (same declared units) | scale, distribution | spei |

Use consecutive months. For SPEI, declare the same nonempty unit string for precipitation and PET.
The adapter does not interpret the units. `spei` drops windows with missing values, and the adapter restores them as NaN.
If no valid windows remain, the adapter rejects the request. It also rejects empty calendar-month groups between
observed calendar months because `spei` 0.8.3 cannot fit those groups.

## Method positions to spei arguments

The rows are `mapping.MAPPING`, and a test keeps them identical. The first column is an axis id of
`method_spec.schema.json`, plus the adapter's own `scale`. An **argument** row is selected by the position. A **fixed**
row is one spei cannot honour through these two functions: the effective method states what spei does whatever was
requested, and the driver records a `method:` warning when the two differ.

| Position | Status | spei argument | Note |
| --- | --- | --- | --- |
| `accumulation` | fixed | timescale | rolling sum over `scale` series steps; a window holding a missing value is dropped |
| `scale` | argument | timescale | months; the adapter takes monthly series |
| `calendar_grouping` | fixed | fit_freq | calendar month, because the adapter passes fit_freq='MS' |
| `calibration_period` | fixed | none | the fit uses the whole series; the span of the data is reported |
| `distribution` | argument | dist | gamma, fisk, lognorm |
| `estimator` | fixed | none | ml: spei's spi and spei fit by scipy maximum likelihood |
| `location_offset` | fixed | none | fitted: scipy's fit leaves the location free, for gamma too |
| `zero_handling` | argument | prob_zero | mass_n0_over_n sets prob_zero=True and none sets False; zeros stay in the fit either way |
| `plotting_position` | fixed | none | parametric fit |
| `inverse_normal` | fixed | none | scipy norm ppf |
| `output_bound` | fixed | none | none: a CDF of 0 or 1 gives an infinite value |
| `missing_data_minimum_sample` | fixed | none | a window holding a missing value is dropped; no minimum sample for the fit |
| `fit_failure` | fixed | none | not handled: scipy's error stops the run, and no series is written |

`zero_handling` is the one position that is both: `mass_n0_over_n` sets `prob_zero=True`, which puts the mass n0 / n on
the CDF and scores a zero as the inverse normal of it. spei does not take the zeros out of the data it fits (`xclim` and
`standard_precip` do), so the effective method reports `mass_n0_over_n_zeros_in_fit`, and a request for
`mass_n0_over_n` always draws a `method:` warning. `none` is `prob_zero=False`. spei's own defaults, which the adapter
uses when the request has no `zero_handling`, are `prob_zero=True` for SPI and `False` for SPEI.

A request for `thom_closed_form`, or for a location fixed at 0, runs spei's maximum-likelihood fit with a free location and
draws a `method:` warning, because spei cannot do otherwise. This is what lets spei take part in the harness slice. The
tokens `ml` and `fisk` are those of the `xclim` adapter; spei's `fit_freq` is set to month start, which is the same
grouping as month end for a monthly index.

`spei` specifies no minimum sample size for fitting. A calendar month whose accumulations are all equal (a month that is
dry in every year, at scale 1) has no distribution to fit, and what happens depends on the distribution: `gamma` stops with
scipy's `FitError` and no `result.json` is written; `fisk` and `lognorm` return a degenerate fit, which scores the
constant 0 as +inf when the zero mass is on (p0 = 1, and the inverse normal of 1 is infinite) and as a finite value
otherwise (-0.72 for `fisk`, -1.49 for `lognorm` in the check of 2026-12-02). The adapter does not change any of this. It
records a warning that lists such calendar months. It also records a warning when the output has infinite values.

## Fixtures

Each case is a request, its input CSVs, and the output the pinned adapter wrote. Inputs are synthetic:
`numpy.random.default_rng(seed).gamma(2.0, 30.0, 300).round(1)` mm for January 1990 to December 2014, and PET
`round(60 + 40 sin(2π (month − 4) / 12), 1)`. The `zero_windows` cases zero June to August in the 1st, 4th, 8th and 12th
years and set 1998-05 to NaN.

| Case | What it shows |
| --- | --- |
| `spi_gamma_zero_windows` | seed 11; gamma SPI-3 with the slice's positions: the `method:` warnings for the estimator and the zeros in the fit; four all-zero August windows scored as a mass; a gap that drops three windows |
| `spi_gamma_no_zero_mass` | the same input with `zero_handling: none`: the same zero windows scored as the smallest values of a fitted gamma: -1.78, against -0.99 with the mass |
| `spei_fisk_budget` | seed 12; SPEI-3 on `precip - pet` with `fisk`, spei's default distribution for SPEI |
| `spi_lognorm` | seed 13, without zeros or gaps; SPI-3 with `lognorm` and `zero_handling: none` |

Where this directory's `.venv` exists, the tests also rerun the adapter and compare. To regenerate the expected outputs
(wall time and platform change on every run):

```bash
for case in intercomparison/adapters/vonk_spei/fixtures/*; do
  uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/adapter.py run "$case/request.json" "$case/expected"
done
```

The offline tests check the frozen values against a scipy fit per calendar month (`dist.fit(data, scale=std(data))`,
then `p0 + (1 - p0) F(x)` with a zero scored `p0`), written without spei. It repeats spei's method, so it checks the
adapter's wiring (month, scale, budget, zero mass), not spei's choices. The two agree exactly, provided the reference
accumulates with pandas' rolling sum as spei does.

**A free-location gamma fit can be ill-conditioned.** In the `spi_gamma_*` cases the 24 February accumulations fit a gamma
with shape 192.6, location -620.0 mm and scale 4.17 mm: the near-normal limit of a three-parameter gamma, on a likelihood
that is nearly flat along that ridge (the log-likelihood differs by 6e-4 between two optimizer starts). Summing the same
months with a direct sum instead of pandas' running sum changes the accumulations by about 1e-14 and February's index by up
to 7e-3. Every other calendar month agrees to 1e-6 under that change. March is on a similar ridge (25 accumulations, shape
159.9, location -594.0 mm, scale 4.83 mm in the frozen macOS arm64 run): on Linux x86_64 with the same numpy and scipy the
optimizer stops at shape 161.7, location -591.9 mm, and March's index differs by up to 0.027. The offline tests therefore
compare February and March of the two gamma cases at 5e-2 and everything else at 1e-3 (the optimizer stops at 1e-4), and a
result from spei's gamma should not be read to more than one decimal when the fit is on such a ridge.

## The documentation example

`example04_package_comparison.ipynb` of spei v0.8.3 (commit `8276b0c99a978f31b103abf8a01b215615bf7350`, SHA-256
`4b3e88dd6b2cce1dbeb82e80a619ac68412636e86feedca22a54e333ee84ce62`) calls
`si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")` on monthly sums of De Bilt precipitation.
Its saved cells hold no output, so the check is that the adapter reproduces the call. [`doc_example.py`](doc_example.py)
repeats the call as written and runs the adapter on the same series (`scale: 3`, `distribution: gamma`,
`zero_handling: mass_n0_over_n`).

- Data: `docs/examples/data/DEBILT.csv` of that tag, SHA-256 `d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff`
  (815,086 bytes, daily, 1959-07 to 2025-05, station 260 De Bilt; the file does not state its source). The repository is
  MIT-licensed; the data is not committed here.
- Command: `uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/doc_example.py <DEBILT.csv>`
- Run on 2026-12-02, macOS arm64, Python 3.12.13: 791 monthly totals, 789 finite values in both, the same months, and a
  maximum absolute difference of 0.0.

**The notebook's comparison.** The notebook then runs `standard_precip` on the same totals (`fit_type="mle"`,
`dist_type="gam"`, `scale=3`) and plots the difference over 1996 to 1999, with the remark "Difference is very small".
[`debilt_comparison.py`](debilt_comparison.py) runs this adapter and the
[`standard_precip` adapter](../standard_precip/README.md) on that series (`uv run python
intercomparison/adapters/vonk_spei/debilt_comparison.py <DEBILT.csv> <new work_dir>`, repository environment, statistics
from `metrics.pair_agreement`) and gives, over the 789 months both report:

| Statistic | Value |
| --- | --- |
| maximum absolute difference | 2.09, in January 1996 (a 3-month total of 77.8 mm: spei -0.98, standard_precip -3.08) |
| mean absolute difference | 0.131 |
| root mean square difference | 0.249 |
| months that differ by more than 0.5 | 5.4% |
| mean absolute difference, January and September | 0.42 and 0.43 (every other calendar month: 0.20 or less) |

The window the notebook plots contains the largest difference, so this run does not reproduce "very small". The positions
of the two packages differ in what the method matrix records (spei fits a free location and keeps zeros in the fit;
`standard_precip` fixes the location at 0 and takes zeros out); this run does not isolate which of them causes the
difference. It is a candidate for the discrepancy ledger (REFIMPL-24, [#1626](https://github.com/monocongo/climate_indices/issues/1626)).

## The slice

The harness slice (gamma SPI-3, division 0101) runs `spei`: the request names `thom_closed_form` and `mass_n0_over_n`,
which spei applies as `ml` and `mass_n0_over_n_zeros_in_fit`, so the manifest records those two `method:` warnings
([`studies/refimpl-08-slice`](../../studies/refimpl-08-slice/manifest.json)).

## Environment

`uv.lock` resolves `numpy` 2.5.5, `scipy` 1.18.1, `pandas` 3.1.2 and `matplotlib` 3.11.2. The survey of
[`comparators.lock.yaml`](../../../docs/research/reference-papers/comparators.lock.yaml) resolved the same except `pandas`
3.1.1; the adapter's pin is this lock. spei 0.8.3's sdist SHA-256 is the one in that file. The first run builds `.venv`
here (Python 3.12, network needed).
