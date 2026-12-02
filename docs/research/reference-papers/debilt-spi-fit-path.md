# De Bilt SPI-3: spei against standard_precip, and where the free-location gamma fit stops

**Ticket:** [#1733](https://github.com/monocongo/climate_indices/issues/1733), REFIMPL-14 follow-up, part of the
[reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602). **Ledger:** entries `DB-FIT`,
`DB-LOC` and `DB-Z` in [discrepancy-ledger.md](discrepancy-ledger.md).
**Status:** complete. Reproduce with
`uv run python scripts/isolate_debilt_spi_fit_path.py <DEBILT.csv>` (one minute; network needed on first use).

## Question

spei's example notebook computes SPI-3 of monthly De Bilt precipitation with spei and with `standard_precip`, plots the
difference, and concludes that "Difference is very small between SPEI an the standard_precip package". Through the
adapters of [#1731](https://github.com/monocongo/climate_indices/issues/1731) the two differ by up to 2.09 SPI units.
Which documented position causes the difference?

## Input

| Item | Value |
| --- | --- |
| Notebook | `docs/examples/example04_package_comparison.ipynb` of spei v0.8.3, commit `8276b0c99a978f31b103abf8a01b215615bf7350`; SHA-256 `4b3e88dd6b2cce1dbeb82e80a619ac68412636e86feedca22a54e333ee84ce62` |
| Data | `docs/examples/data/DEBILT.csv` of the same commit; SHA-256 `d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff` |
| Series | `Prec [m/d] 260_DEBILT` x 1000, resampled to monthly sums: 791 months, 1959-07 to 2025-05 |
| spei call | `si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")` (notebook cell 6) |
| `standard_precip` call | `SPI().calculate(precdf, date_col="date", precip_cols="rain", freq="M", scale=3, fit_type="mle", dist_type="gam")` (cell 8) |

The packages are pinned as the adapters pin them: spei 0.8.3 and standard-precip 2.0.0. xclim 1.0.0 is the third
implementation, run through the committed `intercomparison/adapters/xclim` adapter, because it is the only one of the
three that can switch the location offset while keeping the estimator.

## Result

Over the 789 months both report, spei and `standard_precip` differ by up to **2.0904** in 1996-01 (spei -0.9846,
`standard_precip` -3.0750), with mean absolute difference 0.1312, RMSE 0.2490, r 0.9703, and 5.4% of months above 0.5.
Mean absolute difference by the calendar month that ends the window: January 0.42, September 0.43, April 0.20, and 0.11
or less in the other nine months.

## Where it comes from

Three positions differ between the two calls. Their contributions, measured on the same input:

| Comparison | Months | Max | Month of the max | Mean absolute | RMSE | Above 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| spei against `standard_precip` (the gap) | 789 | 2.0904 | 1996-01 | 0.1312 | 0.2490 | 5.4% |
| spei against xclim, location free (fit path) | 789 | 1.5552 | 1996-01 | 0.1007 | 0.2311 | 6.1% |
| xclim, location free against location fixed at 0 (location offset) | 789 | 0.6666 | 2025-05 | 0.0521 | 0.0829 | 0.4% |
| `standard_precip` against xclim, location fixed at 0 (cross-check) | 789 | 0.0000 | — | 0.0000 | 0.0000 | 0.0% |
| location profile maximum against xclim, location free (cross-check) | 789 | 0.1073 | 1966-02 | 0.0072 | 0.0144 | 0.0% |

The last two rows are identities that make the rows above readable. `standard_precip`'s gamma call is the
fixed-location maximum-likelihood fit to the last digit, and the free-location fit this study computes by profiling the
location reproduces xclim's to 0.11 in the worst month.

- **Location offset (0.67 at most).** spei and xclim fit a free location; `standard_precip` fixes it at 0, so its gamma
  has two parameters. This is a documented position (`location_offset` in [method-matrix.md](method-matrix.md)) and it
  acts on every month, largest in the extreme dry tail (2025-05, the smallest 3-month window in the record).
- **Fit path (1.56 at most).** This is the larger part and no adapter position records it. Section below.
- **Zero handling (no effect).** spei keeps zeros in the fitted data and `standard_precip` takes them out. The monthly
  series has one zero month, 2025-05, and the smallest 3-month total is 39.2 mm, so no value in the fitted data is zero.
  The position cannot act here.
- **Accumulation (no effect).** xclim rolls a mean over the window and the other two roll a sum. A constant factor
  leaves the free-location gamma fit unchanged in the direction measured here: the profile maximum computed on sums
  reaches xclim's result on means to 0.11 in the worst month, which is the fit path's own size of difference.

## The fit path

Both spei and xclim fit the gamma with a free location by maximum likelihood through `scipy.stats.gamma.fit`. They pass
different starting values, and on two calendar-month groups the two starts stop at points that are far apart. Per group,
with shape, location and scale as returned, and the log-likelihood the fit reaches against the maximum of a location
profile:

| Ending month | Values | spei shape | spei location | spei scale | spei log-likelihood | Profile maximum | Loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| January | 66 | 2330.9 | -6544.8 | 2.900 | -394.796 | -369.760 | 25.04 |
| September | 66 | 1908.5 | -6758.3 | 3.655 | -403.054 | -379.008 | 24.05 |
| April | 66 | 2075.9 | -2901.6 | 1.478 | -358.977 | -355.672 | 3.31 |
| February | 66 | 1752.9 | -2681.1 | 1.651 | -370.462 | -370.282 | 0.18 |
| the other eight | 65 or 66 | — | — | — | — | — | 0.08 or less |

spei's January fit has shape 2330.9 and scale 2.900, a fitted standard deviation of 140.0 against the group's sample
standard deviation of 65.6. xclim's start reaches within 0.05 log-likelihood units of the profile maximum on every group.

The reason the two starts matter is the shape of the likelihood. As the location falls and the shape grows with the
scale shrinking, the gamma tends to a normal distribution with the same mean and standard deviation, so the likelihood
has a long, almost flat ridge. A starting value that lands on the low side of the ridge lets the optimiser stop there.
That is what happens here: spei's fit keeps 25 log-likelihood units on the table on the January group and 24 on the
September group, and those are exactly the two months whose mean absolute difference is largest (0.44 and 0.45 against
xclim's free-location fit; 0.42 and 0.43 against `standard_precip`).

This is why the notebook's own hunch, "Most likely is the differences in fitting the gamma distribution", is close: the
fitting does cause most of the difference, but not through a documented fitting choice. It is the point in the
likelihood surface that the free-location fit stops at.

## Which value is right

Not decided here, and not decided by this comparison. The two estimators remain different models: a two-parameter gamma
with no location, and a three-parameter gamma whose location the data are allowed to move. What the evidence does
establish is narrower and enough for the ledger: spei's January and September parameters are not a maximum of the
likelihood that spei's own call documents, so its SPI-3 at those months rests on a fit that the same model improves by
about 25 log-likelihood units.

## The notebook's statement

`example04_package_comparison.ipynb` plots the difference over 1996 to 1999, a window that starts with the largest
difference in the record (1996-01, 2.09 SPI units), on a difference axis without a y limit. The statement in the cell
that follows, "Difference is very small", contradicts the figure the notebook would draw. The notebook holds no cell
output, so the published statement is text only. A draft note for the spei maintainer is at the end of this file; it has
not been sent.

## Limitations

- One station and one index. Nothing here says which of the two estimators is the better SPI.
- The zero position and the accumulation position are excluded by this input, not shown to be harmless in general.
- The fit-path numbers use spei's and xclim's own calls; the adapter of [#1731](https://github.com/monocongo/climate_indices/issues/1731)
  was not used, because it reproduces the notebook's call exactly (maximum difference 0.0). It is unmerged, and this
  script does not need it.
- `standard_precip` writes no warning when its fit is poor. Nothing was checked about its fit quality beyond the
  identity with xclim's fixed-location fit.
- The profile maximum is computed on a grid over the location and then by bisection; the reported loss is
  insensitive to the grid, but it is not a symbolic optimum.

## Draft note for the spei maintainer

Not sent. Send through REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)) if the maintainer
wants it sent.

> Subject: `si.spi` with a free-location gamma can stop well below the likelihood maximum
>
> I compared `si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")` on the De Bilt data of
> `example04_package_comparison.ipynb` (v0.8.3, commit `8276b0c`) with `standard_precip`'s `SPI().calculate(...,
> fit_type="mle", dist_type="gam")`. The two differ by up to 2.09 SPI units, in 1996-01, so the notebook's
> "Difference is very small" does not hold for that window.
>
> Most of the gap is not a method choice. `Dist.fit_dist` starts scipy's `gamma.fit` from `scale=std(data)` and leaves
> the location free. On the January group of 3-month totals that call returns shape 2330.9, location -6544.8 and scale
> 2.900 (fitted sd 140.0 against a sample sd of 65.6) with log-likelihood -394.80. Profiling the location reaches
> -369.76 for the same model, 25 units higher and close to a normal fit, which is what the free-location gamma tends to
> when the shape grows. September shows the same, 24 units. xclim 1.0.0, which fits the same model, reaches the profile
> maximum because of where its starting values put it.
>
> The likely remedy is a better start, for example a location estimate and a method-of-moments shape before the
> optimisation, or a check that reports non-convergence. I have not checked whether the fitted values or the index at
> the extreme months would change for other stations, and I am not claiming which of the two estimators is correct.

The study's numbers, input hashes and script are in this repository under the reference-implementation map
([#1602](https://github.com/monocongo/climate_indices/issues/1602)).