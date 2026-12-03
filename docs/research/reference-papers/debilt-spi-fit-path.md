# De Bilt SPI-3: spei against standard_precip, and where the free-location gamma fit stops

**Ticket:** [#1733](https://github.com/monocongo/climate_indices/issues/1733), REFIMPL-14 follow-up, part of the
[reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602). **Ledger:** entries `DB-FIT`,
`DB-LOC` and `DB-Z` in [discrepancy-ledger.md](discrepancy-ledger.md).
**Status:** complete. Reproduce with the two commands under [Input](#input) (about half a minute; network needed on the
first run, which builds two throwaway environments and the adapter environment).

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
| Packages | spei 0.8.3, standard-precip 2.0.0, xclim 1.0.0, each in its own environment |

```bash
curl -sSL -o DEBILT.csv https://raw.githubusercontent.com/martinvonk/spei/8276b0c99a978f31b103abf8a01b215615bf7350/docs/examples/data/DEBILT.csv
uv run python scripts/isolate_debilt_spi_fit_path.py DEBILT.csv
```

The script refuses any file whose SHA-256 is not the one above. It runs the two notebook calls in throwaway
environments pinned to the versions in the table, and xclim 1.0.0 through the committed
`intercomparison/adapters/xclim` adapter. xclim is the third implementation because it is the only one of the three that
can switch the location offset while keeping the estimator. The adapters of
[#1731](https://github.com/monocongo/climate_indices/issues/1731) are not used: they reproduce the notebook's calls
exactly (maximum difference 0.0), they are unmerged, and the direct calls need nothing from them.

## Result

Over the 789 months both report, spei and `standard_precip` differ by up to **2.0904** in 1996-01 (spei -0.9846,
`standard_precip` -3.0750), with mean absolute difference 0.1312, RMSE 0.2490, r 0.9703, and 5.4% of months above 0.5.
Mean absolute difference by the calendar month that ends the window: January 0.42, September 0.43, April 0.20, and 0.11
or less in the other nine months.

## Where it comes from

Four positions could differ between the calls. Their contributions, measured on the same input:

| Comparison | Months | Max | Month of the max | Mean absolute | RMSE | Above 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| spei against `standard_precip` (the gap) | 789 | 2.0904 | 1996-01 | 0.1312 | 0.2490 | 5.4% |
| spei against xclim, location free (fit path) | 789 | 1.5552 | 1996-01 | 0.1007 | 0.2311 | 6.1% |
| xclim, location free against location fixed at 0 (location offset) | 789 | 0.6666 | 2025-05 | 0.0521 | 0.0829 | 0.4% |
| `standard_precip` against xclim, location fixed at 0 | 789 | 0.0000 | — | 0.0000 | 0.0000 | 0.0% |
| location-profile fit against xclim, location free | 789 | 0.1073 | 1966-02 | 0.0072 | 0.0144 | 0.0% |
| the script's spei fit against spei | 789 | 0.0000 | — | 0.0000 | 0.0000 | 0.0% |

The fourth row is an identity: `standard_precip`'s gamma call is the fixed-location maximum-likelihood fit to the last
digit, which is what lets the third row be read as the location offset alone. The fifth row is a cross-check with a
residual, not an identity: a location-profile fit this study computes, and xclim's own free-location fit, agree to 0.11
SPI units in the worst month. The sixth row shows that the fit the script attributes to spei is spei's own.

- **Fit path (1.56 at most).** This is the larger part, and no adapter position records it. Section below.
- **Location offset (0.67 at most).** spei and xclim fit a free location; `standard_precip` fixes it at 0, so its gamma
  has two parameters. This is a documented position (`location_offset` in [method-matrix.md](method-matrix.md)) and it
  acts on every month, largest in the extreme dry tail (2025-05, the smallest 3-month window in the record).
- **Zero handling (no effect).** spei keeps zeros in the fitted data and `standard_precip` takes them out. The monthly
  series has one zero month, 2025-05, and the smallest 3-month total is 39.2 mm, so no value in the fitted data is zero
  and both sides score a zero mass of 0. The position cannot act here.
- **Accumulation (no effect).** xclim rolls a mean over the window and the other two roll a sum. The two calls differ by
  the constant factor 3, and the gamma family with a free location is equivariant under it: `x -> 3x` maps the fit
  `(shape, loc, scale)` to `(shape, 3 loc, 3 scale)` and leaves every fitted probability unchanged. The script's
  location-profile fit, computed on sums, reproduces xclim's fit on means to 0.11 in the worst month, which is the
  fifth row's residual, so nothing in the gap needs the factor 3.

At 1996-01 the fit path accounts for 1.5552 of the 2.0904, so the location offset accounts for at least 0.535 there: both
positions act at the worst month, and the fit path is the larger.

## The fit path

spei and xclim fit the same model by maximum likelihood: a gamma with the location free, by `scipy.stats.gamma.fit`, per
calendar month, through the whole record. They pass different starting values, and on two of the twelve calendar-month
groups they stop far apart. Per group, on the 3-month sums:

| Ending month | Values | spei shape | spei location | spei scale | spei fitted sd | xclim fitted sd | Sample sd | spei log-likelihood | xclim log-likelihood | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| January | 66 | 2330.9 | -6544.8 | 2.900 | 140.0 | 65.9 | 66.1 | -394.796 | -369.808 | **24.99** |
| September | 66 | 1908.5 | -6758.3 | 3.655 | 159.7 | 75.9 | 76.1 | -403.054 | -379.040 | **24.01** |
| April | 66 | 2075.9 | -2901.6 | 1.478 | 67.3 | 53.2 | 53.4 | -358.977 | -355.685 | 3.29 |
| February | 66 | 1752.9 | -2681.1 | 1.651 | 69.1 | 66.9 | 66.6 | -370.462 | -370.437 | 0.03 |
| March | 66 | 171.3 | -548.8 | 4.292 | 56.2 | 56.6 | 56.9 | -359.629 | -359.547 | 0.08 |
| May to August, October to December | 65 or 66 | — | — | — | — | — | — | — | — | 0.04 or less |

The fitted standard deviation is the visible signature: spei's January fit spreads 140.0 against a sample value of 66.1,
and xclim's 65.9. The gamma is not a poor model for this data; spei's fit stopped at a point on the ridge where it spreads
about twice as wide as the sample.

The reason the starting values decide the outcome is the shape of the likelihood. As the location falls and the shape
grows with the scale shrinking, the gamma tends to a normal distribution with the same mean and standard deviation, so
the surface has a long, almost flat ridge rather than a sharp peak: on the January group the log-likelihood changes by
0.05 units while the shape runs from 125, xclim's, to 2745, a factor of 22. Where a fit stops on that ridge is therefore
set by its starting values and the optimiser's tolerance, not by a maximum it fails to reach. spei starts from
`scale=std(data)` and leaves the location to scipy; xclim starts from a location estimate and a method-of-moments shape
(`xclim/compute/stats.py`, `_fit_start`). On the January group that difference is worth 24.99 log-likelihood units, and on
the September group 24.01.

The calendar-month pattern follows: the two months whose mean absolute difference is largest against xclim's free-location
fit, January (0.44) and September (0.45), are the two groups with the largest gap, and against `standard_precip` they are
0.42 and 0.43. The other nine groups agree to 0.08 log-likelihood units or less and to 0.06 SPI units or less, apart from
April (3.29 and 0.19).

This is why the notebook's own hunch, "Most likely is the differences in fitting the gamma distribution", is close: the
fitting does cause most of the difference, but not through a documented fitting choice. It is the point on the
likelihood surface where the free-location fit stops.

## Which value is right

Not decided here, and not decided by this comparison. The two estimators remain different models: a two-parameter gamma
with no location, and a three-parameter gamma whose location the data are allowed to move. What the evidence does
establish is narrower and enough for the ledger: spei's January and September parameters sit about 25 log-likelihood units
below xclim's fit of the same model on the same data, so its SPI-3 at those months rests on a materially worse fit of that
model. It does not establish that a fit at the higher likelihood gives the better index: the ridge is flat, so the
location and shape stay weakly identified wherever the fit stops, and the study does not pronounce on which index is
right.

## The notebook's statement

`example04_package_comparison.ipynb` plots the difference over 1996 to 1999, a window that starts with the largest
difference in the record (1996-01, 2.09 SPI units), on a difference axis without a y limit. The statement in the cell
that follows, "Difference is very small", contradicts the figure the notebook would draw. The notebook holds no cell
output, so the published statement is text only. A draft note for the spei maintainer is at the end of this file; it has
not been sent.

## Limitations

- One station and one index. Nothing here says which of the two estimators is the better SPI.
- The zero position and the accumulation position are excluded by this input, not shown to be harmless in general.
- The fit-path numbers use spei's and xclim's own calls. xclim's log-likelihoods are computed here from the parameters
  its own fitting routine returns, converted from the rolling means to the sums by the factor 3.
- `standard_precip` writes no warning when its fit is poor. Nothing was checked about its fit quality beyond the
  identity with xclim's fixed-location fit.
- The location-profile fit is the best point on a bounded location range of 50 standard deviations below the smallest
  value, and on the February group the profile is still improving at that bound, so the fifth row is range-dependent: its
  worst month is 0.107 at that range and 0.121 at 100 standard deviations. It is a cross-check, not a reference fit.
- Whether a different station or window would show the same two groups, and the same size of gap, was not tested.

## Draft note for the spei maintainer

Not sent. Send through REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)) if the maintainer
wants it sent.

> Subject: `si.spi` with a free-location gamma can stop well below the fit that xclim reaches
>
> I compared `si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")` on the De Bilt data of
> `example04_package_comparison.ipynb` (v0.8.3, commit `8276b0c`) with `standard_precip`'s `SPI().calculate(...,
> fit_type="mle", dist_type="gam")`. The two differ by up to 2.09 SPI units, in 1996-01, so the notebook's
> "Difference is very small" does not hold for that window.
>
> Most of the gap is not a method choice. `Dist.fit_dist` starts scipy's `gamma.fit` from `scale=std(data)` and leaves
> the location free. On the January group of 3-month totals that call returns shape 2330.9, location -6544.8 and scale
> 2.900, a fitted standard deviation of 140.0 against a sample value of 66.1, with log-likelihood -394.80. xclim 1.0.0
> fits the same model to the same values, starting from a location estimate and a method-of-moments shape, and reaches
> -369.81 with a fitted standard deviation of 65.9, which is 24.99 units higher. September shows the same, 24.01 units.
> The three-parameter gamma likelihood has a long, almost flat ridge towards a normal fit rather than a sharp peak: the
> log-likelihood moves by 0.05 units between a shape of 125 and one of 2745 on that group, so the starting values decide
> where the optimiser stops.
>
> The likely remedy is a better start, for example a location estimate and a method-of-moments shape before the
> optimisation, or a check that reports non-convergence. That removes the loss; it does not identify the location and
> shape, which stay weakly determined on these near-symmetric groups, so I am not claiming which of the two estimators
> is correct. I have not checked other stations.

The study's numbers, input hashes and script are in this repository under the reference-implementation map
([#1602](https://github.com/monocongo/climate_indices/issues/1602)).
