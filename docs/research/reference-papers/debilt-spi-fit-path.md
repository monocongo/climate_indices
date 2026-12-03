# De Bilt SPI-3: spei against standard_precip

**Ticket:** [#1733](https://github.com/monocongo/climate_indices/issues/1733), REFIMPL-14 follow-up, part of the
[reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602). **Ledger:** `DB-FIT`,
`DB-LOC`, and `DB-Z` in [discrepancy-ledger.md](discrepancy-ledger.md).

## Question

spei's example notebook compares two estimates of the Standardized Precipitation Index at a three-month timescale
(SPI-3). It describes the difference between spei and `standard_precip` as "very small". Which method choices and
fitting differences explain the gap on the notebook's own data?

## Input

| Item | Value |
| --- | --- |
| Notebook | [`docs/examples/example04_package_comparison.ipynb`](https://github.com/martinvonk/spei/blob/8276b0c99a978f31b103abf8a01b215615bf7350/docs/examples/example04_package_comparison.ipynb) of spei v0.8.3. SHA-256: `4b3e88dd6b2cce1dbeb82e80a619ac68412636e86feedca22a54e333ee84ce62` |
| Data | `docs/examples/data/DEBILT.csv` at the same commit. SHA-256: `d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff` |
| Series | `Prec [m/d] 260_DEBILT` multiplied by 1,000 and summed by month: 791 months, 1959-07 to 2025-05 |
| spei call | `si.spi(prec_rsum, dist=scs.gamma, prob_zero=True, timescale=3, fit_freq="ME")` (notebook cell 6) |
| `standard_precip` call | `SPI().calculate(precdf, date_col="date", precip_cols="rain", freq="M", scale=3, fit_type="mle", dist_type="gam")` (cell 8) |
| Packages | spei 0.8.3, standard-precip 2.0.0, and xclim 1.0.0 |

```bash
curl -fsSL -o DEBILT.csv https://raw.githubusercontent.com/martinvonk/spei/8276b0c99a978f31b103abf8a01b215615bf7350/docs/examples/data/DEBILT.csv
uv run --locked python scripts/isolate_debilt_spi_fit_path.py < DEBILT.csv
```

The script verifies the CSV before parsing it. The first run requires network access. The two notebook comparators
use separate Python 3.14 environments with pinned NumPy, pandas, and SciPy versions. The xclim adapter uses its
own lockfile and Python 3.12. The report records the versions, the xclim settings and warnings, and the worst paired
values for each comparison.

## Result

Over the 789 months both report, spei and `standard_precip` differ by up to **2.0904** in 1996-01 (spei −0.9846,
`standard_precip` −3.0750). The mean absolute difference is 0.1312, the root mean square difference is 0.2490, and
Pearson's r is 0.9703. The absolute difference exceeds 0.5 in 5.4% of months. The mean absolute difference is largest
for windows ending in January (0.42) and September (0.43).

## Sources of the difference

| Comparison | Months | Max | Month of the max | Mean absolute | RMSE | Above 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| spei against `standard_precip` (the gap) | 789 | 2.0904 | 1996-01 | 0.1312 | 0.2490 | 5.4% |
| spei against xclim, location free, both on sums (fit path) | 789 | 1.5552 | 1996-01 | 0.1007 | 0.2311 | 6.1% |
| xclim, location free, sums against means (aggregation) | 789 | 0.00000124 | 1998-11 | 0.0000 | 0.0000 | 0.0% |
| xclim on means, location free against location fixed at 0 (location offset) | 789 | 0.6666 | 2025-05 | 0.0521 | 0.0829 | 0.4% |
| `standard_precip` against xclim on means, location fixed at 0 | 789 | 7.42e-14 | 1988-06 | 0.0000 | 0.0000 | 0.0% |

- **Fit path.** The two free-location fits on the same three-month sums differ by up to 1.5552 SPI units. This
  comparison includes numerical differences between the implementations and their SciPy versions. There is no
  fit-path axis in the [method matrix](method-matrix.md), which notes different start values for the Fisk fit.
- **Location offset.** xclim switches only [`location_offset`](method-matrix.json) on the means. The maximum difference
  is 0.6666. The fixed-location result agrees with `standard_precip` within 8e-14 SPI units on this run.
- **Zero handling.** spei keeps zeros in the fit and `standard_precip` excludes them. The only monthly zero is
  2025-05. The smallest three-month sum is 39.2 mm, also in 2025-05. Thus there are no zeros in either fit.
- **Aggregation.** The exact gamma likelihood fit is invariant in score under a constant rescaling, but the numerical
  fit need not be. The xclim adapter ran on both native rolling means and the same precomputed sums as spei. The maximum
  difference on this record is 1.24e-6 SPI units, too small to explain the notebook comparison.

At 1996-01, the fit path accounts for 1.5552 SPI units and xclim's location switch accounts for 0.5351. Both changes
move the score in the same direction at that month.

## The free-location fits

Both packages use `scipy.stats.gamma.fit` for maximum likelihood, with the location free, by calendar month. The script
gets spei's parameters from its `SI` fit and checks that its scores match the notebook call exactly. It records the
parameters xclim uses without repeating the fit. The log-likelihoods use the same three-month sums in millimeters.

| Ending month | Values | spei shape | spei location | spei scale | spei fitted SD | xclim fitted SD | Sample SD | spei log-likelihood | xclim log-likelihood | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| January | 66 | 2330.9 | -6544.8 | 2.900 | 140.0 | 65.9 | 66.1 | -394.796 | -369.808 | **24.99** |
| September | 66 | 1908.5 | -6758.3 | 3.655 | 159.7 | 75.9 | 76.1 | -403.054 | -379.040 | **24.01** |
| April | 66 | 2075.9 | -2901.6 | 1.478 | 67.3 | 53.2 | 53.4 | -358.977 | -355.685 | 3.29 |

The difference is largest in January and September. In those groups, spei returns fits with about twice the sample
standard deviation and substantially lower log-likelihood than xclim. spei starts SciPy from `scale=std(data)` and
leaves the initial location to SciPy. xclim estimates an initial location and uses an approximate gamma
maximum-likelihood formula to initialize the shape (`xclim/compute/stats.py`, `_fit_start`). The comparison does not
isolate the initial values from the different SciPy versions or establish why the optimizer stopped.

A free-location gamma can approach a normal distribution as its shape increases, even when its mean and spread stay
fixed. That limit does not explain spei's lower likelihood here: the two fits also have different spreads. A higher
in-sample likelihood for the same model is not proof of a better SPI or of a uniquely identified fit.

## The notebook's statement

The notebook shows no saved cell output. Its plot code sets the difference panel's date limits to 1996 and 1999,
includes the largest difference in January 1996, and does not set a y limit on the difference panel. The quoted
statement does not describe all months in that window. To verify that code and text, download the linked notebook
at the pinned commit and compare its SHA-256 with the table above.

## Limitations

- The comparison covers one station and one timescale. It does not select a preferred estimator or change a default.
- The measured aggregation and zero-handling effects apply only to this input and these calls.
- The study compares the numerical fit paths as shipped in the recorded environments. It does not test the effect
  of changing the initial values alone.

## Draft note for the spei maintainer

Not sent. Send through REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)) if the maintainer
wants it sent.

> Subject: `si.spi` fits on the De Bilt notebook data
>
> In `example04_package_comparison.ipynb` (v0.8.3, commit `8276b0c`), spei and `standard_precip` differ by up to
> 2.09 SPI units. The maximum occurs in January 1996, in the plotted window.
>
> On the same three-month sums, spei's free-location gamma fit for January has a fitted standard deviation of
> 140.0 mm. The sample value is 66.1 mm, and xclim 1.0.0 gives 65.9 mm. xclim's log-likelihood is 24.99 units
> higher for January and 24.01 units higher for September. The two packages use different initial values and
> different SciPy versions in this comparison. I did not isolate the effects of those differences or test other stations.
>
> The result supports revising the notebook statement and checking the free-location fits. It does not establish
> which estimator gives the better SPI.
