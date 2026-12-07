# Conditioning of spei's free-location gamma maximum-likelihood fit

**Ticket:** [#1734](https://github.com/monocongo/climate_indices/issues/1734), REFIMPL-14 follow-up, part of the
[reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602). **Ledger:** `SG-RIDGE`,
`SG-STALL`, and `SG-IRREG` in [discrepancy-ledger.md](discrepancy-ledger.md).

## Question

`spei` (Vonk) 0.8.3 fits a three-parameter gamma distribution by SciPy maximum likelihood with the location parameter
free (`dist.fit(data, scale=np.std(data))`, `prob_zero=True` by default for SPI). On the `spi_gamma_zero_windows`
adapter fixture (`intercomparison/adapters/vonk_spei/fixtures/`), February (24 accumulations) sits on a near-normal
likelihood ridge (shape 192.61, location −620.03 mm, scale 4.1725 mm) where summing directly instead of with pandas'
running `rolling().sum()` changes accumulations by about `1e-14` and moves the index by up to `7.1e-3`.

How often do real precipitation records produce high-shape (`shape > 50`) fits under `spei`'s gamma path across
SPI-1, SPI-3, and SPI-12, how far does an input perturbation of `1e-14` move the index in those fits, and how should
the SPI ([#1619](https://github.com/monocongo/climate_indices/issues/1619)) and SPEI
([#1621](https://github.com/monocongo/climate_indices/issues/1621)) studies report ill-conditioned fits?

## Inputs and method

| Item | Value |
| --- | --- |
| De Bilt series | `docs/examples/data/DEBILT.csv` of `spei` v0.8.3 (commit `8276b0c99a978f31b103abf8a01b215615bf7350`), SHA-256 `d6aba6e088e917f1e371eeb807cdc16438af5f6c20f41c38034c05af1d2fa9ff`; `Prec [m/d] 260_DEBILT * 1000` summed by month: 791 months (`1959-07` to `2025-05`), 12 calendar-month fits per scale |
| Palmer divisions | `T1/precip` (`tests/fixture/palmer/<division>/precips.npy`, pinned by [`intercomparison/inputs/t1/provenance.json`](../../../intercomparison/inputs/t1/provenance.json)): 344 CONUS climate divisions, 1,536 monthly values in inches (`1895-01` to `2022-12`), 4,128 calendar-month fits per scale |
| Timescales | SPI-1, SPI-3, and SPI-12 (36 De Bilt fits; 12,384 Palmer fits) |
| Comparator environment | Locked `intercomparison/adapters/vonk_spei/uv.lock`: Python 3.12.13, `spei` 0.8.3, `numpy` 2.5.5, `pandas` 3.1.2, `scipy` 1.18.1 |
| Call | `SI(monthly, dist=scipy.stats.gamma, prob_zero=True, timescale=scale, fit_freq="MS", fit_window=0, fit_method="MLE", normal_scores_transform=False, agg_func="sum")`, verified equal to `spei.spi(...)` |
| Relative `1e-14` perturbation | Elementwise `x * (1 + u)`, `u ~ Uniform(-1e-14, +1e-14)` from `PCG64(SeedSequence([1734, unit_key]))`, preserving exact `0.0` so zero-mass counts `p0 = n0 / n` do not change |
| Direct-sum perturbation | For SPI-3 and SPI-12, direct window sums `sum(x[i-scale+1 : i+1])` passed at `timescale=1`, isolating the ~1–10 ULP difference from pandas' running `rolling().sum()` |
| Unit-conversion check | 32-division stride (`divisions[::11]`, 384 fits per scale) comparing native inches against millimetres (`* 25.4`) |
| Category scale | Six-class USDM scale with upper-inclusive edges (`-2.0, -1.6, -1.3, -0.8, -0.5`), matching [`protocol.md`](protocol.md) |

```bash
curl -fsSL -o DEBILT.csv https://raw.githubusercontent.com/martinvonk/spei/8276b0c99a978f31b103abf8a01b215615bf7350/docs/examples/data/DEBILT.csv
uv run --locked python scripts/measure_spei_gamma_conditioning.py < DEBILT.csv
```

The script verifies `DEBILT.csv`'s SHA-256 before spawning the locked `vonk_spei` environment. It does not alter how
the adapter fits.

## Prevalence of high-shape, stalled, and irregular fits

A three-parameter gamma distribution has strictly positive skewness `2 / sqrt(shape)` and approaches a normal
distribution as `shape -> +infinity` (`loc -> -infinity`). Multi-month precipitation accumulations become more
symmetric by the Central Limit Theorem, so sample skewness is frequently small or negative and the free-location
gamma likelihood climbs monotonically along a flat near-normal ridge. Because the normal distribution is the
`shape -> +infinity` boundary of the family, any true gamma MLE must achieve a log-likelihood at least as large as
the closed-form normal MLE (`LL_norm`); a fit with `LL_gamma < LL_norm - 1` is therefore a confirmed optimizer stall.
At the opposite boundary (`shape < 1`), the three-parameter gamma density diverges at `x = loc`, making the
log-likelihood unbounded above as `loc -> min(x)^-`.

All 36 De Bilt fits and all 12,384 Palmer fits completed without raising `FitError`.

### De Bilt (12 calendar-month fits per scale)

| Scale | `shape > 50` | `shape > 100` | `shape > 500` | `shape < 1` | Stalled (`LL < LL_norm - 1`) | Max `|ΔSPI|` (`1e-14` rel.) | Max `|ΔSPI|` (direct sum) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SPI-1 | 1 (8.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | `3.37e-9` (Jan) | — |
| SPI-3 | 7 (58.3%) | 6 (50.0%) | 5 (41.7%) | 0 (0.0%) | 3 (25.0%) | `1.40e-6` (Aug) | `4.84e-7` (Aug) |
| SPI-12 | 8 (66.7%) | 4 (33.3%) | 2 (16.7%) | 0 (0.0%) | 1 (8.3%) | `2.70e-3` (Jun) | `9.79e-7` (Aug) |

Notable De Bilt fits:

- **SPI-3 stalled fits** reproduce [#1733](https://github.com/monocongo/climate_indices/issues/1733): January
  (`shape = 2330.9`, `fitted_sd / sample_sd = 2.118`, `LL_gamma - LL_norm = -25.02`), April (`shape = 2075.9`,
  `sd_ratio = 1.260`, `ΔLL = -3.26`), and September (`shape = 1908.5`, `sd_ratio = 2.099`, `ΔLL = -24.02`).
- **SPI-12 October** stalls severely (`shape = 2619.3`, `loc = -64,724.1 mm`, `sd_ratio = 8.719`, `ΔLL = -109.18`).
  Although its `1e-14` perturbation move is only `1.58e-7`, the fitted standard deviation is nearly nine times the
  sample standard deviation, compressing the standardized index toward zero.
- **SPI-12 June** (`shape = 209.3`, `loc = -1,496.5 mm`, `sd_ratio = 0.993`, `ΔLL = +0.12`) is well-behaved in
  likelihood yet moves by `2.70e-3` under a `1e-14` relative input perturbation (amplification of `2.7e11`).

### Palmer 344 CONUS climate divisions (4,128 calendar-month fits per scale)

| Scale | `shape > 50` (divisions) | `shape > 100` | `shape > 500` | `shape < 1` (divisions) | Stalled `LL < LL_norm - 1` (divisions) | `\|sd_ratio - 1\| > 0.15` |
| --- | --- | --- | --- | --- | --- | --- |
| SPI-1 | 58 / 4,128 (1.4%; 46/344) | 40 (1.0%) | 12 (0.3%) | 223 (5.4%; 65/344) | 4 (0.1%; 4/344) | 119 (2.9%) |
| SPI-3 | 575 / 4,128 (13.9%; 226/344) | 408 (9.9%) | 184 (4.5%) | 7 (0.2%; 4/344) | 71 (1.7%; 57/344) | 73 (1.8%) |
| SPI-12 | 2,265 / 4,128 (54.9%; 305/344) | 1,830 (44.3%) | 1,002 (24.3%) | 0 (0.0%; 0/344) | 554 (13.4%; 171/344) | 491 (11.9%) |

Over half of all SPI-12 calendar-month fits (`54.9%`, touching `305 / 344` CONUS divisions) land in the `shape > 50`
near-normal ridge, and nearly a quarter (`24.3%`) exceed `shape = 500`. In `13.4%` of SPI-12 fits (`554 / 4,128`,
spanning `171 / 344` divisions), `spei`'s optimizer stops at least 1 log-likelihood unit below the closed-form normal
MLE; `538` of those `554` stalled fits (`97.1%`) have `shape > 50`.

## Perturbation sensitivity on the Palmer divisions

In [`protocol.md`](protocol.md), `1e-6` is the upper edge of the *equivalent* difference class and `0.005` is the
upper edge of *below reporting precision* (half of the second decimal place).

### High-shape near-normal ridge (`shape > 50`)

| Scale | Perturbation | Fits | Median | 95th pct | Max (division, month, shape) | `> 1e-6` | `> 1e-3` | `> 0.005` | `> 0.01` | USDM class changes (fits / months) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SPI-1 | `1e-14` rel. | 58 | `5.06e-9` | `1.66e-4` | `0.00722` (`2103`, May, 201.0) | 7 (12.1%) | 2 (3.4%) | 1 (1.7%) | 0 (0.0%) | 0 / 0 |
| SPI-3 | `1e-14` rel. | 575 | `6.21e-9` | `2.09e-3` | `0.01108` (`4506`, Feb, 198.6) | 99 (17.2%) | 32 (5.6%) | 13 (2.3%) | 1 (0.2%) | 12 / 16 |
| SPI-3 | Direct sum | 575 | `4.13e-9` | `1.61e-3` | `0.03185` (`3608`, Aug, 109.8) | 91 (15.8%) | 31 (5.4%) | 14 (2.4%) | 7 (1.2%) | 6 / 6 |
| SPI-12 | `1e-14` rel. | 2,265 | `1.30e-8` | `1.99e-3` | `0.12250` (`2010`, Nov, 5423.9) | 406 (17.9%) | 144 (6.4%) | 55 (2.4%) | 20 (0.9%) | 25 / 29 |
| SPI-12 | Direct sum | 2,265 | `5.95e-9` | `1.25e-3` | `0.05960` (`3309`, Jun, 18676.9) | 386 (17.0%) | 125 (5.5%) | 50 (2.2%) | 18 (0.8%) | 23 / 29 |

At SPI-12, `53 / 344` divisions have at least one `shape > 50` month where a `1e-14` relative perturbation crosses the
`0.005` two-decimal reporting limit, and `25` calendar-month fits (`29` division-months) change six-class USDM drought
category from floating-point noise alone. Switching from pandas' running `rolling().sum()` to direct window sums
produces nearly the same tail (`50` fits `> 0.005`, max `0.05960`, `23` fits / `29` months changing USDM category).

### Comparison with interior (`1 <= shape <= 50`) and irregular (`shape < 1`) fits

| Scale | Regime (`1e-14` rel.) | Fits | Median | 95th pct | Max (division, month, shape) | `> 1e-6` | `> 0.005` | USDM class changes (fits / months) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SPI-1 | `1 <= shape <= 50` | 3,847 | `5.80e-13` | `6.80e-11` | `7.53e-6` (`0806`, Aug, 9.09) | 12 (0.3%) | 0 (0.0%) | 0 / 0 |
| SPI-1 | `shape < 1` | 223 | `1.10e-5` | `0.36509` | `2.30761` (`3504`, Jul, 0.49) | 166 (74.4%) | 25 (11.2%) | 13 / 226 |
| SPI-3 | `1 <= shape <= 50` | 3,546 | `1.92e-12` | `4.96e-7` | `0.57224` (`3501`, Jan, 9.58) | 57 (1.6%) | 1 (0.03%) | 1 / 3 |
| SPI-3 | `shape < 1` | 7 | `8.71e-5` | `0.78577` | `0.83982` (`0405`, Sep, 0.69) | 5 (71.4%) | 3 (42.9%) | 0 / 0 |
| SPI-12 | `1 <= shape <= 50` | 1,863 | `1.42e-11` | `8.18e-7` | `0.03129` (`3310`, Aug, 39.37) | 62 (3.3%) | 1 (0.05%) | 1 / 2 |
| SPI-12 | `shape < 1` | 0 | — | — | — | — | — | — |

The interior regime (`1 <= shape <= 50`) is well-conditioned: at SPI-1 none of the 3,847 interior fits moves by more
than `7.53e-6`. Across all 9,256 interior fits for SPI-1, 3, and 12 combined, only two exceed `0.005`: one is itself
a stalled fit (`3501` January, SPI-3, `shape = 9.58`, `ΔLL = -6.82`, `sd_ratio = 1.245`), and the other is near the
ridge boundary (`3310` August, SPI-12, `shape = 39.37`, moving to `39.68`, `max |ΔSPI| = 0.0313`).

By contrast, `shape < 1` fits at SPI-1 (`5.4%` of fits, mostly arid summer months where `loc` approaches the positive
sample minimum) are even more fragile than the high-shape ridge: `74.4%` exceed `1e-6`, `11.2%` exceed `0.005`, and
`13` fits (`226` division-months) change USDM drought class under a `1e-14` relative perturbation (max `2.31` SPI units
in division `3504` July). At SPI-3, direct summation moves the `shape < 1` fit in division `0406` September by `1.685`
SPI units (`14` division-months changing USDM class).

### Scale-conversion check (inches against millimetres)

Multiplying precipitation by `25.4` is mathematically invariant for a three-parameter gamma, yet on the 32-division
stride (`384` fits per scale) the exact counts of `shape > 50` fits (`3`, `50`, `241`) and stalled fits (`0`, `8`,
`52`) are unchanged while `spei`'s SPI moves by up to `0.0251` at SPI-1 (`1` fit `> 0.005`), `0.0094` at SPI-3 (`1`
fit `> 0.005`, `2` USDM class changes), and `0.0460` at SPI-12 (`11` fits `> 0.005`, `7` USDM class changes).

## Disposition for the discrepancy ledger

Proposed for REFIMPL-24 ([#1626](https://github.com/monocongo/climate_indices/issues/1626)) and recorded as
`SG-RIDGE`, `SG-STALL`, and `SG-IRREG` in [discrepancy-ledger.md](discrepancy-ledger.md):

- **Comparator limitation / defect in a comparator** (not numerical noise). Numerical noise in [`protocol.md`](protocol.md)
  sits within the *equivalent* (`<= 1e-6`) or *numerically identical* (`<= 1e-10`) classes. Here a `1e-14` input
  perturbation — or changing only the summation order or precipitation unit — is amplified by 10 to 14 orders of
  magnitude to `0.005–0.12` on the `shape > 50` ridge and `0.84–2.31` on `shape < 1` fits, crossing the two-decimal
  reporting limit and changing USDM drought categories. In addition, `13.4%` of SPI-12 fits stop more than 1
  log-likelihood unit below the normal-limit MLE.
- **Root cause:** leaving the gamma location parameter free during SciPy's Nelder-Mead MLE from `scale=std(data)`
  without bounding `loc` or checking convergence against the normal boundary.
- **No adapter change:** per [#1734](https://github.com/monocongo/climate_indices/issues/1734), the `vonk_spei` adapter
  continues to report what `spei` 0.8.3 ships.

## Sentence for the SPI and SPEI study protocols

For inclusion in the pre-registrations of REFIMPL-17 ([#1619](https://github.com/monocongo/climate_indices/issues/1619))
and REFIMPL-19 ([#1621](https://github.com/monocongo/climate_indices/issues/1621)):

> For `spei` (Vonk) free-location gamma runs, every calendar-month fit is flagged as ill-conditioned if its fitted
> shape exceeds 50 (near-normal flat ridge), is below 1 (unbounded lower-boundary likelihood), or attains a
> log-likelihood more than 1.0 unit below the closed-form normal MLE on the same sample (optimizer stall); studies
> retain all flagged fits in the primary tables (no result is dropped), report the count and share of each flag by
> timescale alongside the agreement metrics, do not interpret pairwise differences below 0.05 on `shape > 50` ridge
> months as method differences, and report a stratified sensitivity summary separating unflagged interior fits from
> flagged fits.

## Draft note for the spei maintainer

Not sent. Send through REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)) if the maintainer
wants it sent (can be combined with the draft note from [`debilt-spi-fit-path.md`](debilt-spi-fit-path.md)).

> Subject: Numerical conditioning of free-location `scipy.stats.gamma.fit` in `spei.spi`
>
> In `spei` 0.8.3 (`scipy` 1.18.1, `numpy` 2.5.5, `pandas` 3.1.2), `spei.spi(..., dist=scipy.stats.gamma, prob_zero=True)`
> fits a three-parameter gamma with a free location starting from `scale=np.std(data)`. Across 344 US climate
> divisions (1895–2022, 4,128 calendar-month fits per scale) and the De Bilt example series (1959–2025), three
> numerical regimes appear frequently enough to affect reported SPI values at the second decimal and drought classes:
>
> 1. **Near-normal ridge (`shape > 50`):** 1.4% of division-months at SPI-1, 13.9% at SPI-3 (7/12 at De Bilt), and
>    54.9% at SPI-12 (8/12 at De Bilt). On these fits, a `1e-14` relative input perturbation — or computing window
>    sums directly instead of with pandas' running `rolling().sum()` — moves SPI by more than `0.005` in ~2.2–2.4% of
>    ridge fits (up to `0.12` at SPI-12) and changes USDM drought categories in 23–25 SPI-12 calendar-month fits.
> 2. **Stalled optimization (`LL_gamma < LL_norm - 1`):** 1.7% of fits at SPI-3 (3/12 at De Bilt) and 13.4% at SPI-12
>    (171/344 divisions; 1/12 at De Bilt, October `sd_ratio = 8.72`, `ΔLL = -109.2`) stop more than 1 log-likelihood
>    unit below the closed-form normal MLE, producing fitted standard deviations up to 119x the sample SD.
> 3. **Unbounded lower boundary (`shape < 1`):** 5.4% of fits at SPI-1 (65/344 divisions), where `loc` approaches the
>    sample minimum and a `1e-14` relative perturbation moves SPI by up to `2.31` units (13 fits / 226 division-months
>    changing USDM class).
>
> Fixing `floc=0` (standard two-parameter gamma SPI) or checking optimizer convergence against the normal boundary
> would eliminate these regimes if that aligns with `spei`'s intended defaults; at minimum, documenting the sensitivity
> of free-location gamma fits at longer timescales would help users interpret second-decimal differences.

## Limitations

- Measures precipitation SPI only (one European station and 344 CONUS climate divisions); SPEI water-balance inputs
  with `dist=gamma` were not tested directly (though `spei`'s default SPEI distribution is `fisk`, not `gamma`).
- Run on a single platform (macOS arm64) and pinned stack (`scipy` 1.18.1, `spei` 0.8.3); cross-platform differences on
  the same ridge can be larger (as `intercomparison/adapters/vonk_spei/README.md` documents for Linux x86_64 vs macOS
  arm64, up to `0.027` on a 25-year series).
- Uses one deterministic `1e-14` perturbation realization per series plus direct window summation; multiple random seeds
  would raise the upper tail counts slightly where Nelder-Mead simplex paths bifurcate.
