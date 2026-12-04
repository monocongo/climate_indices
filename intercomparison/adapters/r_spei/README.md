# R `SPEI` adapter

R `SPEI` 1.8.1 for SPI, SPEI, and Thornthwaite and Hargreaves PET (REFIMPL-13, issue [1615](https://github.com/monocongo/climate_indices/issues/1615)). `adapter.py` runs in the repository environment; `compute.R` runs in this directory's container with `--network none`, and data pass by CSV file. The adapters for `SCI` and `SEI` are not here yet.

## Build and run

```bash
docker build -t climate-indices-intercomparison-r-spei:1.8.1 intercomparison/adapters/r_spei
python intercomparison/adapters/r_spei/adapter.py run intercomparison/adapters/r_spei/fixtures/spi_slice_0101_gamma_ubpwm/request.json /tmp/r_spei_slice
```

The base image is pinned by digest. SPEI is the tarball recorded in `docs/research/reference-papers/comparators.lock.yaml`, checked against its sha256 and fetched from the CRAN Archive, where 1.8.1 moved when 1.9.0 appeared. Its dependencies come from the Posit Package Manager snapshot of 2026-12-01, and each `result.json` records the versions of R, `SPEI`, `lmom`, `TLMoments` and `lmomco`; the snapshot date fixes the rest of what `SPEI` imports. CI does not build the image: after changing `compute.R` or the Dockerfile, rebuild and rerun every fixture by hand.

## Requests

| Index | Inputs | Positions |
|---|---|---|
| `spi` | `precip` | `scale`, `distribution`, `estimator`, `calibration_period` (`YYYY/YYYY`) |
| `spei` | `precip`, `pet`, in the same units | the same; the adapter passes `precip - pet` to `spei()` |
| `pet`, `TW48` | `tas` (`degC`) | `pet_method`, `latitude` |
| `pet`, `HG85` | `tasmin`, `tasmax` (`degC`) | the same |
| `pet`, `DA02` | `tasmin`, `tasmax` (`degC`), `pr` (`mm` or `mm/month`) | the same |

Inputs are consecutive months. PET is in mm per month. Penman is not offered: its meteorology is not acquired yet (issue [1723](https://github.com/monocongo/climate_indices/issues/1723)).

## Positions

A position SPEI takes as an argument selects it, and a token without an SPEI equivalent is refused. A fixed position is reported as SPEI behaves, and `diff_method` warns where the request differs.

| Position | Status | SPEI argument | Note |
|---|---|---|---|
| `accumulation` | fixed | kernel | rectangular kernel: a plain sum over `scale`; the first scale-1 steps are NA |
| `scale` | argument | scale | months |
| `calendar_grouping` | fixed | none | calendar month, from the ts frequency 12 and the first label |
| `calibration_period` | argument | ref.start, ref.end | January of the first year to December of the last, narrowed to the data; the effective method reports that span |
| `distribution` | argument | distribution | gamma, pearson3, log_logistic |
| `estimator` | argument | fit | ub_pwm, pp_pwm, ml (log_logistic only); only ub_pwm returns values (README.md) |
| `location_offset` | fixed | none | gamma has two parameters; pearson3 and log_logistic fit a location |
| `zero_handling` | fixed | none | gamma and pearson3 fit the positive values and never apply p0 (README.md); log_logistic has none |
| `plotting_position` | fixed | none | parametric fit; SPEI means pp_pwm to use a = -0.35, which never takes effect (README.md) |
| `inverse_normal` | fixed | none | qnorm |
| `output_bound` | fixed | none | none: a CDF of 0 or 1 gives -Inf or Inf |
| `missing_data_minimum_sample` | fixed | na.rm | na.rm=TRUE: a missing value makes its window NA, dropped from the fit; a fit needs 4 reference values |
| `fit_failure` | fixed | none | an invalid L-moment set or a constant series is NA, silently |
| `pet_method` | argument | thornthwaite, hargreaves | TW48; HG85; DA02 is hargreaves with Pre |
| `latitude` | argument | lat | degrees north |

The harness slice requests the `thom_closed_form` estimator, which SPEI does not have, so `r_spei` is not in `run.py`'s `ADAPTER_COMMANDS`. `fixtures/spi_slice_0101_gamma_ubpwm` runs the same inputs with `ub_pwm`.

## Behaviour to know before comparing

- With `Gamma` or `PearsonIII`, SPEI fits the positive values only, computes the share of zeros, mixes it into the result, and then overwrites that line with the unmixed CDF. A zero accumulation is therefore `-Inf` under `Gamma`, and the zero share never enters either distribution.
- SPEI does not clip.
- `fit = "pp-pwm"` and `fit = "max-lik"` return no value at all, without an error or a warning. SPEI 1.8.1 calls `lmomco::pwm.pp(x, -0.35, 0, ...)`, and in `lmomco` 2.5.8 the second argument is `pp`, not `A`, so the moments are `NA`. For `max-lik`, the `switch` that computes the moments has no branch for it. The adapter passes both through as shipped, reports `fit_failure: nan_every_value`, and warns.
- A Thornthwaite heat index comes from the monthly climatology of the whole input series.
- `hargreaves` given precipitation writes 0 where an input is missing. `compute.R` keeps such a step missing.
- A calibration period that reaches outside the data is narrowed to the months the data hold, and `effective_method.calibration_period` reports that span; a period with no month in the data is refused.

## Fixtures

Each directory of `fixtures/` holds a request, its inputs and the frozen result.

- `spei_synthetic_*` and `spei_division_0101_*` reproduce `tests/fixture/spei_loglogistic/`. Their `precip` is the water balance `P - PET + 1000` that fixture was fitted on, and `pet` is zero. R 4.6.1 on macOS made the fixture and R 4.6.2 on Linux made these: they differ by at most 3.6e-13, not bit for bit.
- `spi_gamma_zeros_ubpwm` and `spi_pearson3_zeros_ubpwm` hold the zero behaviour above. `spi_gamma_zeros_ubpwm_1991_2010` calibrates the same input on part of its record.
- `spi_slice_0101_gamma_ubpwm` is the harness slice's input.
- `spei_synthetic_glo_pppwm_all_missing` and `spei_synthetic_glo_ml_all_missing` hold the two estimators that return nothing.
- `pet_*_0101` are 1981-2010 of climate division 0101. The division has no committed daily extremes, so `tasmin` and `tasmax` are its mean temperature minus and plus a synthetic seasonal half-range.
- `pet_tw48_missing_0101` is `pet_tw48_0101` with two temperatures missing, which freeze the rule that a step with a missing input stays missing rather than becoming 0.
