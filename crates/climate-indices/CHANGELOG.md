# Changelog

All notable changes to the `climate-indices` crate are recorded here. The crate
follows its own `0.x` version track, independent of the `climate_indices` Python
distribution, and uses [Semantic Versioning](https://semver.org/).

## 0.2.0 - 2026-12-14

Existing public items keep their signatures, but fitted and Palmer results move.
The minimum Rust version stays 1.85.

### Added

- `beta` module: the method-of-moments fit and the CDF of the beta distribution (#1432).
- `gev` module: the generalized extreme-value fit by L-moments (#1864).
- `zero_inflated` module: fit and CDF of a zero-inflated Pearson III, GEV or generalized
  logistic mixture (#1755).
- `lmoments::censored_lmoments` and `lmoments::fit_censored` for left-censored samples
  (#1755, #1787).
- `ClimateError::InvalidInput`, a new variant of the non-exhaustive error enum.

### Changed

- The sample L-moments and the Pearson III and generalized logistic fits are rewritten
  from the Hosking and Wallis (1997) equations (#1745, #1800).
- The self-calibrating Palmer kernels are marked experimental; their licence terms are
  undetermined (#1885).
- `LICENSE` adds the SciPy notice for the ported root finder, the Cephes notices for
  the incomplete-beta port and a provenance notice for the self-calibrating Palmer
  kernels (#1904).

### Fixed

- `pearson::pearson_parameters` fits the non-zero values only; exact zeros count only in
  the probability of zero (#1562).
- A constant sample with a rounding residue has no L-moments, so its fit is invalid.
- The Palmer recursion flushes only the months still pending at the end of a record, each
  with its own PMDI (#1665, #1666), and gives an exact PMDI tie to X1 (#1662).
- Palmer soil water loss divides by the total capacity of both layers; `water_balance`
  output does not change (#1664).
- `recurrence` saturates the trailing gap count at the `i64` maximum instead of wrapping
  (#1146).

### Numerical changes

Changes against 0.1.1:

- `pearson::pearson_parameters`: location, scale and skewness change for samples with
  exact zeros. The shape now solves its incomplete-beta relation instead of a rational
  approximation, which moves skewness by up to about 1.5e-5, relative. An L-skewness of
  at most 1e-8 in magnitude, formerly 1e-6, is fitted as normal. Probabilities computed
  from these parameters change with them (#1562, #1745, #1751).
- `loglogistic::loglogistic_parameters`: location moves by up to 1.03e-5, relative, for
  shapes below 1e-3 in magnitude, and scale by up to 3.68e-5 near unit shape (#1800).
  Elsewhere the changes are at rounding level.
- `palmer_pdi`: PDSI, PHDI and PMDI can change for already resolved months that 0.1.1
  overwrote at the end of a record. PMDI also changes for months still pending before the
  last one (#1665, #1666).
- `palmer_pdi` and `palmer_wells`: PMDI changes for exact ties (#1662).
- `recurrence`: output changes only for a gap count at the `i64` maximum (#1146).

## 0.1.1 - 2026-11-03

This entry records the stable `0.1.1` release. It is not an `-rc.N` prerelease
for the separate crate rehearsal.
The additions preserve the `0.1.0` public API and its Rust 1.85 minimum.

### Added

- `gamma::gamma_ks_statistics` computes gamma goodness-of-fit D statistics (#1434).
- `empirical::plotting_positions` computes SEI plotting positions for signed series (#1435).
- `empirical::plotting_positions_in_place` writes those positions into a
  caller-provided mutable view, so a caller can reuse an owned values copy as the
  result (#1532).
- `runs::identify_runs` identifies threshold runs and computes per-run metrics (#1436).
- `compound::resample_metrics` evaluates paired and independence-null monthly
  bootstrap metrics from caller-supplied resample indices (#1437).
- `fire::initial_spread_index`, `buildup_index`, `fwi`, `daily_severity_rating`,
  and `overwinter_dc` complete the CFFWIS numerical kernels (#1438).
  Fosberg FFWI, HDW, and Haines remain outside the crate (#1439–#1441).
- `aggregation::trailing_sum` and `trailing_mean` provide trailing windows over
  borrowed `(steps, cells)` float64 views, including strided views (#1485).
  Outputs retain the input shape and mark incomplete or missing windows as NaN.
  Independent reductions preserve each window's operation order.
- Criterion cases cover empirical plotting positions for 1 and 32 cells.

### Changed

- Complete-input KBDI uses a table-based drying term and advances eight cells
  at a time (ADR-0025). This path preserves `rtol = atol = 1e-10`,
  not bitwise identity. Other inputs retain the recurrence driver.
- SPI and SPEI examples use the shared aggregation kernel (#1485).
- The README, crate metadata, module overview, and numerical contract describe
  the expanded kernel set (#1442). No kernel changes are part of release preparation.

## 0.1.0 - 2026-10-26

The first stable release. Its code is the same as `0.1.0-rc.1`.

### Added

- Numerical kernels for SPI, SPEI, EDDI, PET, PNP, PCI, the Palmer family,
  fire-weather indices, and flood indices, previously built only into the
  `climate_indices` Python extension.

## 0.1.0-rc.1 - 2026-10-20

A pre-release that rehearses the `0.1.0` release path before the stable version
is spent (see `docs/release-process.md`). Cargo does not select it by default, so
it changes nothing for a user who does not name it.

### Added

- Numerical kernels for SPI, SPEI, EDDI, PET, PNP, PCI, the Palmer family,
  fire-weather indices, and flood indices, previously built only into the
  `climate_indices` Python extension.

## 0.0.0 - 2026-10-08

- Name reservation. Contains no algorithms.
