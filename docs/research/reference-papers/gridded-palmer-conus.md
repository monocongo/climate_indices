# Gridded CONUS Palmer demonstration

**Ticket:** REFIMPL-37, [#1639](https://github.com/monocongo/climate_indices/issues/1639). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Protocol:** [`protocol.md`](protocol.md) version 1.1.0. **Tag:** `prereg/1639-1`.
**Status:** pre-registered on 2026-12-04; no result yet.
The maintainer of `climate_indices` wrote the protocol and runs the study.

## Pre-registration

### What was already known

- [`gridded-scpdsi-prototype.md`](gridded-scpdsi-prototype.md) ran `scpdsi()` on this grid, period, PET and AWC at library `c2cb3862`: 27 cells failed. Its outputs were not compared with any product.
- [`palmer-rust-parity.md`](palmer-rust-parity.md): the Python and Rust paths were byte-identical on the 344 divisions on macOS arm64.
- `tests/test_nclimdiv_reference.py`: on NCEI's own divisional inputs (calibration 1931 to 1990), the median absolute PDSI difference from nClimDiv is 0.0127 for `pdsi()` and 0.4731 for `scpdsi()`.

### Fixed choices

| Item | Choice |
| --- | --- |
| Climate inputs | the `T4/nclimgrid` tier ([`inputs.md`](inputs.md)): all 469,758 land cells, January 1981 through December 2024 (528 months), verified by the tier content digest |
| Soil | USGS gNATSGO available water capacity, 0 to 100 cm (<https://doi.org/10.5066/P9TI3IS8>), SHA-256 `d31bca9a73a3bd5cd68c8a769e35bf1948d17cb58e56e10dad5f1b71c91bf2b5`, harmonized by `prototype_gridded_scpdsi.py prepare` |
| PET | Thornthwaite from the tier's `tavg`, as nClimDiv uses |
| Calibration Period | 1981 to 2024, the whole record. nClimDiv calibrates on 1931 to 1990, which the tier does not cover |
| Units | inches |
| Outputs | `pdsi()`: PDSI, PHDI, PMDI, Z-Index. `scpdsi()`: the same four, self-calibrated. PET and AWC |
| Failure handling | a failing cell is NaN in all four outputs of its entry point and is listed; no retry, no parameter substitution |
| Analysis code | `scripts/gridded_palmer_conus.py` and `scripts/prototype_gridded_scpdsi.py` at commit `9872e062` |
| Comparator | the nClimDiv fixture (`tests/fixture/nclimdiv`), an external product; no comparator package is run |
| Ladder | P0 only. nClimDiv is built from other inputs, so P1 is not reachable |

### Hypotheses

| Row | Hypothesis | Fails if |
| --- | --- | --- |
| H1 | Two runs on one machine, commit and input give identical outputs | any float64 output digest differs between the two manifests |
| H2 | On every 100th land cell the Rust and Python paths agree | any of the eight outputs differs by more than `1e-10` in absolute value, a NaN position or a sign differs, or one path fails and the other does not |
| H3 | `scpdsi()` fails on the same cells as the prototype (a replication) | the set of failing coordinates differs from `gridded-scpdsi-prototype-full-grid-results.json` |

### Divisional characterization

This has no hypothesis and no tolerance: inputs, soil and Calibration Period all differ from nClimDiv's.
No category measure applies.
It validates neither entry point and changes no status in [`VALIDATION.md`](../../../VALIDATION.md).

- **Unit:** one climate division (344).
- **Aggregation:** a cell belongs to the division whose polygon, in NOAA's `CONUS_CLIMATE_DIVISIONS` shapefile, contains its centre. The shapefile's NAD 83 coordinates are used as the grid's. The division value for a month is the cosine-of-latitude weighted mean of its finite cells.
- **Period:** January 1981 through December 2022 (504 months), where the fixture ends.
- **Pairs:** each of the eight gridded series against the nClimDiv series of the same name; the self-calibrated series against the standard nClimDiv one.
- **Measures, per division:** median absolute difference, mean difference (grid minus nClimDiv), share of months within 0.5, and Pearson r, over months where both are finite.
- **Summary:** minimum, 10th percentile, median, 90th percentile and maximum across divisions.

Anything else reported is exploratory and is marked so.

### Figure specifications

1. **Drought month.** CONUS maps of PDSI and scPDSI for July 2012 from the grid, with the nClimDiv divisional PDSI for the same month. One diverging colour scale, centred on 0, clipped at -6 and 6; failed cells in a distinct grey.
2. **Divisional comparison.** A division map of the median absolute difference from nClimDiv, one panel for `pdsi()` and one for `scpdsi()` PDSI, on one sequential scale.

## Amendments

| No. | Date | Change | Affects a number |
| --- | --- | --- | --- |
| A1 | 2026-12-04 | The first run at the tagged analysis code stopped before computing anything: the driver assumed ascending latitudes, and nClimGrid's run north to south. The analysis code is now `09e94a3e`. No output existed. | no |
