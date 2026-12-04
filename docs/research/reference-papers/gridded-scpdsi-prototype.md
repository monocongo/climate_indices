# Gridded scPDSI: per-cell driver prototype

**Ticket:** REFIMPL-36, [#1638](https://github.com/monocongo/climate_indices/issues/1638). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Pinned version:** library `c2cb3862` (`origin/main`, 2026-12-03); script `abc3afbc`, recorded in both result files.
**Status:** measured; the choice of option is the maintainer's and is not made here. Results: [`gridded-scpdsi-prototype-results.json`](gridded-scpdsi-prototype-results.json) (every 10th latitude and longitude) and [`gridded-scpdsi-prototype-full-grid-results.json`](gridded-scpdsi-prototype-full-grid-results.json) (full grid). No library behaviour changed.

## Question

How should scPDSI be computed over a large grid for the paper's demonstration, given that ADR-0011 keeps `palmer.scpdsi()` per location? The ticket's options:

1. A driver in the demonstration scripts only: a pool over cells that calls `scpdsi()` and records failures.
2. A Rust-side loop over cells behind the existing binding, still per location.
3. A public block or xarray route for scPDSI, which revisits ADR-0011.

## Reproduce

Use macOS or Linux for peak memory measurements. The sweep records the checked-out commit and whether tracked files have changes. Use a clean worktree for results that must match a commit.

```bash
uv sync --extra aws --group dev
uv run maturin develop --release
.venv/bin/python scripts/prototype_gridded_scpdsi.py prepare \
    --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --usgs-awc-dir AWC_DIR --stride 10 --out stride10.npz
.venv/bin/python scripts/prototype_gridded_scpdsi.py sweep --inputs stride10.npz \
    --out docs/research/reference-papers/gridded-scpdsi-prototype-results.json
.venv/bin/python scripts/prototype_gridded_scpdsi.py prepare \
    --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --usgs-awc-dir AWC_DIR --stride 1 --out full.npz
.venv/bin/python scripts/prototype_gridded_scpdsi.py sweep --inputs full.npz --workers 4 10 --repeat 1 \
    --out docs/research/reference-papers/gridded-scpdsi-prototype-full-grid-results.json
```

`AWC_DIR` holds `awc_gNATSGO_US.tif` from <https://doi.org/10.5066/P9TI3IS8>, saved as `usgs_awc.tif`. The download is a browser step: on 2026-12-03 ScienceBase answered a scripted request with HTTP 403 and a challenge page. The run used 1,107,534,422 bytes, SHA-256 `d31bca9a73a3bd5cd68c8a769e35bf1948d17cb58e56e10dad5f1b71c91bf2b5`.

## Sample

- **Climate.** The `T4/nclimgrid` tier, January 1981 to December 2024 (528 months). The raw files match retrieval `2026-11` in `intercomparison/inputs/t4/sources.json`, and `t4_nclimgrid.py prepare` reproduced the tier's content digest on them.
- **Cells.** All 469,758 land cells, and the 4,723 of them on every 10th latitude and longitude.
- **Calibration.** 1981 to 2024, the whole record.
- **PET.** Thornthwaite from the tier's `tavg`.
- **AWC.** USGS gNATSGO, 0 to 100 cm, area-averaged onto the full-resolution grid in bands of 25 latitude rows, then strided. Quantiles over the full grid, in inches: minimum 1.00, quartiles 4.34, 5.38, 6.34, maximum 21.98. Six land cells were filled from neighbours within their band; no cell is missing.
- **Units.** Precipitation and PET are converted from mm to inches.

## Measurements

One machine: Apple M5 (4 performance and 6 efficiency cores), 32 GB, macOS, Python 3.14.7, NumPy 2.4.6, release build of the extension. Library info logging is off. Every configuration ran in its own interpreter, and the sweep checks that all of them produced identical outputs (SHA-256 over PDSI, PHDI, PMDI and Z).

### Full grid, 469,758 cells, one run each

| Mode | Workers | Wall time (s) | ms per cell | Speed-up over serial | Parent peak RSS (GiB) |
| --- | --- | --- | --- | --- | --- |
| serial | 1 | 121.5 | 0.259 | 1.0 | 10.1 |
| thread pool | 4 | 219.7 | 0.468 | 0.55 | 9.3 |
| thread pool | 10 | 253.3 | 0.539 | 0.48 | 8.4 |
| process pool | 4 | 47.0 | 0.100 | 2.6 | 8.7 |
| process pool | 10 | 33.0 | 0.070 | 3.7 | 10.3 |

The largest worker process peaked at about 0.16 GiB. The wall time covers the whole `run_grid` driver with inputs in memory: output allocation, pool start-up, chunk transfer and the `scpdsi()` calls. It excludes reading the NetCDF files, harmonizing AWC, computing PET, and writing outputs.

The pooled figures were measured at the commit named in the result files, where the driver submitted every chunk at once through `Executor.map()`. It now keeps at most twice the worker count of chunks uncollected; the measurements were not repeated.

**Memory.** The inputs (precipitation and PET as float64) and the four float64 outputs allocate 11.1 GiB by array size. The measured parent peaks are lower; macOS memory compression is the likely reason, but that was not checked. Plan for the allocated figure plus the workers.

**Preparation.** Taken from the `prepare_seconds` and `prepare_peak_rss_bytes` provenance fields, which exclude writing the `.npz`.

| `prepare` run | Total (s) | AWC (s) | Thornthwaite PET (s) | Peak RSS (GiB) |
| --- | --- | --- | --- | --- |
| full grid, empty AWC cache | 41.2 | 20.3 | 7.2 | 11.3 |
| full grid, AWC cached | 21.4 | 0.1 | 6.8 | 10.5 |
| every 10th, AWC cached | 12.0 | 0.1 | 0.05 | 0.55 |

The two cached rows are in the result files under `inputs`. The empty-cache row comes from a run log that is not committed.

### Strided subset, 4,723 cells, best of three

| Mode | Workers | ms per cell |
| --- | --- | --- |
| serial | 1 | 0.249 |
| thread pool | 2 / 4 / 10 | 0.261 / 0.413 / 0.522 |
| process pool | 2 / 4 / 10 | 0.302 / 0.295 / 0.414 |

The serial figure predicts the full grid well (117 s extrapolated, 122 s measured). The process-pool figures do not: at about 1.2 s of serial work, pool start-up likely dominates (not timed separately). Measure pools at full size.

### Where the time goes

On an evenly spaced sample of 200 cells in a serial run, 36 to 37% of the wall time was inside extension calls (0.363 on the full grid, 0.370 on the subset). The rest is Python and NumPy: input preparation and validation, the CAFEC coefficients, the percentile rescales between the Wells recursions, and the dispatch checks. The measurement does not split that remainder into overhead and arithmetic.

This is consistent with the thread results. Some bindings release the GIL, but `palmer_k_prime` and `palmer_raw_zindex` do not (`crates/climate-py/src/palmer.rs`), and four or ten threads were slower than one.

## Failures

`scpdsi()` raised `ConvergenceError` on **27 of 469,758 cells (0.0057%)**, and no cell raised `InsufficientDataError` or returned an empty result. The strided subset had none, which is unsurprising at that rate.

| Message | Cells |
| --- | --- |
| `invalid fitted duration factors for the Wells recursion: dryc = <value> is non-finite or has magnitude >= 1` (values 1.0017 to 1.0503) | 26 |
| `scPDSI calibration produced invalid dry/wet percentile anchors` | 1 (42.35 N, 71.10 W) |

| Area (from the cell coordinates) | Cells |
| --- | --- |
| South Puget Sound lowland, 47.0 to 47.2 N, 122.4 to 122.7 W | 15 |
| Northeast Olympic Peninsula, about 48.0 N, 123.3 W | 6 |
| East slope of the north Cascades, 47.9 to 48.2 N, 120.6 to 120.9 W | 3 |
| Hood Canal, 47.69 N, 122.90 W | 1 |
| Eastern Massachusetts, 42.35 N, 71.10 W | 1 |
| Northern California Coast Ranges, 39.27 N, 122.73 W | 1 |

The failing cells have low AWC for the grid: 2.0 to 5.0 in, median 2.75 in against 5.38 in overall. That is an association in one run. No AWC, PET or calibration-period variation was run, so the failing set may well change with any of them. Every cell is in the full-grid result file with its coordinates, AWC and message.

## Options against the measurements

| Option | What the numbers say |
| --- | --- |
| 1. Script-side driver | The full grid takes 33 s of driver time with a 10-process pool, about 2 minutes serial. Failures are isolated per cell with no library change. Threads are not worth using. |
| 2. Rust-side cell loop | A loop alone would not remove the Python and NumPy stages that sit between the kernel calls; those would have to move to Rust too. Even removing the whole non-extension share bounds the serial gain at about 2.7 times (estimate, not measured), before any parallelism. |
| 3a. Per-location xarray wrapper (`apply_ufunc(vectorize=True)`) | ADR-0011 allows it. It is new public API, out of this ticket's scope, and was not measured. |
| 3b. Blocked kernel | Revisits ADR-0011. Nothing measured here argues for it: per-cell isolation of the 27 failures is what a blocked call would have to rebuild. |

**Recommendation:** option 1. It needs no library change and no superseding ADR. With 10 processes its cost is comparable to preparing the inputs (33 s against 41 s with an empty AWC cache, 21 s cached); serially it is several times that.

## Expected full-grid run, under option 1

- **Wall time,** on this machine: 41 s of `prepare` with an empty AWC cache (input reading, 20 s of AWC harmonization, 7 s of PET), then 33 s of driver time with 10 processes. Writing the `.npz` and the outputs was not measured.
- **Memory:** 11.1 GiB of input and output arrays held at once, plus about 0.16 GiB per worker (about 1.6 GiB for 10). Writing results in spatial chunks would lower it; that was not prototyped.
- **Failure handling:** A failing cell has NaN in all four outputs. The report records its coordinates, failure class, and message. The driver records calibration failures, missing AWC, infinite precipitation or PET, and empty results. The JSON report uses `null` for missing AWC. The driver does not retry failures or substitute parameters. Any other exception stops the run without a new report. REFIMPL-37 ([#1639](https://github.com/monocongo/climate_indices/issues/1639)) has to publish the list with the product.

## Limits

- One machine, one run per full-grid configuration.
- Thornthwaite PET only. It is not the PET of the gridded products the library is compared with.
- The gNATSGO release fills its own gaps upstream, and the published raster does not mark them. The column is 100 cm.
- The AWC source here is the prototype's; the source for the published product is REFIMPL-37's decision.
- The script pins the `spawn` start method for process pools. Only macOS was measured.
- Per-call overhead was not isolated. The non-extension share is only a ceiling on it, and the bound of about 2.7 times assumes extension time is unchanged.
