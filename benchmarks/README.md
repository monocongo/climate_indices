# Benchmarks

Reproducible performance measurement for the #893 vectorization/parallelization
epic. Reports here are evidence artifacts, not CI gates.

## CFFWIS behavior indices and overwinter Drought Code (#1438)

The Rust kernels evaluate ISI, BUI, the Canadian FWI, DSR, and the Lawson and
Armitage (2008) overwinter start-up Drought Code elementwise, completing the
Fire Weather Index System in the crate. RUSTUP-01 approved the port for crate
completeness, not for a Python speedup.

The derived chain is memory-bound, so the native path stays near 1x. A
3.65-million-value grid (3650 days x 1000 cells), best of five after a warm-up
call per backend, with NumPy errors ignored, on macOS 27.0.1 arm64, CPython
3.14.7, NumPy 2.4.2, and a release-mode extension:

| Measurement | Python | Rust | Python/Rust |
| --- | --- | --- | --- |
| ISI -> BUI -> FWI -> DSR chain, 3.65M values | 168.675 ms | 159.887 ms | 1.05 |
| `fire.cffwis()` over the same grid | 668.869 ms | 422.408 ms | 1.58 |

The orchestrator row includes the three moisture-code recurrences, which are
faster in Rust; the derived chain alone is the near-1x trade. The registry entry
`fire_overwinter_dc` times 0.071 ms Python against 0.077 ms Rust on the
1825-value daily sample (0.93x): the public call's validation and logging
dominate one power-and-log expression at that size. The other registry entry,
`fire_behavior_indices`, measures the whole `fire.cffwis()` workflow on that
sample at 19.288 ms Python against 0.424 ms Rust (45.48x), where the Python day
loop's per-day overhead dominates the small grid.

Reproduce the elementwise measurement with the harness helpers:

```bash
uv run maturin develop --release
PYTHONWARNINGS=error CLIMATE_INDICES_LOG_LEVEL=ERROR uv run python - <<'PY'
import sys
import numpy as np

sys.path.insert(0, "benchmarks")
import rust_vs_python as bench
from climate_indices import fire

rng = np.random.default_rng(20261028)
days, cells = 3650, 1000
ffmc = rng.uniform(0.0, 101.0, (days, cells))
wind = rng.uniform(0.0, 20.0, (days, cells))
dmc = rng.uniform(0.0, 200.0, (days, cells))
dc = rng.uniform(0.0, 800.0, (days, cells))

def run():
    isi = fire.initial_spread_index(ffmc, wind)
    bui = fire.buildup_index(dmc, dc)
    fwi = fire.cffwis_fwi(isi, bui)
    return fire.daily_severity_rating(fwi)

rust, python = bench.measure_backends(run, run, repeats=5)
print(f"Rust {rust * 1e3:.3f} ms  Python {python * 1e3:.3f} ms  Python/Rust {python / rust:.2f}")
PY
```

## Run Theory metrics (#1436)

These measurements use macOS arm64, CPython 3.14.7, and the release-mode extension.
The 100-year daily series has 36,500 steps and 892 runs below -1.0.
The eager xarray grid repeats this series over 25 cells.
Each result includes Python validation, binding copies, and result construction.
The xarray measurement also includes its existing per-cell dispatch.

| Measurement | Python | Rust | Python/Rust |
| --- | --- | --- | --- |
| `identify_runs`, one series | 1.728208 ms | 0.046875 ms | 36.87x |
| `identify_runs_xarray`, 25 cells | 47.254416 ms | 1.802875 ms | 26.21x |
| Registry `runs_identify`, both directions and pooling options | 1.411834 ms | 0.043042 ms | 32.80x |

The harness alternates backend order and takes the minimum of seven calls after warm-up.
It ignores NumPy floating-point errors and disables warning promotion to permit native dispatch.
Default error policies retain Python, so these figures do not describe default-policy performance.
The measurements use synthetic data, not an external scientific reference.

Reproduce the series and grid measurements from the repository root:

```bash
uv run maturin develop --release
uv run python - <<'PY'
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path("benchmarks").resolve()))
from rust_vs_python import measure_backends, native_policy
from climate_indices import runs
from tests import conftest

rng = np.random.default_rng(1436)
series = np.convolve(rng.normal(size=36500), np.ones(31) / np.sqrt(31), mode="same")
grid = xr.DataArray(np.tile(series[:, None], (1, 25)), dims=("time", "site"))
with native_policy(), pytest.MonkeyPatch.context() as patch:
    for label, run in (
        ("series", lambda: runs.identify_runs(series)),
        ("grid", lambda: runs.identify_runs_xarray(grid)),
    ):
        rust, python, calls = conftest.rust_and_python(patch, runs, run)
        assert calls == {"identify_runs"}
        if label == "grid":
            np.testing.assert_array_equal(rust.values, python.values)
        else:
            conftest.assert_native_parity(rust, python)
        patch.undo()
        rust_seconds, python_seconds = measure_backends(run, run, repeats=7)
        print(label, python_seconds, rust_seconds, python_seconds / rust_seconds)
PY
```

The registry entry also joins the existing benchmark automatically:

```bash
uv run benchmarks/rust_vs_python.py --cold-entries runs_identify --skip-sweep --skip-threads --skip-dask --repeat 7
```

## Compound bootstrap resample metrics (#1437)

The Rust kernel evaluates paired and independence-null metrics from Python-generated year indices.
Python retains every random draw, point estimate, quantile, and p-value.
The following measurements use macOS 27.0.1 arm64, CPython 3.14.7, NumPy 2.4.2, and a release-mode extension.
They report complete public calls, including Python sampling and inference summaries.

| Measurement | Python | Rust | Python/Rust |
| --- | --- | --- | --- |
| Registry monthly series, 35 years, 1,999 resamples | 76.331 ms | 16.871 ms | 4.52 |
| Monthly block, 60 years, 100 cells, 1,999 resamples | 8.211097 s | 1.761301 s | 4.66 |

The registry harness alternates the backend order.
The block measurement runs the Rust backend first, then Python.
Both report the minimum of three calls after one warm-up call per backend.
Other sessions used the same machine, so these results are local evidence, not isolated hardware measurements.
NumPy errors are ignored to permit native dispatch; default error policies retain Python.

Reproduce the measurements with the existing benchmark helpers:

```bash
uv run maturin develop --release
CLIMATE_INDICES_LOG_LEVEL=ERROR uv run python - <<'PY'
import dataclasses
import sys
import numpy as np
sys.path.insert(0, "benchmarks")
import rust_vs_python as bench
from climate_indices import compound
from tests.parity_registry import ENTRIES_BY_NAME
from tests.test_compound_bootstrap import prepared

print(bench.render_entries(bench.time_entries([ENTRIES_BY_NAME["compound_bootstrap"]], repeats=3)))
hazards = dataclasses.replace(
    prepared(cells=100),
    exceedance=np.random.default_rng(1437).random((2, 720, 100)) < 0.7,
)
def run():
    return compound.bootstrap_dependence(
        hazards, statistic="joint_probability", seed=17, block_length_years=4,
    )
rust = bench.measure(run, 3)
with bench.python_backend():
    python = bench.measure(run, 3)
print(f"Rust {rust:.6f} s; Python {python:.6f} s; ratio {python / rust:.3f}")
PY
```

Index draws remain separate calls to `_year_indices`, in their original order.
Only metric evaluation uses batches of at most 256 resamples, which limits additional index memory.
Exact parity tests cover both grouping modes, all statistics, two or three sources, and block lengths 1, 4, and 60.
They cross a batch boundary and include the no-draw case where a block spans the entire support.

## Gamma goodness-of-fit D statistics (#1434)

The single-series gamma check now computes sorted CDFs and KS D statistics in Rust.
Python retains exact p-values and warning decisions for candidate and near-threshold fits.
The spatial check does not change.

The following measurements use macOS arm64, CPython 3.14.7, and a release-mode extension.
The daily comparison uses the same environment and input before and after this change.
The before measurement uses `f86d6964`, with the existing native fit and transform enabled.
The after measurement adds native gamma D statistics.

| Measurement | Before | After | Before/after |
| --- | --- | --- | --- |
| Daily single-series SPI-30, 40 years | 5.199 ms | 3.374 ms | 1.54x |
| Monthly supplied-parameter D statistics, registry corpus | 0.068 ms (Python) | 0.014 ms (Rust) | 5.00x |

The daily measurement uses 366 steps per year, seed 1434, and gamma-distributed precipitation without missing values.
Logging is disabled, warnings are filtered, and NumPy errors are ignored to permit native dispatch.
Default error policies retain Python, so these figures do not describe default-policy performance.
The daily result is the minimum of five batches of 100 calls after warm-up.
Reproduce it on each revision with this command:

```bash
uv run maturin develop --release
uv run python - <<'PY'
import logging
import platform
import timeit
import warnings

import numpy as np
from climate_indices import indices, compute

logging.disable(logging.CRITICAL)
values = np.random.default_rng(1434).gamma(2.0, 4.0, 40 * 366)

def run():
    return indices.spi(values, 30, indices.Distribution.gamma, 1981, 1981, 2020, compute.Periodicity.daily)

with np.errstate(all="ignore"), warnings.catch_warnings():
    warnings.simplefilter("ignore")
    run()
    result = run()
    assert result.shape == values.shape and np.isfinite(result[29:]).all()
    seconds = min(timeit.repeat(run, number=100, repeat=5)) / 100
print(platform.platform(), platform.python_version(), f"{seconds * 1000:.6f} ms/call")
PY
```

The registry benchmark compares the complete `_gamma_ks_statistics` call, including the binding copy.
Its input preparation follows `tests/parity_registry.py`.
It alternates the backend order and reports the minimum of five calls after warm-up:

```bash
CLIMATE_INDICES_LOG_LEVEL=ERROR uv run benchmarks/rust_vs_python.py --cold-entries gamma_ks_statistics --skip-sweep --skip-threads --skip-dask --repeat 5
```

## Profiling the gridded SPI workflow (#921)

```bash
uv run benchmarks/profile_gridded_spi.py
```

The script builds the reference grid from #893 as deterministic synthetic data
(38x87 cells, 40 years of monthly precipitation, seed 42), exercises the
fitting/transform path on a small warm-up grid so first-call imports and caches
stay out of the measurement window, then runs `climate_indices.spi(DataArray)`
on the numpy-backed (in-memory) adapter branch — the serial baseline for
gridded SPI. A Dask-backed input returns a lazy result; Dask scheduling and
multi-core scaling belong to #927 and #928. Gridded SPI/SPEI now reach the NumPy
core one spatial block at a time (#923, see the conversion status below), so the
figures here describe the per-cell path this harness was built to measure. The
report stays committed as the pre-#923 profile artifact; the before/after table
is in the #929 section below, and rerunning the script now reports the spatial
path instead.

Each run measures three things and always rewrites
`benchmarks/results/profile_gridded_spi.txt`:

1. an unprofiled baseline at the default INFO log level,
2. the same run under `cProfile` (the raw report),
3. an unprofiled baseline with logging at WARNING (isolates the per-cell log cost).

Both baselines are the minimum of two runs, so noise adds time rather than
flattering whichever level runs first.

Rerunning on another machine therefore replaces the committed reference report;
check `git diff` before committing a refreshed artifact.

### Findings (macOS arm64, Python 3.13, 2026-09)

Reference grid: 3306 cells x 480 months.

| measurement | time |
|---|---|
| baseline, INFO logging | 1.1 s |
| baseline, WARNING logging | 0.7 s |
| cProfile-instrumented | 2.4 s |

Per-cell logging costs ~0.4 s (~35%) of the INFO wall clock. `cProfile` roughly
doubles the wall clock on this call-heavy path, so the profiled report is for
relative attribution, not absolute timing.

Hottest paths by cumulative time (2.392 s profiled total):

| path | calls | cumtime |
|---|---|---|
| `numpy._vectorize_call_with_signature` | 1 | 2.391 s |
| `climate_indices/xarray_adapter.py:507` (`wrapper`, one call per grid cell) | 3306 | 2.381 s |
| `climate_indices/indices.py:417` (`spi`) | 3306 | 2.377 s |
| `climate_indices/compute.py:1085` (`transform_fitted_gamma`) | 3306 | 1.860 s |
| `structlog/stdlib.py:218` (`info`) | 19837 | 1.187 s |
| `climate_indices/compute.py:942` (`gamma_parameters`) | 3306 | 0.971 s |
| `climate_indices/compute.py:779` (`_check_goodness_of_fit_gamma`) | 3306 | 0.449 s |

Hottest paths by self time:

| path | tottime |
|---|---|
| `climate_indices/compute.py:779` (`_check_goodness_of_fit_gamma`) | 0.172 s |
| `structlog/dev.py:296` (console renderer) | 0.141 s |
| `climate_indices/compute.py:743` (`_ks_poor_fit_p_value`) | 0.105 s |
| `scipy/stats/_continuous_distns.py:3612` (`_cdf`) | 0.089 s |
| `structlog/_frames.py:36` (`_find_first_app_frame_and_name`) | 0.048 s |

Interpretation:

- Per-grid-cell invocation is still real, via
  `xr.apply_ufunc(..., vectorize=True)`: 3306 Python calls into
  `xarray_adapter.py:507`, ~0.7 ms each under the profiler.
- The adapter path emits six `structlog` info records per cell from
  `indices.spi`/`compute` (19836 / 3306), plus one run-level
  `xarray_adapter_completed` record. The profiler attributes about half of the
  profiled total to their rendering and call-site frame inspection; the
  unprofiled runs put the real cost at ~0.4 s of 1.1 s. This is a logging-volume
  cost, not an algorithmic one.
- The numerical work is a per-cell gamma fit with a Kolmogorov-Smirnov
  goodness-of-fit check (`compute.py:942`, `compute.py:779`) plus scipy `cdf`/`ppf`
  transforms — all serial Python/scipy calls per cell. Compiled scipy internals
  are charged to their Python callers, so their cumtime share is approximate.
- `src/climate_indices/` contains no Numba usage; the epic's "already
  Numba-accelerated kernels" premise does not hold for the SPI path, and the
  warm-up in the harness only absorbs first-call imports and caches.
- The epic's ">11 minutes" reference matches the explicit lat/lon `for` loops in
  `notebooks/muitprocess_spi_nclimgrid.ipynb`, which bypass the canonical adapter
  path. The canonical path measured here is 1.1 s, so that comparison says more
  about the entry point than about per-core speed; the #929 section below
  evaluates the epic's 10x criterion against this harness's baseline instead.

## Parallel scaling of the gridded indices (#928)

```bash
uv run benchmarks/parallel_scaling.py                                 # spi,spei on 1, 2, 4, ... workers up to the CPU count
uv run benchmarks/parallel_scaling.py --cores 1,2,4,8 --indices spi,spei,pet,eddi --repeat 5
uv run benchmarks/parallel_scaling.py --indices spi,spei,pet,eddi --serial-only --repeat 3
uv run benchmarks/parallel_scaling.py --indices spi,spei,pet,eddi | tee benchmarks/results/parallel_scaling.txt
```

The script runs the same reference grid through the public xarray API on a
Dask-backed input with the `processes` scheduler, for SPI, SPEI, Thornthwaite
PET (`pet_thornthwaite`, latitude passed as a `(lat,)` coordinate so the spatial
kernel stays on its broadcast path) and EDDI. It re-chunks the spatial
dimensions for each worker count (time stays a single chunk, per ADR-0003) and
reports every sample of the `--repeat` timed runs after a warm-up, with the
tables quoting the minimum, plus the block count and the parallel efficiency.
Speedup is relative to the first `--cores` entry. Every
`compute()` call creates a fresh process pool, so pool start-up is inside every
timing, not only the baseline: the harness measures the out-of-the-box
`processes` scheduler. The serial in-memory number to compare against is printed
by the same run, and `--serial-only` prints just that reference; it filters
goodness-of-fit warnings, so it sits just below a warning-visible default call
such as the #921 baseline above.

The compute call passes `chunksize=1`: Dask's default batches up to six ready
tasks per submission, which runs a whole six-block batch sequentially on one
worker and silently flattens the curve.

PET for SPEI is synthetic (a fixed fraction of the precipitation); the Dask
sweep runs with logging quiet and goodness-of-fit warnings filtered, so the Dask
timings measure the fitting path rather than the log renderer. The before/after
table for #929 is below.

## Before/after on the reference grid (#929)

```bash
uv run benchmarks/parallel_scaling.py --indices spi,spei,pet,eddi --repeat 3
uv run benchmarks/parallel_scaling.py --indices spi,spei,pet,eddi --serial-only --repeat 3
```

Each run first times the in-memory, single-process call for every requested
index, at the default INFO log level and again with logging quiet, then (unless
`--serial-only`) the Dask worker counts. The pre-vectorization numbers below were
taken with `--serial-only` on the commit before the first spatial-block
conversion, `d4e9ba0d` (the parent of the #923 merge), with this script copied
into that checkout; both sides ran the same Python 3.14.7 environment on a
10-core macOS arm64 machine.

Reference grid: 38x87 cells, 40 years monthly, scale 3, calibration 1981-2010;
fastest of three runs after a warm-up. "Quiet" pins per-cell logging and
goodness-of-fit warnings off, which isolates the fitting path. Both columns
filter goodness-of-fit warnings, as the Dask runs do, so the INFO/quiet delta
isolates log rendering; INFO is the library's default log level, not the full
cost of a warning-visible default call.

| index | serial before, INFO | serial before, quiet | serial after, INFO | serial after, quiet | vectorization speedup | best parallel after |
| --- | --- | --- | --- | --- | --- | --- |
| SPI | 1.120 s | 0.898 s | 0.204 s | 0.204 s | 4.4x | 0.837 s (2 workers) |
| SPEI | 1.193 s | 0.783 s | 0.221 s | 0.220 s | 3.6x | 0.877 s (2 workers) |
| Thornthwaite PET | 1.429 s | 1.063 s | 0.020 s | 0.020 s | 53x | 0.685 s (1 worker) |
| EDDI | 14.960 s | 14.717 s | 0.043 s | 0.043 s | 342x | 0.699 s (1 worker) |

"Vectorization speedup" is serial-before-quiet over serial-after-quiet: the
spatial block replaced the per-cell Python loop, so one kernel call per non-core
block replaces 3306. The INFO column collapses after the conversion because the
per-cell `structlog` volume goes with the loop (SPI: 19837 records before, a few
per block after).

The #921 profile's 0.7 s quiet SPI figure is the Python 3.13.13 run of the same
pre-conversion path; the 0.898 s here is a Python 3.14.7 measurement of it, and
rerunning the identical command a few minutes later gave 0.770 s, so read the
speedup column as ±15% rather than exact.

Raw output: `benchmarks/results/serial_before.txt` (pre-conversion) and
`benchmarks/results/parallel_scaling.txt` (post-conversion). The harness only
writes to standard output, so neither file is rewritten by the commands above:
`parallel_scaling.txt` is the `tee` of the #928 full-sweep command, and
`serial_before.txt` is the historical pre-conversion run on `d4e9ba0d` with the
harness copied in, so `--serial-only` here re-measures the post-conversion path
instead. Re-measure rather than trusting either file on another machine or
dependency set; the pre-conversion artifact's header omits the dask and xarray
versions the current script prints.

### The 10x criterion (#893)

**Met end to end for EDDI only; SPI and SPEI fall short.** Against the
pre-vectorization serial canonical path on the reference grid:

- EDDI: 14.717 s -> 0.699 s through the Dask path, ~21x end to end, and 342x
  for the in-process vectorization alone.
- PET: 53x in-process, but 1.6x end to end (1.063 s -> 0.685 s) because the Dask
  path is slower than the serial in-memory call at this size.
- SPI: 4.4x in-process, 1.1x end to end (0.898 s -> 0.837 s).
- SPEI: 3.6x in-process, 0.89x end to end (0.783 s -> 0.877 s).

The SPI/SPEI shortfall is Dask overhead, not a serial-vs-parallel gap in the
kernels: after vectorization each finishes in ~0.2 s, while a fresh `processes`
pool plus its start-up and the result transfer add 0.66-0.71 s at one worker and
about 1.0 s at eight, on the same added-cost basis (SPI: 0.863 s pooled against
0.204 s in memory at one worker, 1.197 s at eight, i.e. ~0.99 s of added cost).
Parallelism pays when the work per block exceeds that
cost, and the 3306-cell reference grid no longer does. The epic's ">11 minutes"
reference measures the explicit lat/lon loops in
`notebooks/muitprocess_spi_nclimgrid.ipynb`, which bypass the adapter: the
canonical path was 1.1 s before the conversion. Reaching 10x for SPI and SPEI
therefore needs a larger grid than the reference one: even the warmed-pool
figure recorded for this grid (0.23 s at eight workers, `docs/xarray_compatibility.md`,
#927 harness) is 3.9x the 0.898 s serial baseline, so executor reuse alone does
not close the gap.

## Before/after timings for the gridded Palmer PDSI kernel (#937)

```bash
uv run benchmarks/profile_gridded_palmer.py
```

The script builds the same #893 reference grid as synthetic precipitation, PET,
and per-cell AWC (38x87 cells, 40 years monthly, seed 42), warms up on a small
grid, then times `palmer.pdsi()` two ways on the reference grid: the per-cell
loop `__main__._apply_along_axis_palmers` used before #937 (one call per grid
cell, 3306 calls), and the spatial block path #937 added
(`spatial_time_major=True`, one call for the whole grid). Each measurement is
the minimum of two runs. #929, which would otherwise own the general
before/after table format for this epic, is unmerged with no branch as of
#937, so this script defines its own rather than waiting on it; #929 may fold
this into a shared format later. Always rewrites
`benchmarks/results/profile_gridded_palmer.txt`.

### Findings (macOS arm64, Python 3.14, 2026-09)

Reference grid: 3306 cells x 480 months.

| measurement | time |
|---|---|
| per-cell loop (pre-#937) | 135.4 s |
| spatial block (#937) | 1.2 s |
| speedup | 111.3x |

Raw output: `benchmarks/results/profile_gridded_palmer.txt` (the same run; the
speedup is computed from unrounded times).

The per-cell figure is consistent with the #921 SPI profile's per-cell
overhead (structlog volume, one Python call per cell) plus Palmer's own
per-location water-balance and spell-recursion cost; #937's vectorized
recursion pays that cost once for the whole grid instead of once per cell.

## Per-cell invocation inventory (#922)

Static audit of the index-invocation sites in `src/climate_indices/`, as of
`02c9cb38`, for Python-level loops that call an index function once per grid cell
or per time series. Scope is the library and its xarray adapter layer; notebooks
are excluded (see the #921 findings above for why the notebook figure differs).
The three `__spi__.py` rows it listed were removed with that module in 3.0.0
(#957) and are omitted here.

Reference grid: 38 x 87 = 3306 cells, 40 years monthly = 480 time steps, so one
per-cell pass is 3306 calls.

### Canonical xarray adapter path (per-cell loop present)

| site | invocation | loop dimensions | calls per adapter call |
|---|---|---|---|
| `xarray_adapter.py:1717` (`xarray_adapter`, Dask branch) | wrapped `spi`/`spei`/`eddi`/`percentage_of_normal` | `lat x lon`, one call per cell across all blocks | 3306 |
| `xarray_adapter.py:1808` (`xarray_adapter`, in-memory branch) | same | `lat x lon` | 3306 |
| `xarray_adapter.py:2084` (`pet_thornthwaite`) | `indices.pet` | `lat x lon` | 3306 |
| `xarray_adapter.py:2353` (`pet_hargreaves`) | `eto.eto_hargreaves` | `lat x lon` | 3306 |

All four pass `vectorize=True` to `xr.apply_ufunc`, so the wrapped 1-D kernel
runs once per combination of the non-core (broadcast) dimensions, one call per
cell: 3306 for the 38 x 87 reference grid, and extra non-core dimensions
multiply that count. On a Dask-backed input `dask="parallelized"` schedules
those calls as per-block tasks: chunking the spatial dimensions changes task
count and wall time, not the per-cell total. The core dimension (`time`) must be
a single chunk on the generic adapter path (`validation.validate_dask_chunks`
raises before `apply_ufunc` runs); `pet_thornthwaite` and `pet_hargreaves`
pass `dask_gufunc_kwargs={"allow_rechunk": True}` so they can rechunk a split
time dimension. Counts multiply per invocation: each adapter
call covers one index, scale, and distribution, so a 14-pass SPI run over
`--scales 1 2 3 6 9 12 24` and both distributions is 14 repeated adapter calls
(46,284 per-cell calls). The CLI reaches the same total through its own scale
and distribution loops (`__main__.py:1519-1520`).

This path is serial within a process and is the one the #921 profile measured:
3306 calls into the calendar wrapper at `xarray_adapter.py:507` for a single
SPI-1/gamma run.

### Conversion status (#923)

`spi` and `spei` accept the spatial blocks the Dask path already schedules: the
adapter's `spatial_kernel=True` forwards `vectorize=False` to `xr.apply_ufunc` and
transposes the core dimension, so one `(time, *cells)` block reaches the NumPy core
and the gamma fitting, transform, and goodness-of-fit check run once per block
instead of once per cell. The Pearson Type III L-moment fit and its
goodness-of-fit check run once per block the same way (#940).
`tests/test_spatial_kernel.py` pins the call count, the
equivalence with the single-series path, and the NaN, partial-final-year, and daily
calendar contracts.

The PET entry points own their `xr.apply_ufunc` calls rather than the shared decorator,
because latitude is a broadcast input rather than a secondary time series. They now
forward `vectorize=False` too, handing `indices.pet` and `eto.eto_hargreaves` a
`(time, *cells)` block with the per-cell latitude array (#941), so Thornthwaite's
monthly day-length term and Hargreaves' daily radiation are computed once per block
instead of once per grid cell. A 2-D input, or a latitude carrying a dimension the
temperature does not, stays on the per-cell path.

`indices.eddi` and `indices.percentage_of_normal` now take the same block (#942). EDDI
ranks each calendar period's values against its own calibration climatology with a
cell-chunked count, one pass over the whole grid rather than a per-year,
per-period loop, and percentage of normal averages each cell's calendar-period normals
and divides the block by them. Both keep the legacy 1-D and 2-D behaviour, and both
require `spatial_time_major=True` for a 3-D input since their dimension errors are
pinned to `DataShapeError`. The ranking count holds one chunk of the
`(calibration years, years, *cells)` comparison at a time, bounded near 4 MB, so grid
size no longer multiplies into it.

`palmer.pdsi` gained a spatial block path at the NumPy layer in #937 (see
`### Conversion status (#937)` below), and its xarray adapter landed in #1016:
`climate_indices.pdsi()` takes DataArrays and returns a Dataset of the four
indices, reaching the kernel once per block with AWC broadcast like PET's
latitude. `palmer.scpdsi` stays per-location (ADR-0011) and has no xarray entry
point.

### Legacy CLI path (per-cell loop present, parallel across workers)

`__main__.py`'s layout classifier accepts `(lat, lon, time)` or
`(time, lat, lon)`, but the shared-array path this section measures stores a grid
time-last and rejects a time-major grid, which only the xarray-backed KBDI path
accepts; the mismatches that still survive validation are tracked in #932. The
counts below assume `(lat, lon, time)`, split along axis 0 (latitude) across a
`multiprocessing.Pool`, with the per-cell loop inside each worker. The loops run
in parallel across processes but are not eliminated, and each worker's per-cell
call carries the same per-cell overhead the #921 profile measured (per-cell
`structlog` records and the per-kernel goodness-of-fit check): the Pool divides
wall clock, it does not reduce total per-cell Python cost.

| site | invocation | loop dimensions | calls |
|---|---|---|---|
| `__main__.py:1289` (`_apply_along_axis`) | `_spi` via `np.apply_along_axis(axis=2)` | `lat x lon`, looped by `np.apply_along_axis` in Python | 3306 per scale x distribution (`:1519-1520`) |
| `__main__.py:1289` (`_apply_along_axis`) | `_pnp` via `np.apply_along_axis(axis=2)` | same | 3306 per scale only (`:1609`, no distribution loop) |
| `__main__.py:1347,1349` (`_apply_along_axis_double`, loop at `:1343,1345`) | `_spei`/`_pet` | `lat x lon` | 3306 |

The `__main__.py` sites duplicate
the adapter path's work on the same kernels, so a baseline measured through the
CLI and a baseline measured through the canonical path are not interchangeable.
`_apply_along_axis_palmers` (previously a per-cell loop at this table's `:1409,1411`)
is converted for grid input; see `### Conversion status (#937)` below.

### Conversion status (#937)

`palmer.pdsi()` accepts a time-major spatial block the same way `spi`/`spei` do
(`spatial_time_major=True`, ADR-0009/ADR-0011). Palmer's recursion has genuine
per-cell control flow, unlike the fitting-based kernels' pure arithmetic, so the
spatial path is a masked vectorization of the spell recursion itself rather than
a broadcast: every recursion stage takes an `active` cell mask and writes only
where it holds, and the K8 backtracking window is preallocated to the record
length instead of the historical `K8_SIZE = 40` bound. `__main__._apply_along_axis_palmers`
now passes a whole `(lat_chunk, lon, time)` grid chunk to one `palmer.pdsi()` call
for `DatasetLayout.GRID`, instead of the nested `for i / for j` loop the table above
described; `DatasetLayout.DIVISIONS` has no cell-adjacency structure to batch and stays
on the per-location loop. `tests/test_palmer_spatial.py` pins the equivalence with
the per-location path (bit-for-bit, not a tolerance — see ADR-0011 for why), the
ADR-0009 ambiguous-shape rejection, and the all-missing-cell and per-cell-AWC
contracts; `tests/test_main_palmers.py` pins the CLI worker's grid path the same way
`TestPalmersWorker` already pinned the division path. `palmer.scpdsi()` explicitly
rejects a spatial block (ADR-0011) and is unaffected.

`climate_indices.pdsi()` registers `palmer.pdsi` with the xarray adapter (#1016):
it forwards `vectorize=False`, hands the kernel a `(time, *cells)` block with the
per-cell AWC, and rewraps the four outputs as a Dataset. `palmer.scpdsi()` still
has no xarray entry point (ADR-0011).

### Already vectorized (no per-cell index invocation)

- `fire.py:1144` (`_kbdi_xarray`) passes `vectorize=False` and `fire.py:2460`
  (`_hdw_xarray`) omits it: those kernels loop over time (or the level dimension)
  and operate on whole block arrays, so cells are handled by NumPy operations
  rather than a Python call per cell.
- `indices.spi`, `indices.spei`, `indices.eddi`, `indices.percentage_of_normal`,
  `indices.pet`, and `eto.eto_hargreaves` each accept a declared `(time, *cells)`
  spatial block directly via their own `spatial_time_major` parameter, not only
  through the dispatch sites above. Their internal loops stay over time steps or
  calendar periods rather than over grid cells once given a block
  (`compute.py:797`, `compute.py:869` check goodness of fit per calibration time
  step; `indices.py:396` ranks EDDI per period). `indices.pci` is a single-year
  scalar with no loop at all.

### Per-cell calendar transforms (not index kernels, cost not accounted for)

The per-cell `np.apply_along_axis` sites in the CLI (`__main__.py:605`,
`__main__.py:1585`) call `utils.DailyCalendarPlan.to_all_leap` /
`to_gregorian`, not an index function, so they are outside the #923 conversion.
They are still per-cell Python calls: `np.apply_along_axis` loops the spatial
dimensions in Python, and each transform loops over years inside that call
(`utils.py:418`, `utils.py:458`). The daily adapter path runs equivalent
transforms per cell through `_compute_with_daily_calendar_plan`
(`xarray_adapter.py`), driven by the same plan methods, and counted inside the
wrapper above. Unmeasured overhead on both paths; no ticket owns it.

### Structural blockers

`palmer.pdsi` and `palmer.scpdsi` take two monthly series (precipitation and PET)
plus an available water capacity -- a per-cell field for `pdsi` blocks -- and loop
over years and months (`palmer.py:231`, `palmer.py:323`, `palmer.py:365`,
`palmer.py:733`); before #899 they also allocated a per-location `data` dict of
`(n_years, 12)` arrays. `palmer.pdsi` gained the n-D
kernel in #937 and the adapter-layer entry point in #1016, and
`_apply_along_axis_palmers` (`__main__.py:1165`) is converted for grid input.
The remaining per-cell Palmer index path is `scpdsi` (the CLI's divisions input
stays per-location by design). `scpdsi` additionally runs
`_palmer_wells.calculate` per location (`palmer.py:1035`, `palmer.py:1047`), a
per-month backtracking state machine, and duration-factor fits
(`self_calibration.py:342`, `self_calibration.py:394`, `self_calibration.py:449`)
inside the same per-location call; the CLI never invokes `scpdsi`, so those fits
are only reachable through the per-series API, and standard `pdsi` does not
self-calibrate. #899
refactors these internals with unchanged output, not into an n-D kernel. The #923
tasks name SPI, SPEI, and PET (its acceptance criteria name SPI), so Palmer was a
follow-up rather than part of that conversion.

Standard PDSI's structural blocker above is resolved (#937): the water balance and
CAFEC stages above are now shared elementwise arithmetic over a cell axis (the
"per-location `data` dict" is additionally gone as of #899, replaced by the
`_PalmerPrepared`/`_PalmerRecursion` dataclasses this paragraph's line references
predate), and the spell recursion is a masked n-D kernel -- see
`### Conversion status (#937)` above and ADR-0011 for the design and why `scpdsi`
stays blocked here: its four Wells recursions and per-location duration-factor fits
per cell, plus a `ConvergenceError` path a blocked kernel has nowhere to put, make
it a second version of this same effort rather than an extension of it.

## Real-grid SPI benchmark: v2.4.0 vs main on the Morocco CHIRPS case (#1097)

```bash
# fixture (external, ~33 MB; not committed):
# https://drive.google.com/file/d/1Px9dOCoqY7Ro-22Nl4pPKUOpJEb7AHsD/view
uv run benchmarks/parallel_scaling.py \
  --netcdf mar_cli_chirps3_month1_1981_2024c.nc --scale 6 --cores 1,2,4,8 --repeat 3 \
  --write-output /tmp/spi6_gamma_output.nc
CLIMATE_INDICES_CHIRPS_NC=mar_cli_chirps3_month1_1981_2024c.nc \
  uv run pytest tests/test_numerical_equivalence.py -m validation -k chirps -v --disable-warnings
```

Fixture: Morocco CHIRPS v3 monthly precipitation from
[Ouranosinc/xclim#2091](https://github.com/Ouranosinc/xclim/issues/2091),
34,164,848 bytes, sha256
`19e2f96275233cc88030639e641b2fe09d49937f315b5b1a3e97c819f6d28cea`; `time=528`
(1981-01 to 2024-12), `lat=165`, `lon=244`, units mm. 12,738,528 cells are NaN
(the ocean mask, 59.9%) and 1,428,447 are zero.

Workload: SPI-6, `dist="gamma"`, calibration 1991-2020, `time` as a single chunk
(ADR-0003), zeros replaced with 0.01 mm, land mask taken from the first time
step, 16,134 land cells. Three timed runs per configuration after a warm-up; the
Dask side is `scheduler="processes"` with `chunksize=1` and the spatial chunks
chosen per worker count, so pool start-up is inside every timing. Compute-only
seconds are the minimum of the three samples, with all three in brackets.

### Correctness gate

`benchmarks/results/chirps_spi6_equivalence.txt` is the `pytest -m validation -k
chirps` output: SPI-6 `gamma` over the prepared CHIRPS grid matches the per-cell
NumPy API bit for bit, and the Dask-backed grid matches the eager grid bit for
bit under every worker count this benchmark times. Every timing below was
accepted only after that gate passed.

Pearson is not timed. On this fixture it fails the gate: the eager block is 60%
missing cells and the block-path Pearson result is all-NaN, so no speedup could
be claimed from it. The failure is pinned by an `xfail(strict=True)` case in
`tests/test_numerical_equivalence.py` and reported as
[#1118](https://github.com/monocongo/climate_indices/issues/1118); `gamma` is the
release-to-main control, as #1097 requires.

| configuration | v2.4.0 `d4ed0fc` | main `873aa035` |
| --- | ---: | ---: |
| eager serial in-memory | 34.347 s [34.347, 34.458, 34.560] | 1.224 s [1.224, 1.271, 1.293] |
| Dask, 1 worker | 35.423 s [35.423, 35.901, 36.161] | 2.546 s [2.546, 2.613, 2.745] |
| Dask, 2 workers | 22.082 s [22.814, 22.082, 22.396] | 2.060 s [2.366, 2.161, 2.060] |
| Dask, 4 workers | 17.453 s [17.453, 17.604, 18.238] | 1.750 s [1.753, 1.765, 1.750] |
| Dask, 8 workers | 11.695 s [12.006, 12.031, 11.695] | 1.901 s [1.997, 1.916, 1.901] |
| NetCDF read + grid preparation | 1.012 s | 1.060 s |
| NetCDF write (float32) | 0.032 s | 0.104 s |

Measured, not inferred:

- The eager in-memory call on `main` is 28.1x faster than on `v2.4.0` on the
  same grid and the same case (34.347 s -> 1.224 s, compute only).
- On `v2.4.0` Dask scales: 3.03x from 1 to 8 workers (35.423 s -> 11.695 s).
  It does not close the gap to `main`: the release's best Dask configuration is
  still 9.6x slower than `main`'s eager call.
- On `main` Dask still does not beat the eager call at this size, but by a
  narrower margin than on the 38x87 grid: there the best Dask configuration
  (2 workers, 0.837 s) is 4.10x slower than eager (0.204 s quiet, from the
  table above); here the best configuration (4 workers) is 1.43x slower than
  eager (1.750 s vs 1.224 s), and 8 workers is slower than 4. The
  within-Dask speedup is 1.45x from 1 to 4 workers. The one-worker Dask call is
  1.322 s above the eager call (2.546 s vs 1.224 s); that difference is the
  measured total process-scheduler overhead (pool start-up, scheduling,
  serialization, result transfer), not pool start-up alone.
- Read and write are outside the compute figures; a full serial workflow at this
  size is read 1.060 s + compute 1.224 s + write 0.104 s on `main`. The read
  figure includes the grid preparation (transpose, mask, zeros, roll), and the
  write figure is the eager serial result, added unchanged to every Dask total.

Interpretation (not measured): once the serial kernel is fast enough that the
whole 40,260-cell grid is 1.2 s of work, the fixed overhead of a fresh
`processes` pool is most of what Dask would do at this size, so the parallel
path loses regardless of the worker count. Worker-count tuning cannot recover
it.

Reproduce with the same commands; the results are retained verbatim in
`benchmarks/results/chirps_spi6_gamma_main.txt` and
`benchmarks/results/chirps_spi6_gamma_v2.4.0.txt`.

### Deviations and limits

- `v2.4.0` predates `benchmarks/`, so `parallel_scaling.py` and
  `profile_gridded_spi.py` were copied into that checkout to run it; the numbers
  are the same harness on both sides. The release's `requires-python` is
  `<3.14`, so that side ran Python 3.13.13 against `main`'s 3.14.7. `h5py` was
  installed into the v2.4.0 environment because its `h5netcdf` has no HDF5
  backend otherwise; the environment lines in the two result files record both.
- `main` requires the first spatial cell of a masked grid to hold data (its
  calibration preflight samples the first spatial point only), and the CHIRPS
  grid's first cell is ocean. The harness rolls both spatial axes so cell
  `[0, 0]` is a land cell, keeping every value with its own coordinates; the
  roll offset is printed in the results header. This changes no per-cell value.
- The Dask sweep is not strong scaling with fixed chunks: `_chunk_for_workers`
  gives each worker one spatial block, so the block count grows with the worker
  count. #1097 asked for identical spatial chunking across worker counts, so the
  within-Dask speedup mixes added workers with finer chunks; the eager-vs-Dask
  and release-vs-main figures do not depend on that choice.
- The land mask is the first time step's finite cells; every later step outside
  it is forced to NaN, so a cell that is missing first and finite later is
  dropped from the fit rather than benchmarked. A first-step land cell that goes
  missing later aborts in the finite-tail gate.
- Same-checkout comparisons only: run-to-run spread reaches ~15% within one
  session (the CHIRPS 2-worker samples) and ~7.5% between the #928 and #1097
  synthetic reruns (SPI at 8 workers, 1.287 s against 1.197 s), so do not read
  small deltas across sessions. The v2.4.0-vs-main gaps above (28.1x, 9.6x) are
  far larger than that spread, but they also cross Python versions (3.13.13 vs
  3.14.7, disclosed above).
- No cross-PR multiplication: the 28.1x here is this grid, this index, and these
  two commits; it does not compose with #818's per-cell figures, #944's 6x, or
  the xclim `APP`-fit speedup from xclim#2091.

## Scale-out on an EC2 Dask cluster (#1127)

#928, #937 and #1097 above all measure Dask's `processes` scheduler on one
machine: multiple worker *processes*, not worker *nodes*. This is a distinct
comparison axis -- the same SPI workload through `dask.distributed` against
remote workers on a real cluster, where network serialization and a
distributed scheduler replace local process-pool overhead. It is reported next
to the single-machine numbers, never folded into them.

`benchmarks/parallel_scaling.py --netcdf ... --scheduler ADDRESS` runs this
mode: it connects to a running `dask.distributed` scheduler, and `--cores`
then counts worker *processes* on that cluster rather than local cores,
packed one node at a time (`_select_workers`, node-major by `(host,
address)`). Chunked inputs are persisted onto the selected workers before
timing starts (reported separately as `distribute` seconds, not part of
`compute`), and every distributed result must match the eager serial run's
output bit for bit -- `_run_real_grid` raises rather than printing a number if
it does not. The harness also refuses to run if any connected worker is not
logging at `WARNING` or was not started from the client's own checkout
revision, since either mismatch would make the timings incomparable to the
single-machine baseline without saying so.

This section is a runbook for a maintainer to provision and run the cluster
directly; it is not automated by any agent, and no cloud credentials are used
by an agent to run it.

### Cluster provisioning (manual, maintainer-run)

**Region and topology.** us-east-1, next to the `noaa-nclimgrid-monthly-pds`
NODD bucket, so reading the fixture costs no egress. One placement group. One
security group, self-referencing so the scheduler and worker ports (8786,
8787, and the ephemeral worker range) are reachable only from other instances
in the same group; SSH open only from the maintainer's own IP.

**A Dask scheduler has no authentication.** It must never be reachable from
the public internet -- keep the security group closed to everything but the
maintainer's SSH and the group's own instances.

**Cost control.**
- Every instance: `--instance-initiated-shutdown-behavior terminate`, plus
  `shutdown -h +180` in user-data, so a forgotten cluster self-terminates
  after 3 hours regardless of what else fails.
- Tag every resource `Project=climate-indices-1127`.
- Teardown: `aws ec2 terminate-instances` filtered by that tag, then
  `aws ec2 describe-instances` to confirm nothing is left `running` or
  `pending`, then delete the security group and placement group.
- `m7i.4xlarge` on-demand pricing is approximate and drifts; check current
  pricing before estimating total cost. 1 client + 4 workers for a few hours
  is a small fraction of an `m7i.4xlarge`'s daily on-demand rate.

**Nodes.** 5x `m7i.4xlarge` (16 vCPU, 64 GB), one client/scheduler node and
four worker nodes -- the single-machine `processes` baseline for comparison
runs on the client node, so it uses the same hardware the distributed run
does. User-data on every node: install `uv`, clone the repository at the
commit under test, `uv sync --group test`.

Worker nodes:

```bash
CLIMATE_INDICES_LOG_LEVEL=WARNING uv run dask worker tcp://<scheduler-private-ip>:8786 \
  --nworkers 16 --nthreads 1
```

`--nworkers 16 --nthreads 1` mirrors the `processes` scheduler's one-thread
worker processes at 16 workers per node, so the two scheduler backends are
compared at the same process-per-core ratio.

Client/scheduler node:

```bash
uv run dask scheduler
```

**Fixture**, on the client node:

```bash
aws s3 cp --no-sign-request s3://noaa-nclimgrid-monthly-pds/nclimgrid_prcp.nc .
aws s3api head-object --no-sign-request --bucket noaa-nclimgrid-monthly-pds \
  --key nclimgrid_prcp.nc
```

Record the `head-object` output (ETag, `Last-Modified`, size) in the results
header alongside the harness's own SHA-256. Per
`docs/research/nclimgrid-acquisition-and-redistribution.md` this is a mutable
period-of-record object, so this is a retrieval-pinned snapshot, not a claim
of an immutable source. #1121 pinned this object's provenance in
`benchmarks/results/nclimgrid_fixture_provenance.txt`; confirm the digest
matches before reusing it.

**Runs**, from the client node, each `tee`'d into `benchmarks/results/`:

```bash
# 1. single-machine baseline, on the client node, before workers matter to it
uv run benchmarks/parallel_scaling.py --netcdf nclimgrid_prcp.nc --var-name prcp \
  --scale 6 --cores 1,2,4,8,16 --repeat 3 \
  | tee benchmarks/results/nclimgrid_spi6_ec2_single.txt

# 2. distributed, same workload, across 1/2/4 worker nodes (16 processes per node)
uv run benchmarks/parallel_scaling.py --netcdf nclimgrid_prcp.nc --var-name prcp \
  --scale 6 --cores 16,32,64 --repeat 3 --scheduler tcp://<scheduler-private-ip>:8786 \
  | tee benchmarks/results/nclimgrid_spi6_ec2_distributed.txt
```

Prepend the instance type and AMI ID to each results file before committing
it. Hand both files back for the write-up below; **do not** commit the
fixture itself (1.47 GB; stays external, as #1097's CHIRPS fixture did).

### Findings

Pending the maintainer's cluster run. Once `nclimgrid_spi6_ec2_single.txt` and
`nclimgrid_spi6_ec2_distributed.txt` land, this subsection reports, following
the #1097 discipline above: the environment header, the equivalence gate
result stated before any speedup, every sample retained with the minimum
reported, and a "Deviations and limits" list. The key comparisons: `processes`
at 16 workers vs. distributed at 1 node x 16 (isolates distributed-scheduler
and network overhead from local process-pool overhead, same hardware both
sides); the 1 -> 2 -> 4 node curve; and `distribute` seconds set against
`compute` seconds.
## Legacy CLI multiprocessing vs xarray/Dask on CONUS nClimGrid (#1121)

Neither #1097 (above) nor #928 puts the CLI's `multiprocessing.Pool` path
(ADR-0002) in the comparison -- both sides of that grid are the xarray/Dask
API. This section is the other half: SPI-6 gamma over a real, full-CONUS
precipitation grid, through both `process_climate_indices` (the CLI) and
`parallel_scaling.py --netcdf` (the xarray/Dask API), on the same `main`
checkout, with output equivalence asserted before any number is compared.

```bash
uv run benchmarks/cli_multiprocessing.py prepare \
  nclimgrid_prcp.nc nclimgrid_prcp_1981_2024.nc --start 1981 --end 2024
uv run benchmarks/parallel_scaling.py --netcdf nclimgrid_prcp_1981_2024.nc \
  --var-name prcp --scale 6 --cores 1,2,4,8 --repeat 3 \
  --write-output xarray_spi6_gamma.nc
uv run benchmarks/cli_multiprocessing.py time nclimgrid_prcp_1981_2024.nc \
  --var-name prcp --scale 6 --repeat 3 \
  --output-dir cli_out --xarray-output xarray_spi6_gamma.nc
```

Fixture: nClimGrid-Monthly precipitation from the NOAA-managed NODD bucket
(`noaa-nclimgrid-monthly-pds/nclimgrid_prcp.nc`), 1,796,927,222 bytes, sha256
`85118392e6be2321b76472631290916d45e81865866ee0d950fb1ad9b14b9c44`, retrieved
2026-09-22T21:24:54Z (ETag `2ad66993ba82dfe27af796d4d37ee7e0`, Last-Modified
2026-09-08). Per
[`docs/research/nclimgrid-acquisition-and-redistribution.md`](../docs/research/nclimgrid-acquisition-and-redistribution.md),
this is a retrieval-pinned snapshot of a mutable period-of-record object, not
an immutable per-month source; full endpoint, checksum, citation, and
redistribution-notice fields are in
`benchmarks/results/nclimgrid_fixture_provenance.txt`.

Workload: `benchmarks/cli_multiprocessing.py prepare` trims the fixture to
1981-01 through 2024-12 (528 months, matching #1097's CHIRPS series length so
only spatial scale changes between the two issues), masks every step to the
land cells of the first step, and replaces zeros with 0.01 mm -- the same
treatment `parallel_scaling.load_netcdf_grid` applies, so both paths compute
from byte-identical input. Full CONUS grid: 825,460 cells (596 lat x 1385
lon), 469,758 land (56.9%), 355,702 masked (43.1%, outside the CONUS land
mask); 2,291,008 zero months replaced. SPI-6, `dist="gamma"`, calibration
1991-2020. Three timed runs per configuration after a warm-up; the CLI's
worker count is fixed by ADR-0002 (`--multiprocessing all_but_one`, 9 workers
on the 10-CPU benchmark machine), not swept.

### Correctness gate

The CLI's `spi_gamma_06` output matches the xarray/Dask output cell for cell:
245,683,434 finite land-cell/time-step values (469,758 land cells x 523
post-padding months) compared bit for bit at float32, after sorting both
sides by lat/lon (the xarray harness rolls its spatial axes to seed its
calibration preflight with a land cell; the CLI never rolls). No timing below
is quoted before that gate. Pearson is timed on the CLI side (the CLI computes
both distributions unconditionally, with no flag to select one) but not
compared -- xarray-path Pearson is known-broken on a heavily masked grid
(#1118), so there is nothing correct to compare it against.

| configuration | compute (min of 3) | total |
| --- | ---: | ---: |
| CLI gamma, `multiprocessing.Pool`, 9 workers | 28.679 s | 34.176 s (min of 3) |
| CLI pearson, `multiprocessing.Pool`, 9 workers | 104.726 s | 112.858 s (min of 3) |
| xarray eager, serial in-memory | 63.156 s | 81.511 s (derived) |
| xarray/Dask, 1 worker | 129.821 s | 148.177 s (derived) |
| xarray/Dask, 2 workers | 90.661 s | 109.017 s (derived) |
| xarray/Dask, 4 workers | 69.561 s | 87.916 s (derived) |
| xarray/Dask, 8 workers | 65.001 s | 83.357 s (derived) |

"compute" is Pool-map-only for the CLI and Dask-`.compute()`-only for xarray,
independently sampled 3 times on every row. "total" is open + shared-memory
copy + compute + write for the CLI, independently sampled 3 times; for xarray
it is read + compute + write, but read (17.850 s) and write (0.506 s) were
each measured once and reused across every xarray row above ("derived" =
that row's own compute sample + the shared read + the shared write, not a
separately-sampled total). Every sample is retained in
`benchmarks/results/nclimgrid_spi6_cli.txt` and
`benchmarks/results/nclimgrid_spi6_gamma_xarray.txt`.

Measured, not inferred:

- At this scale the CLI's 9-worker `multiprocessing.Pool` path is faster than
  either xarray/Dask configuration on **compute**: 2.20x faster than xarray
  eager, and 2.27x faster than the best Dask configuration (8 workers). Eager
  pays no process-spawn cost at all, so the CLI-vs-eager ratio is if anything
  conservative for the CLI, which is paying Pool-spawn overhead eager never
  incurs; CLI-vs-Dask-8 is the more tightly controlled comparison, since both
  are spawn-inclusive.
- On **total** the gap is larger -- 2.39x and 2.44x -- but this number is not
  independently confirmatory the way compute is: xarray's read (17.850 s) is
  this session's first, cold touch of the fixture, while the CLI reopened the
  same file 4 times (one warm-up, three timed) against an OS page cache that
  read had already warmed, and did so via `xr.open_mfdataset`'s
  time-auto-chunked, dask-threaded materialization rather than the harness's
  plain single-threaded `xr.open_dataset(...).values` read (see "Deviations
  and limits"). The CLI's own I/O overhead (open + copy + write, 34.176 -
  28.679 = 5.497 s) being smaller than xarray's read + write (18.356 s) is
  consistent with both of those advantages, not just with the CLI's shared-
  memory architecture. Treat compute (2.20x/2.27x) as the controlled
  comparison; total is directionally consistent but not independent evidence.
- xarray/Dask scales with worker count on this grid (129.821 s -> 65.001 s,
  1.997x from 1 to 8 workers) but never beats its own eager call: even the
  best Dask configuration (8 workers, 65.001 s) is slightly slower than eager
  (63.156 s). Dask at 1 worker (129.821 s) is more than 2x slower than eager,
  a wider gap than #1097's CHIRPS case showed at 1/29th the land-cell count.
- The CLI's pearson leg (104.726 s compute) is not comparable to any xarray
  number (see the correctness gate above), but is recorded as a fact: at this
  grid size, computing both distributions the CLI always computes takes
  133.4 s of compute (28.679 + 104.726).

Interpretation (not measured): the CLI's `multiprocessing.Array` shared memory
is a single zero-copy buffer every worker indexes into directly; Dask's
`scheduler="processes"` instead pickles each block's input and result across
process boundaries. At CHIRPS scale (#1097, 16,134 land cells) that transport
cost was small next to the fit; at this grid's 469,758 land cells -- 29x more
-- it appears to cost more than the fit saves by parallelizing, which is
consistent with Dask-8 barely reaching eager's serial time instead of clearly
beating it. This is a negative result for the xarray/Dask API's process
scheduler at CONUS scale, not a reason to revisit the vectorization work
(#1097's 28.1x), which is a different, already-settled axis.

### Deviations and limits

- Memory pressure: this 32 GB machine's swap (`sysctl vm.swapusage`, checked
  before/after each run, not traced continuously) was 5.70 GB used (17.8% of
  RAM) at the start of the session, before either run; 18.75 GB used (58.6%)
  by the time the Dask sweep finished; and 13.49 GB used (42.2%) by the time
  the CLI run finished. Swap was never reset between runs, so the CLI started
  from the Dask sweep's already-elevated 18.75 GB and ended lower -- it ran
  under that same elevated pressure, not less of it, so its advantage is not
  an artifact of a cleaner starting state. It is still an artifact of running
  under pressure at all: with both paths swapping by more than half of
  physical RAM at points, the exact ratios above (2.20x-2.44x) should be read
  as directionally reliable, not precise -- a run with enough free RAM that
  neither path swaps could shrink or widen the gap. The qualitative
  conclusion (CLI faster at this scale) rests on the
  shared-memory-vs-pickling architecture argument above, not on the exact
  multiplier.
- The CLI's file open (`xr.open_mfdataset` with `lat`/`lon` chunked whole and
  `time` left to dask's auto-chunking, `__main__._CHUNKS_BY_INPUT_TYPE`)
  materializes via dask's threaded scheduler; the xarray/Dask harness's own
  reference read (`load_netcdf_grid`) is a plain, single-threaded
  `xr.open_dataset(...).values` call. This is a second, unmeasured
  contributor -- alongside the page-cache warmth noted above -- to the CLI's
  smaller I/O overhead in the "total" column, independent of the
  multiprocessing.Pool-vs-Dask architecture difference the Interpretation
  above is about.
- The CLI's own INFO-level logging and the library's `RuntimeWarning`/
  `MissingDataWarning` output (this grid's 43.1% masked fraction exceeds the
  20% missing-data threshold checked per call) are not suppressed on the CLI
  side the way `_quiet_logging()`/`_quiet_worker()` suppress them for the
  Dask sweep; `benchmarks/results/nclimgrid_spi6_cli.txt` retains only the
  benchmark's own summary lines, not that interleaved output.
- `--multiprocessing` is a real CLI flag (`single`, `all_but_one`, `all`), so
  the worker count is configurable in principle; only the default
  (`all_but_one`) is timed here, matching the issue's "single data point --
  worker count is fixed by ADR-0002" framing.
- Same-session comparison only, per the discipline above; do not compare
  these seconds to #1097's CHIRPS seconds or #928's synthetic-grid seconds --
  compare the *ratios* (CLI vs. eager vs. Dask), which is what this section's
  measured claims are built from.
- A distributed (multi-node) Dask cluster is a different comparison --
  network serialization and a distributed scheduler replace local
  process-pool overhead entirely -- and is out of scope here; tracked
  separately in #1127.

## Rust PET kernels vs the Python reference (#1276, RUST-006)

The PET kernels #1276 ports (`climate-indices`'s `eto::thornthwaite`,
`eto::hargreaves`, `pm_eto::pm_eto`, and `pm_eto::penman_monteith_eto`) were timed
against the pure-Python implementations they reproduce exactly (`rtol = atol =
1e-10`, identical NaN positions). These are ad-hoc measurements rather than a
committed harness: a call reaches the Rust path only with NumPy's
floating-point errors ignored and default warning filters (the dispatch guard
`_native_backend.takes`), so the Rust column is the best case for the
dispatch, not what a caller under default error policies gets. The Python
column had `eto._native`/`pm_eto._native` set to None.

### Findings (macOS arm64, Python 3.14, 2026-10-08)

Minimum of three runs, after a warm-up call.

| kernel | inputs | Rust | Python | ratio |
|---|---|---|---|---|
| Thornthwaite | 480 months x 38 x 87 cells, per-cell latitude | 22.6 ms | 31.6 ms | 1.39x |
| Hargreaves | 3660 days x 20 x 20 cells, per-cell latitude | 11.5 ms | 11.5 ms | 1.00x |
| Penman-Monteith (`penman_monteith_eto`, RHmin/RHmax + sunshine) | 3660 days x 400 cells | 79.5 ms | 70.5 ms | 0.89x |

### Interpretation

- The Thornthwaite kernel is the clear gain: its 365-day daylight table is the
  one part of the three methods that NumPy evaluates with enough scalar work per
  element for native execution to pay for the boundary crossing (1.39x).
- Hargreaves is a wash. Its Python body is a handful of vectorized operations
  per day of the year, and the kernel's copy of the three daily blocks costs
  roughly what that vectorized arithmetic saves.
- Penman-Monteith is slower in Rust at this size (0.89x). The kernel copies each
  input through the PyO3 boundary and then walks the intermediate chain
  elementwise, while NumPy's vectorized operations over the same arrays are
  already memory-bandwidth-bound.
- As RUST-006's acceptance criteria note, these elementwise kernels may gain
  little: RUST-011 owns whether each is worth its conversion overhead, and this
  table is the evidence for that decision rather than a decision itself.

## Rust against Python for the flood family (RUST-016)

`tests/test_benchmark_flood.py` times each Rust-backed flood index against the Python
implementation it replaces, on the same synthetic gridded record, by switching
`climate_indices.flood._native._native` between the built extension and `None`.
It also times the `flood_events` scan, which is NumPy only. Run it with:

```bash
uv run pytest tests/test_benchmark_flood.py -m benchmark --benchmark-enable
```

`BENCHMARK_FLOOD_GRID_SIDES` (default `8,16,32`) and `BENCHMARK_FLOOD_RECORD_YEARS`
(default `5`) set the scale. Each throughput test records `python_seconds`,
`rust_seconds`, and `speedup` in the benchmark's `extra_info`.

### Findings (Windows x86-64, five-year record, best of three)

| Index | 16x16 Rust/Python | 64x64 Rust/Python |
|---|---|---|
| Effective precipitation | 0.21 | 0.25 |
| EDI | 0.48 | 0.49 |
| Flood Index | 0.85 | 0.69 |
| Antecedent Precipitation Index | 0.15 | 0.86 |

A ratio below 1 means Rust is faster. The Flood Index kernel first measured 2.69
and 3.79: it walked the time-first block one column at a time, a strided read for
every element, while NumPy streams the same block in memory order. Walking it a row
at a time, with the same arithmetic per element, brought it under the Python path.

## Rust kernels vs the Python reference across the parity registry (RUST-011)

The ported kernels were previously measured one family at a time: the PET kernels
in the section above, the flood family in `tests/test_benchmark_flood.py`. This
harness measures every one of them at once. It walks `tests/parity_registry.py` --
the registry the parity tests are generated from -- and times each entry twice on
the same input, once through the extension and once with every dispatch module
switched to the pure-Python path, so a kernel cannot enter the registry without
appearing here. It also measures the extension's import and first-call cost, the
fixed and per-cell cost of the two spatial-block entries, thread scaling across four
1024-cell blocks, and one gridded Dask call per scheduler and NumPy error policy.

```bash
PYTHONWARNINGS=error uv run benchmarks/rust_vs_python.py --repeat 5 --write
```

The Rust column is the dispatch-enabled case: a call reaches the extension only
with NumPy's floating-point errors ignored and no `RuntimeWarning` filter set to
error (`_native_backend.takes`), the guard `docs/architecture.md` records and
RUST-015 settled the routing around. Rust-labeled measurements run under
`np.errstate(all="ignore")` with warning filters cleared locally, including when
`PYTHONWARNINGS=error` is set. Context-aware warnings disable native dispatch, so
these measurements reject that configuration. Thread workers explicitly receive
the requested NumPy policy. Raw output, with the machine and version header, is committed at
`benchmarks/results/rust_vs_python.txt`.

### Steady state, best of five after a warm-up call

A single station series per entry: 35 years of monthly values (420 values) or 5
years of daily values (1825), the registry's fixed samples. `Python/Rust` above
1.00 means the Rust path is faster. Each repetition alternates which backend runs
first, so drift over the run (clock, cache, thermal) does not favour either side.
The two later registry entries, `empirical` and `empirical_spatial_block`, are
measured in the `#1387`-scale subsection below instead.

| entry | family | Rust | Python | Python/Rust |
|---|---|---|---|---|
| `spi_gamma` | monthly | 0.335 ms | 0.381 ms | 1.14 |
| `spi_gamma_mean_zero` | monthly | 0.381 ms | 0.423 ms | 1.11 |
| `spi_pearson` | monthly | 0.937 ms | 1.113 ms | 1.19 |
| `spei_loglogistic` | monthly | 0.233 ms | 0.363 ms | 1.56 |
| `spi_gamma_spatial_block` | block | 0.432 ms | 0.477 ms | 1.10 |
| `spei_gamma` | monthly | 0.334 ms | 0.387 ms | 1.16 |
| `percentage_of_normal` | monthly | 0.055 ms | 0.062 ms | 1.13 |
| `eddi` | monthly | 0.181 ms | 0.284 ms | 1.57 |
| `eddi_spatial_block` | block | 0.225 ms | 0.412 ms | 1.83 |
| `pci` | daily | 0.056 ms | 0.054 ms | 0.97 |
| `fit_diagnostics` | monthly | 2.002 ms | 2.030 ms | 1.01 |
| `thornthwaite` | monthly | 0.030 ms | 6.581 ms | 219.07 |
| `hargreaves` | daily | 0.106 ms | 3.804 ms | 35.84 |
| `penman_monteith` | daily | 0.142 ms | 0.125 ms | 0.88 |
| `pm_eto_intermediates` | daily | 0.019 ms | 0.009 ms | 0.45 |
| `fire_ffmc` | daily | 0.234 ms | 10.259 ms | 43.83 |
| `fire_duff_moisture_code` | daily | 0.272 ms | 9.170 ms | 33.67 |
| `fire_drought_code` | daily | 0.261 ms | 9.343 ms | 35.75 |
| `fire_kbdi` | daily | 0.226 ms | 9.666 ms | 42.77 |
| `flood_pe` | daily | 0.024 ms | 0.057 ms | 2.37 |
| `flood_edi` | daily | 0.039 ms | 0.082 ms | 2.10 |
| `flood_flood_index` | daily | 0.038 ms | 0.083 ms | 2.17 |
| `flood_api` | daily | 0.173 ms | 8.015 ms | 46.26 |
| `palmer_pdsi` | monthly | 0.189 ms | 36.774 ms | 194.06 |
| `palmer_scpdsi` | monthly | 0.273 ms | 17.066 ms | 62.45 |

Rust is faster in 22 of the 25 entries.

### Cold: extension import and first call

| measurement | seconds |
|---|---|
| `import climate_indices`, fresh interpreter (interpreter start-up removed) | 0.661 |
| first call `spi_gamma`, fresh interpreter | 0.006982 |
| first call `thornthwaite`, fresh interpreter | 0.000227 |
| first call `fire_kbdi`, fresh interpreter | 0.000917 |
| first call `flood_api`, fresh interpreter | 0.000513 |

The import is the package's own import graph (NumPy, pandas, xarray, and the
extension); first-call timings exclude that import but include first-use initialization.

### Fixed and per-cell cost of a spatial block

The two block entries swept over 1 to 32 cells. A least-squares fit of seconds
against cell count gives two whole-call empirical coefficients: a fixed term --
Python orchestration, validation, the binding crossing, and the copy in -- and a
per-cell term, which is not kernel time alone, because binding and Python-side work
that grows with cell count is inside the same slope.

| entry | Rust fixed | Python fixed | Rust per cell | Python per cell |
|---|---|---|---|---|
| `spi_gamma_spatial_block` | 0.273 ms | 0.335 ms | 53.948 µs | 55.916 µs |
| `eddi_spatial_block` | 0.198 ms | 0.340 ms | 7.682 µs | 15.672 µs |

`spi_gamma_spatial_block`, every swept count:

| cells | Rust | Python | Python/Rust |
|---|---|---|---|
| 1 | 324.5 µs | 388.4 µs | 1.20 |
| 2 | 392.3 µs | 458.1 µs | 1.17 |
| 4 | 509.3 µs | 578.2 µs | 1.14 |
| 8 | 668.4 µs | 749.3 µs | 1.12 |
| 16 | 1136.1 µs | 1227.0 µs | 1.08 |
| 32 | 2004.8 µs | 2130.4 µs | 1.06 |

`eddi_spatial_block`, every swept count:

| cells | Rust | Python | Python/Rust |
|---|---|---|---|
| 1 | 190.7 µs | 290.8 µs | 1.52 |
| 2 | 218.6 µs | 390.1 µs | 1.78 |
| 4 | 235.7 µs | 450.4 µs | 1.91 |
| 8 | 261.8 µs | 469.3 µs | 1.79 |
| 16 | 328.0 µs | 589.5 µs | 1.80 |
| 32 | 439.9 µs | 835.5 µs | 1.90 |

At one cell the two backends differ by 1.20x (SPI gamma) and 1.52x (EDDI): most
of a small call is the fixed cost both paths pay.

### The empirical transform on a #1387-scale block

#1387 measured the Python empirical ranking loop -- one full pass over the
calibration sample per calibration year -- at 0.57 s to 4.58 s on blocks of 47
to 94 million values. The port replaces that loop with one sort per column and
a binary search per value. `benchmarks/empirical_transform.py` repeats the
47-million-value block with the native dispatch on and off, in a fresh process,
so the binding's input copies are inside both the time and the peak RSS:

```bash
for years in 20 60; do
  for backend in python rust; do
    for run in 1 2 3; do
      BACKEND=$backend CALIBRATION_YEARS=$years uv run benchmarks/empirical_transform.py
    done
  done
done
```

The block is 60 years x 12 months x 65,536 cells (47,185,920 values, 360 MiB) of
gamma-distributed values, transformed at `output_scale="normal"`. Each invocation
prints one JSON record. For each backend and calibration window, select the record
with the smallest `seconds` value from the three fresh-process runs.
Use that record's RSS fields for the same table row.
The Rust rows fail unless the recorder saw `empirical_transform`,
so a silent fallback to Python cannot be reported under the native label. Peak
RSS is the process high-water mark around the call.

Measured on 2026-11-02, Apple Silicon arm64, macOS 27.0.1, Python 3.14.7,
NumPy 2.4.2, SciPy 1.17.0, Rust 1.99.0, release-mode extension:

| calibration years | Rust | Python | Python/Rust | Rust peak RSS increase | Python peak RSS increase |
|---|---|---|---|---|---|
| 20 | 0.635 s | 0.930 s | 1.46 | 503 MB | 469 MB |
| 60 | 0.957 s | 2.136 s | 2.23 | 755 MB | 485 MB |

The Python ranking loop is the row that scales with the window: its time grows
2.30x from 20 to 60 calibration years while the native path grows 1.51x. Neither
row removes the per-value inverse normal. The kernel ranks the values copy the
binding already holds and overwrites it with the probabilities, so the native
peak fell 378 MB at both windows: from 881 MB to 503 MB at 20 years and from
1132 MB to 755 MB at 60. That matches the `V + C + 8Y` bound in the
ported-kernels section of `docs/architecture.md`. The native route still needs
34 MB more than Python at 20 years and 270 MB more at 60 years. The measured
seconds cover `_distributions.empirical.rank` alone -- the ranking and the transform --
not the validation, aggregation, and logging ahead of it, and the peak bytes are
a bound for one call rather than a steady-state working set.

One complete public call reaches the same kernel. The same 47,185,920 values are
packed as the time-major block `(720, 65,536, 1)` and passed to
`indices.standardized_index`:

```python
indices.standardized_index(
    block, 1, indices.Distribution.empirical, 1900, 1900, 1919,
    compute.Periodicity.monthly, clip_negatives=False, spatial_time_major=True,
)
```

The native call takes 0.679 s and a 944 MB peak RSS increase at 20 calibration
years, and 0.999 s and 802 MB at 60 (1959 as the final calibration year). The
60-year peak fell 378 MB with the same kernel saving; the 20-year peak did not
fall. After the transform, `indices._clip_fitted_values` allocates a full-size
`np.clip` result, and at 20 years the calibration buffer the kernel frees is too
small for that allocation to reuse, so the clipped copy sets the 20-year peak.
These rows cover the complete call, including validation, aggregation, clipping,
and the inverse normal, and remain a per-call bound rather than a steady-state
working set.

A separate harness, `benchmarks/rust_vs_python.py`, times the two new registry
entries on the registry's fixed samples. Run it with:

```bash
uv run benchmarks/rust_vs_python.py --skip-sweep --skip-threads --skip-dask
```

It measured `empirical` at 0.140 ms Rust against 0.178 ms Python (1.27x) and
`empirical_spatial_block` at 0.174 ms against 0.234 ms (1.35x). The committed run
in `benchmarks/results/rust_vs_python.txt` predates both entries, and the tables
above it pick them up at its next regeneration.

#### Why the Python fallback keeps the ranking loop

#1387 also asked for a pure-Python rewrite that ranks from one sorted
calibration sample instead of one pass per calibration year. NumPy has no
built-in batched `np.searchsorted`. A custom gather-based binary search does
achieve `O(log n_calibration_years)` search rounds per value after sorting.
The measured runtime, including sorting and NumPy array operations, is the
reason to retain the fallback loop, not an inability to achieve logarithmic search.

`benchmarks/empirical_ranking.py` contains four reference implementations and
replaces the earlier, uncommitted prototypes as the source of the measurements below.
Run each implementation in a fresh process:

```bash
for years in 20 60; do
  for implementation in loop cube merge binary; do
    for run in 1 2 3; do
      uv run benchmarks/empirical_ranking.py --implementation "$implementation" --calibration-years "$years"
    done
  done
done
```

The default block contains 60 years x 12 months x 65,536 cells, or 47,185,920 values.
The alternatives process chunks of 8,192 flattened month/cell columns; each chunk includes all 60 query years.
Use `--chunk-columns` to change this size or `--cells` for a smaller workload.
Each invocation checks all four implementations against direct comparisons with ties, NaNs, infinities, and incomplete chunks.
It prints one JSON record with the workload, versions, elapsed time, and peak RSS.
The RSS fields are `null` where Python has no `resource` module, as on Windows.
Select the smallest `seconds` value from three fresh-process runs for each implementation and calibration window.
The timer includes sorting and work-array allocation, but excludes input generation and the plotting-position and inverse-normal transforms.

Measured on 2026-10-29, Apple Silicon arm64, macOS 27.0.1, Python 3.14.7, NumPy 2.4.2:

| implementation | 20y count | 60y count |
|---|---|---|
| per-year loop (kept) | 0.588 s | 1.708 s |
| boolean comparison cube, one reduction per chunk | 0.559 s | 1.592 s |
| sort-once merge (`argsort`) | 1.901 s | 2.904 s |
| batched binary search | 1.266 s | 1.993 s |

Both sorting alternatives are slower than the loop at the measured 20- and 60-year windows.
The boolean comparison cube improves runtime by about 5–7%, but allocates a comparison cube per chunk.
These results describe the committed implementations and workload; they do not rule out faster NumPy designs.
The decision is therefore:

- Eligible calls use the native `empirical_transform` kernel, including grid-scale work.
  Both operands must be plain, aligned float64 arrays with matching trailing shapes.
  The kernel must be available, and the floating-point and warning policies must permit native execution.
  NumPy's default floating-point policy does not permit it; the full-transform benchmark uses `np.errstate(all="ignore")`.
  Calls that fail these checks use the Python loop, even with the extension installed.
- The pure-Python fallback retains its exact maximum-tie rank and one input-sized float64 work array.
  Boolean comparison temporaries, calibration-validity masks, and missing-value masks also use memory.
  The work-array size is not a total peak-memory bound; the preceding full-transform table reports measured RSS increases.
  The loop's cost grows linearly with the calibration window.

### Thread scaling

4096 cells in four blocks of 1024, every row the same work, best of five.

| threads | Rust | Python | Python/Rust |
|---|---|---|---|
| 1 | 0.278 s | 0.291 s | 1.04 |
| 2 | 0.150 s | 0.159 s | 1.05 |
| 4 | 0.096 s | 0.100 s | 1.04 |

### Gridded Dask: which scheduler reaches the kernels

40 years x 25 x 25 cells, chunked spatially, best of five. Thread pools explicitly
initialize each worker with the requested NumPy policy. Process rows set only the
caller's policy and use default workers. The recorder observes only this process;
the separate spawned-worker probe does not observe the timed workers.

| scheduler | NumPy error policy (threads: worker; processes: caller) | seconds | Rust kernels reached (recorder, this process) |
|---|---|---|---|
| threads | default | 0.021 | False |
| threads | ignore | 0.020 | True |
| processes | default | 1.022 | n/a |
| processes | ignore | 1.007 | n/a |

spawned worker probe: `{"extension_imported": true, "float_error_policy": ["ignore", "warn"]}`

NumPy's error state is thread-local, so setting the caller's policy alone does
not establish the policy in task threads. Explicit all-ignore thread workers
reach Rust here. The separate default spawned-worker probe reports mixed `ignore`
and `warn` policies, consistent with Python dispatch in that configuration, not
all process pools: a caller-provided pool initializer can set all-ignore.
Native reachability in the timed process workers is unobserved (`n/a`). Their
1.01-1.02 s against the threads/ignore row's 0.020 s is not an isolated scheduler
comparison: the expected Python process path versus the observed Rust thread path
combines backend and scheduler/serialization effects.

### Interpretation

- The recursions and the per-cell fits are where the port pays: Thornthwaite
  (219x), the Palmer recursions (194x, 62x), the fire recurrences (34-44x),
  Hargreaves (36x), and the Antecedent Precipitation Index (46x) all replace a
  Python-level loop over time steps with a loop over cells in Rust, which is
  ADR-0007's whole argument, now measured across the registry rather than per
  family.
- The fitting-based indices gain least: SPI, SPEI, and EDDI sit at 1.10-1.83x.
  Their fit and transform are ported and dispatch natively on the Rust path
  (`_distributions/gamma.py`'s `_native_parameters`, `_native_probabilities`,
  `_distributions/pearson.py`'s and `_distributions/loglogistic.py`'s `_native_parameters`, `_native_cdf`); the Python path those
  replace already calls SciPy's compiled routines, so porting them moves little
  time next to replacing a Python loop over time steps.
- Entries within 5% of parity are ties at this size: `pci` (0.97) and
  `fit_diagnostics` (1.01). One run is retained per entry and only its best
  sample, so read these as ties rather than as a measured direction.
- `pm_eto_intermediates` (0.45) and `penman_monteith` (0.88) are slower in Rust,
  matching RUST-006's block-scale finding for the same equation: the kernel
  copies each input across the boundary and then walks an elementwise chain
  NumPy already evaluates at memory bandwidth. Recommendation: keep the dispatch.
  The routing contract is input-based (`docs/architecture.md`, RUST-015), and a
  kernel-based exemption would make Rust availability depend on which index is
  called rather than on its arguments; the measured cost is bounded at a few
  tenths of a millisecond. Callers for whom Penman-Monteith dominates a grid
  should read this table as "no gain", not as a regression to be investigated.
- Thread scaling confirms the GIL is released for the dispatched kernels (2.9x on
  four threads), and the Python path scales the same way on this workload because
  its own NumPy calls release the GIL too. Two entries keep the GIL deliberately:
  `pnp_percentages` (a division per element costs about what the copy to release
  it would) and `pci` (one small year of daily values). Rayon is therefore **not adopted**: the kernels are
  single-threaded, and an outer pool (Dask threads, a library caller's pool)
  already parallelizes cell blocks, so a Rust-side pool would add a second
  parallelism layer over Dask's and the CLI's process pools with no measured
  single-call gain to offset the oversubscription risk. Revisit if a workload
  appears where kernel time dominates a call that no outer parallelism can
  split -- a long single-cell record, say -- and then only with a measured
  per-call gain at that shape. The full-grid run below tests that condition at
  CONUS scale; it does not fire there.
- Default spawned workers in the separate Dask probe retain a mixed NumPy error
  policy, consistent with Python dispatch. Caller-provided process pools with
  all-ignore worker policies can differ; the separate dispatch recipe below now
  observes them in process workers and CLI workers rather than reporting `n/a`.

### Observed dispatch and fallback reasons (#1531)

An installed extension does not prove that a call ran in Rust. The recipe
`benchmarks/native_dispatch.py` records the kernels that actually ran and names
the shared gate that declined:

```bash
uv run maturin develop --release
uv run benchmarks/native_dispatch.py
```

It runs NumPy `indices.spi` (gamma) and `indices.standardized_index`
(empirical), xarray eager, Dask `threads`, Dask `processes`, and the CLI pool,
under the default caller policy and an all-ignore caller policy. It reuses
`tests/conftest.py::NativeRecorder` and adds no library code; it asserts its own
reason names still agree with `_native_backend.takes`, so the report cannot
drift from the gate. One JSON record per route and policy carries the observed
kernel set, each fallback reason, and the NumPy policy and warning filters active
in the process or thread that ran.

On macOS arm64 (Python 3.11, NumPy 2.4.2):

| route | default policy | all-ignore caller | all-ignore caller + all-ignore worker |
|---|---|---|---|
| NumPy `indices.spi` (gamma) | Python; `numpy-policy: divide=warn, over=warn, invalid=warn` | Rust | -- |
| NumPy empirical | Python; same reason | Rust | -- |
| xarray eager (gamma, empirical) | Python; same reason | Rust | -- |
| Dask `threads` | Python; same reason | Python; same reason (thread default) | Rust |
| Dask `processes` | Python; same reason | Python; same reason (worker default) | Rust |
| CLI pool (gamma) | Python; same reason | Rust | -- |

The two worker rows are the ones the RUST-011 harness could not observe. Under
an all-ignore caller, Dask's `threads` and `processes` schedulers still start
each worker from its own default policy, so they stay on Python. The default
caller policy keeps every route on Python. `tests/test_native_dispatch.py` pins
the NumPy fallback output and the CLI worker policy; it does not pin every
route's output.

The library owns the CLI pool, so it now passes the caller's floating-point
policy to each worker (`_cli_transport._initialize_worker`). NumPy's error state
is thread-local and process-local, which is why the scheduler the user owns needs
the opt-in below.

#### Dask opt-in: install the all-ignore policy in each worker

`compute._native` reaches a worker process with the extension imported, but the
worker's NumPy policy is its own. Opt in by initializing each worker:

```python
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from dask import compute
from climate_indices import Distribution, spi


def all_ignore() -> None:
    # the native gate requires every NumPy floating-point error ignored
    np.seterr(all="ignore")


if __name__ == "__main__":
    # spawn re-imports this module in each child, so only the parent starts the pool
    lazy = spi(grid, scale=3, distribution=Distribution.gamma,
               calibration_year_initial=1981, calibration_year_final=2010)
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=all_ignore,
    ) as pool:
        result = compute(lazy, scheduler="processes", pool=pool)
```

The initializer runs once in each worker process before any task, so the policy is
active where the tasks run. A distributed client cannot use
`client.run(np.seterr, all="ignore")` instead: NumPy's policy is thread-local, and
`client.run` executes once in each worker's event-loop thread, not in the executor
threads that run tasks, so those keep the default policy and still decline native
dispatch. The library does not configure a user-owned scheduler (ADR-0002), so set
the policy in each task thread before relying on native dispatch there.

`benchmarks/native_dispatch.py` fails when a route expected to run natively
reports no kernel, and `tests/test_native_dispatch.py` covers the expectation and
the CLI worker policy.

### Limits

- One machine (macOS arm64, Python 3.14.7), best of five after a warm-up. The
  routine artifact records the interpreter, platform, architecture, and the
  repetition count -- not the command, the CPU model, or dependency versions --
  and keeps only each entry's best sample, so the spread behind a ratio cannot be
  audited from it. The full-grid artifact does record the CPU, the revision, and
  both inputs' SHA-256. The routine run shared the machine with other work (load
  average about 6.6), so read differences under 5% and the thread-scaling ratio
  as noisy.
- The real-grid CHIRPS and nClimGrid cases in the sections above need their
  external fixtures, which are not in the repository, so the routine run measures
  a single station series, a synthetic cell block, and a synthetic 25 x 25 grid;
  the opt-in full-grid run below covers CONUS scale.
- The registry's fixed samples are small relative to a production grid, which is
  why the fixed/per-cell fit and the thread-scaling table are reported alongside
  the steady-state table rather than instead of it.

### Full grid: nClimGrid-Monthly CONUS (opt-in)

The tables above use the registry's small samples, which cannot say whether
kernel time comes to dominate a CONUS-scale call -- the condition the Rayon
decision names. `--netcdf` times six entries on every land cell of a real grid
instead: nClimGrid-Monthly precipitation for 1981-2024, prepared with the
`cli_multiprocessing.py prepare` recipe from the retrieval #1121 recorded (the
prepared file is byte-identical to #1121's, SHA-256 `e88478c2...`), and nClimGrid
mean temperature on the same grid: 469,758 land cells x 528 months. Each entry
computes from the grid's own inputs -- Thornthwaite PET from the temperature at
each cell's latitude, a 1991-2020 calibration, scale 6, PDSI in inches with a
constant 6-inch available water capacity, because nClimGrid's soil constants are
not published at 5 km -- once as a single eager call and once as eight blocks of
about 58,720 cells across a thread pool. Best of two samples with no warm-up call;
every sample and both inputs' SHA-256 are in
`benchmarks/results/rust_vs_python_nclimgrid.txt`. The run takes about 70 minutes
and about 19 GB of memory here (Apple M5, 4 performance and 6 efficiency cores,
32 GB), so it is never part of the routine run.

```bash
uv run benchmarks/cli_multiprocessing.py prepare nclimgrid_prcp.nc nclimgrid_prcp_1981_2024.nc --start 1981 --end 2024
uv run benchmarks/rust_vs_python.py --netcdf nclimgrid_prcp_1981_2024.nc --tavg nclimgrid_tavg.nc --repeat 2 --write
```

One eager call on every land cell. `inside extension calls` is the share of the
Rust samples' combined wall clock spent inside the extension's functions (the
binding crossing, the copy in, and the kernel), divided by the sum of both Rust
samples; the duration column beside it is the best sample instead, so the percentage
and the duration are different aggregates. It is not kernel-only time -- binding and
copy-in are inside it too -- and the per-sample numerators are not retained, so the
percentage cannot be recomputed from the artifact. The rest of each call is Python
orchestration both paths share. Loading, land-cell packing, and Thornthwaite PET are
built before timing starts, and the loader replaces zero precipitation with 0.01 mm,
so these are index-only figures on prepared inputs rather than raw-grid pipeline
timings.

| entry | Rust | Python | Python/Rust | inside extension calls | Rust kernels reached |
|---|---|---|---|---|---|
| `spi_gamma` | 35.36 s | 46.86 s | 1.33 | 58% | True |
| `spi_pearson` | 69.00 s | 97.25 s | 1.41 | 35% | True |
| `spei_gamma` | 26.51 s | 41.54 s | 1.57 | 49% | True |
| `eddi` | 3.93 s | 6.68 s | 1.70 | 80% | True |
| `thornthwaite` | 3.34 s | 3.73 s | 1.12 | 97% | True |
| `palmer_pdsi` | 48.98 s | 135.77 s | 2.77 | 58% | True |

Eight blocks across a thread pool, every row the same work.

| entry | threads | Rust | Python | Python/Rust | Rust kernels reached |
|---|---|---|---|---|---|
| `spi_gamma` | 1 | 32.39 s | 31.78 s | 0.98 | True |
| `spi_gamma` | 2 | 16.56 s | 16.36 s | 0.99 | True |
| `spi_gamma` | 4 | 9.60 s | 10.24 s | 1.07 | True |
| `spi_gamma` | 8 | 6.86 s | 10.10 s | 1.47 | True |
| `spi_pearson` | 1 | 40.36 s | 43.00 s | 1.07 | True |
| `spi_pearson` | 2 | 20.91 s | 23.37 s | 1.12 | True |
| `spi_pearson` | 4 | 13.22 s | 19.88 s | 1.50 | True |
| `spi_pearson` | 8 | 15.53 s | 31.70 s | 2.04 | True |
| `spei_gamma` | 1 | 25.43 s | 26.96 s | 1.06 | True |
| `spei_gamma` | 2 | 13.04 s | 14.15 s | 1.09 | True |
| `spei_gamma` | 4 | 8.12 s | 9.38 s | 1.16 | True |
| `spei_gamma` | 8 | 6.37 s | 11.52 s | 1.81 | True |
| `eddi` | 1 | 4.00 s | 6.66 s | 1.66 | True |
| `eddi` | 2 | 2.05 s | 3.72 s | 1.81 | True |
| `eddi` | 4 | 1.22 s | 2.44 s | 2.00 | True |
| `eddi` | 8 | 0.96 s | 1.91 s | 2.00 | True |
| `thornthwaite` | 1 | 3.30 s | 3.41 s | 1.03 | True |
| `thornthwaite` | 2 | 1.80 s | 1.87 s | 1.04 | True |
| `thornthwaite` | 4 | 1.08 s | 1.26 s | 1.17 | True |
| `thornthwaite` | 8 | 0.85 s | 1.43 s | 1.68 | True |
| `palmer_pdsi` | 1 | 14.90 s | 92.07 s | 6.18 | True |
| `palmer_pdsi` | 2 | 8.78 s | 59.85 s | 6.82 | True |
| `palmer_pdsi` | 4 | 6.34 s | 59.42 s | 9.38 | True |
| `palmer_pdsi` | 8 | 13.28 s | 99.10 s | 7.46 | True |

Reading the full grid:

- Extension time -- binding, copy-in, and kernel together, not kernel alone -- is
  most of a call only for Thornthwaite (97%), EDDI (80%), and SPI gamma and PDSI
  (58%); SPI Pearson and SPEI spend 35-49% of a Rust call inside the extension.
- The Rayon trigger does not fire. Where extension time dominates, an outer pool
  already splits the grid: Rust PDSI goes from 14.90 s on one thread to 6.34 s on
  four, SPI gamma from 32.39 s to 6.86 s on eight. Rayon stays out.
- Block size matters more than the backend for one call: the same cells as eight
  blocks run back to back on one thread beat the single eager call on both paths
  (Rust PDSI 14.90 s against 48.98 s, Python SPI gamma 31.78 s against 46.86 s),
  with one exception: Rust EDDI is 3.93 s eager against 4.00 s as eight blocks, a
  tie within this run's own spread.
  The eager SPI and SPEI ratios (1.33-1.57) are therefore mostly the Python
  path's cost on whole-grid arrays, not kernel speed: at block size the fit
  family is at parity on one thread (SPI gamma 0.98, Pearson 1.07, SPEI 1.06).
  Chunk a full grid rather than computing it in one call, on either backend.
- Where Rust is not faster at full scale: SPI gamma and SPEI on one or two
  threads (0.98-1.09). Thornthwaite is at parity to a slight Rust lead for eager,
  one, and two threads (1.03-1.12) because the spatial Python path is already
  vectorized across cells -- the steady-state table's 219x is the per-series
  Python loop, not a grid result -- and it gains at four and eight threads (1.17,
  1.68).
- Where it is: PDSI in every configuration (2.77 eager, 6.18-9.38 pooled), whose
  Python recursion stops scaling at two threads; EDDI (1.66-2.00); SPI Pearson in
  every configuration (1.07-2.04); and the fitting-based indices at eight threads
  (1.47-2.04), where the Python path's scaling flattens first.
- Eight threads are slower than four for PDSI and SPI Pearson on both paths,
  consistent with four of the eight blocks running on efficiency cores while the
  pool waits for the slowest; SPI gamma, SPEI, and Thornthwaite improve at eight.
  On this machine a pool sized to the performance cores is the safer choice.
- The two samples of a configuration differ by up to 1.4x in a few rows (Python
  EDDI eager 9.58 s and 6.68 s, Rust SPEI eager 37.13 s and 26.51 s); the best
  sample is reported and both are in the artifact.

## Dispatch and PM optimization (#1281 / #1324)

Measured 2026-10-10 on Apple M5, macOS arm64, CPython 3.14.7, NumPy 2.4.2,
SciPy 1.17.0, pinned Rust 1.99.0 (`b940084d7`). Baseline: `origin/main`
`74fef017`, with only the new harness added. No Xeon or AVX-512 measurements
are claimed. Thirty timed calls per backend after warm-up, alternating public
backend order; library-default console INFO logging, output redirected to files.
No checks from this session ran concurrently with the retained comparison;
other host load was uncontrolled. IQR is Q3−Q1, not a confidence interval. Changes in untouched rows and Python timings show host/run
variation; ratios compare backends within each run.

```bash
# In a baseline worktree at 74fef017, copy the harness and select its original registry:
git show 846fa230:benchmarks/profile_dispatch_overhead.py > benchmarks/profile_dispatch_overhead.py
uv sync && uv run maturin develop --release
uv run python benchmarks/profile_dispatch_overhead.py --label before-full \
  --entries $(uv run python -c 'from tests.parity_registry import ENTRIES_BY_NAME; print(*ENTRIES_BY_NAME)')
# In the optimized worktree, use its shipped harness and rebuild:
uv sync && uv run maturin develop --release
uv run python benchmarks/profile_dispatch_overhead.py --label after-final --profile
```

Raw samples and metadata are in
[`before-full-20261010T004923Z.json`](results/before-full-20261010T004923Z.json),
[`phase0-isolated-20261010T005447Z.json`](results/phase0-isolated-20261010T005447Z.json),
and [`after-final-20261010T011635Z.json`](results/after-final-20261010T011635Z.json).
The baseline command excludes supplemental SPEI Pearson, whose shipped kernel
requirements include the new KS seam; the baseline registry has no such requirement.
The final artifact includes source/extension SHA-256 digests because the measured
implementation was uncommitted. Measurements predate review fixes to PM cache
allocation, operand validation, alignment, and SciPy warning routing; they have not
been rerun against the final reviewed tree. Prep is paired public-minus-prepared-extension
replay time; it includes validation, orchestration, logging, and any remaining
Python computation. It is an estimate, not an independently isolated timer.
Raw replay sums every captured extension call and includes binding copies and
allocation, not only Rust arithmetic. Every required registry kernel must run.

### All original registry entries

Times: median microseconds (IQR microseconds). Ratios: Python/native; above 1
favors native. Original registry inputs, fixtures, and numerical assertions are
unchanged. The new KS entry is reported separately below.

| Entry | Native before µs (IQR) | Native after µs (IQR) | Python before→after µs (IQR) | Python/native before→after |
| --- | ---: | ---: | ---: | ---: |
| `spi_gamma` | 303.21 (11.81) | 318.77 (15.70) | 346.79 (10.78) → 368.77 (12.60) | 1.14 → 1.16 |
| `spi_gamma_mean_zero` | 349.19 (16.51) | 367.98 (17.46) | 386.79 (8.23) → 413.96 (11.56) | 1.11 → 1.12 |
| `spi_pearson` | 848.31 (24.55) | 329.50 (11.39) | 1040.85 (26.42) → 1100.25 (34.07) | 1.23 → 3.34 |
| `spei_loglogistic` | 216.75 (6.68) | 227.71 (6.43) | 340.02 (10.66) → 355.77 (6.97) | 1.57 → 1.56 |
| `spi_gamma_spatial_block` | 377.31 (13.90) | 394.42 (20.36) | 438.69 (11.86) → 463.67 (18.47) | 1.16 → 1.18 |
| `spei_gamma` | 306.23 (10.05) | 321.58 (7.51) | 356.85 (9.98) → 377.06 (6.34) | 1.17 → 1.17 |
| `percentage_of_normal` | 51.31 (2.89) | 53.54 (3.39) | 55.67 (2.46) → 60.17 (2.93) | 1.08 → 1.12 |
| `eddi` | 168.27 (4.80) | 153.31 (6.86) | 262.79 (7.13) → 276.77 (6.63) | 1.56 → 1.81 |
| `eddi_spatial_block` | 211.52 (5.56) | 197.29 (4.73) | 388.08 (10.48) → 401.40 (7.91) | 1.83 → 2.03 |
| `pci` | 51.48 (2.73) | 51.96 (2.41) | 51.77 (3.54) → 53.96 (2.23) | 1.01 → 1.04 |
| `fit_diagnostics` | 1893.42 (73.11) | 1976.29 (27.54) | 1891.60 (49.15) → 1990.35 (34.15) | 1.00 → 1.01 |
| `thornthwaite` | 29.71 (4.69) | 30.33 (5.53) | 6536.35 (123.30) → 6772.40 (78.01) | 220.02 → 223.27 |
| `hargreaves` | 105.06 (7.03) | 107.19 (9.15) | 3632.58 (56.07) → 3792.62 (94.54) | 34.58 → 35.38 |
| `penman_monteith` | 133.12 (4.43) | 100.65 (3.47) | 114.98 (5.77) → 120.17 (6.05) | 0.86 → 1.19 |
| `pm_eto_intermediates` | 17.60 (0.55) | 10.08 (0.38) | 7.96 (0.23) → 8.48 (0.28) | 0.45 → 0.84 |
| `fire_ffmc` | 217.02 (15.73) | 225.12 (11.57) | 9770.50 (150.56) → 10197.67 (113.66) | 45.02 → 45.30 |
| `fire_duff_moisture_code` | 234.90 (9.81) | 243.75 (11.79) | 8686.75 (122.00) → 9101.88 (101.70) | 36.98 → 37.34 |
| `fire_drought_code` | 221.29 (12.71) | 229.62 (8.28) | 8300.00 (152.05) → 8675.85 (112.26) | 37.51 → 37.78 |
| `fire_kbdi` | 200.00 (13.94) | 204.25 (11.85) | 8619.79 (231.19) → 8991.94 (134.29) | 43.10 → 44.02 |
| `flood_pe` | 21.00 (1.12) | 20.85 (0.61) | 48.94 (3.08) → 51.67 (1.91) | 2.33 → 2.48 |
| `flood_edi` | 33.90 (3.75) | 35.44 (1.98) | 71.21 (46.93) → 75.73 (3.81) | 2.10 → 2.14 |
| `flood_flood_index` | 34.10 (2.15) | 34.69 (1.83) | 75.40 (45.76) → 76.58 (2.52) | 2.21 → 2.21 |
| `flood_api` | 167.08 (8.99) | 177.25 (21.19) | 7511.06 (143.03) → 7985.54 (175.38) | 44.95 → 45.05 |
| `palmer_pdsi` | 170.67 (23.08) | 190.19 (72.61) | 34559.33 (287.23) → 37120.29 (411.45) | 202.50 → 195.18 |
| `palmer_scpdsi` | 244.44 (13.15) | 250.75 (38.44) | 15805.54 (273.59) → 16473.56 (245.41) | 64.66 → 65.70 |

Supplemental SPEI Pearson (not a registry-input change): native 847.31 (38.08)
→ 333.31 (9.61) µs; Python 1033.10 (41.47) → 1094.67 (25.59) µs;
ratio 1.22→3.28. Its baseline and pre-port profiles are in
[`phase2-before-20261010T010958Z.json`](results/phase2-before-20261010T010958Z.json).
The new `pearson_ks_statistics` primitive is 23.40 (1.54) µs native versus
584.73 (10.36) µs through the SciPy oracle (24.99×), with no pre-port native row.

### PM attribution and realistic astronomy

Station terms use exact-bit single-entry caches; astronomy uses a verified-key
1024-slot direct-mapped cache. Eq 6 shares one scalar expression and no longer
requires seven intermediate arrays. Squaring follows NumPy's `np.square` fast
path (`x*x`); fourth powers retain `powf(4.0)`. Constants cross PyO3 as floats;
real arrays are copied before detach. Multi-operand guards check reporting once.
`_recurrence.py` delegates to the audited fire/flood closures and has no additional
`_native_float64` call to change.

PM prep: 39.29 (3.47)→12.71 (2.57) µs; Eq 6 prep: 13.58 (0.32)→5.67 (0.56) µs.
Prepared PM extension time: 92.69 (2.58)→87.98 (1.05) µs for the registry's
monotonic-day case. Its remaining astronomy cost cannot be cached across unique
keys. Eq 6's all-array fast path avoids an operand-variant branch per element;
without it, the phase-1 probe regressed the registry's raw call from 4.33 to
7.67 µs. The final raw call is 4.46 (0.28) µs, versus baseline 4.08 (0.17) µs.
Eq 6 remains slower than NumPy on this host; the task's ≈1.1× target is not met.
No hardware-specific routing threshold was introduced from one laptop run.

Separate sweep cases cycle days 1–365 or use monotonic days. They do not alter
`parity_registry.py`'s Penman-Monteith input. These cases use the temperature-range
radiation/minimum-temperature humidity paths; the registry uses RHmin/RHmax and
sunshine, so absolute times are not interchangeable.

| n | Cycling native µs (IQR) | Cycling Python µs (IQR) | Cycling ratio | Monotonic native µs (IQR) | Monotonic Python µs (IQR) | Monotonic ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 365 | 28.75 (0.57) | 47.40 (0.90) | 1.65 | 28.62 (0.34) | 47.17 (0.49) | 1.65 |
| 1826 | 64.81 (0.77) | 110.44 (2.05) | 1.70 | 98.12 (2.82) | 111.42 (3.28) | 1.14 |
| 18262 | 456.67 (5.35) | 841.44 (14.25) | 1.84 | 834.12 (15.02) | 855.21 (17.57) | 1.03 |
| 146000 | 3512.44 (22.28) | 6476.33 (53.08) | 1.84 | 6564.73 (66.32) | 6531.06 (49.34) | 0.99 |
| 1000000 | 24022.02 (86.47) | 45210.92 (253.80) | 1.88 | 44873.40 (224.73) | 45557.85 (202.80) | 1.02 |

At 10⁶, prepared extension costs are 23.64 ns/element cycling and 44.45 monotonic.
The artifacts also contain all requested sizes for Eq 6, Thornthwaite, and
Hargreaves. A fresh-process 10⁷-element PM RSS probe hands over three real arrays
(240 MB) and six scalar operands. Prep peak RSS increases by 0 bytes; whole-call
peak rises from 426,983,424 to 827,523,072 bytes. This does not mean the entire
call is allocation-free: real-array copies and the returned array remain O(n).

### Profile gates, parity, and follow-ups

Thirty production-logging calls under `cProfile`, before the Pearson port:

| Entry | Existing Rust seams at zero time | Existing seams + KS D at zero | Entire GoF + existing seams at zero (upper bound) |
| --- | ---: | ---: | ---: |
| `spi_gamma` | 1.04 | 1.11 | 1.28 |
| `spei_gamma` | 1.03 | 1.11 | 1.28 |
| `spi_pearson` | 1.02 | 1.05 | 2.76 |
| `spei_pearson` | 1.02 | 1.05 | 2.78 |
| `spei_loglogistic` | 1.01 | 1.01 | 1.01 |
| `percentage_of_normal` | 1.01 | 1.01 | 1.01 |

Profiling attribution is not unprofiled latency. The last column deliberately
includes work that cannot all move (warning decisions, exact p-values): even
that optimistic bound is below ≈1.3× for Gamma/SPEI/PNP → no further porting.
Pearson's CDF-heavy GoF path justified batching calibration CDF→D in Rust.
Python still filters warning candidates, computes critical values and exact
p-values, and emits the original warning text. Near-boundary statistics use
SciPy rather than changing the decision at a last-bit difference. Full
fit→transform fusion and spatial GoF porting were not needed for the measured
station improvement and remain separate proposals, not silently added scope.

`rtol = atol = 1e-10` is unchanged. The cached PM kernel is bit-identical to an
independent uncached Rust evaluation across changing station inputs, NaNs,
cycling/monotonic days, and collisions. Registry maxima on this host: new KS
D max abs 3.331e-16, max rel 1.830e-15; PM max abs 8.882e-16, max rel 4.337e-16;
Eq 6 is exact. Warning text/metadata and near-threshold routing have regression
tests. Existing parity-test changes only update strict kernel-call expectations
for the new seam (and scalar-boundary assertions), not oracle values/tolerances.

- SIMD investigation deferred: realistic cycling PM already exceeds 1.5× at
  n≥10⁵ here. Monotonic PM still ties; no vector-libm or parity relaxation was
  attempted. #1281 follow-up: repeat on Xeon/AVX-512 before deciding whether a
  separate default-off experiment is justified.
- PCI and `fit_diagnostics` remain expected ≈1.0×: validation dominates PCI;
  unported SciPy KS testing dominates diagnostics. Keep both existing dispatches
  for consistent routing and reuse by other callers; these data do not justify
  further porting or claim a useful standalone speedup.
- #1281: Eq 6 still loses on M5; assess measured crossover/routing on additional
  hosts. No registry input change or numerical improvement masks that result.
- #1324: raw samples, revision/runtime metadata, final source/extension digests,
  profiles and RSS are now durable. Remote/isolated-host repeat runs remain open.

## Hourly standardized energy indices (#1177)

```bash
uv run benchmarks/profile_hourly_srepi.py
```

The script builds deterministic hourly input, runs `energy.srepi` at a 720-hour
(30-day) mean scale over a 30-year calibration period, and reports the wall time and
peak traced allocation for one series and one 25-cell time-major block. A warm-up call
runs first. `--years` and `--cells` change the span and grid width. Under `--backend
native` the warm-up call records the kernels the run reached and fails when the expected
ones (`empirical_transform`, and `trailing_sum` for the grid) did not run, so an
installed-but-unused extension cannot report a Python number under the native label. The block is
three-dimensional, `(time, cells, 1)`, and passed with `spatial_time_major=True`,
because a two-dimensional `(time, cells)` input is read as one series.

On a 41-year span (360,144 hourly values) this host reports about 0.03 s and 6 MiB peak
for the series, and 2.2 s and 150 MiB peak for the 25-cell block. The block's window
sum is the cost: `compute.sum_to_scale` re-sums every sliding window for a time-major
block, so its work grows with `scale`. The xarray route runs one kernel per cell
instead and is cheaper on a wide grid.

## Timescale Aggregation port (#1485)

The Rust kernel reduces each window independently, in the existing Spatial Block order.
It does not use a running sum or prefix subtraction.
Multiple cells use sequential addition; a singleton cell uses NumPy's pairwise grouping.
Its complexity remains O(steps × cells × Timescale).
The binding copies the input before releasing the GIL; the core allocates only its output.

### Accuracy and dispatch

`uv run python scripts/native_parity_maxima.py --write-contract` measures four Aggregation entries.
Their maximum absolute and relative errors are both zero on this host.
The ordinary entries use the registry's fixed precipitation samples, including zeros and missing values.
The signed entries inject cancellation, overflow, both infinities, and NaN.
Their signed-zero and subnormal probes change no window sum.
`tests/test_native_parity_aggregation.py` checks those cases and Timescales 2, 3, 7, 8, 12, 128, 129, and 720.
Every comparison retains `rtol = atol = 1e-10` and identical NaN positions.
No tolerance exception is needed.

The singleton Spatial Block order is not the series convolution order.
For `np.tile([1e16, 1, 1, 1, 1, 1, 1, -1e16], 3)`, the ungated singleton kernel differs from convolution:

| Timescale | Maximum absolute error | Maximum relative error | Last kernel sum | Last convolution sum |
| --- | --- | --- | --- | --- |
| 8 | 4 | 0.42857142857142855 | 4 | 0 |
| 12 | 8 | 0.25 | -9999999999999992 | -9999999999999996 |
| 24 | 8 | 1 | 16 | 8 |

These are rejected dispatch candidates, not accepted parity errors.
NumPy 2.4.2 uses sequential `small_correlate` through length 11, then a dot product that can use BLAS.
The kernel's singleton pairwise grouping begins at eight, so a one-dimensional series keeps `np.convolve` at every Timescale.
C-contiguous Spatial Blocks can dispatch at any valid Timescale; other block layouts retain Python.
This preserves each seam rather than silently making their cancellation results equal.

The one-dimensional series dispatch was a measured cost, not a benefit, so it was removed.
Isolated `compute.sum_to_scale` calls under `np.errstate(all="ignore")`, measured on 2026-11-02 with the fastest of five `timeit` repeats:

| Length | Timescale | Python microseconds | Kernel microseconds | Kernel / Python |
| --- | --- | --- | --- | --- |
| 492 | 3 | 1.8 | 3.6 | 1.93 |
| 492 | 7 | 2.1 | 4.0 | 1.93 |
| 8784 | 3 | 6.1 | 21.2 | 3.51 |
| 8784 | 7 | 8.7 | 29.0 | 3.32 |
| 360144 | 3 | 219.6 | 1161.7 | 5.29 |
| 360144 | 7 | 337.3 | 1363.3 | 4.04 |

The kernel copies the input, allocates the output, and reduces each singleton window with a scalar pairwise fold, while `np.convolve` is vectorized.
The kernel lost at every measured length, so `compute.sum_to_scale` no longer dispatches a one-dimensional series.
Every series keeps `np.convolve`, and only a C-contiguous Spatial Block dispatches.
The dispatch condition also tests the shape before the shared gate, so a series call does not read the reporting policy at all.
The Spatial Block path is where the kernel pays off.

### Time and memory

The following measurements ran on an Apple M5, macOS 27.0.1 arm64, CPython 3.14.7,
NumPy 2.4.2, SciPy 1.17.0, and Rust 1.99.0.
The extension used the release profile without custom compiler flags.
Each backend used the same deterministic input and one warm-up call.
`profile_hourly_srepi.py` times repeated calls with `perf_counter` and no active tracer, and reports the fastest call;
it records the peak with `tracemalloc` in a separate call, because an active tracer inflates the timed window and penalizes the backend with more tracked allocations.
Both backends used `np.errstate(all="ignore")`; the Python run disabled `compute._native`.
The native run enabled all eligible compute kernels, including the existing empirical transform.
The Python column is therefore not the default-policy native install: a native install pays the dispatch gate on every call, and it keeps the Python path only when the gate declines.
These are complete SREPI timings, not isolated Aggregation speedups.

```bash
uv run maturin develop --release
/usr/bin/time -l uv run benchmarks/profile_hourly_srepi.py --years 41 --cells 25 --backend python
/usr/bin/time -l uv run benchmarks/profile_hourly_srepi.py --years 41 --cells 25 --backend native
```

| Case | Shape | Timescale | Python seconds | Native seconds | Python traced peak MiB | Native traced peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Hourly SREPI series | `(360144,)` | 720 | 0.032827 | 0.027616 | 6.0 | 5.5 |
| Hourly SREPI grid | `(360144, 25, 1)` | 720 | 2.163633 | 1.302347 | 150.0 | 68.7 |
| Monthly sum series | `(492,)` | 3 | 0.000002 | 0.000003 | <0.1 | <0.1 |
| Monthly sum grid | `(492, 25, 1)` | 3 | 0.000023 | 0.000012 | 0.2 | <0.1 |

The hourly series uses NumPy convolution on both backends, because every one-dimensional series keeps it.
The short monthly series row predates the removal of the one-dimensional dispatch; after removal that series is the same NumPy convolution on both backends, and a re-run measured 0.000002 s natively.
The grid case is the change's measured benefit: the isolated Aggregation call is 1.61 times faster (1.928 s to 1.197 s at Timescale 720), and the complete SREPI call is about 1.68 times faster with a smaller traced peak.
`tracemalloc` does not count Rust-owned buffers, so its smaller native peak is not a total-memory reduction.
The external process high-water resident size was **392.7188 MiB for Python and 521.9531 MiB for native**.
Those process maxima include imports, input creation, warm-ups, and all four cases; they are not per-call allocation figures.
The native run used more process memory despite its shorter grid wall time.
These are individual local measurements, not statistical estimates or cross-platform performance guarantees.

## Palmer family performance (REFIMPL-35, #1637)

Three layers of speedup are reported separately, because one headline multiple
would mix them: algorithmic vectorization (a per-cell loop against the Spatial
Block), the compiled kernel (Python against Rust on one thread), and threading
(disjoint cell blocks on a thread pool). Raw samples are in three files under
`benchmarks/results/`, all measured at `379c6962` with no modified tracked files
and five repetitions per row ([#1753](https://github.com/monocongo/climate_indices/issues/1753)):

| file | holds |
|---|---|
| `palmer_performance_comparators_20261205T230113Z.json` | other implementations, with each recipe's provenance |
| `palmer_performance_library_20261205T231309Z.json` | series and divisions |
| `palmer_performance_grid_20261205T232246Z.json` | 1024-cell subset, full-grid `pdsi()` and full-grid `scpdsi()` |

The manuscript table and figure specification is in
`docs/research/reference-papers/palmer-performance.md`.

### Commands

Build each comparator recipe locally before running the benchmark. Use only
recipe directories you trust, because the benchmark executes their code.
The recipes fetch upstream code at pinned revisions and do not commit it.
Rerun older recipes if their provenance lacks the executable or package
fingerprints. The Sibada recipe installs the pinned Rcpp source in its own R
library.

```bash
uv sync --no-build --all-groups
uv run maturin develop --release
C=docs/research/reference-papers/containers; W=/path/to/recipes
$C/palmer-ncei-pdi/run.sh . $W/pdi_f-supplied-dp supplied-dp   # gfortran
$C/palmer-jonking93/run.sh . $W/jonking93                      # docker
$C/palmer-ktripa/run.sh . $W/ktripa
$C/palmer-sibada/run.sh . $W/sibada                            # R and a C++ compiler
uv run benchmarks/palmer_performance.py comparators --repeat 5 --work /path/to/work --recipes $W
uv run benchmarks/palmer_performance.py library --repeat 5 --work /path/to/work
uv run benchmarks/palmer_performance.py grid --repeat 5 --work /path/to/work/grid --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc
uv run benchmarks/palmer_performance.py report benchmarks/results/palmer_performance_*.json
```

The full `grid` run takes about three hours at five repetitions (the default is
three) and peaks at about 20 GiB of resident memory.
Use `--workloads` with any of `subset`, `pdsi`, and `scpdsi` to select workloads.
Each run uses private scratch space under `--work`. A cached `tier.nc` remains
there for later grid runs. An interrupted run keeps its raw checkpoint there.
The `report` command accepts only complete results.

### Method and hardware

Apple M5 (4 "Super" and 6 "Efficiency" cores), 32 GiB, AC power, macOS 27.2.1
arm64, CPython 3.14.7, NumPy 2.4.6, extension built in release mode. The
comparator toolchains are in the recipe provenance inside the comparators file:
GNU Fortran 16.2.0, R 4.6.2 with Rcpp 1.1.2 and `clang++ -O2`. Protocol C7: a
fresh process per sample, warm-up inside it, five repetitions,
median with minimum and maximum, input read outside the timer,
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` set to 1
(also for the external programs and the container). Each repetition runs every
configuration once, always in the same order, so a configuration keeps its position
and predecessor throughout and the published ratios do not balance execution order
([#1785](https://github.com/monocongo/climate_indices/issues/1785)).
The script records `load_s`
and `write_s` separately from computation for the series, divisions, subset,
`ktripa`, `jonking93`, and `Sibada/scPDSI` rows. Writes use the operating system's
page cache without forcing data to disk. Full-grid rows record input read time
but write no output. They compare digests. The `pdi.f` wall clock cannot separate
input and output. Its warm-up is a separate run of the program.

The library, `ktripa`, and `jonking93` read peak RSS after computation and before
output serialization. The `pdi.f` and Sibada figures cover the full process,
including output serialization.

Timed library calls run with the `climate_indices` logger at WARNING. At the
default level each call emits two INFO events: in a one-off check with output to
a pipe (observed, not in the result files), a Rust loop over the 344 divisions
took 64 ms against 43 ms for `pdsi()` and 120 ms against 97 ms for `scpdsi()`.

This is a desktop, not an idle benchmark host, and other work ran on it during the
set. A one-minute sampler listed the busiest processes: in 51 of its 197 samples
(26%) a process outside the benchmark used at least half a core. Most often it was
macOS media analysis (`mediaanalysisd`), then test runs in other worktrees of this
repository, then Spotlight indexing. Docker and its VM are not counted, because
the `JonKing93/pdsi` comparator runs in a container. Swap in use was 4.5 GiB when
the set began and 7.9 GiB when it ended. The sampler's log is not in the committed
files.

This is the fourth attempt at one set on 2026-12-05. The earlier ones are not
committed: a three-repetition morning set whose `library` and grid repetitions
were disturbed by other work, a noon set stopped partway, and a complete afternoon
set with foreign load in 40 of 130 samples (31%). The rule for choosing was fixed
before this set ran: it replaces the afternoon set if it completes, passes the
row checks, and has no larger foreign-load share. It did, and no row or sample was
chosen individually. Read the ranges, not only the medians: one slow repetition
moves a maximum without moving a median, as in the 162.8 s `JonKing93/pdsi`
sample and the 13.1 s `ktripa/scpdsi-tools` sample.

Inputs:

- **Series and divisions**: the 344 climate-division fixtures, 1895-2022 (1536
  months), the stored PET in `tests/fixture/palmer/<division>/pet.npy`,
  calibration 1931-1990. "One series" is division 0101, mean of 20 calls.
- **Grid**: the T4 nClimGrid tier (content SHA-256 `b8f5cad3...`), 469,758 land
  cells x 528 months (1981-2024). One Thornthwaite PET is computed once and
  supplied to every run. AWC is a constant 6 inches, a stand-in because no
  pinned AWC exists at 5 km; calibration 1991-2020. The "subset" is 1024 land
  cells drawn with seed 1637, because a per-cell loop over the full grid takes
  hours.

Every timed output passed its equivalence check. Library rows on series,
divisions and subset: against an untimed reference of the same backend and
against the Python reference, rtol = atol = 1e-10 with identical NaN positions
and signs. Full-grid `pdsi()`: byte identity (SHA-256) with both references.
Full-grid `scpdsi()`: byte identity with an untimed serial Rust reference; the
backends are compared on the subset only. Comparators:
each against its own recipe's untimed run (byte identity for `pdi.f`,
`jonking93` and `Sibada/scPDSI`; the 1e-10 tolerance for `ktripa`). Start-up rows compute no
output, so they are exempt from the equivalence rule. Their only check is the exit
status: a start-up command that does not exit 0 stops the run. The files record
`equivalence_passed: null` on them. The equivalence checks
show that a timed run computed what that implementation computes. They do not
show that implementations agree with each other; see
`docs/research/reference-papers/palmer-recursion-divergence.md` for that.

### Layer 1: vectorization (same backend, one thread)

`pdsi()` only; `scpdsi()` is per location (ADR-0011).

| workload | backend | per-cell loop | Spatial Block | loop / block |
|---|---|---|---|---|
| 344 divisions x 1536 months | Python | 42.96 s | 1.389 s | 31x |
| 344 divisions x 1536 months | Rust | 0.0461 s | 0.0268 s | 1.7x |
| 1024 T4 cells x 528 months | Python | 43.71 s | 0.719 s | 61x |
| 1024 T4 cells x 528 months | Rust | 0.101 s | 0.0670 s | 1.5x |

### Layer 2: compiled kernel (one thread, same code path)

| workload | index | path | Python | Rust | Python / Rust |
|---|---|---|---|---|---|
| one series, 1536 months | `pdsi` | loop | 0.127 s | 0.132 ms | 962x |
| one series, 1536 months | `scpdsi` | loop | 0.0546 s | 0.265 ms | 206x |
| 344 divisions | `pdsi` | loop | 42.96 s | 0.0461 s | 932x |
| 344 divisions | `scpdsi` | loop | 18.89 s | 0.0983 s | 192x |
| 344 divisions | `pdsi` | block | 1.389 s | 0.0268 s | 52x |
| 1024 T4 cells | `pdsi` | loop | 43.71 s | 0.101 s | 432x |
| 1024 T4 cells | `scpdsi` | loop | 19.73 s | 0.196 s | 101x |
| 1024 T4 cells | `pdsi` | block | 0.719 s | 0.0670 s | 11x |
| full T4 grid | `pdsi` | one eager block | 119.7 s | 20.38 s | 5.9x |

The kernel's multiple falls from hundreds to single digits as the work in each
Python-level operation grows. On the block path the two stages behave
differently (seconds, median of each stage; time outside both is not shown):

| workload | water balance, Python / Rust | recursion, Python / Rust |
|---|---|---|
| 344 divisions | 0.0399 / 0.0121 | 1.34 / 0.00961 |
| 1024 T4 cells | 0.0204 / 0.0432 | 0.690 / 0.0165 |
| full T4 grid | 6.42 / 9.65 | 109 / 5.44 |

The block-path gain comes from the recursion. On both T4 workloads the Rust
water balance is slower than the NumPy one.

### Layer 3: threading (full T4 grid)

Speedup and efficiency are relative to one thread at the same block count. Pool
times are execution only: the blocks are cut and copied before the timer. The
one-eager-block call has no such step, so a ratio of a pool row to it leaves that
setup cost out.

**`pdsi()`**

| blocks | threads | Python median [min-max] s | speedup | efficiency | Rust median [min-max] s | speedup | efficiency |
|---|---|---|---|---|---|---|---|
| 8 | 1 | 86.95 [86.87-87.44] | 1.00 | 1.00 | 14.96 [14.84-15.15] | 1.00 | 1.00 |
| 8 | 2 | 55.31 [55.00-55.86] | 1.57 | 0.79 | 9.373 [9.074-9.684] | 1.60 | 0.80 |
| 8 | 4 | 53.63 [52.90-53.69] | 1.62 | 0.41 | 8.734 [8.544-9.779] | 1.71 | 0.43 |
| 8 | 8 | 83.45 [83.25-84.58] | 1.04 | 0.13 | 18.22 [17.65-21.29] | 0.82 | 0.10 |
| 64 | 1 | 94.22 [93.58-98.56] | 1.00 | 1.00 | 12.11 [12.09-12.31] | 1.00 | 1.00 |
| 64 | 2 | 140.3 [139.6-140.9] | 0.67 | 0.34 | 7.222 [7.212-7.272] | 1.68 | 0.84 |
| 64 | 4 | 253.7 [250.4-265.6] | 0.37 | 0.09 | 6.321 [5.974-6.425] | 1.92 | 0.48 |
| 64 | 8 | 355.9 [340.0-356.7] | 0.26 | 0.03 | 5.517 [5.355-5.652] | 2.19 | 0.27 |

Splitting into blocks is itself faster than one eager call (Python 119.7 s,
Rust 20.38 s, against the one-thread rows above: 1.3x to 1.4x for Python, 1.4x to
1.7x for Rust). Do not credit that part to threads. Peak resident memory across
the full-grid `pdsi()` rows is 15.3 to 20.2 GiB.

**8 threads slower than 4** (first seen in the nClimGrid section of the RUST-011
report above) reproduces with 8 blocks on both backends (Python 83.45 s against
53.63 s, Rust 18.22 s against 8.734 s). With 64 blocks the Rust penalty goes
away: 8 threads take 13% less time than 4 (5.517 s against 6.321 s, ranges not
overlapping), and the speedup is 2.2x against 1.9x, so more threads gain little.
This fits unequal cores: 8 equal blocks on 8 threads must put some blocks on
Efficiency cores, and the slowest sets the wall clock. Core speed has not been
isolated from memory pressure on this machine, so the size of the penalty is not
attributed. Unequal cores do not explain two other 8-block Rust results: 8 threads
are slower than 1 (18.22 s against 14.96 s), and 4 threads gain almost nothing
over 2 (8.734 s against 9.373 s, overlapping ranges). Their cause was not
measured. Two Rust Palmer kernels
(`palmer_k_prime` and `palmer_raw_zindex`) keep the interpreter lock, so part of
every pooled Rust call is serial; its share was not measured. Before timing, each
pooled sample runs a warm-up call through the pool; on the Rust backend it also
checks that a call through the pool reaches the Rust kernels. Python behaves
differently: with 64
blocks every added thread makes it slower. Interpreter lock contention between
many small array operations is the likely cause; it was not measured.

**`scpdsi()`**, one call per cell, Rust kernels, 64 blocks:

| threads | median [min-max] s | speedup | efficiency |
|---|---|---|---|
| 1 | 83.64 [83.23-84.64] | 1.00 | 1.00 |
| 2 | 97.14 [96.46-98.11] | 0.86 | 0.43 |
| 4 | 127.9 [127.1-128.2] | 0.65 | 0.16 |
| 8 | 144.4 [139.8-144.7] | 0.58 | 0.07 |

Every added thread makes it slower. On the subset, the Rust water balance and
recursion are 0.052 s of the 0.196 s loop, so most of a call is outside those two
stages; interpreter lock contention is the likely cause and was not measured.
With this AWC stand-in 333 of the 469,758 cells cannot be calibrated and stay
NaN, the same count in every sample. Process pools were not timed here; see
`docs/research/reference-papers/gridded-scpdsi-prototype.md` (REFIMPL-36). Peak
resident memory is 15.0 GiB in every row.

The Python path was not run on the full grid. As an estimate, not a measurement:
the subset's per-cell Python loop (19.73 s for 1024 cells) scaled linearly to
469,758 cells is about 9,050 s, or 2.5 h, in one thread. It assumes the 1024
cells are representative of the grid and that cost per cell does not change with
scale.

### Other implementations (344 divisions, one thread, identical PET)

| implementation | index | median [min-max] s | water balance s | recursion s | start-up s (separate) | peak RSS MiB |
|---|---|---|---|---|---|---|
| NCEI `pdi.f`, double precision, `-O0` | `pdsi` | 1.45 [1.35-1.61] | not separable | not separable | included | 3 |
| `JonKing93/pdsi`, GNU Octave 9.2.0 | `pdsi` | 112.9 [111.7-162.8] | 45.7 | 66.8 | 0.288 | 110 |
| `Sibada/scPDSI` 0.1.3 | `pdsi` | 0.220 [0.203-0.267] | not separable | not separable | 0.117 | 342 |
| `Sibada/scPDSI` 0.1.3 | `scpdsi` | 0.745 [0.683-1.02] | not separable | not separable | 0.117 | 350 |
| `ktripa/scpdsi-tools` | `scpdsi` | 6.52 [6.38-13.1] | 0.272 | 5.86 | 0.148 | 107 |
| climate_indices, Python loop | `pdsi` | 42.96 [42.44-72.89] | 10.5 | 30.9 | 0.767 | 218 |
| climate_indices, Python block | `pdsi` | 1.389 [1.341-3.228] | 0.0399 | 1.34 | 0.767 | 295 |
| climate_indices, Rust loop | `pdsi` | 0.0461 [0.0449-0.0996] | 0.00635 | 0.0108 | 0.767 | 219 |
| climate_indices, Rust block | `pdsi` | 0.0268 [0.0254-0.0405] | 0.0121 | 0.00961 | 0.767 | 253 |
| climate_indices, Python loop | `scpdsi` | 18.89 [17.88-32.08] | 10.8 | 5.55 | 0.767 | 218 |
| climate_indices, Rust loop | `scpdsi` | 0.0983 [0.0978-0.104] | 0.00630 | 0.0295 | 0.767 | 219 |

Read each row with these limits:

- `pdi.f` is a whole program: its figure includes process start and text input
  and output, which every other row excludes. It is also built without
  optimization (`-O0`), as the equivalence recipe builds it, so it is not the
  speed the program could reach.
- `JonKing93/pdsi` runs in a linux/amd64 container under emulation, because no
  arm64 image is published. Its time says nothing about Octave or MATLAB on
  native hardware.
- `Sibada/scPDSI` and `pdi.f` expose no boundary between water balance and
  recursion without changing their code.
- Rows labelled `pdsi` do not all compute the same recursion: the lineages
  differ, and so do their outputs.
- Start-up rows only load the runtime and package. They carry no throughput, and
  the Octave one no memory figure, since only the Docker client could be measured.
  They are also the noisiest start-up rows here: the `climate_indices` start-up ranges from
  0.52 s to 1.12 s over its five samples, the first being the slowest.

### Limits

- One machine and one operating system; no other platform was timed. Rerunning
  from a fresh machine belongs to the reproducibility package (#1641).
- Full-grid `scpdsi()` was not run on the Python path (an extrapolated estimate is
  given with its table), and no process pool was timed.
- External implementations were timed on the divisions only, by the scope of
  #1637.
- Of the fairness rules listed for REFIMPL-23 (#1625), these were applied:
  warm-up excluded, thread settings stated, five runs with median and best,
  hardware and versions recorded, and an equivalence check before a timing
  counts. Method is not matched across the two Palmer lineages, and nothing here
  compiles just in time or uses Dask.

## Left-censored GEV and GLO fits (#1787)

`lmoments.fit_censored` dispatches `"gev"` and `"glo"` fits of a plain float64 ndarray to the
`fit_censored` kernel. It solves the same shape equation as the Python fit, one column at a time,
and columns that share a censored share reuse its constants and bridge coefficients. The snippet
runs the dispatched call on both backends, asserts that the kernel ran and that the fits agree at
the documented tolerance (see `Censored GEV and GLO fits` in `crates/climate-indices/NUMERICS.md`),
and times them. Build the extension first and keep the machine quiet; the Rust call includes the
binding's copy of the block.

```bash
uv run maturin develop --release
uv run python - <<'PY'
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("benchmarks").resolve()))
from rust_vs_python import measure_backends, native_policy
from climate_indices import lmoments
from tests import conftest

block = np.random.default_rng(1787).gamma(2.0, 3.0, size=(40, 100_000))
with native_policy(), pytest.MonkeyPatch.context() as patch:
    for threshold in (-10.0, 2.0, 5.0):  # 0%, about 14%, and about 50% of the values censored
        for distribution in ("gev", "glo"):
            run = lambda: lmoments.fit_censored(block, threshold, distribution)
            rust, python, calls = conftest.rust_and_python(patch, lmoments, run)
            assert calls == {"fit_censored"}
            for ours, wanted in zip(rust, python, strict=True):
                np.testing.assert_allclose(ours, wanted, rtol=1e-8, atol=1e-9, equal_nan=True)
            patch.undo()
            rust_seconds, python_seconds = measure_backends(run, run, repeats=5)
            print(f"{distribution} threshold={threshold:5.1f} python={python_seconds * 1e3:7.1f} ms "
                  f"rust={rust_seconds * 1e3:7.1f} ms speedup={python_seconds / rust_seconds:.2f}x")
PY
```

Measured on an Apple silicon laptop in a release build, 100,000 cells of 40 values drawn from
`gamma(2.0, 3.0)`, best of five interleaved runs. The machine was shared at the time, so the
figures are CPU time of the dispatched call, which equalled wall time on each run; a rerun on a
quiet machine prints wall-clock figures.

| Distribution | Threshold | Censored | Python (ms) | Rust (ms) | Speedup |
| --- | --- | --- | --- | --- | --- |
| GEV | -10.0 | 0% | 240.0 | 102.8 | 2.34x |
| GEV | 2.0 | 14% | 773.1 | 770.8 | 1.00x |
| GEV | 5.0 | 50% | 917.0 | 905.3 | 1.01x |
| GLO | -10.0 | 0% | 198.3 | 68.0 | 2.92x |
| GLO | 2.0 | 14% | 756.4 | 289.1 | 2.62x |
| GLO | 5.0 | 50% | 1036.2 | 374.0 | 2.77x |

The GLO fit gains at every censoring level; the GEV fit gains only with nothing censored. Each
root iteration evaluates three incomplete integrals: `gammainc` for
the GEV fit and `betaincc` for the GLO fit. A rough check of the crate's `igam` found it no faster
than `scipy.special.gammainc` (1,000,000 calls through the `gamma_probabilities` kernel, which adds
a little overhead of its own, took 111 ms against 79 ms), so the GEV port removes NumPy overhead and
little else. That is the whole gain with nothing censored. The reason the GLO fit gains more was
not isolated. A per-share table of sub-brackets gained about 15% on the censored GEV fit and was
left out, because it made a column's iterates depend on how many columns with the same share
preceded it.

## Beta port (#1432)

`_distributions/beta.py` dispatches the method-of-moments fit and the CDF behind
`standardized_index(..., Distribution.beta)` to `beta::beta_parameters` and `beta::beta_cdf_block`.
The CDF is the crate's Cephes `incbet`, not SciPy's Boost `ibeta`; the two agree to `1e-10`
(see `Beta CDF` in `crates/climate-indices/NUMERICS.md`). The port adds the beta kernels to
the Rust crate. These measurements use the all-ignore NumPy error policy. The default policy
keeps the Python path. The snippet checks parity and times both backends. Build the extension
first. Run the benchmark on an idle machine.

```bash
uv run maturin develop --release
uv run python - <<'PY'
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("benchmarks").resolve()))
from rust_vs_python import measure_backends, native_policy
from climate_indices import compute
from climate_indices.drought import indices
from tests import conftest

rng = np.random.default_rng(1432)
args = (1, indices.Distribution.beta, 1950, 1951, 2009, compute.Periodicity.monthly)
with native_policy(), pytest.MonkeyPatch.context() as patch:
    for cells in (1, 64, 4096):
        # 60 years of monthly bounded values with 5% exact zeros, as (time, cells, 1)
        values = rng.beta(2.0, 3.0, size=(60 * 12, cells, 1))
        values[rng.random(values.shape) < 0.05] = 0.0
        run = lambda: indices.standardized_index(values, *args, aggregation="mean", spatial_time_major=True)
        rust, python, calls = conftest.rust_and_python(patch, compute, run)
        assert {"beta_cdf", "beta_parameters"} <= calls
        np.testing.assert_allclose(rust, python, rtol=1e-10, atol=1e-10, equal_nan=True)
        patch.undo()
        rust_seconds, python_seconds = measure_backends(run, run, repeats=5)
        print(f"cells={cells:5d} python={python_seconds * 1e3:8.2f} ms rust={rust_seconds * 1e3:8.2f} ms "
              f"speedup={python_seconds / rust_seconds:.2f}x")

    values = np.full((60, 12, 64), 0.9999)
    alpha, beta = np.full((12, 64), 1000.0), np.full((12, 64), 0.05)
    zero = np.zeros((12, 64))
    run = lambda: compute.transform_fitted_beta(
        values, 1950, 1950, 2009, compute.Periodicity.monthly, alpha, beta, zero, zero
    )
    rust, python, calls = conftest.rust_and_python(patch, compute, run)
    assert "beta_cdf" in calls
    np.testing.assert_allclose(rust, python, rtol=1e-10, atol=1e-10, equal_nan=True)
    patch.undo()
    rust_seconds, python_seconds = measure_backends(run, run, repeats=5)
    print(f"corner: python={python_seconds * 1e3:.2f} ms rust={rust_seconds * 1e3:.2f} ms")
PY
```

These release-build results are from a shared Apple M5 machine. Each figure is the best of
five interleaved runs. The first three rows fit and transform 60 years of monthly values
with 5% exact zeros and a Timescale of 1. The last row supplies the shapes directly and
puts every value in a region where the Rust continued fraction needs many terms.

| Case | Python (ms) | Rust (ms) |
| --- | --- | --- |
| 1 cell | 0.43 | 0.31 |
| 64 cells | 8.76 | 3.76 |
| 4,096 cells | 544.84 | 253.43 |
| 64 cells, supplied shapes (1,000, 0.05) | 5.10 | 129.19 |

The native path was about 2.2 times faster in the 4,096-cell case and about 25 times
slower in the supplied-shape case. The Rust and Python timings include their respective
inverse normal functions and Python's boundary mass mixing. These are whole-call timings;
they do not predict performance for other inputs. For the Rust kernels alone, run
`cargo bench -p climate-indices --bench kernels -- beta`.

## Censored L-moments and zero-inflated helpers (#1866)

`lmoments.samlmu_censored`, `lmoments.fit_zero_inflated` and `lmoments.cdf_zero_inflated` dispatch to
the `samlmu_censored`, `zero_inflated_parameters` and `zero_inflated_cdf` kernels for a plain float64
ndarray, as `fit_censored` does (#1787). The snippet runs each public helper with `lmoments._native` on and
off, asserts that the kernel ran and that the results agree at the parity tolerance, and times both. The
Rust call includes the binding's copy of its inputs. Build the extension first and keep the machine quiet.

```bash
uv run maturin develop --release
uv run python - <<'PY'
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("benchmarks").resolve()))
from rust_vs_python import measure_backends, native_policy
from climate_indices import lmoments
from tests import conftest


def block_of(cells: int) -> np.ndarray:
    rng = np.random.default_rng(1866)
    values = rng.gamma(2.0, 3.0, size=(40, cells))
    return np.where(rng.random(values.shape) < 0.2, 0.0, values)  # about 20% zeros


def runs(block: np.ndarray):
    yield "samlmu_censored", "samlmu_censored", lambda: lmoments.samlmu_censored(block, 5.0)
    for distribution in ("pe3", "gev", "glo"):
        parameters = lmoments.fit_zero_inflated(block, distribution)  # one value per column, as a caller holds them
        yield (
            f"fit_zero_inflated {distribution}",
            "zero_inflated_parameters",
            lambda d=distribution: lmoments.fit_zero_inflated(block, d),
        )
        yield (
            f"cdf_zero_inflated {distribution}",
            "zero_inflated_cdf",
            lambda d=distribution, p=parameters: lmoments.cdf_zero_inflated(block, *p, d),
        )


print("| Cells | Helper | Python (ms) | Rust (ms) | Speedup |")
print("| --- | --- | --- | --- | --- |")
with native_policy(), pytest.MonkeyPatch.context() as patch:
    for cells in (12, 120, 1_200, 12_000, 120_000):
        block = block_of(cells)
        for label, kernel, run in runs(block):
            rust, python, calls = conftest.rust_and_python(patch, lmoments, run)
            assert calls == {kernel}, (label, calls)
            conftest.assert_native_parity(rust, python)
            patch.undo()
            rust_seconds, python_seconds = measure_backends(run, run, repeats=5)
            print(f"| {cells:,} | `{label}` | {python_seconds * 1e3:.3f} | {rust_seconds * 1e3:.3f} "
                  f"| {python_seconds / rust_seconds:.1f}x |", flush=True)
PY
```

Measured on an Apple silicon laptop (10 cores) in a release build, `(40, cells)` blocks of `gamma(2.0, 3.0)`
with about 20% zeros, best of five interleaved runs. The machine was not idle: its load average was 2.7 to 2.9
while the snippet ran, so the smallest blocks, which take microseconds, vary most between runs.

| Cells | Helper | Python (ms) | Rust (ms) | Speedup |
| --- | --- | --- | --- | --- |
| 12 | `samlmu_censored` | 0.106 | 0.009 | 12.0x |
| 12 | `fit_zero_inflated pe3` | 0.783 | 0.017 | 45.8x |
| 12 | `cdf_zero_inflated pe3` | 0.095 | 0.037 | 2.6x |
| 12 | `fit_zero_inflated gev` | 0.201 | 0.007 | 29.3x |
| 12 | `cdf_zero_inflated gev` | 0.034 | 0.017 | 2.0x |
| 12 | `fit_zero_inflated glo` | 0.123 | 0.006 | 20.8x |
| 12 | `cdf_zero_inflated glo` | 0.031 | 0.016 | 2.0x |
| 120 | `samlmu_censored` | 0.151 | 0.033 | 4.5x |
| 120 | `fit_zero_inflated pe3` | 1.408 | 0.139 | 10.1x |
| 120 | `cdf_zero_inflated pe3` | 0.414 | 0.331 | 1.3x |
| 120 | `fit_zero_inflated gev` | 0.305 | 0.038 | 8.1x |
| 120 | `cdf_zero_inflated gev` | 0.091 | 0.063 | 1.4x |
| 120 | `fit_zero_inflated glo` | 0.182 | 0.026 | 6.9x |
| 120 | `cdf_zero_inflated glo` | 0.085 | 0.041 | 2.1x |
| 1,200 | `samlmu_censored` | 0.621 | 0.306 | 2.0x |
| 1,200 | `fit_zero_inflated pe3` | 5.033 | 1.630 | 3.1x |
| 1,200 | `cdf_zero_inflated pe3` | 3.637 | 3.342 | 1.1x |
| 1,200 | `fit_zero_inflated gev` | 6.257 | 0.429 | 14.6x |
| 1,200 | `cdf_zero_inflated gev` | 0.681 | 0.700 | 1.0x |
| 1,200 | `fit_zero_inflated glo` | 0.716 | 0.272 | 2.6x |
| 1,200 | `cdf_zero_inflated glo` | 0.688 | 0.647 | 1.1x |
| 12,000 | `samlmu_censored` | 5.297 | 3.393 | 1.6x |
| 12,000 | `fit_zero_inflated pe3` | 40.571 | 16.028 | 2.5x |
| 12,000 | `cdf_zero_inflated pe3` | 37.071 | 33.519 | 1.1x |
| 12,000 | `fit_zero_inflated gev` | 53.191 | 4.531 | 11.7x |
| 12,000 | `cdf_zero_inflated gev` | 6.292 | 7.081 | 0.9x |
| 12,000 | `fit_zero_inflated glo` | 6.270 | 3.461 | 1.8x |
| 12,000 | `cdf_zero_inflated glo` | 6.733 | 7.307 | 0.9x |
| 120,000 | `samlmu_censored` | 61.070 | 35.068 | 1.7x |
| 120,000 | `fit_zero_inflated pe3` | 409.932 | 161.285 | 2.5x |
| 120,000 | `cdf_zero_inflated pe3` | 382.539 | 339.075 | 1.1x |
| 120,000 | `fit_zero_inflated gev` | 553.545 | 46.589 | 11.9x |
| 120,000 | `cdf_zero_inflated gev` | 66.107 | 72.887 | 0.9x |
| 120,000 | `fit_zero_inflated glo` | 71.289 | 35.779 | 2.0x |
| 120,000 | `cdf_zero_inflated glo` | 69.406 | 75.073 | 0.9x |

The fits gain at every size, and most on few cells. From 1,200 cells the GEV fit gains most of the three (12 to
15 times): its Python fit runs a vectorized Newton iteration over the whole block until the last column
converges, but the cause of the gap was not isolated. The censored L-moments gain 1.6 to 12 times.

The CDF has no size gate. It gains 2.0 to 2.6 times at 12 cells, 1.3 to 2.1 times at 120 cells and 1.0 to 1.1
times at 1,200 cells.
From 12,000 cells it is 1.1 times faster for Pearson III but 0.9 times for the GEV and GLO, about 10% slower
than NumPy. The binding copies all five inputs before it releases the GIL, which is the likely place that
10% goes; the copy was not timed on its own. A gate on the size would add a constant that depends on the
machine, for a loss that small.

## Native GEV fit (#1864)

`compute.gev_parameters` (and so SPEI with the GEV, and `suitability`) fits every calendar step and
cell in the `gev_parameters` kernel when the native gate allows: a plain float64 block, no value past
`1e100`, and the all-ignore NumPy error policy. The snippet runs `_distributions.gev.fit_parameters`
on both backends, asserts that the kernel ran, that the parameters agree at the library's
`rtol = atol = 1e-10`, and that the failed and attempted fit counts match, and times them. Build the
extension first and keep the machine quiet.

```bash
uv run maturin develop --release
PYTHONPATH="$PWD" uv run python - <<'PY'
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("benchmarks").resolve()))
from rust_vs_python import measure_backends, native_policy
from climate_indices import compute
from climate_indices._distributions import gev
from tests import conftest

rng = np.random.default_rng(1864)
# skewed and partly negative, like a P - PET series: 40 years, 12 calendar steps, 1,000 cells
block = rng.gamma(3.0, 20.0, size=(40, 12, 1000)) - 40.0
for label, calibration, repeats in (("40 x 12 x 1000 block", block, 7), ("one monthly series", block[:, :, 0], 50)):
    with native_policy(), pytest.MonkeyPatch.context() as patch:
        run = lambda: gev.fit_parameters(calibration, 12)
        rust, python, calls = conftest.rust_and_python(patch, compute, run)
        assert calls == {"gev_parameters"}
        for ours, wanted in zip(rust[:3], python[:3], strict=True):
            np.testing.assert_allclose(ours, wanted, rtol=1e-10, atol=1e-10)
        assert rust[3:] == python[3:]  # the failed and attempted fit counts
        patch.undo()
        rust_seconds, python_seconds = measure_backends(run, run, repeats=repeats)
        print(f"{label:<22} python={python_seconds * 1e3:8.3f} ms rust={rust_seconds * 1e3:8.3f} ms "
              f"speedup={python_seconds / rust_seconds:.1f}x")
PY
```

Measured on an Apple silicon laptop in a release build, best of seven (the block) or fifty (one
series) interleaved runs. The machine was shared and its load average was about 17, so the figures
moved between runs; four runs of the snippet gave:

| Case | Python (ms) | Rust (ms) | Speedup |
| --- | --- | --- | --- |
| 40 years x 12 steps x 1,000 cells | 98 to 155 | 5.5 to 8.0 | 17x to 21x |
| one monthly series (12 fits) | 2.1 | 0.014 to 0.016 | 130x to 155x |

An earlier, quieter run of a separate script gave 78 ms against 5.8 ms (13x) for the block. The kernel
alone (`native.gev_parameters` on the same 12,000 columns) took 5.4 to 5.6 ms, so the binding and the
reshape add little. A single series gains most because the Python path is a loop of twelve
`lmoments.fit_gev` calls, each with its own NumPy setup.

**The CDF stays NumPy.** A prototype `gev_cdf_block` kernel, written like `loglogistic_cdf_block` and
not kept in the tree, was *slower* than `_distributions.gev.cdf`: 8.5 to 8.6 ms against 5.0 ms on the
same (40, 12, 1000) block (three runs of the dispatched kernel, one of NumPy), and 20 us against 10 us
on a (40, 12) block. The kernel alone took the same 8.6 ms, so the cost is not dispatch overhead. The
likely reason is that NumPy's vectorised `log1p` and `exp` beat the scalar libm calls the kernel makes;
the formula is three transcendental calls per value, and that was not isolated further.
`_distributions.gev.cdf` therefore has no dispatcher, and `spei_gev` in `tests/parity_registry.py`
lists no CDF kernel. A faster kernel would need vectorised `log1p` and `exp` of its own, a
larger change than this fit.

## Native inverse normal for Pearson III, log-logistic and GEV (#1833)

These three fits now use the `norm_ppf` kernel for the last step, as gamma and beta already did. The snippet
times SPEI on a 40-year, 38 x 87 monthly grid with and without that one kernel, so both runs use the same
build and every other native kernel. It counts the inverse-normal calls, which shows the kernel was reached,
and asserts that the outputs agree at `rtol = atol = 1e-10`. Build the extension first and keep the machine quiet.

```bash
uv run maturin develop --release
PYTHONPATH="$PWD" uv run python - <<'PY'
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("benchmarks").resolve()))
from rust_vs_python import native_policy

from climate_indices import compute
from climate_indices.drought import indices

logging.getLogger("climate_indices").setLevel(logging.WARNING)
native = compute._native


class WithoutNormPpf:
    """The extension as these three fits used it before #1833: the inverse normal stays SciPy."""

    def __getattr__(self, name):
        if name == "norm_ppf":
            raise AttributeError(name)
        return getattr(native, name)


class CountingNormPpf:
    """The extension with a count of inverse-normal calls, so the run proves the kernel was reached."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def __getattr__(self, name):
        if name == "norm_ppf":

            def counted(values):
                self.calls += 1
                return self.inner.norm_ppf(values)

            return counted
        return getattr(self.inner, name)


rng = np.random.default_rng(1833)
# 40 years of monthly values on a 38 x 87 grid
precip = rng.gamma(2.0, 40.0, size=(480, 38, 87))
pet = rng.gamma(4.0, 15.0, size=(480, 38, 87))


def run(distribution, backend):
    compute._native = backend
    try:
        return indices.spei(
            precips_mm=precip,
            pet_mm=pet,
            scale=3,
            distribution=distribution,
            periodicity=compute.Periodicity.monthly,
            data_start_year=1981,
            calibration_year_initial=1981,
            calibration_year_final=2020,
            spatial_time_major=True,
        )
    finally:
        compute._native = native


for name in ("loglogistic", "gev", "pearson"):
    distribution = indices.Distribution[name]
    with native_policy():
        counting = CountingNormPpf(native)
        after, before = run(distribution, counting), run(distribution, WithoutNormPpf())
        assert counting.calls > 0, "the inverse-normal kernel was not reached"
        np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-10)
        difference = float(np.nanmax(np.abs(after - before)))
        best = {"before": float("inf"), "after": float("inf")}
        for repeat in range(7):
            for label in ("before", "after") if repeat % 2 else ("after", "before"):
                backend = native if label == "after" else WithoutNormPpf()
                start = time.perf_counter()
                run(distribution, backend)
                best[label] = min(best[label], time.perf_counter() - start)
    print(
        f"{name:<12} SciPy={best['before'] * 1e3:8.1f} ms norm_ppf={best['after'] * 1e3:8.1f} ms "
        f"speedup={best['before'] / best['after']:.2f}x max|diff|={difference:.1e}",
        flush=True,
    )
PY
```

Measured on an Apple silicon laptop (10 cores, load average 4 to 7) in a release build, best of seven
interleaved runs, over three runs of the snippet:

| SPEI distribution | SciPy inverse normal (ms) | `norm_ppf` (ms) | Speedup |
| --- | --- | --- | --- |
| log-logistic | 58.9 to 59.3 | 49.2 to 49.5 | 1.19x to 1.21x |
| GEV | 56.4 to 56.8 | 46.9 to 47.3 | 1.20x to 1.21x |
| Pearson III | 420 to 424 | 411 to 414 | 1.02x to 1.03x |

The largest difference in any run was 2.2e-16.
