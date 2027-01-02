# Multiprocessing for the CLI, Dask for the xarray API

## Status

Amended: the `__spi__.py` entry point this record originally named was removed
in 3.0.0 (`84b35215`, #957; see
[the API changes record](../deprecations/api-changes.md)), leaving
`__main__.py` as the whole CLI path. The decision — multiprocessing for the CLI,
Dask for the xarray API — is unchanged.

Amended for [#2093](https://github.com/monocongo/climate_indices/issues/2093):
the CLI starts its worker processes with `concurrent.futures.ProcessPoolExecutor`
instead of `multiprocessing.Pool`. `Pool` loses the task of a worker that dies and
waits for it forever; the executor raises `BrokenProcessPool`. The shared-memory
arrays, the split into chunks and the decision are unchanged.

The CLI (`__main__.py`) parallelizes gridded NetCDF processing with a pool of Python worker processes and shared-memory arrays, splitting work across lat/lon; the xarray API instead delegates to Dask (via `xr.apply_ufunc(..., dask="parallelized")`) when given a Dask-backed array, without importing `dask` directly. We use different mechanisms per layer rather than standardizing on one: multiprocessing keeps the CLI's memory usage predictable and avoids requiring a Dask dependency for CLI-only users, while Dask gives the xarray workflow lazy evaluation and integrates naturally with the rest of the xarray/Dask ecosystem that those users are already in.

## Consequences

Parallelization logic is duplicated across the two layers and must be reasoned about separately — a performance fix to one does not carry over to the other.
