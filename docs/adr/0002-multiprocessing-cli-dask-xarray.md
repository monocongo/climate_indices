# Multiprocessing for the CLI, Dask for the xarray API

## Status

Amended: the `__spi__.py` entry point this record originally named was removed
in 3.0.0 (`84b35215`, #957; see
[the API changes record](../deprecations/api-changes.md)), leaving
`__main__.py` as the whole CLI path.

Amended: the text below described the CLI as using multiprocessing only. The
indices added to the command line later call the xarray API and compute through
Dask: `kbdi` (#894); `pe`, `edi`, `flood_index`, and `api` (#1150); and `hdd`,
`cdd`, `edd`, `wind_profile`, `srepi`, `demand_index`, and `srli` (#1401). The
text also gave a second reason for multiprocessing: that CLI-only users would not
need Dask. That was never accurate, because `pyproject.toml` lists Dask as a
required dependency. The decision stands for the shared-memory indices and for
the xarray API.

Amended for [#2093](https://github.com/monocongo/climate_indices/issues/2093):
the CLI starts its worker processes with `concurrent.futures.ProcessPoolExecutor`
instead of `multiprocessing.Pool`. `Pool` loses the task of a worker that dies and
waits for it forever; the executor raises `BrokenProcessPool`. The shared-memory
arrays, the split into chunks and the decision are unchanged.

The CLI (`__main__.py`) computes `spi`, `spei`, `pnp`, `pet`, and `palmers` over shared-memory arrays, splitting gridded NetCDF work across latitude for the worker processes of a `ProcessPoolExecutor`. With one process it uses no pool. Its other indices call the xarray API. The xarray API instead delegates to Dask (via `xr.apply_ufunc(..., dask="parallelized")`) when given a Dask-backed array, without importing `dask` directly. We use different mechanisms rather than standardizing on one: multiprocessing keeps the memory usage of the CLI's shared-memory indices predictable, while Dask gives the xarray workflow lazy evaluation and integrates naturally with the rest of the xarray/Dask ecosystem that those users are already in.

## Consequences

Parallelization logic is duplicated across the CLI's shared-memory path and the Dask path and must be reasoned about separately — a performance fix to one does not carry over to the other.
