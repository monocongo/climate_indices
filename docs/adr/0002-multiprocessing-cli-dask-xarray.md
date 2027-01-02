# Multiprocessing for the CLI, Dask for the xarray API

## Status

Amended: the `__spi__.py` entry point this record originally named was removed
in 3.0.0 (`84b35215`, #957; see
[the API changes record](../deprecations/api-changes.md)), leaving
`__main__.py` as the whole CLI path. The decision — multiprocessing for the CLI,
Dask for the xarray API — is unchanged.

Amended: the command line no longer uses worker processes only. `spi`, `spei`,
`pnp`, `pet`, and `palmers` still compute over shared-memory arrays in worker
processes, or in the command's own process when it runs with one. The indices
added to the command line later call the xarray API of the `fire`, `flood`, and
`energy` packages and compute through Dask: `kbdi` (#894); `pe`, `edi`,
`flood_index`, and `api` (#1150); and `hdd`, `cdd`, `edd`, `wind_profile`,
`srepi`, `demand_index`, and `srli` (#1401). Dask runs them on threads unless the
user configures another scheduler. Dask is a required dependency of the package,
and the command line imports it, so sparing CLI-only users a Dask dependency is
no longer a reason for the split. The xarray API itself still neither imports nor
configures Dask. The original decision and its reasoning remain below; what they
say about the CLI now applies only to the five shared-memory indices.

The CLI (`__main__.py`) parallelizes gridded NetCDF processing with Python's `multiprocessing.Pool` and shared-memory arrays, splitting work across lat/lon; the xarray API instead delegates to Dask (via `xr.apply_ufunc(..., dask="parallelized")`) when given a Dask-backed array, without importing `dask` directly. We use different mechanisms per layer rather than standardizing on one: multiprocessing keeps the CLI's memory usage predictable and avoids requiring a Dask dependency for CLI-only users, while Dask gives the xarray workflow lazy evaluation and integrates naturally with the rest of the xarray/Dask ecosystem that those users are already in.

## Consequences

Parallelization logic is duplicated across the two layers and must be reasoned about separately — a performance fix to one does not carry over to the other.
