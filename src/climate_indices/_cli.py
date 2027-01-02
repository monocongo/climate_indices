"""Shared helpers for the climate_indices command-line interface."""

import argparse
from collections.abc import Callable
from typing import Any

import dask
import xarray as xr
from dask.system import CPU_COUNT

from climate_indices import compute

_DEFAULT_SCALES_HELP = (
    "Timestep scales over which the PNP, SPI, SPEI, and standardized energy index values are to be computed"
)

# the periodicities the CLI accepts; only the standardized energy indices accept
# hourly, whose xarray adapters plan and restore the hourly calendar themselves
CLI_PERIODICITIES = (compute.Periodicity.monthly, compute.Periodicity.daily, compute.Periodicity.hourly)

# Dask array chunk budget the CLI applies when chunk shapes are left to Dask
# ("auto"); a budget the caller configured is honored rather than overwritten
DEFAULT_ARRAY_CHUNK_SIZE = "100 MB"

# the array.chunk-size Dask ships in its own configuration
_DASK_ARRAY_CHUNK_SIZE_DEFAULT = dask.config.defaults[0]["array"]["chunk-size"]


def _open_with_default_chunks(
    opener: Callable[..., xr.Dataset],
    *args: Any,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Open a dataset with the default Dask array chunk size applied.

    Only the open call runs under the configured chunk size, since Dask resolves
    ``"auto"`` chunk shapes as the array is created; the caller's own dask
    configuration is restored once the dataset and its chunk layout exist. A
    caller-configured ``array.chunk-size`` — an environment variable, a dask
    configuration file, or ``dask.config.set()`` — is left in place instead of
    being overwritten by the default.

    Args:
        opener: dataset opener, e.g. ``xarray.open_dataset`` or
            ``xarray.open_mfdataset``.
        *args: positional arguments forwarded to the opener.
        **kwargs: keyword arguments forwarded to the opener.

    Returns:
        The dataset returned by the opener.
    """
    if dask.config.get("array.chunk-size") != _DASK_ARRAY_CHUNK_SIZE_DEFAULT:
        return opener(*args, **kwargs)

    with dask.config.set({"array.chunk-size": DEFAULT_ARRAY_CHUNK_SIZE}):
        return opener(*args, **kwargs)


def _worker_count(option: str, cpus: int) -> int:
    """
    Return the number of workers a ``--multiprocessing`` value stands for.

    Args:
        option: ``"single"``, ``"all_but_one"``, or ``"all"``.
        cpus: number of CPUs available.

    Returns:
        The worker count, at least one: a one-CPU host's all-but-one count is zero.
    """
    if option == "single":
        return 1
    return cpus if option == "all" else max(1, cpus - 1)


def _dask_workers(option: str) -> dask.config.set:
    """
    Apply a ``--multiprocessing`` value to the indices that compute through Dask.

    ``"single"`` and ``"all"`` override a worker count the caller configured. The
    default, ``"all_but_one"``, leaves it in place, since argparse does not record
    whether the option was typed. CPUs are counted as Dask counts them, which
    respects CPU affinity and container limits; ``multiprocessing.cpu_count()``
    does not.

    Args:
        option: ``"single"``, ``"all_but_one"``, or ``"all"``.

    Returns:
        A context manager that restores the caller's Dask configuration on exit.
    """
    if option == "all_but_one" and dask.config.get("num_workers", None) is not None:
        return dask.config.set({})
    return dask.config.set(num_workers=_worker_count(option, CPU_COUNT))


def _add_common_spi_arguments(
    parser: argparse.ArgumentParser,
    scales_help: str = _DEFAULT_SCALES_HELP,
) -> None:
    """
    Register the climate_indices CLI's common arguments.

    Args:
        parser: parser to which the arguments are added.
        scales_help: help text for the ``--scales`` argument.
    """

    parser.add_argument(
        "--periodicity",
        help="Process input as monthly, daily, or hourly values (hourly for srepi, demand_index, and srli only)",
        choices=CLI_PERIODICITIES,
        type=compute.Periodicity.from_string,
        required=True,
    )
    parser.add_argument(
        "--scales",
        help=scales_help,
        type=int,
        nargs="*",
    )
    parser.add_argument(
        "--output_scale",
        help=(
            "Scale the standardized SPI/SPEI output: 'normal' (default) is the "
            "standard-normal z-score, 'probability' the fitted cumulative probability "
            "in [0, 1], and 'bounded' its 2p - 1 mapping in [-1, 1]"
        ),
        choices=list(compute.OUTPUT_SCALES),
        default=None,
    )
    parser.add_argument(
        "--calibration_start_year",
        help="Initial year of the calibration period",
        type=int,
    )
    parser.add_argument("--calibration_end_year", help="Final year of calibration period", type=int)
    parser.add_argument(
        "--calibration_year_initial",
        dest="calibration_start_year",
        help="Alias for --calibration_start_year",
        type=int,
    )
    parser.add_argument(
        "--calibration_year_final",
        dest="calibration_end_year",
        help="Alias for --calibration_end_year",
        type=int,
    )
    parser.add_argument(
        "--netcdf_precip",
        help="Precipitation NetCDF file to be used as input for indices computations",
    )
    parser.add_argument(
        "--var_name_precip",
        help="Precipitation variable name used in the precipitation NetCDF file",
    )
    parser.add_argument(
        "--output_file_base",
        help="Base output file path and name for the resulting output files",
        required=True,
    )
    parser.add_argument(
        "--multiprocessing",
        help="options for multiprocessing -- single core, all cores but one "
        "(keeps a configured Dask worker count), or all cores",
        choices=["single", "all_but_one", "all"],
        required=False,
        default="all_but_one",
    )
