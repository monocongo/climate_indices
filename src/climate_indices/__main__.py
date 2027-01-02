"""Command-line interface for climate indices processing"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any, Literal, cast

import numpy as np
import xarray as xr

from climate_indices import compute, energy, fire, flood, provenance, utils
from climate_indices._cli import (
    _add_common_spi_arguments,
    _dask_workers,
    _open_with_default_chunks,
    _worker_count,
)
from climate_indices._cli_output import build_index_attrs, hdf5_engine, write_netcdf_atomic
from climate_indices._cli_transport import (
    LATITUDE_ARRAY_KEY,
    PALMER_RESULT_KEYS,
    RESULT_ARRAY_KEY,
    Transport,
    WorkItem,
    accepted_dimensions,
    canonical_dimensions,
    run_along_axis,
    run_along_axis_double,
    run_palmers,
    transport_dimensions,
)
from climate_indices._units import _convert_precipitation_units, _convert_temperature_units
from climate_indices.cf_metadata_registry import _spi_zero_handling_attributes, output_scale_key
from climate_indices.drought import indices, palmer
from climate_indices.exceptions import ConvergenceError, InsufficientDataError
from climate_indices.logging_config import configure_logging
from climate_indices.validation import DatasetLayout, detect_dataset_layout, expected_dimensions
from climate_indices.xarray_adapter import _report_effective_calibration_years

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _InputContext:
    """
    A precipitation or temperature input's validated dimensions, used to check
    the companion inputs against it.

    Built from precipitation for every index but ``pet``, which is computed
    from temperature alone; only that route leaves ``latitudes``,
    ``longitudes``, and ``divisions`` unset, since temperature alone carries
    no coordinate data to compare companion inputs against.
    """

    input_type: DatasetLayout
    dimensions: tuple[Hashable, ...]
    times: np.ndarray
    latitudes: np.ndarray | None = None
    longitudes: np.ndarray | None = None
    divisions: np.ndarray | None = None


@dataclass
class _IndexRequest:
    """
    One index computation's inputs and output settings.

    Replaces the untyped dictionary the CLI used to rebuild at every call site:
    the fields a given index does not use stay ``None``, and the dataclass is
    mutable only because the inputs' start year is known once they are opened.
    """

    index: str
    output_file_base: str
    input_type: DatasetLayout
    periodicity: compute.Periodicity
    chunksizes: str
    netcdf_precip: str | None = None
    var_name_precip: str | None = None
    netcdf_temp: str | None = None
    var_name_temp: str | None = None
    netcdf_pet: str | None = None
    var_name_pet: str | None = None
    netcdf_pe: str | None = None
    var_name_pe: str | None = None
    netcdf_awc: str | None = None
    var_name_awc: str | None = None
    netcdf_wind: str | None = None
    var_name_wind: str | None = None
    netcdf_values: str | None = None
    var_name_values: str | None = None
    scale: int | None = None
    distribution: indices.Distribution | None = None
    # the output convention for the standardized indices; "normal" unless a
    # non-default --output_scale was given
    output_scale: str = "normal"
    zero_handling: compute.ZeroHandling = "classic"
    # write the outputs packed (int16 where they fit, else float32), per --pack
    pack_output: bool = False
    calibration_start_year: int | None = None
    calibration_end_year: int | None = None
    # the initial year of the inputs, read from them as the computation starts
    data_start_year: int | None = None

    @classmethod
    def from_arguments(
        cls,
        arguments: argparse.Namespace,
        *,
        index: str,
        input_type: DatasetLayout,
        scale: int | None = None,
        distribution: indices.Distribution | None = None,
    ) -> _IndexRequest:
        """
        Build a request for one index from the parsed command line arguments.

        param arguments: the parsed command line arguments
        param index: the index to compute, which may be a member of the
            ``--index`` value rather than the value itself
        param input_type: the input type determined by argument validation
        param scale: the time scale to compute, for a scaled index
        param distribution: the distribution to fit, for a fitted index
        return: the request those arguments describe
        """
        inputs = {name: getattr(arguments, name) for name in _registry_for(index).input_paths}
        return cls(
            index=index,
            output_file_base=arguments.output_file_base,
            input_type=input_type,
            periodicity=arguments.periodicity,
            chunksizes=arguments.chunksizes,
            netcdf_precip=inputs.get("netcdf_precip"),
            var_name_precip=inputs.get("var_name_precip"),
            netcdf_temp=inputs.get("netcdf_temp"),
            var_name_temp=inputs.get("var_name_temp"),
            netcdf_pet=inputs.get("netcdf_pet"),
            var_name_pet=inputs.get("var_name_pet"),
            netcdf_pe=inputs.get("netcdf_pe"),
            var_name_pe=inputs.get("var_name_pe"),
            netcdf_awc=inputs.get("netcdf_awc"),
            var_name_awc=inputs.get("var_name_awc"),
            netcdf_wind=inputs.get("netcdf_wind"),
            var_name_wind=inputs.get("var_name_wind"),
            netcdf_values=inputs.get("netcdf_values"),
            var_name_values=inputs.get("var_name_values"),
            calibration_start_year=arguments.calibration_start_year,
            calibration_end_year=arguments.calibration_end_year,
            scale=scale,
            distribution=distribution,
            output_scale=getattr(arguments, "output_scale", None) or "normal",
            zero_handling=getattr(arguments, "zero_handling", "classic"),
            pack_output=getattr(arguments, "pack_output", False),
        )


@dataclass(frozen=True)
class _ComputeContext:
    """The opened inputs and output settings a registration's compute and write steps share."""

    request: _IndexRequest
    dataset: xr.Dataset
    output_dims: tuple[Hashable, ...]
    output_shape: tuple[int, ...]
    output_encodings: dict[str, Any] | None
    output_engine: Literal["h5netcdf", "netcdf4"] | None
    arguments: dict[str, Any]
    # the shared-array transport for this CLI invocation
    transport: Transport
    # inputs a registration prepared alongside the request, e.g. Palmer's AWC
    prepared: xr.Dataset | None = None
    # the daily 366-day calendar plan shared by input conversion and output restoration
    calendar_plan: utils.CalendarPlan | None = None
    # each input described as opened, by role, before unit normalization rewrote it
    input_records: dict[str, provenance.InputSnapshot] = field(default_factory=dict)

    def output_provenance(self) -> dict[str, Any]:
        """The inputs and effective kernel arguments an output's provenance record names."""
        inputs: dict[str, Any] = dict(self.input_records)
        if self.prepared is not None and self.request.var_name_awc is not None:
            # unit conversion rewrote the AWC values in place, not its attributes
            inputs["awc"] = provenance.label_opened_input(
                self.prepared[self.request.var_name_awc],
                uri=self.request.netcdf_awc,
                opened=self.prepared,
            )
        parameters = dict(self.arguments)
        if self.request.index in ("spi", "spei") and self.request.var_name_precip is not None:
            _report_effective_calibration_years(
                parameters, self.dataset[self.request.var_name_precip], parameters, "time"
            )
        return {"inputs": inputs, "parameters": parameters}


def _validate_precipitation_input(
    args: argparse.Namespace,
    *,
    netcdf_file: str | None = None,
    var_name: str | None = None,
    label: str = "precipitation",
) -> _InputContext:
    """
    Validate the precipitation input and derive the input type from it.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    param netcdf_file: the file to validate in place of ``--netcdf_precip``, for
        an input that carries the precipitation input's dimensions, such as PE
    param var_name: the variable name to validate in place of ``--var_name_precip``
    param label: the input's name in the error messages
    return: the validated input, for comparison against the companion inputs
    raise ValueError: if the input is missing or invalid
    """
    if netcdf_file is None:
        netcdf_file = args.netcdf_precip
        var_name = args.var_name_precip

    # make sure a file was specified
    if netcdf_file is None:
        msg = f"Missing the required {label} file"
        _logger.error(msg)
        raise ValueError(msg)

    # make sure a variable name was specified
    if var_name is None:
        msg = f"Missing {label} variable name"
        _logger.error(msg)
        raise ValueError(msg)

    with xr.open_dataset(netcdf_file) as dataset_precip:
        # make sure we have a valid variable name
        if var_name not in dataset_precip.variables:
            msg = f"Invalid {label} variable name: '{var_name}' does not exist in {label} file '{netcdf_file}'"
            _logger.error(msg)
            raise ValueError(msg)

        # verify that the variable's dimensions are in the expected order
        dimensions = dataset_precip[var_name].dims
        layout = detect_dataset_layout(dimensions, label)

        # get the values of the precipitation coordinate variables,
        # for comparison against those of the other data variables
        latitudes = None
        longitudes = None
        divisions = None
        if layout == DatasetLayout.GRID:
            latitudes = dataset_precip["lat"].values[:]
            longitudes = dataset_precip["lon"].values[:]
        elif layout == DatasetLayout.DIVISIONS:
            divisions = dataset_precip["division"].values[:]
        times = dataset_precip["time"].values[:]

    return _InputContext(
        input_type=layout,
        dimensions=dimensions,
        times=times,
        latitudes=latitudes,
        longitudes=longitudes,
        divisions=divisions,
    )


def _validate_companion_input(
    args: argparse.Namespace,
    *,
    netcdf_file: str | None,
    var_name: str | None,
    label: str,
) -> _InputContext:
    """
    Validate an index's own input series and derive the input type from it.

    The wind-profile and standardized-energy inputs carry the same layouts as a
    precipitation input, so they are validated the same way, under their own
    names.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    param netcdf_file: the input file the index reads
    param var_name: the input's variable name
    param label: the input's name in the error messages
    return: the validated input
    raise ValueError: if the input is missing or invalid
    """
    if netcdf_file is None:
        msg = f"Missing the required {label} file"
        _logger.error(msg)
        raise ValueError(msg)

    return _validate_precipitation_input(args, netcdf_file=netcdf_file, var_name=var_name, label=label)


def _validate_temperature_input(args: argparse.Namespace) -> _InputContext:
    """
    Validate the temperature input and derive the input type from it.

    Only the indices computed from temperature alone -- PET and the energy
    degree days -- take this route; every other index derives its input type
    from precipitation or from its own series.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    return: the validated input
    raise ValueError: if the temperature input is missing or invalid
    """

    # PET and the degree days require a temperature file
    if args.netcdf_temp is None:
        msg = "Missing the required temperature file argument"
        _logger.error(msg)
        raise ValueError(msg)

    # don't allow a daily periodicity (yet, this will be
    # possible once we have Hargreaves or a daily Thornthwaite). The energy
    # degree days are computed per daily time step instead, and reject any
    # other periodicity in their own validator.
    if args.index == "pet" and args.periodicity is not compute.Periodicity.monthly:
        msg = "Invalid periodicity argument for PET: " + f"'{args.periodicity}' -- only 'monthly' is supported"
        _logger.error(msg)
        raise ValueError(msg)

    with xr.open_dataset(args.netcdf_temp) as dataset_temp:
        # make sure we have a valid temperature variable name
        if args.var_name_temp not in dataset_temp.variables:
            msg = (
                f"Invalid temperature variable name: '{args.var_name_temp}'"
                + f" does not exist in temperature file '{args.netcdf_temp}'"
            )
            _logger.error(msg)
            raise ValueError(msg)

        # verify that the temperature variable's dimensions are in the expected order
        dimensions = dataset_temp[args.var_name_temp].dims
        layout = detect_dataset_layout(dimensions, "temperature")

        return _InputContext(
            input_type=layout,
            dimensions=dimensions,
            times=dataset_temp["time"].values[:],
        )


def _validate_pe_or_precipitation_input(args: argparse.Namespace) -> _InputContext:
    """
    Validate the input of an index computed from effective precipitation (PE).

    The index takes either a precomputed PE file, or a precipitation file from
    which PE is computed first. As with a PET file and a temperature file, only
    one may be provided, since there is no way to determine which to use.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    return: the validated input, for comparison against the companion inputs
    raise ValueError: if both inputs are provided, or the input is missing or invalid
    """
    if args.netcdf_pe is None:
        if args.var_name_pe is not None:
            msg = "The --var_name_pe argument requires the --netcdf_pe argument"
            _logger.error(msg)
            raise ValueError(msg)
        return _validate_precipitation_input(args)

    if args.netcdf_precip is not None:
        msg = "Both precipitation and PE files were specified, only one of these should be provided"
        _logger.error(msg)
        raise ValueError(msg)

    return _validate_precipitation_input(
        args,
        netcdf_file=args.netcdf_pe,
        var_name=args.var_name_pe,
        label="effective precipitation",
    )


def _same_cells(reference: np.ndarray, other: np.ndarray) -> bool:
    """
    Tell whether two files' coordinates name the same cells in the same order.

    The files are paired by position, so the coordinates may differ by rounding,
    up to a tenth of the smallest grid spacing, and by nothing more: the default
    relative tolerance of ``np.allclose`` spans whole cells of a very fine grid.

    param reference: the precipitation file's coordinates along one dimension
    param other: the other file's coordinates along that dimension
    return: True if the coordinates differ by no more than rounding
    """
    # a single coordinate has no spacing to measure, and no other cell to be confused with
    rtol = 0.0 if reference.size > 1 else 1e-5
    return reference.shape == other.shape and np.allclose(
        reference, other, rtol=rtol, atol=utils.get_tolerance(reference)
    )


def _validate_matching_input_file(
    context: _InputContext,
    label: str,
    netcdf_file: str,
    var_name: str | None,
) -> None:
    """
    Validate a companion input file against the precipitation input.

    The companion variable must carry the same input type as the precipitation
    variable, and its coordinates and times must match it.

    param context: the validated precipitation input
    param label: the companion variable's label, e.g. "PET" or "temperature"
    param netcdf_file: path of the companion NetCDF file
    param var_name: name of the companion variable within the file
    raise ValueError: if the companion input is invalid or does not match
    """

    # the transport contract rather than the wider layout contract: a companion
    # rides the shared-array transport, which canonicalizes any accepted order to
    # time-last before the kernels index it
    expected = transport_dimensions(context.input_type)

    with xr.open_dataset(netcdf_file) as dataset:
        # make sure we have a valid variable name
        if var_name is None:
            msg = f"Missing {label} variable name"
            _logger.error(msg)
            raise ValueError(msg)
        if var_name not in dataset.variables:
            msg = f"Invalid {label} variable name: '{var_name}' does not exist in {label} file '{netcdf_file}'"
            _logger.error(msg)
            raise ValueError(msg)

        # verify that the variable's dimensions are in the expected order
        dimensions = dataset[var_name].dims
        if dimensions not in expected:
            msg = (
                f"Invalid dimensions of the {label} variable: {dimensions} (expected names and order: {list(expected)})"
            )
            _logger.error(msg)
            raise ValueError(msg)

        # verify that the coordinate variables match with those of the precipitation dataset
        if context.input_type == DatasetLayout.GRID:
            assert context.latitudes is not None
            assert context.longitudes is not None
            if not _same_cells(reference=context.latitudes, other=dataset["lat"].values):
                msg = f"Precipitation and {label} variables contain non-matching latitudes"
                _logger.error(msg)
                raise ValueError(msg)
            if not _same_cells(reference=context.longitudes, other=dataset["lon"].values):
                msg = f"Precipitation and {label} variables contain non-matching longitudes"
                _logger.error(msg)
                raise ValueError(msg)

        elif context.input_type == DatasetLayout.DIVISIONS:
            assert context.divisions is not None
            if not np.array_equal(context.divisions, dataset["division"][:]):
                msg = f"Precipitation and {label} variables contain non-matching division IDs"
                _logger.error(msg)
                raise ValueError(msg)

        # make sure times match
        if not np.array_equal(context.times, dataset["time"][:]):
            msg = f"Precipitation and {label} variables contain non-matching times"
            _logger.error(msg)
            raise ValueError(msg)


def _validate_pet_or_temperature_input(args: argparse.Namespace, context: _InputContext) -> None:
    """
    Validate the PET input, or the temperature input it is computed from.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    param context: the validated precipitation input
    raise ValueError: if neither input is provided, both are provided, or the
        provided input is invalid
    """

    if args.netcdf_temp is None:
        if args.netcdf_pet is None:
            msg = "Missing the required temperature or PET files, neither were provided"
            _logger.error(msg)
            raise ValueError(msg)

        # validate the PET file
        _validate_matching_input_file(context, "PET", args.netcdf_pet, args.var_name_pet)

    elif args.netcdf_pet is not None:
        # we can't have both temperature and PET files specified,
        # no way to determine which to use
        msg = "Both temperature and PET files were specified, only one of these should be provided"
        _logger.error(msg)
        raise ValueError(msg)

    else:
        # temperature-derived PET is Thornthwaite PET, which is defined for
        # monthly means only
        if args.periodicity is not compute.Periodicity.monthly:
            msg = "Invalid periodicity argument for PET: " + f"'{args.periodicity}' -- only 'monthly' is supported"
            _logger.error(msg)
            raise ValueError(msg)

        # validate the temperature file
        _validate_matching_input_file(context, "temperature", args.netcdf_temp, args.var_name_temp)


def _validate_awc_input(args: argparse.Namespace, context: _InputContext) -> None:
    """
    Validate the available water capacity input against the precipitation input.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    param context: the validated precipitation input
    raise ValueError: if the AWC input is missing or invalid
    """

    if args.netcdf_awc is None:
        msg = "Missing the required available water capacity file"
        _logger.error(msg)
        raise ValueError(msg)

    # validate the AWC file
    with xr.open_dataset(args.netcdf_awc) as dataset_awc:
        # make sure we have a valid AWC variable name
        if args.var_name_awc is None:
            msg = "Missing the AWC variable name"
            _logger.error(msg)
            raise ValueError(msg)
        if args.var_name_awc not in dataset_awc.variables:
            msg = (
                f"Invalid AWC variable name: '{args.var_name_awc}' " + f"does not exist in AWC file '{args.netcdf_awc}'"
            )
            _logger.error(msg)
            raise ValueError(msg)

        # verify that the AWC variable's dimensions are in the expected order
        dimensions = dataset_awc[args.var_name_awc].dims
        expected = expected_dimensions(context.input_type, includes_time=False)
        if expected is None:
            # the layout was determined; it simply has no per-location form
            msg = "Available water capacity input requires gridded or US climate division data"
            _logger.error(msg)
            raise ValueError(msg)

        if dimensions not in expected:
            msg = (
                f"Invalid dimensions of the AWC variable: {dimensions} "
                + f"(expected names and order: {list(expected)})"
            )
            _logger.error(msg)
            raise ValueError(msg)

        # verify that the coordinate variables match with those of the precipitation dataset
        if context.input_type == DatasetLayout.GRID:
            assert context.latitudes is not None
            assert context.longitudes is not None
            if not _same_cells(reference=context.latitudes, other=dataset_awc["lat"].values):
                msg = "Precipitation and AWC variables contain non-matching latitudes"
                _logger.error(msg)
                raise ValueError(msg)
            if not _same_cells(reference=context.longitudes, other=dataset_awc["lon"].values):
                msg = "Precipitation and AWC variables contain non-matching longitudes"
                _logger.error(msg)
                raise ValueError(msg)

        elif context.input_type == DatasetLayout.DIVISIONS:
            assert context.divisions is not None
            if not np.array_equal(context.divisions, dataset_awc["division"][:]):
                msg = "Precipitation and AWC variables contain non-matching division IDs"
                _logger.error(msg)
                raise ValueError(msg)


def _validate_scales(args: argparse.Namespace) -> None:
    """
    Validate the Timescales of a scaled index.

    Energy indices use the adapter's periodicity-specific bounds and process
    each requested Timescale once.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    raise ValueError: if no scales were provided or one is negative
    raise InvalidArgumentError: if an energy Timescale exceeds its periodicity's limits
    """

    if not args.scales:
        msg = (
            "Scaled indices (SPI, SPEI, and/or PNP) specified without "
            + "including one or more time scales (missing --scales argument)"
        )
        _logger.error(msg)
        raise ValueError(msg)

    if any(n < 0 for n in args.scales):
        msg = "One or more negative scale specified within --scales argument"
        _logger.error(msg)
        raise ValueError(msg)

    if args.index in _ENERGY_OUTPUT_NAMES:
        for scale in args.scales:
            indices._validate_scale(scale, args.periodicity)
        args.scales = list(dict.fromkeys(args.scales))


def _validate_calibration_years(args: argparse.Namespace) -> None:
    """
    Validate that both calibration years were provided for indices that require them.

    :param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    :raise ValueError: if the initial or final calibration year is missing
    """
    missing = [
        flag
        for flag, year in (
            ("--calibration_start_year", getattr(args, "calibration_start_year", None)),
            ("--calibration_end_year", getattr(args, "calibration_end_year", None)),
        )
        if year is None
    ]
    if missing:
        plural = "s" if len(missing) > 1 else ""
        msg = f"Missing the required {_join_flag_names(missing)} argument{plural}"
        _logger.error(msg)
        raise ValueError(msg)


def _validate_output_scale(args: argparse.Namespace, handlers: Sequence[_IndexAdapter]) -> None:
    """
    Validate that ``--output_scale`` applies to at least one requested index,
    and warn about any requested indices it will be ignored for.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    param handlers: the handlers registered for the requested ``--index`` value
    raise ValueError: if none of the requested indices accept ``--output_scale``
    """
    standardized = any(handler.index in _OUTPUT_SCALE_INDICES for handler in handlers)
    if not standardized:
        msg = f"The --output_scale argument is not applicable to --index {args.index}"
        _logger.error(msg)
        raise ValueError(msg)
    # a mixed pipeline (e.g. --index all) applies the scale to its SPI/SPEI
    # members only, so say which outputs ignore it rather than doing so silently
    unsupported = [
        handler.index
        for handler in handlers
        if isinstance(handler, _SingleOutputAdapter) and handler.index not in _OUTPUT_SCALE_INDICES
    ]
    if unsupported:
        _logger.warning(
            "The --output_scale argument does not apply to the %s output(s) of --index %s",
            ", ".join(unsupported),
            args.index,
        )


def _validate_cli_zero_handling(args: argparse.Namespace, handlers: Sequence[_IndexAdapter]) -> None:
    """Validate that the requested zero-handling mode applies to SPI only."""
    zero_handling = getattr(args, "zero_handling", "classic")
    compute._validate_zero_handling(zero_handling)
    if zero_handling != "classic" and any(handler.index == "spei" for handler in handlers):
        raise ValueError("--zero_handling is not supported for SPEI")
    if zero_handling != "classic" and not any(handler.index == "spi" for handler in handlers):
        raise ValueError(f"--zero_handling is not applicable to --index {args.index}")


# the arguments every --index value accepts: the dispatch, cadence, output and
# execution settings, plus the two globals their own validators police
_UNIVERSAL_FLAGS = frozenset(
    {
        "index",
        "periodicity",
        "output_file_base",
        "multiprocessing",
        "chunksizes",
        "pack_output",
        "output_scale",
        "zero_handling",
    }
)


def _flag_display(parser: argparse.ArgumentParser, dests: set[str]) -> list[str]:
    """The command line spelling of each provided dest, in parser order.

    A dest with alias spellings (the calibration year aliases share one) is
    reported once, naming every spelling because the parsed namespace does not
    record which one was typed.
    """
    spellings: dict[str, list[str]] = {}
    for action in parser._actions:  # noqa: SLF001 -- argparse exposes no ordered public view
        if action.dest in dests and action.option_strings:
            spellings.setdefault(action.dest, []).append(action.option_strings[0])
    return ["/".join(names) for names in spellings.values()]


def _join_flag_names(names: Sequence[str]) -> str:
    """Join flag names as a short English list: ``--a``, ``--a and --b``, ``--a, --b, and --c``."""
    if len(names) <= 1:
        return names[0] if names else ""
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _validate_consumed_flags(args: argparse.Namespace, handlers: Sequence[_IndexAdapter]) -> None:
    """
    Reject a provided argument that no requested index consumes.

    Every registration declares its consumed argument dests, so a flag handed
    to the wrong index is a clear error rather than a silent no-op. The
    arguments every index accepts are exempt, as are ``output_scale`` and
    ``zero_handling``, which their own validators restrict.

    :param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    :param handlers: the handlers registered for the requested ``--index`` value
    :raise ValueError: if a provided argument is consumed by none of them
    """
    parser = _build_parser()
    known = {action.dest for action in parser._actions}  # noqa: SLF001 -- argparse exposes no ordered public view
    consumed = set().union(*(handler.consumed_flags for handler in handlers))

    # a selected input source shadows the variable name of the input it
    # replaces; the file flags keep their own mutual-exclusion checks, so only
    # subtract a name when the replaced file itself is absent
    if getattr(args, "netcdf_pe", None) is not None and getattr(args, "netcdf_precip", None) is None:
        consumed.discard("var_name_precip")
    if getattr(args, "netcdf_pet", None) is not None and getattr(args, "netcdf_temp", None) is None:
        consumed.discard("var_name_temp")
    if getattr(args, "netcdf_temp", None) is not None and getattr(args, "netcdf_pet", None) is None:
        consumed.discard("var_name_pet")

    provided = {
        dest
        for dest, value in vars(args).items()
        if value is not None and dest in known and dest not in _UNIVERSAL_FLAGS and dest not in consumed
    }
    if provided:
        names = _flag_display(parser, provided)
        verb = "arguments are" if len(names) > 1 else "argument is"
        msg = f"The {_join_flag_names(names)} {verb} not applicable to --index {args.index}"
        _logger.error(msg)
        raise ValueError(msg)


def _validate_cli_periodicity(args: argparse.Namespace, handlers: Sequence[_IndexAdapter]) -> None:
    """Reject hourly periodicity for indices without hourly support."""
    if getattr(args, "periodicity", None) is compute.Periodicity.hourly and any(
        handler.index not in _HOURLY_INDICES for handler in handlers
    ):
        msg = (
            f"Invalid periodicity argument for {args.index}: '{args.periodicity}' -- "
            "only srepi, demand_index, and srli support hourly"
        )
        _logger.error(msg)
        raise ValueError(msg)


def _validate_args(args: argparse.Namespace) -> DatasetLayout:
    """
    Validate the processing settings to confirm that proper argument
    combinations have been provided.

    Each registration behind the ``--index`` value -- one handler per computable
    index, and one per member of an aggregate such as ``all`` -- declares its own
    input requirements, so the checks here are driven by those declarations
    rather than by the index name.

    param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    raise ValueError: if one or more of the command line arguments is invalid
    """

    handlers = _handlers_for_index(args.index)

    _validate_cli_periodicity(args, handlers)
    _validate_consumed_flags(args, handlers)

    for handler in handlers:
        handler.validate_arguments(args)

    if any(handler.requires_calibration_years for handler in handlers):
        _validate_calibration_years(args)

    # only the standardized indices have an output scale to set
    if getattr(args, "output_scale", None) is not None:
        _validate_output_scale(args, handlers)

    _validate_cli_zero_handling(args, handlers)

    # the input that determines the input type, and the shape companions must match
    if any(handler.requires_pe for handler in handlers):
        context = _validate_pe_or_precipitation_input(args)
    elif any(handler.requires_precip for handler in handlers):
        context = _validate_precipitation_input(args)
    elif any(handler.requires_wind for handler in handlers):
        context = _validate_companion_input(
            args, netcdf_file=args.netcdf_wind, var_name=args.var_name_wind, label="wind speed"
        )
    elif any(handler.requires_values for handler in handlers):
        context = _validate_companion_input(
            args, netcdf_file=args.netcdf_values, var_name=args.var_name_values, label="values"
        )
    else:
        context = _validate_temperature_input(args)

    # index-specific checks that need the precipitation input's shape
    for handler in handlers:
        handler.validate_inputs(args, context)

    if any(handler.requires_pet_or_temp for handler in handlers):
        _validate_pet_or_temperature_input(args, context)

    if any(handler.requires_awc for handler in handlers):
        _validate_awc_input(args, context)

    if any(handler.requires_scales for handler in handlers):
        _validate_scales(args)

    return context.input_type


# the CLI indices that write a standardized output, the only ones that accept
# --output_scale
_OUTPUT_SCALE_INDICES = ("spi", "spei", "srepi", "demand_index", "srli")

# the CLI indices that accept --periodicity hourly: the standardized energy
# indices, whose xarray adapters plan and restore the hourly calendar
_HOURLY_INDICES = ("srepi", "demand_index", "srli")

# the increment each periodicity's log messages are expressed in
_SCALE_INCREMENTS: dict[compute.Periodicity, str] = {
    compute.Periodicity.daily: "day",
    compute.Periodicity.monthly: "month",
    compute.Periodicity.hourly: "hour",
}


def _get_scale_increment(periodicity: compute.Periodicity) -> str:
    return _SCALE_INCREMENTS[periodicity]


def _log_status(request: _IndexRequest) -> None:
    # get the scale increment for use in later log messages
    if request.scale is None:
        _logger.info(f"Computing {request.index.upper()}")

    elif request.distribution is None:
        _logger.info(f"Computing {request.scale}-{_get_scale_increment(request.periodicity)} {request.index.upper()}")

    else:
        _logger.info(
            f"Computing {request.scale}-{_get_scale_increment(request.periodicity)} {request.index.upper()}/{request.distribution.display_name.capitalize()}"
        )


def _daily_calendar_plan(dataset: xr.Dataset) -> utils.CalendarPlan:
    """
    Plan the 366-day calendar conversion for a daily input dataset.

    The plan's positional mapping assumes a series beginning on January 1 and
    stepping one calendar day at a time, so those are validated here rather
    than left to silently misalign the values.

    :param dataset: the input dataset whose time coordinate defines the span
    :return: the plan shared by the input conversion and the output restoration
    """
    time_values = np.asarray(dataset["time"].values, dtype="datetime64[D]")
    year_start = int(time_values[0].astype("datetime64[Y]").astype(int)) + 1970
    if time_values[0] != np.datetime64(f"{year_start:04d}-01-01", "D"):
        raise ValueError("Daily input must begin on January 1 to preserve calendar-day semantics")
    if time_values.size > 1 and not np.all(np.diff(time_values) == np.timedelta64(1, "D")):
        raise ValueError("Daily input time coordinate must contain contiguous daily steps")
    final_year = int(time_values[-1].astype("datetime64[Y]").astype(int)) + 1970
    return utils.CalendarPlan.from_year_span(year_start, final_year - year_start + 1, len(time_values))


def _validate_monthly_start(dataset: xr.Dataset) -> None:
    """
    Validate that a monthly input series begins in January and has consecutive months.

    The monthly kernels assign each value to the calendar month at its position
    from January of the start year, so a series that begins in another month or
    skips a month would be computed as if its positions were consecutive calendar
    months. The xarray API rejects the same input, so the command line rejects it
    here rather than miscomputing.

    :param dataset: the input dataset whose time coordinate defines the start month
    :raise ValueError: if there are no time values, the values are not dates, the first is not in January, or a month is missing
    """
    time = dataset["time"]
    if time.size == 0:
        raise ValueError("Monthly input time coordinate must contain at least one time value")
    if isinstance(time.values[0], str):
        # ISO date strings carry a month to check, although xarray leaves them undecoded
        time = time.astype("datetime64[s]")
    # count months from the calendar's own fields: datetime64 cannot hold every
    # cftime date, such as February 30 of a 360_day calendar
    try:
        months = time.dt.year.values * 12 + time.dt.month.values - 1
    except (AttributeError, TypeError) as error:
        raise ValueError(f"Monthly input time coordinate must hold dates, not {time.dtype} values") from error
    if months[0] % 12 != 0:
        raise ValueError(
            "Monthly input must begin in January to preserve calendar-month semantics "
            f"(first time value: {time.values[0]})"
        )
    expected = months[0] + np.arange(months.size)
    if not np.all(months == expected):
        gap = int(np.argmax(months != expected))
        year, month = divmod(int(expected[gap]), 12)
        raise ValueError(
            "Monthly input time coordinate must contain contiguous monthly steps "
            f"(after {time.values[gap - 1]}, found {time.values[gap]} instead of {year:04d}-{month + 1:02d})"
        )


# the chunking xr.open_mfdataset() uses per input type, collapsing the whole
# dimension so index kernels always see complete series/grids/divisions
_CHUNKS_BY_INPUT_TYPE: dict[DatasetLayout, dict[str, int]] = {
    DatasetLayout.GRID: {"lat": -1, "lon": -1},
    DatasetLayout.DIVISIONS: {"division": -1},
    DatasetLayout.TIMESERIES: {"time": -1},
}


def _input_chunksizes(dataset: xr.Dataset) -> tuple[tuple[int, ...], tuple[Any, ...]]:
    """
    Find the first input variable's chunk sizes, for copying onto the output.

    A variable counts as chunked when its encoding reports non-empty
    ``chunksizes`` and it is not explicitly marked contiguous. Only a
    ``contiguous`` value of ``True`` disqualifies a variable, since xarray
    versions differ on whether the key is present at all.

    Note that the netcdf spec doesn't require that all data variables have the
    same chunk sizes.

    param dataset: the opened inputs
    return: the chunk sizes found and the dimensions they correspond to, or a
        pair of empty tuples if no data variable reports chunk sizes without
        being explicitly marked contiguous
    """
    for da in dataset.data_vars.values():
        if not da.encoding.get("contiguous", False):
            # tuple of chunksizes, respectively by dimension
            chunksizes = da.encoding.get("chunksizes", ())
            if chunksizes:
                return chunksizes, da.dims
    return (), ()


# each shared-memory input's provenance role, with the request fields naming its file and variable
_INPUT_ROLES = (
    ("precipitation", "netcdf_precip", "var_name_precip"),
    ("temperature", "netcdf_temp", "var_name_temp"),
    ("pet", "netcdf_pet", "var_name_pet"),
)


def _snapshot_inputs(
    request: _IndexRequest, dataset: xr.Dataset, opened_files: Mapping[str, xr.Dataset]
) -> dict[str, provenance.InputSnapshot]:
    """
    Describe each input as opened, for the outputs' provenance records.

    ``open_mfdataset`` keeps only the first file's global attributes, and the first
    copy's attributes for a variable that several files hold, so each file's own
    dataset is passed in. Its coordinates are recorded too, not those of the
    precipitation file, whose grid the opened inputs share.

    param request: the index request being computed
    param dataset: the opened, trimmed inputs
    param opened_files: each file's own dataset, by path
    return: each input's description by role
    """
    records: dict[str, provenance.InputSnapshot] = {}
    for role, file_field, var_field in _INPUT_ROLES:
        path, var_name = getattr(request, file_field), getattr(request, var_field)
        if path is None or var_name is None or var_name not in dataset:
            continue
        variable, opened = dataset[var_name], opened_files.get(path)
        if opened is not None and request.input_type == DatasetLayout.GRID:
            # the combined files share the first file's grid, but the record describes this file
            variable = variable.assign_coords(
                {dim: opened[dim].variable for dim in ("lat", "lon") if dim in opened.coords}
            )
        labeled = provenance.label_opened_input(variable, uri=path, opened=opened)
        records[role] = provenance.snapshot_input(labeled)
    if request.index == "pet" and request.netcdf_temp is not None:
        latitude = provenance.label_opened_input(
            dataset["lat"], uri=request.netcdf_temp, opened=opened_files.get(request.netcdf_temp)
        )
        records["latitude"] = provenance.snapshot_input(latitude)
    return records


def _trim_to_input_variables(request: _IndexRequest, dataset: xr.Dataset) -> tuple[xr.Dataset, list[str]]:
    """
    Keep only the data variables an index's request actually uses.

    param request: the index request being computed
    param dataset: the opened inputs
    return: the trimmed dataset and the kept variable names
    """
    input_var_names = [name for name in (request.var_name_precip, request.var_name_temp, request.var_name_pet) if name]
    # keep the latitude variable if we're dealing with divisions
    if request.input_type == DatasetLayout.DIVISIONS:
        input_var_names.append("lat")
    for var in dataset.data_vars:
        if var not in input_var_names:
            dataset = dataset.drop_vars(names=[var])
    return dataset, input_var_names


def _output_dims(request: _IndexRequest) -> tuple[Hashable, ...]:
    """
    The output variable's dimensions: the input's canonical time-last order.

    The shared arrays store every time-carrying variable time-last, so a
    time-major input is written back time-last, matching the computed values.

    param request: the index request being computed
    return: the output variable's dimensions
    raise ValueError: if neither a precipitation nor temperature variable name
        was specified
    """
    if request.var_name_precip is None and request.var_name_temp is None:
        raise ValueError(
            "Unable to determine output dimensions, no precipitation or temperature variable name was specified."
        )
    return canonical_dimensions(request.input_type)


def _reordered_chunksizes(
    chunksizes: tuple[int, ...],
    source_dims: tuple[Any, ...],
    output_dims: tuple[Hashable, ...],
) -> tuple[int, ...]:
    """
    Reorder a copied chunk-size tuple from the source variable's dimension
    order to the output variable's.

    The copied chunksizes follow the source variable's dimension order, which
    can differ from the output variable's -- reorder by dimension name so that
    each chunk length corresponds to the correct output dimension.

    param chunksizes: chunk sizes found on the source variable
    param source_dims: the source variable's dimensions, in the same order
    param output_dims: the output variable's dimensions
    return: chunksizes reordered to match output_dims, or an empty tuple if
        the source and output dimensions don't match
    """
    if not chunksizes or source_dims == tuple(output_dims):
        return chunksizes
    chunksizes_by_dim = dict(zip(source_dims, chunksizes, strict=False))
    if set(chunksizes_by_dim) == set(output_dims):
        return tuple(chunksizes_by_dim[dim] for dim in output_dims)
    _logger.warning(
        "Ignoring '--chunksizes input': chunked variable dimensions %s do not match output dimensions %s",
        source_dims,
        output_dims,
    )
    return ()


def _trimmed_output_encodings(output_encodings: dict[str, Any] | None, shape: tuple[int, ...]) -> dict[str, Any] | None:
    """
    Trim a copied chunksizes encoding to the shape of the data being written.

    An input variable written with an unlimited dimension can report a chunk
    larger than the output's dimension, which the writer either rejects or
    silently drops, so trim the requested chunks to the output shape.

    param output_encodings: the encodings to apply to the written variable
    param shape: the shape of the data being written
    return: the encodings with any chunk sizes trimmed to the shape, or None
    """
    if not output_encodings or len(output_encodings["chunksizes"]) != len(shape):
        return output_encodings
    chunksizes = output_encodings["chunksizes"]
    trimmed = tuple(min(chunk, length) for chunk, length in zip(chunksizes, shape, strict=True))
    if trimmed != tuple(chunksizes):
        _logger.warning("Trimming copied input chunksizes %s to the output shape %s", chunksizes, shape)
    return {"chunksizes": trimmed}


def _normalize_precipitation_units(dataset: xr.Dataset, var_name: str | None, *, monthly: bool) -> None:
    """
    Convert a precipitation variable's values to millimeters, in place.

    Delegates to the shared CF-units module, so every CLI index accepts the
    same unit spellings the xarray adapters do. A monthly run takes a monthly
    depth and rejects a per-day rate, which is not a monthly total.

    param dataset: the dataset holding the variable
    param var_name: name of the precipitation variable, or None when the
        index takes no precipitation input
    param monthly: True when the input is a monthly depth rather than a daily value
    raise InvalidArgumentError: if the variable's units are unrecognized
    """
    if var_name is None:
        return
    dataset[var_name] = _convert_precipitation_units(
        dataset[var_name], "mm", argument_name=f"{var_name}.attrs['units']", monthly=monthly
    )


def _normalize_temperature_units(dataset: xr.Dataset, var_name: str | None) -> None:
    """
    Convert a temperature variable's values to degrees Celsius, in place.

    Delegates to the shared CF-units module, so every CLI index accepts the
    same unit spellings the xarray adapters do.

    param dataset: the dataset holding the variable
    param var_name: name of the temperature variable, or None when the index
        takes no temperature input
    raise InvalidArgumentError: if the variable's units are unrecognized
    """
    if var_name is None:
        return
    dataset[var_name] = _convert_temperature_units(
        dataset[var_name], "celsius", argument_name=f"{var_name}.attrs['units']"
    )


def _normalize_pet_units(dataset: xr.Dataset, var_name: str | None, *, monthly: bool) -> None:
    """
    Convert a PET variable's values to millimeters, in place.

    Delegates to the shared CF-units module, so every CLI index accepts the
    same unit spellings the xarray adapters do. A monthly run takes a monthly
    depth and rejects a per-day rate, which is not a monthly total.

    param dataset: the dataset holding the variable
    param var_name: name of the PET variable, or None when the index takes no
        PET input
    param monthly: True when the input is a monthly depth rather than a daily value
    raise InvalidArgumentError: if the variable's units are unrecognized
    """
    if var_name is None:
        return
    dataset[var_name] = _convert_precipitation_units(
        dataset[var_name], "mm", argument_name=f"{var_name}.attrs['units']", monthly=monthly
    )


def _compute_write_index(request: _IndexRequest, transport: Transport) -> tuple[str, str] | None:
    """
    Computes a climate index and writes the result into a corresponding NetCDF.

    :param request: the index, inputs, and output settings to compute with
    :param transport: the shared-array transport for this CLI invocation
    :return: the name of the output file and of the variable written into it, or
        None for an index that writes more than one output file
    """

    handler = _shared_array_adapter(request.index)

    _log_status(request)

    # open the NetCDF files as an xarray DataSet object
    files = [path for path in (request.netcdf_precip, request.netcdf_temp, request.netcdf_pet) if path is not None]
    chunks = _CHUNKS_BY_INPUT_TYPE.get(request.input_type)
    if chunks is None:
        raise ValueError(f"Unsupported input type: {request.input_type}")

    # Since multiple variables can be in the same file, de-duplicate the
    # filelist, preserving its order so that the variable whose chunk sizes
    # get copied doesn't depend on set iteration order.
    files = list(dict.fromkeys(files))
    # combining the files loses attributes, so keep each file's own dataset for the
    # provenance records; preprocess runs once per file, in the order of the list
    opened_files: list[xr.Dataset] = []

    def _keep_opened_file(opened: xr.Dataset) -> xr.Dataset:
        opened_files.append(opened)
        if request.input_type != DatasetLayout.GRID:
            return opened
        # validation accepts coordinates that differ by rounding, but combining the files matches
        # them exactly, so give every file the grid of the first; join="override" would do so for
        # every dimension, and stop on an unused one whose length differs between the files
        first = opened_files[0]
        return opened.assign_coords({dim: first[dim].variable for dim in ("lat", "lon") if dim in first.coords})

    dataset = xr.open_mfdataset(files, chunks=chunks, preprocess=_keep_opened_file)

    output_chunksizes: tuple[int, ...] = ()
    chunksizes_dims: tuple[Any, ...] = ()
    if request.chunksizes == "input":
        output_chunksizes, chunksizes_dims = _input_chunksizes(dataset)

    # trim out all data variables from the dataset except the ones we'll need
    dataset, input_var_names = _trim_to_input_variables(request, dataset)
    # before unit normalization replaces the inputs' own units
    input_records = _snapshot_inputs(request, dataset, dict(zip(files, opened_files, strict=False)))

    # Palmer takes monthly depths regardless of the declared periodicity, so it is
    # checked, and a per-day rate is rejected for it, on the same path as a monthly index
    monthly_inputs = request.periodicity == compute.Periodicity.monthly or request.index == "palmers"
    if monthly_inputs:
        _validate_monthly_start(dataset)

    # get the initial year of the data
    request.data_start_year = int(str(dataset["time"].values[0])[0:4])

    # a daily input needs the 366-day conversion for the shared arrays and the
    # inverse conversion when the result is written
    calendar_plan = _daily_calendar_plan(dataset) if request.periodicity == compute.Periodicity.daily else None

    output_dims = _output_dims(request)
    output_chunksizes = _reordered_chunksizes(output_chunksizes, chunksizes_dims, output_dims)

    # convert data into the appropriate units, if necessary
    # precipitation and PET should be in millimeters, temperature in Celsius
    _normalize_precipitation_units(dataset, request.var_name_precip, monthly=monthly_inputs)
    _normalize_temperature_units(dataset, request.var_name_temp)
    _normalize_pet_units(dataset, request.var_name_pet, monthly=monthly_inputs)

    # the Palmer routines take inches, whereas the conversions above normalize
    # precipitation and PET to millimeters for every other index; this runs
    # before the inputs are copied into shared memory below, so an invalid AWC
    # label is rejected without paying for those full-array copies
    prepared = handler.prepare_inputs(request, dataset)

    # confirm every variable's dimensions before copying any of them, so an
    # invalid variable cannot leave the shared arrays half filled
    valid_dimensions = accepted_dimensions(request.input_type)
    for var_name in input_var_names:
        dimensions = dataset[var_name].dims
        if dimensions not in valid_dimensions:
            expected = list(valid_dimensions)
            message = f"Invalid dimensions for variable '{var_name}': {dimensions} (expected one of {expected})"
            _logger.error(message)
            raise ValueError(message)

    output_shape = transport.copy_in(dataset, input_var_names, calendar_plan, request.input_type)

    output_encodings = {"chunksizes": output_chunksizes} if output_chunksizes else None
    # pin the HDF5-backed writer so copied chunk sizes are always honored
    output_engine = hdf5_engine() if output_chunksizes else None

    context = _ComputeContext(
        request=request,
        dataset=dataset,
        output_dims=output_dims,
        output_shape=output_shape,
        output_encodings=output_encodings,
        output_engine=output_engine,
        calendar_plan=calendar_plan,
        prepared=prepared,
        transport=transport,
        arguments=handler.build_arguments(request),
        input_records=input_records,
    )

    handler.compute(context)
    return handler.write(context)


def _pet(temperatures: np.ndarray, latitude: float, parameters: dict[str, Any]) -> np.ndarray:
    return indices.pet(
        temperature_celsius=temperatures,
        latitude_degrees=latitude,
        data_start_year=parameters["data_start_year"],
    )


def _spi(precips: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return indices.spi(
        values=precips,
        scale=parameters["scale"],
        distribution=parameters["distribution"],
        data_start_year=parameters["data_start_year"],
        calibration_year_initial=parameters["calibration_year_initial"],
        calibration_year_final=parameters["calibration_year_final"],
        periodicity=parameters["periodicity"],
        output_scale=parameters["output_scale"],
        zero_handling=parameters["zero_handling"],
    )


def _spei(precips: np.ndarray, pet_mm: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return indices.spei(
        precips_mm=precips,
        pet_mm=pet_mm,
        scale=parameters["scale"],
        distribution=parameters["distribution"],
        data_start_year=parameters["data_start_year"],
        calibration_year_initial=parameters["calibration_year_initial"],
        calibration_year_final=parameters["calibration_year_final"],
        periodicity=parameters["periodicity"],
        output_scale=parameters["output_scale"],
    )


def _pnp(precips: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return indices.percentage_of_normal(
        precips,
        scale=parameters["scale"],
        data_start_year=parameters["data_start_year"],
        calibration_year_initial=parameters["calibration_start_year"],
        calibration_year_final=parameters["calibration_end_year"],
        periodicity=parameters["periodicity"],
    )


def _palmers(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float | np.ndarray,
    parameters: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # pdsi() vectorizes a whole grid chunk (ADR-0009); scpdsi() stays
    # per-location (ADR-0011) and is looped inside that chunk below. The grid
    # worker passes its block with spatial_time_major=True; the divisions worker's
    # per-location call leaves it unset and gets the legacy 1-D reading.
    spatial_time_major = parameters.get("spatial_time_major", False)
    try:
        computed_pdsi, computed_phdi, computed_pmdi, computed_zindex, _fitting_params = palmer.pdsi(
            precips,
            pet,
            awc,
            parameters["data_start_year"],
            parameters["calibration_start_year"],
            parameters["calibration_end_year"],
            spatial_time_major=spatial_time_major,
        )
    except ConvergenceError as error:
        # a block marks its own uncalibratable cells; a single location raises
        if spatial_time_major:
            raise
        _logger.warning("PDSI left missing for one location: %s", error)
        computed_pdsi, computed_phdi, computed_pmdi, computed_zindex = (
            np.full(np.shape(precips), np.nan) for _ in range(4)
        )
        # the all-missing contract covers scPDSI too, even though it calibrates
        # independently: a location that cannot calibrate is left fully missing
        computed_scpdsi = np.full(np.shape(precips), np.nan)
        return computed_pdsi, computed_phdi, computed_pmdi, computed_zindex, computed_scpdsi
    # same contract for a grid: pdsi() leaves a cell it could not calibrate all missing
    calibrated_cells = np.flatnonzero(~np.isnan(computed_pdsi).all(axis=0))
    computed_scpdsi = _palmers_scpdsi(precips, pet, awc, parameters, spatial_time_major, calibrated_cells)
    return computed_pdsi, computed_phdi, computed_pmdi, computed_zindex, computed_scpdsi


def _palmers_scpdsi(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float | np.ndarray,
    parameters: dict[str, Any],
    spatial_time_major: bool,
    calibrated_cells: np.ndarray,
) -> np.ndarray:
    """
    Compute the self-calibrating PDSI for every location in a Palmer block.

    ``scpdsi()`` rejects a spatial block and stays per-location (ADR-0011), so a
    grid chunk loops over its cells -- the CLI's multiprocessing already
    parallelizes chunks -- while a divisions call computes its one location
    directly. A location without an AWC, or whose calibration cannot fit usable
    duration factors (``ConvergenceError``/``InsufficientDataError``), is left
    missing instead of aborting the run, matching the all-missing shortcut in
    ``palmer.pdsi()``. A grid cell whose standard PDSI did not calibrate is left
    missing without being computed.

    :param precips: precipitation block, time-major when spatial_time_major
    :param pet: PET block matching precips
    :param awc: available water capacity, scalar or per-cell
    :param parameters: the Palmer arguments built by the registration
    :param spatial_time_major: whether a 3+-D block is read as (time, *cells)
    :param calibrated_cells: flat indices of the cells whose standard PDSI calibrated (grid only)
    :return: the scPDSI series, shaped like the input block
    """
    calibration_years = (
        parameters["data_start_year"],
        parameters["calibration_start_year"],
        parameters["calibration_end_year"],
    )
    if not spatial_time_major:
        try:
            return palmer.scpdsi(precips, pet, cast(float, awc), *calibration_years)[0]
        except (ConvergenceError, InsufficientDataError):
            return np.full(np.shape(precips), np.nan, dtype=float)

    cell_series = np.asarray(precips).reshape(precips.shape[0], -1)
    pet_series = np.asarray(pet).reshape(pet.shape[0], -1)
    # ADR-0009 lets a block call broadcast a scalar AWC across its cells
    awc_values = np.broadcast_to(np.ravel(np.asarray(awc)), (cell_series.shape[1],))
    computed_scpdsi = np.full(cell_series.shape, np.nan, dtype=float)
    for cell in calibrated_cells:
        try:
            computed_scpdsi[:, cell] = palmer.scpdsi(
                cell_series[:, cell],
                pet_series[:, cell],
                float(awc_values[cell]),
                *calibration_years,
            )[0]
        except (ConvergenceError, InsufficientDataError):
            continue  # leave this location missing rather than abort the run
    return computed_scpdsi.reshape(np.asarray(precips).shape)


def _parallel_process(request: _IndexRequest, arguments: dict[str, Any], transport: Transport) -> None:
    """
    Apply the requested index's kernel across the shared-memory input arrays.

    The transport splits the work along the first axis -- latitude, or division
    -- and runs one worker process per chunk.

    :param request: the index request being computed
    :param arguments: the kernel's arguments, as the index's registration builds them
    :param transport: the shared-array transport for this CLI invocation
    """
    handler = _shared_array_adapter(request.index)

    transport.execute(
        kernel=handler.kernel,
        input_names=handler.input_array_keys(request),
        output_names=handler.output_keys,
        coordinate_input=handler.coordinate_input,
        layout=request.input_type,
        arguments=arguments,
        worker=handler.worker,
    )


class _IndexAdapter(ABC):
    """The CLI pipeline interface, with explicit no-op validation methods."""

    index: str
    input_paths: tuple[str, ...] = ()
    requires_precip = False
    requires_pe = False
    requires_pet_or_temp = False
    requires_awc = False
    requires_wind = False
    requires_values = False
    requires_scales = False
    requires_calibration_years = False
    consumed_flags: frozenset[str] = frozenset()

    @staticmethod
    def validate_arguments(args: argparse.Namespace) -> None:
        """Check index-specific arguments before opening inputs."""
        return None

    @staticmethod
    def validate_inputs(args: argparse.Namespace, context: _InputContext) -> None:
        """Check companion inputs against the primary input."""
        return None

    @staticmethod
    @abstractmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        """Run this index, including any prerequisite computation."""


class _SharedArrayAdapter(_IndexAdapter):
    """Require the complete shared-array path, not a subset of optional hooks."""

    output_keys: tuple[str, ...] = (RESULT_ARRAY_KEY,)
    coordinate_input = False

    @staticmethod
    @abstractmethod
    def kernel(*args: Any, **kwargs: Any) -> Any:
        """Compute one spatial block or series in a worker."""

    @staticmethod
    @abstractmethod
    def worker(item: WorkItem) -> None:
        """Apply the kernel to the transport's shared arrays."""

    @staticmethod
    @abstractmethod
    def input_array_keys(request: _IndexRequest) -> tuple[str, ...]:
        """Name the shared inputs in kernel argument order."""

    @staticmethod
    @abstractmethod
    def build_arguments(request: _IndexRequest) -> dict[str, Any]:
        """Build the kernel parameters."""

    @staticmethod
    def prepare_inputs(request: _IndexRequest, dataset: xr.Dataset) -> xr.Dataset | None:
        """Prepare companion inputs before the transport copies arrays."""
        return None

    @staticmethod
    def prepare_arrays(context: _ComputeContext) -> None:
        """Copy any coordinate arrays required by this index."""
        return None

    @staticmethod
    @abstractmethod
    def compute(context: _ComputeContext) -> None:
        """Allocate outputs and execute the kernel."""

    @staticmethod
    @abstractmethod
    def write(context: _ComputeContext) -> tuple[str, str] | None:
        """Write all outputs through the atomic writer."""


# Keep adapter invariant checks active when Python optimization is enabled.
_UNVALIDATED_PRECIP = "the precipitation variable name was not validated"
_UNVALIDATED_PET = "the PET variable name was not validated"
_UNVALIDATED_TEMP = "the temperature variable name was not validated"
_UNVALIDATED_AWC = "the AWC variable name was not validated"
_UNVALIDATED_DISTRIBUTION = "the distribution was not validated"
_UNVALIDATED_SCALE = "the scale was not validated"


def _precipitation_array_key(request: _IndexRequest) -> tuple[str, ...]:
    if request.var_name_precip is None:
        raise ValueError(_UNVALIDATED_PRECIP)
    return (request.var_name_precip,)


def _spi_arguments(request: _IndexRequest) -> dict[str, Any]:
    return {
        "data_start_year": request.data_start_year,
        "scale": request.scale,
        "distribution": request.distribution,
        "calibration_year_initial": request.calibration_start_year,
        "calibration_year_final": request.calibration_end_year,
        "periodicity": request.periodicity,
        "output_scale": request.output_scale,
        "zero_handling": request.zero_handling,
    }


def _spei_arguments(request: _IndexRequest) -> dict[str, Any]:
    # SPEI has no zero-mass placement, and the CLI rejects --zero_handling for it
    return {key: value for key, value in _spi_arguments(request).items() if key != "zero_handling"}


def _standardized_variable_attributes(
    request: _IndexRequest,
    source: xr.DataArray,
    cf_base: str,
    display_name: str,
    var_name_base: str,
    run: Mapping[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Name and describe a standardized-index output for the requested output scale.

    The long name, units, variant metadata and Declared Output Range come from the registry
    entry for the output scale; the scale and distribution are recorded in the
    history entry instead. ``extra`` carries attributes the registry does not hold,
    and ``run`` the inputs and parameters the provenance record names.
    """
    if request.distribution is None:
        raise ValueError(_UNVALIDATED_DISTRIBUTION)
    if request.scale is None:
        raise ValueError(_UNVALIDATED_SCALE)
    cf_key = output_scale_key(cf_base, request.output_scale)
    attrs = build_index_attrs(
        source,
        cf_key,
        index_name=display_name,
        calculation_metadata={
            "scale": request.scale,
            "distribution": request.distribution,
            "output_scale": request.output_scale,
        },
        extra=extra,
        **(run or {}),
    )
    var_name = var_name_base + "_" + request.distribution.value + "_" + str(request.scale).zfill(2)
    if request.output_scale != "normal":
        var_name += "_" + request.output_scale

    return var_name, attrs


def _compute_single_array(context: _ComputeContext) -> None:
    """
    Apply the index's kernel across the shared inputs, into one shared result array.

    :param context: the opened inputs and output settings of the request
    """
    handler = _shared_array_adapter(context.request.index)
    # an aggregate pipeline reuses the result buffer across indices, whose
    # output shapes can differ (e.g. transposed input dimensions), so reallocate
    # rather than reshape an incompatible buffer
    transport = context.transport
    if RESULT_ARRAY_KEY not in transport or transport.shape(RESULT_ARRAY_KEY) != context.output_shape:
        transport.allocate(RESULT_ARRAY_KEY, context.output_shape)

    handler.prepare_arrays(context)

    _parallel_process(context.request, context.arguments, transport)


def _output_source(request: _IndexRequest, dataset: xr.Dataset) -> xr.DataArray:
    """
    The input DataArray a shared-memory index was computed from.

    Precipitation is the primary input for every index but PET, which is
    computed from temperature alone; that order is what the output's history
    and inherited attributes draw on.

    :param request: the index request being written
    :param dataset: the opened inputs
    :return: the primary input variable
    """
    for var_name in (request.var_name_precip, request.var_name_temp, request.var_name_pet):
        if var_name is not None:
            return dataset[var_name]
    raise ValueError(f"the '{request.index}' index has no input variable to draw output metadata from")


def _write_single_output(context: _ComputeContext) -> tuple[str, str]:
    """
    Write a computed single-output index into its NetCDF file.

    :param context: the opened inputs and output settings of the request
    :return: the name of the file written and of the variable within it
    """
    request = context.request
    handler = _shared_array_adapter(request.index)
    if not isinstance(handler, _SingleOutputAdapter):
        raise TypeError(f"the '{handler.index}' index does not write a single output")

    output_var_name, output_var_attributes = handler.variable_attributes(
        request, _output_source(request, context.dataset), context.output_provenance()
    )

    # get the shared memory results array and convert it to a numpy array
    # the shared buffer holds float64, so this is already a private copy
    index_values = context.transport.read(handler.output_keys[0], context.output_shape)

    # convert daily values back into normal/Gregorian calendar years
    if context.calendar_plan is not None:
        index_values = np.apply_along_axis(
            context.calendar_plan.to_gregorian,
            len(context.output_dims) - 1,
            index_values,
        )

    # create a new variable to contain the index values, assign into the dataset
    dataset = context.dataset
    variable = xr.Variable(
        dims=context.output_dims,
        data=index_values,
        attrs=output_var_attributes,
        encoding=_trimmed_output_encodings(context.output_encodings, index_values.shape),
    )
    dataset[output_var_name] = variable

    # TODO set global attributes accordingly for this new dataset

    # remove all data variables except for the new variable
    drop_var_names = [var_name for var_name in dataset.data_vars if var_name != output_var_name]
    if len(drop_var_names):
        dataset = dataset.drop_vars(names=drop_var_names)

    # write the dataset as NetCDF
    netcdf_file_name = request.output_file_base + "_" + output_var_name + ".nc"
    write_netcdf_atomic(dataset, netcdf_file_name, engine=context.output_engine, pack=request.pack_output)

    return netcdf_file_name, output_var_name


def _validate_flood_arguments(args: argparse.Namespace) -> None:
    """
    Validate that a flood index was given the arguments it can use.

    The flood indices are computed for daily inputs only, through the flood
    module, and each requires its own defining argument. The arguments an index
    cannot use are rejected centrally, from the registration's declared flags
    (see ``_validate_consumed_flags``).

    :param args: an arguments object of the type returned by
        argparse.ArgumentParser.parse_args()
    :raise ValueError: if the periodicity is not daily, or a required argument
        is missing
    """
    index = args.index

    if args.periodicity is not compute.Periodicity.daily:
        msg = f"Invalid periodicity argument for {index}: '{args.periodicity}' -- only 'daily' is supported"
        _logger.error(msg)
        raise ValueError(msg)

    if index == "flood_index" and args.year_start_month is None:
        msg = "Missing the required --year_start_month argument"
        _logger.error(msg)
        raise ValueError(msg)

    if index == "api" and args.api_k is None:
        msg = "Missing the required --api_k argument"
        _logger.error(msg)
        raise ValueError(msg)


def _validate_degree_day_arguments(args: argparse.Namespace) -> None:
    """
    Validate the arguments a degree-day index can use.

    Each degree day needs the base temperature it is defined against: the
    heating degree days the heating base, the cooling degree days the cooling
    base, and the energy degree days both.

    :param args: an arguments object whose index is a degree-day index
    :raise ValueError: if the periodicity is not daily, or the base temperature
        the selected index is defined against is missing
    """
    if args.periodicity is not compute.Periodicity.daily:
        msg = f"Invalid periodicity argument for {args.index}: '{args.periodicity}' -- only 'daily' is supported"
        _logger.error(msg)
        raise ValueError(msg)

    if args.index != "cdd" and args.heating_base_temperature is None:
        msg = "Missing the required --heating_base_temperature argument"
        _logger.error(msg)
        raise ValueError(msg)

    if args.index != "hdd" and args.cooling_base_temperature is None:
        msg = "Missing the required --cooling_base_temperature argument"
        _logger.error(msg)
        raise ValueError(msg)


# the distributions `--index spi` computes; log-logistic is the SPEI reference
# distribution and `indices.spi()` rejects it (#106), as it does gev (#1583), and
# empirical (#1168) and beta (#1169) are reserved for `indices.standardized_index()`.
# `--index spei` computes every distribution `indices.spei()` accepts.
_SPI_DISTRIBUTIONS = (indices.Distribution.gamma, indices.Distribution.pearson)
_SPEI_DISTRIBUTIONS = indices._SPEI_DISTRIBUTIONS


# The parser checks these declarations before opening any input files.
_PRECIP_FLAGS = frozenset({"netcdf_precip", "var_name_precip"})
_TEMPERATURE_FLAGS = frozenset({"netcdf_temp", "var_name_temp"})
_PET_FLAGS = frozenset({"netcdf_pet", "var_name_pet"})
_AWC_FLAGS = frozenset({"netcdf_awc", "var_name_awc"})
_PE_FLAGS = frozenset({"netcdf_pe", "var_name_pe"})
_WIND_FLAGS = frozenset({"netcdf_wind", "var_name_wind"})
_VALUES_FLAGS = frozenset({"netcdf_values", "var_name_values"})
_CALIBRATION_FLAGS = frozenset({"calibration_start_year", "calibration_end_year"})
_SCALE_FLAGS = frozenset({"scales"})


class _SingleOutputAdapter(_SharedArrayAdapter):
    """Share allocation and atomic writing for single-output kernels."""

    compute = staticmethod(_compute_single_array)
    write = staticmethod(_write_single_output)

    @staticmethod
    @abstractmethod
    def variable_attributes(
        request: _IndexRequest, source: xr.DataArray, run: Mapping[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Name and describe the output variable, from the request and ``run``'s provenance."""


class _SPIAdapter(_SingleOutputAdapter):
    """Compute SPI for each requested timescale and distribution."""

    index = "spi"
    input_paths = ("netcdf_precip", "var_name_precip")
    requires_precip = True
    requires_scales = True
    requires_calibration_years = True
    consumed_flags = _PRECIP_FLAGS | _CALIBRATION_FLAGS | _SCALE_FLAGS
    kernel = staticmethod(_spi)
    worker = staticmethod(run_along_axis)
    input_array_keys = staticmethod(_precipitation_array_key)
    build_arguments = staticmethod(_spi_arguments)

    @staticmethod
    def variable_attributes(
        request: _IndexRequest, source: xr.DataArray, run: Mapping[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        return _standardized_variable_attributes(
            request,
            source,
            "spi",
            "SPI",
            "spi",
            run,
            extra=_spi_zero_handling_attributes(request.zero_handling),
        )

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        for scale in arguments.scales:
            for distribution in _SPI_DISTRIBUTIONS:
                _compute_write_index(
                    _IndexRequest.from_arguments(
                        arguments, index="spi", input_type=input_type, scale=scale, distribution=distribution
                    ),
                    transport,
                )


class _SPEIAdapter(_SingleOutputAdapter):
    """Compute SPEI after the pipeline supplies PET."""

    index = "spei"
    input_paths = ("netcdf_precip", "var_name_precip", "netcdf_pet", "var_name_pet")
    requires_precip = True
    requires_pet_or_temp = True
    requires_scales = True
    requires_calibration_years = True
    consumed_flags = _PRECIP_FLAGS | _TEMPERATURE_FLAGS | _PET_FLAGS | _CALIBRATION_FLAGS | _SCALE_FLAGS
    kernel = staticmethod(_spei)
    worker = staticmethod(run_along_axis_double)
    build_arguments = staticmethod(_spei_arguments)

    @staticmethod
    def input_array_keys(request: _IndexRequest) -> tuple[str, ...]:
        if request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP)
        if request.var_name_pet is None:
            raise ValueError(_UNVALIDATED_PET)
        return (request.var_name_precip, request.var_name_pet)

    @staticmethod
    def variable_attributes(
        request: _IndexRequest, source: xr.DataArray, run: Mapping[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        return _standardized_variable_attributes(
            request,
            source,
            "spei",
            "SPEI",
            "spei",
            run,
        )

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        for scale in arguments.scales:
            for distribution in _SPEI_DISTRIBUTIONS:
                _compute_write_index(
                    _IndexRequest.from_arguments(
                        arguments, index="spei", input_type=input_type, scale=scale, distribution=distribution
                    ),
                    transport,
                )


class _PNPAdapter(_SingleOutputAdapter):
    """Compute Percentage of Normal Precipitation for each requested timescale."""

    index = "pnp"
    input_paths = ("netcdf_precip", "var_name_precip")
    requires_precip = True
    requires_scales = True
    requires_calibration_years = True
    consumed_flags = _PRECIP_FLAGS | _CALIBRATION_FLAGS | _SCALE_FLAGS
    kernel = staticmethod(_pnp)
    worker = staticmethod(run_along_axis)
    input_array_keys = staticmethod(_precipitation_array_key)

    @staticmethod
    def build_arguments(request: _IndexRequest) -> dict[str, Any]:
        return {
            "data_start_year": request.data_start_year,
            "scale": request.scale,
            "calibration_start_year": request.calibration_start_year,
            "calibration_end_year": request.calibration_end_year,
            "periodicity": request.periodicity,
        }

    @staticmethod
    def variable_attributes(
        request: _IndexRequest, source: xr.DataArray, run: Mapping[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        if request.scale is None:
            raise ValueError(_UNVALIDATED_SCALE)
        attrs = build_index_attrs(
            source,
            "pnp",
            index_name="PNP",
            calculation_metadata={"scale": request.scale},
            **(run or {}),
        )
        return "pnp_" + str(request.scale).zfill(2), attrs

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        for scale in arguments.scales:
            _compute_write_index(
                _IndexRequest.from_arguments(arguments, index="pnp", input_type=input_type, scale=scale), transport
            )


class _PETAdapter(_SingleOutputAdapter):
    """Compute PET and make its file available to later pipeline members."""

    index = "pet"
    input_paths = ("netcdf_temp", "var_name_temp")
    consumed_flags = _TEMPERATURE_FLAGS
    kernel = staticmethod(_pet)
    worker = staticmethod(run_along_axis_double)
    coordinate_input = True

    @staticmethod
    def input_array_keys(request: _IndexRequest) -> tuple[str, ...]:
        if request.var_name_temp is None:
            raise ValueError(_UNVALIDATED_TEMP)
        return (request.var_name_temp, LATITUDE_ARRAY_KEY)

    @staticmethod
    def build_arguments(request: _IndexRequest) -> dict[str, Any]:
        return {"data_start_year": request.data_start_year}

    @staticmethod
    def variable_attributes(
        request: _IndexRequest, source: xr.DataArray, run: Mapping[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        attrs = build_index_attrs(
            source,
            "pet_thornthwaite",
            index_name="PET",
            **(run or {}),
        )
        return "pet_thornthwaite", attrs

    @staticmethod
    def prepare_arrays(context: _ComputeContext) -> None:
        latitudes = context.dataset["lat"]
        context.transport.write(LATITUDE_ARRAY_KEY, latitudes.values)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        # A provided PET file replaces computation only when another index consumes it.
        if arguments.netcdf_pet is not None and arguments.index != "pet":
            return

        request = _IndexRequest.from_arguments(arguments, index="pet", input_type=input_type)
        # Intermediate PET stays unpacked so packing cannot change a later index's values.
        request.pack_output = request.pack_output and arguments.index == "pet"
        result = _compute_write_index(request, transport)
        if result is None:
            raise RuntimeError("PET computation should return file and variable name")
        arguments.netcdf_pet, arguments.var_name_pet = result


class _PalmersAdapter(_SharedArrayAdapter):
    """Prepare, compute, and write all five Palmer outputs."""

    index = "palmers"
    input_paths = ("netcdf_precip", "var_name_precip", "netcdf_pet", "var_name_pet", "netcdf_awc", "var_name_awc")
    requires_precip = True
    requires_pet_or_temp = True
    requires_awc = True
    requires_calibration_years = True
    consumed_flags = _PRECIP_FLAGS | _TEMPERATURE_FLAGS | _PET_FLAGS | _AWC_FLAGS | _CALIBRATION_FLAGS
    kernel = staticmethod(_palmers)
    worker = staticmethod(run_palmers)
    # Shared key, output name, CF metadata key, and history display name.
    outputs = (
        (PALMER_RESULT_KEYS[0], "pdsi", "pdsi", "PDSI"),
        (PALMER_RESULT_KEYS[1], "phdi", "phdi", "PHDI"),
        (PALMER_RESULT_KEYS[2], "pmdi", "pmdi", "PMDI"),
        (PALMER_RESULT_KEYS[3], "zindex", "z_index", "Palmer Z-Index"),
        (PALMER_RESULT_KEYS[4], "scpdsi", "scpdsi", "scPDSI"),
    )
    output_keys = tuple(key for key, _var_name, _cf_key, _index_name in outputs)

    @staticmethod
    def validate_arguments(args: argparse.Namespace) -> None:
        # checked before any index of an --index all run writes its output
        if args.periodicity is not compute.Periodicity.monthly:
            msg = "Invalid periodicity argument for Palmer: " + f"'{args.periodicity}' -- only 'monthly' is supported"
            _logger.error(msg)
            raise ValueError(msg)

    @staticmethod
    def input_array_keys(request: _IndexRequest) -> tuple[str, ...]:
        if request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP)
        if request.var_name_pet is None:
            raise ValueError(_UNVALIDATED_PET)
        if request.var_name_awc is None:
            raise ValueError(_UNVALIDATED_AWC)
        return (request.var_name_precip, request.var_name_pet, request.var_name_awc)

    @staticmethod
    def build_arguments(request: _IndexRequest) -> dict[str, Any]:
        return {
            "data_start_year": request.data_start_year,
            "calibration_start_year": request.calibration_start_year,
            "calibration_end_year": request.calibration_end_year,
        }

    @staticmethod
    def prepare_inputs(request: _IndexRequest, dataset: xr.Dataset) -> xr.Dataset:
        """Convert monthly depths and AWC to the inches the Palmer kernel requires."""
        if request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP)
        if request.var_name_pet is None:
            raise ValueError(_UNVALIDATED_PET)
        for var_name in (request.var_name_precip, request.var_name_pet):
            # Out-of-place division also promotes integer input arrays.
            dataset[var_name].values = dataset[var_name].values / 25.4
        if request.netcdf_awc is None or request.var_name_awc is None:
            raise ValueError("Missing the AWC file and/or variable name argument(s)")
        awc_dataset = xr.open_dataset(request.netcdf_awc)
        awc_var_name = request.var_name_awc
        # An absent units attribute means the AWC is already in inches.
        awc_units = str(awc_dataset[awc_var_name].attrs.get("units", "")).strip().lower()
        if awc_units in ("mm", "millimeters", "millimeter"):
            awc_dataset[awc_var_name].values = awc_dataset[awc_var_name].values / 25.4
        elif awc_units and awc_units not in ("inch", "inches"):
            # Use !r so control characters cannot alter log lines or terminal output.
            raise ValueError(f"Unsupported available water capacity units: {awc_units!r}")
        return awc_dataset

    @staticmethod
    def compute(context: _ComputeContext) -> None:
        request = context.request
        if request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP)
        if request.var_name_pet is None:
            raise ValueError(_UNVALIDATED_PET)
        if request.var_name_awc is None:
            raise ValueError(_UNVALIDATED_AWC)
        if context.prepared is None:
            raise RuntimeError("the AWC dataset is opened before the shared arrays are filled")
        transport = context.transport
        awc_array = context.prepared[request.var_name_awc]
        transport.write(request.var_name_awc, awc_array.values)
        for key in _PalmersAdapter.output_keys:
            if key not in transport:
                transport.allocate(key, context.output_shape)
        # Palmer inputs are monthly, so the outputs need no 366-day calendar conversion.
        _parallel_process(request, context.arguments, transport)

    @staticmethod
    def write(context: _ComputeContext) -> None:
        dataset = context.dataset
        source = _output_source(context.request, dataset)
        output_encodings = _trimmed_output_encodings(context.output_encodings, context.output_shape)
        for key, var_name, cf_key, index_name in _PalmersAdapter.outputs:
            index_values = context.transport.read(key, context.output_shape)
            # No Palmer output has a Declared Output Range: NCEI's own PDSI/PHDI/PMDI reach 13.79 and its
            # Z-index 19.74, and a CF reader honouring valid_max would mask those values (#1875).
            attrs = build_index_attrs(source, cf_key, index_name=index_name, **context.output_provenance())
            dataset[var_name] = xr.Variable(
                dims=context.output_dims,
                data=index_values,
                attrs=attrs,
                encoding=output_encodings,
            )
            drop_var_names = [name for name in dataset.data_vars if name != var_name]
            if len(drop_var_names):
                dataset = dataset.drop_vars(names=drop_var_names)
            netcdf_file_name = context.request.output_file_base + "_" + var_name + ".nc"
            write_netcdf_atomic(
                dataset,
                netcdf_file_name,
                engine=context.output_engine,
                pack=context.request.pack_output,
            )

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        _compute_write_index(_IndexRequest.from_arguments(arguments, index="palmers", input_type=input_type), transport)


def _labeled_input(dataset: xr.Dataset, var_name: str, netcdf_file: str) -> xr.DataArray:
    """
    Select an xarray-route input, labeled with its file and global attributes for provenance.

    A variable selected from a Dataset does not carry the Dataset's global
    attributes, so the library could not record them otherwise. A label that
    ``with_source()`` saved in the file is kept. The copy is shallow: the data
    stays lazy and keeps its encoding.

    :param dataset: the opened input file
    :param var_name: the input variable
    :param netcdf_file: the file it was opened from
    :return: the labeled input variable
    """
    return provenance.label_opened_input(dataset[var_name], uri=netcdf_file, opened=dataset)


def _time_whole_chunks(input_type: DatasetLayout) -> dict[str, Any]:
    """
    Dask chunks for a daily input of an xarray-backed index: time whole, space split.

    The recurrences and annual statistics behind these indices run sequentially
    over time but independently per grid cell/division, and their xarray
    adapters require the time axis in a single Dask chunk: keeping time whole
    and chunking the spatial axes means the multi-decade daily inputs are never
    all resident at once.

    :param input_type: the input type determined by argument validation
    :return: the chunk sizes to open the input with
    """
    if input_type == DatasetLayout.GRID:
        return {"lat": "auto", "lon": "auto", "time": -1}
    if input_type == DatasetLayout.DIVISIONS:
        return {"division": "auto", "time": -1}
    return {"time": -1}


def _write_xarray_index(
    request: _IndexRequest,
    values: xr.DataArray,
    output_file: str,
    source: xr.DataArray,
) -> None:
    """
    Write an xarray-computed index to NetCDF, honoring ``--chunksizes``.

    :param request: the index's request
    :param values: the computed index, already named for its output variable
    :param output_file: the NetCDF file to write
    :param source: the input variable whose on-disk chunks ``--chunksizes input`` copies
    """
    # honor --chunksizes input by copying the source variable's on-disk chunks
    # to the output variable, trimmed to the written shape; pin the
    # HDF5-backed writer so copied chunk sizes are always honored
    output_encodings = None
    if request.chunksizes == "input":
        input_chunksizes = source.encoding.get("chunksizes")
        if input_chunksizes:
            output_encodings = _trimmed_output_encodings({"chunksizes": input_chunksizes}, values.shape)
    output_engine = hdf5_engine() if output_encodings else None
    if output_encodings:
        values.encoding.update(output_encodings)

    _logger.info("Writing %s values to file: %s", request.index.upper(), output_file)

    # to_netcdf() truncates its target before the lazy computation runs, so a
    # kernel error would leave a hollow file in place of any earlier output:
    # write beside the target and replace it only once the values are written
    write_netcdf_atomic(values, output_file, engine=output_engine, pack=request.pack_output)


_UNVALIDATED_PRECIP_INPUT = "the precipitation input was not validated"


class _KBDIAdapter(_IndexAdapter):
    """Use the fire xarray path without shared-array calendar or unit conversion."""

    index = "kbdi"
    input_paths = ("netcdf_precip", "var_name_precip", "netcdf_temp", "var_name_temp")
    requires_precip = True
    consumed_flags = _PRECIP_FLAGS | _TEMPERATURE_FLAGS | frozenset({"kbdi_units", "kbdi_initial"})

    @staticmethod
    def validate_arguments(args: argparse.Namespace) -> None:
        if args.periodicity is not compute.Periodicity.daily:
            msg = "Invalid periodicity argument for KBDI: " + f"'{args.periodicity}' -- only 'daily' is supported"
            _logger.error(msg)
            raise ValueError(msg)
        if args.netcdf_temp is None:
            msg = "Missing the required temperature file argument"
            _logger.error(msg)
            raise ValueError(msg)
        if args.var_name_temp is None:
            msg = "Missing temperature variable name"
            _logger.error(msg)
            raise ValueError(msg)

    @staticmethod
    def validate_inputs(args: argparse.Namespace, context: _InputContext) -> None:
        with xr.open_dataset(args.netcdf_temp) as dataset_temp:
            if args.var_name_temp not in dataset_temp.variables:
                msg = (
                    f"Invalid temperature variable name: '{args.var_name_temp}'"
                    + f" does not exist in temperature file '{args.netcdf_temp}'"
                )
                _logger.error(msg)
                raise ValueError(msg)
            dimensions_temp = dataset_temp[args.var_name_temp].dims
            # Compare names, not storage order, because fire.kbdi() aligns dimensions by name.
            if set(dimensions_temp) != set(context.dimensions):
                msg = (
                    f"Invalid dimensions of the temperature variable: {dimensions_temp} "
                    + f"(expected the precipitation variable dimensions: {context.dimensions})"
                )
                _logger.error(msg)
                raise ValueError(msg)
            if not np.array_equal(context.times, dataset_temp["time"].values[:]):
                msg = "Precipitation and temperature variables contain non-matching times"
                _logger.error(msg)
                raise ValueError(msg)
            _KBDIAdapter._validate_coordinates(dataset_temp, context)

    @staticmethod
    def _validate_coordinates(dataset_temp: xr.Dataset, context: _InputContext) -> None:
        if context.input_type == DatasetLayout.GRID:
            if context.latitudes is None:
                raise ValueError("the input latitudes were not validated")
            if context.longitudes is None:
                raise ValueError("the input longitudes were not validated")
            if not _same_cells(reference=context.latitudes, other=dataset_temp["lat"].values):
                msg = "Precipitation and temperature variables contain non-matching latitudes"
                _logger.error(msg)
                raise ValueError(msg)
            if not _same_cells(reference=context.longitudes, other=dataset_temp["lon"].values):
                msg = "Precipitation and temperature variables contain non-matching longitudes"
                _logger.error(msg)
                raise ValueError(msg)
        elif context.input_type == DatasetLayout.DIVISIONS:
            if context.divisions is None:
                raise ValueError("the input divisions were not validated")
            if not np.array_equal(context.divisions, dataset_temp["division"][:]):
                msg = "Precipitation and temperature variables contain non-matching division IDs"
                _logger.error(msg)
                raise ValueError(msg)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        request = _IndexRequest.from_arguments(arguments, index="kbdi", input_type=input_type)
        if request.netcdf_precip is None or request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP_INPUT)
        if request.netcdf_temp is None or request.var_name_temp is None:
            raise ValueError("the temperature input was not validated")
        chunks = _time_whole_chunks(request.input_type)
        with (
            _open_with_default_chunks(xr.open_dataset, request.netcdf_precip, chunks=chunks) as dataset_precip,
            _open_with_default_chunks(xr.open_dataset, request.netcdf_temp, chunks=chunks) as dataset_temp,
        ):
            # Resolve defaults here so flags for other indices remain detectable as unused.
            units: Literal["metric", "imperial"] = arguments.kbdi_units or "metric"
            initial_kbdi: float = 0.0 if arguments.kbdi_initial is None else arguments.kbdi_initial
            # validation accepts coordinates that differ by rounding, but fire.kbdi() does not,
            # so put the temperature on the precipitation grid
            precipitation, temperature = xr.align(
                _labeled_input(dataset_precip, request.var_name_precip, request.netcdf_precip),
                _labeled_input(dataset_temp, request.var_name_temp, request.netcdf_temp),
                join="override",
                copy=False,
            )
            kbdi_values = fire.kbdi(precipitation, temperature, units=units, initial_kbdi=initial_kbdi)
            if not isinstance(kbdi_values, xr.DataArray):
                raise TypeError("KBDI computation must return an xarray.DataArray")
            kbdi_values.name = "kbdi_imperial" if units == "imperial" else "kbdi"
            output_file = f"{request.output_file_base}_{kbdi_values.name}.nc"
            _write_xarray_index(
                request,
                kbdi_values,
                output_file,
                precipitation,
            )


class _PEAdapter(_IndexAdapter):
    """Compute PE and supply its file to indices that require it."""

    index = "pe"
    input_paths = ("netcdf_precip", "var_name_precip")
    requires_precip = True
    consumed_flags = _PRECIP_FLAGS
    validate_arguments = staticmethod(_validate_flood_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        request = _IndexRequest.from_arguments(arguments, index="pe", input_type=input_type)
        if request.netcdf_precip is None or request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP_INPUT)
        # Intermediate PE stays unpacked, as intermediate PET does.
        request.pack_output = request.pack_output and arguments.index == "pe"
        with _open_with_default_chunks(
            xr.open_dataset, request.netcdf_precip, chunks=_time_whole_chunks(input_type)
        ) as dataset_precip:
            precipitation = _labeled_input(dataset_precip, request.var_name_precip, request.netcdf_precip)
            pe_values = flood.effective_precipitation(precipitation)
            pe_values.name = "pe"
            output_file = f"{request.output_file_base}_pe.nc"
            _write_xarray_index(request, pe_values, output_file, precipitation)
        arguments.netcdf_pe, arguments.var_name_pe = output_file, "pe"


def _run_from_pe(
    arguments: argparse.Namespace,
    input_type: DatasetLayout,
    index: str,
    compute_index: Callable[[xr.DataArray], xr.DataArray],
    transport: Transport,
) -> None:
    """
    Compute an index from effective precipitation, computing PE first if it was not provided.

    :param arguments: the parsed command line arguments
    :param input_type: the input type determined by argument validation
    :param index: the index to compute
    :param compute_index: the flood module's xarray call that computes the index from PE
    """
    if arguments.netcdf_pe is None:
        _registry_for("pe").run(arguments, input_type, transport)

    request = _IndexRequest.from_arguments(arguments, index=index, input_type=input_type)
    if request.netcdf_pe is None or request.var_name_pe is None:
        raise ValueError("the PE input was not validated")

    with _open_with_default_chunks(
        xr.open_dataset, request.netcdf_pe, chunks=_time_whole_chunks(input_type)
    ) as dataset_pe:
        pe = _labeled_input(dataset_pe, request.var_name_pe, request.netcdf_pe)
        index_values = compute_index(pe)

        # the xarray route names the result after its PE input
        index_values.name = index
        _write_xarray_index(request, index_values, f"{request.output_file_base}_{index}.nc", pe)


class _EDIAdapter(_IndexAdapter):
    """Compute the Effective Drought Index from supplied or computed PE."""

    index = "edi"
    input_paths = ("netcdf_pe", "var_name_pe")
    requires_pe = True
    consumed_flags = _PRECIP_FLAGS | _PE_FLAGS | _CALIBRATION_FLAGS
    validate_arguments = staticmethod(_validate_flood_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        _run_from_pe(
            arguments,
            input_type,
            "edi",
            lambda pe: flood.edi(
                pe,
                calibration_year_initial=arguments.calibration_start_year,
                calibration_year_final=arguments.calibration_end_year,
            ),
            transport,
        )


class _FloodIndexAdapter(_IndexAdapter):
    """Compute the Flood Index from supplied or computed PE."""

    index = "flood_index"
    input_paths = ("netcdf_pe", "var_name_pe")
    requires_pe = True
    consumed_flags = _PRECIP_FLAGS | _PE_FLAGS | _CALIBRATION_FLAGS | frozenset({"year_start_month"})
    validate_arguments = staticmethod(_validate_flood_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        _run_from_pe(
            arguments,
            input_type,
            "flood_index",
            lambda pe: flood.flood_index(
                pe,
                calibration_year_initial=arguments.calibration_start_year,
                calibration_year_final=arguments.calibration_end_year,
                year_start_month=arguments.year_start_month,
            ),
            transport,
        )


class _APIAdapter(_IndexAdapter):
    """Compute the Antecedent Precipitation Index through xarray."""

    index = "api"
    input_paths = ("netcdf_precip", "var_name_precip")
    requires_precip = True
    consumed_flags = _PRECIP_FLAGS | frozenset({"api_k"})
    validate_arguments = staticmethod(_validate_flood_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        request = _IndexRequest.from_arguments(arguments, index="api", input_type=input_type)
        if request.netcdf_precip is None or request.var_name_precip is None:
            raise ValueError(_UNVALIDATED_PRECIP_INPUT)
        with _open_with_default_chunks(
            xr.open_dataset, request.netcdf_precip, chunks=_time_whole_chunks(input_type)
        ) as dataset_precip:
            precipitation = _labeled_input(dataset_precip, request.var_name_precip, request.netcdf_precip)
            api_values = flood.antecedent_precipitation_index(precipitation, arguments.api_k)
            if not isinstance(api_values, xr.DataArray):
                raise TypeError("API computation must return an xarray.DataArray")
            api_values.name = "api"
            _write_xarray_index(request, api_values, f"{request.output_file_base}_api.nc", precipitation)


# the request fields naming each energy index's input file and variable
_ENERGY_INPUT_FIELDS: tuple[tuple[str, str], ...] = (
    ("netcdf_temp", "var_name_temp"),
    ("netcdf_wind", "var_name_wind"),
    ("netcdf_values", "var_name_values"),
)

_UNVALIDATED_BASE = "the base temperature was not validated"
_UNVALIDATED_HEIGHT = "the wind-profile heights were not validated"


def _energy_input(request: _IndexRequest) -> tuple[str, str]:
    """
    Return the file and variable name of the series an energy index transforms.

    :param request: the index's request
    :return: the input file and its variable name
    :raise ValueError: if the request names no energy input
    """
    for netcdf_field, var_name_field in _ENERGY_INPUT_FIELDS:
        netcdf_file: str | None = getattr(request, netcdf_field)
        if netcdf_file is not None:
            var_name: str | None = getattr(request, var_name_field)
            if var_name is None:
                raise ValueError("the input variable name was not validated")
            return netcdf_file, var_name

    msg = f"No input series was validated for {request.index}"
    _logger.error(msg)
    raise ValueError(msg)


def _run_energy_index(
    arguments: argparse.Namespace,
    input_type: DatasetLayout,
    index: str,
    transform: Callable[..., xr.DataArray],
    *,
    scale: int | None = None,
    name_suffix: str = "",
) -> None:
    """
    Compute one energy index through the energy module's xarray API.

    The energy indices compute through xarray only, as the fire and flood
    indices do: their adapters stamp the CF metadata, keep Dask arrays lazy,
    and transform each grid cell independently. The output variable is named
    for its CF registry entry, plus the Timescale and output scale for the
    standardized indices. Hourly names also carry the periodicity to keep
    them separate from existing daily and monthly outputs.

    :param arguments: the parsed command line arguments
    :param input_type: the input type determined by argument validation
    :param index: the energy index being computed
    :param transform: the energy call that computes it from the input series
    :param scale: the time scale computed, for a scaled index
    :param name_suffix: appended to the output variable name, for an index whose
        output name distinguishes the arguments it was computed with
    """
    request = _IndexRequest.from_arguments(arguments, index=index, input_type=input_type, scale=scale)
    netcdf_file, variable = _energy_input(request)

    with _open_with_default_chunks(xr.open_dataset, netcdf_file, chunks=_time_whole_chunks(input_type)) as dataset:
        source = _labeled_input(dataset, variable, netcdf_file)
        index_values = transform(source)

        # name the output for its registry entry rather than its input variable
        name = _ENERGY_OUTPUT_NAMES[index] + name_suffix
        if scale is not None:
            name += "_" + str(scale).zfill(2)
            if request.periodicity is compute.Periodicity.hourly:
                name += "_hourly"
            if request.output_scale != "normal":
                name += "_" + request.output_scale
        index_values.name = name

        _write_xarray_index(request, index_values, f"{request.output_file_base}_{index_values.name}.nc", source)


class _EnergyAdapter(_IndexAdapter):
    """Declare the CF output name used by the shared xarray energy runner."""

    output_name: str


class _HDDAdapter(_EnergyAdapter):
    """Compute heating degree days through xarray."""

    index = "hdd"
    output_name = "heating_degree_days"
    input_paths = ("netcdf_temp", "var_name_temp")
    consumed_flags = _TEMPERATURE_FLAGS | frozenset({"heating_base_temperature"})
    validate_arguments = staticmethod(_validate_degree_day_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        if arguments.heating_base_temperature is None:
            raise ValueError(_UNVALIDATED_BASE)
        _run_energy_index(
            arguments,
            input_type,
            "hdd",
            partial(energy.heating_degree_days, base_temperature=arguments.heating_base_temperature),
        )


class _CDDAdapter(_EnergyAdapter):
    """Compute cooling degree days through xarray."""

    index = "cdd"
    output_name = "cooling_degree_days"
    input_paths = ("netcdf_temp", "var_name_temp")
    consumed_flags = _TEMPERATURE_FLAGS | frozenset({"cooling_base_temperature"})
    validate_arguments = staticmethod(_validate_degree_day_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        if arguments.cooling_base_temperature is None:
            raise ValueError(_UNVALIDATED_BASE)
        _run_energy_index(
            arguments,
            input_type,
            "cdd",
            partial(energy.cooling_degree_days, base_temperature=arguments.cooling_base_temperature),
        )


class _EDDAdapter(_EnergyAdapter):
    """Compute energy degree days through xarray."""

    index = "edd"
    output_name = "energy_degree_days"
    input_paths = ("netcdf_temp", "var_name_temp")
    consumed_flags = _TEMPERATURE_FLAGS | frozenset({"heating_base_temperature", "cooling_base_temperature"})
    validate_arguments = staticmethod(_validate_degree_day_arguments)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        if arguments.heating_base_temperature is None or arguments.cooling_base_temperature is None:
            raise ValueError(_UNVALIDATED_BASE)
        _run_energy_index(
            arguments,
            input_type,
            "edd",
            partial(
                energy.energy_degree_days,
                heating_base_temperature=arguments.heating_base_temperature,
                cooling_base_temperature=arguments.cooling_base_temperature,
            ),
        )


class _WindProfileAdapter(_EnergyAdapter):
    """Compute hub-height wind speed with the selected profile method."""

    index = "wind_profile"
    output_name = "hub_height_wind_speed"
    input_paths = ("netcdf_wind", "var_name_wind")
    requires_wind = True
    consumed_flags = _WIND_FLAGS | frozenset(
        {"reference_height", "hub_height", "wind_profile_method", "wind_shear_alpha", "roughness_length"}
    )

    @staticmethod
    def validate_arguments(args: argparse.Namespace) -> None:
        if args.hub_height is None:
            msg = "Missing the required --hub_height argument"
            _logger.error(msg)
            raise ValueError(msg)
        if args.wind_profile_method == "log":
            if args.roughness_length is None:
                msg = "Missing the required --roughness_length argument for the log wind profile"
                _logger.error(msg)
                raise ValueError(msg)
            if args.wind_shear_alpha is not None:
                msg = "The --wind_shear_alpha argument is not applicable to the log wind profile"
                _logger.error(msg)
                raise ValueError(msg)
        elif args.roughness_length is not None:
            msg = "The --roughness_length argument requires --wind_profile_method log"
            _logger.error(msg)
            raise ValueError(msg)

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        if arguments.hub_height is None:
            raise ValueError(_UNVALIDATED_HEIGHT)
        reference_height = 10.0 if arguments.reference_height is None else arguments.reference_height
        if arguments.wind_profile_method == "log":
            transform = partial(
                energy.hub_height_wind_speed,
                reference_height=reference_height,
                hub_height=arguments.hub_height,
                method="log",
                roughness_length=arguments.roughness_length,
            )
            _run_energy_index(arguments, input_type, "wind_profile", transform, name_suffix="_log")
            return
        alpha = 1 / 7 if arguments.wind_shear_alpha is None else arguments.wind_shear_alpha
        transform = partial(
            energy.hub_height_wind_speed,
            reference_height=reference_height,
            hub_height=arguments.hub_height,
            method="power",
            alpha=alpha,
        )
        _run_energy_index(arguments, input_type, "wind_profile", transform)


class _SREPIAdapter(_EnergyAdapter):
    """Compute SREPI for each requested timescale."""

    index = "srepi"
    output_name = "srepi"
    input_paths = ("netcdf_values", "var_name_values")
    requires_values = True
    requires_scales = True
    consumed_flags = _VALUES_FLAGS | _CALIBRATION_FLAGS | _SCALE_FLAGS

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        for scale in arguments.scales:
            _run_energy_index(
                arguments,
                input_type,
                "srepi",
                partial(
                    energy.srepi,
                    scale=scale,
                    periodicity=arguments.periodicity,
                    calibration_year_initial=arguments.calibration_start_year,
                    calibration_year_final=arguments.calibration_end_year,
                    output_scale=arguments.output_scale or "normal",
                    zero_handling=arguments.zero_handling,
                ),
                scale=scale,
            )


class _DemandIndexAdapter(_EnergyAdapter):
    """Compute the standardized demand index for each requested timescale."""

    index = "demand_index"
    output_name = "standardized_demand_index"
    input_paths = ("netcdf_values", "var_name_values")
    requires_values = True
    requires_scales = True
    consumed_flags = _VALUES_FLAGS | _CALIBRATION_FLAGS | _SCALE_FLAGS

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        for scale in arguments.scales:
            _run_energy_index(
                arguments,
                input_type,
                "demand_index",
                partial(
                    energy.standardized_demand_index,
                    scale=scale,
                    periodicity=arguments.periodicity,
                    calibration_year_initial=arguments.calibration_start_year,
                    calibration_year_final=arguments.calibration_end_year,
                    output_scale=arguments.output_scale or "normal",
                    zero_handling=arguments.zero_handling,
                ),
                scale=scale,
            )


class _SRLIAdapter(_EnergyAdapter):
    """Compute SRLI for each requested timescale."""

    index = "srli"
    output_name = "srli"
    input_paths = ("netcdf_values", "var_name_values")
    requires_values = True
    requires_scales = True
    consumed_flags = _VALUES_FLAGS | _CALIBRATION_FLAGS | _SCALE_FLAGS

    @staticmethod
    def run(arguments: argparse.Namespace, input_type: DatasetLayout, transport: Transport) -> None:
        for scale in arguments.scales:
            _run_energy_index(
                arguments,
                input_type,
                "srli",
                partial(
                    energy.srli,
                    scale=scale,
                    periodicity=arguments.periodicity,
                    calibration_year_initial=arguments.calibration_start_year,
                    calibration_year_final=arguments.calibration_end_year,
                    output_scale=arguments.output_scale or "normal",
                ),
                scale=scale,
            )


_INDEX_REGISTRY: dict[str, _IndexAdapter] = {
    adapter.index: adapter
    for adapter in (
        _SPIAdapter(),
        _SPEIAdapter(),
        _PNPAdapter(),
        _PETAdapter(),
        _PalmersAdapter(),
        _KBDIAdapter(),
        _PEAdapter(),
        _EDIAdapter(),
        _FloodIndexAdapter(),
        _APIAdapter(),
        _HDDAdapter(),
        _CDDAdapter(),
        _EDDAdapter(),
        _WindProfileAdapter(),
        _SREPIAdapter(),
        _DemandIndexAdapter(),
        _SRLIAdapter(),
    )
}

_ENERGY_OUTPUT_NAMES = {
    adapter.index: adapter.output_name for adapter in _INDEX_REGISTRY.values() if isinstance(adapter, _EnergyAdapter)
}

# the indices behind each --index value, in the order they are run: PET runs
# before the indices that consume its output when no PET input was provided
_INDEX_PIPELINES: dict[str, tuple[str, ...]] = {
    "spi": ("spi",),
    "spei": ("pet", "spei"),
    "pnp": ("pnp",),
    "scaled": ("spi", "pet", "spei", "pnp"),
    "pet": ("pet",),
    "palmers": ("pet", "palmers"),
    "kbdi": ("kbdi",),
    # EDI and the Flood Index compute PE first when no PE file was provided, so
    # each names only itself here: the PE step reads the precipitation input
    # that a provided PE file replaces
    "pe": ("pe",),
    "edi": ("edi",),
    "flood_index": ("flood_index",),
    "api": ("api",),
    "hdd": ("hdd",),
    "cdd": ("cdd",),
    "edd": ("edd",),
    "wind_profile": ("wind_profile",),
    "srepi": ("srepi",),
    "demand_index": ("demand_index",),
    "srli": ("srli",),
    "all": ("spi", "pet", "spei", "pnp", "palmers"),
}


def _registry_for(index: str) -> _IndexAdapter:
    """
    Return the registration of one computable index.

    :param str index: the index's name
    :return: the index's registration
    :raise ValueError: if no index is registered under that name
    """
    try:
        return _INDEX_REGISTRY[index]
    except KeyError:
        raise ValueError(f"Unsupported index: '{index}'") from None


def _handlers_for_index(index: str) -> tuple[_IndexAdapter, ...]:
    """
    Return the registrations behind an ``--index`` value, in execution order.

    :param str index: the ``--index`` value, which may be an aggregate of
        several indices
    :return: the registrations of the indices that value runs
    :raise ValueError: if no pipeline is registered under that name
    """
    try:
        pipeline = _INDEX_PIPELINES[index]
    except KeyError:
        raise ValueError(f"Unsupported index: '{index}'") from None

    return tuple(_INDEX_REGISTRY[name] for name in pipeline)


def _shared_array_adapter(index: str) -> _SharedArrayAdapter:
    adapter = _registry_for(index)
    if not isinstance(adapter, _SharedArrayAdapter):
        raise TypeError(f"the '{index}' index does not compute from shared arrays")
    return adapter


def _build_parser() -> argparse.ArgumentParser:
    """Build the command line argument parser.

    Every index-specific argument is consumed by at least one registration; the
    universal arguments are the ones every ``--index`` value accepts.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        help="Indices to compute",
        choices=list(_INDEX_PIPELINES),
        required=True,
    )
    _add_common_spi_arguments(parser)
    parser.add_argument(
        "--zero_handling",
        choices=list(compute._ZERO_HANDLING_MODES),
        default="classic",
        help="SPI zero placement: classic (default), center_of_mass, or mean_zero",
    )
    parser.add_argument(
        "--netcdf_temp",
        help="Temperature NetCDF file to be used as input for indices computations",
    )
    parser.add_argument(
        "--var_name_temp",
        help="Temperature variable name used in the temperature NetCDF file",
    )
    parser.add_argument(
        "--netcdf_pet",
        help="PET NetCDF file to be used as input for SPEI and/or Palmer computations",
    )
    parser.add_argument("--var_name_pet", help="PET variable name used in the PET NetCDF file")
    parser.add_argument(
        "--netcdf_awc",
        help="Available water capacity NetCDF file to be used as input for the Palmer computations",
    )
    parser.add_argument(
        "--var_name_awc",
        help="Available water capacity variable name used in the AWC NetCDF file",
    )
    parser.add_argument(
        "--netcdf_pe",
        help="Effective precipitation NetCDF file to be used as input for EDI and Flood Index computations,"
        " in place of a precipitation file",
    )
    parser.add_argument("--var_name_pe", help="Effective precipitation variable name used in the PE NetCDF file")
    parser.add_argument(
        "--year_start_month",
        help="Calendar month (1-12) on which each year of Flood Index annual maxima starts",
        type=int,
        choices=range(1, 13),
        metavar="{1..12}",
    )
    parser.add_argument(
        "--api_k",
        help="Daily decay constant of the Antecedent Precipitation Index, strictly between 0 and 1",
        type=float,
    )
    parser.add_argument(
        "--kbdi_units",
        help="Units of the KBDI input and output values (default: metric)",
        choices=["metric", "imperial"],
        required=False,
    )
    parser.add_argument(
        "--kbdi_initial",
        help="Initial KBDI value (default: 0.0)",
        type=float,
        required=False,
    )
    parser.add_argument(
        "--netcdf_wind",
        help="Wind speed NetCDF file to be used as input for the wind-profile computation",
    )
    parser.add_argument("--var_name_wind", help="Wind speed variable name used in the wind speed NetCDF file")
    parser.add_argument(
        "--netcdf_values",
        help="NetCDF file holding the production, degree-day, or residual-load series to standardize",
    )
    parser.add_argument("--var_name_values", help="Variable name of the series to standardize")
    parser.add_argument(
        "--heating_base_temperature",
        help="Heating base temperature in °C, for the heating and energy degree days",
        type=float,
    )
    parser.add_argument(
        "--cooling_base_temperature",
        help="Cooling base temperature in °C, for the cooling and energy degree days",
        type=float,
    )
    parser.add_argument(
        "--reference_height",
        help="Height in metres of the wind speed input (default: 10)",
        type=float,
    )
    parser.add_argument("--hub_height", help="Turbine hub height in metres", type=float)
    parser.add_argument(
        "--wind_profile_method",
        help="Wind profile extrapolation: power (default) or log",
        choices=["power", "log"],
    )
    parser.add_argument(
        "--wind_shear_alpha",
        help="Power-law shear exponent (default: 1/7)",
        type=float,
    )
    parser.add_argument(
        "--roughness_length",
        help="Surface roughness length in metres, required by the log profile",
        type=float,
    )
    parser.add_argument(
        "--chunksizes",
        help="Output file chunksizes. Can be 'none' (default), or 'input' to match input chunks",
        choices=["none", "input"],
        required=False,
        default="none",
    )
    parser.add_argument(
        "--pack",
        dest="pack_output",
        help=(
            "EXPERIMENTAL. Compress the output variables, storing each as int16 with a 1e-4 "
            "scale_factor when all its values fit within +/-3.2767 (max error 5e-5) "
            "and as float32 otherwise. A PET or PE file that a later index reads is written "
            "unpacked. Off by default, which keeps the default float64 output."
        ),
        action="store_true",
        default=False,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """
    Perform climate indices processing on NetCDF datasets, which may be
    gridded, US climate division, or single-location time-series inputs.

    :param argv: command line arguments; defaults to ``sys.argv[1:]`` when omitted.

    Example command line arguments for SPI only using monthly precipitation input:

    --index spi
    --periodicity monthly
    --scales 1 2 3 6 9 12 24
    --calibration_start_year 1998
    --calibration_end_year 2016
    --netcdf_precip example_data/nclimgrid_prcp_lowres.nc
    --var_name_precip prcp
    --output_file_base ~/data/test/spi/nclimgrid_lowres
    """
    configure_logging()
    try:
        # log some timing info, used later for elapsed time
        start_datetime = datetime.now()
        _logger.info("Start time:    %s", start_datetime)

        # parse the command line arguments
        parser = _build_parser()
        arguments = parser.parse_args(argv)

        process_climate_indices(arguments=arguments)

        # report the elapsed time
        end_datetime = datetime.now()
        _logger.info("End time:      %s", end_datetime)
        elapsed = end_datetime - start_datetime
        _logger.info("Elapsed time:  %s", elapsed)

    except Exception:
        _logger.exception("Failed to complete", exc_info=True)
        raise


def process_climate_indices(
    arguments: argparse.Namespace,
) -> None:
    """
    Process climate indices based on the provided arguments.

    :param arguments: the parsed command line arguments
    :return: The results of the climate indices processing
    """

    try:
        # validate the arguments and determine the input type
        input_type = _validate_args(arguments)

        # a fresh transport per invocation, so result storage retained from an
        # earlier invocation in this process (with a possibly incompatible
        # shape) is never reused
        transport = Transport(_worker_count(arguments.multiprocessing, multiprocessing.cpu_count()))

        # apply the worker limit to the Dask-backed xarray indices as well as
        # the multiprocessing.Pool indices driven through Transport
        with _dask_workers(arguments.multiprocessing):
            # run every index behind the --index value, in pipeline order
            for handler in _handlers_for_index(arguments.index):
                handler.run(arguments, input_type, transport)

    except Exception:
        _logger.exception("Failed to complete", exc_info=True)
        raise

    return None


if __name__ == "__main__":
    # (please do not remove -- useful for running as a script when debugging)

    # Under "python -m climate_indices" the functions above belong to the module
    # "__main__", which spawn and forkserver workers do not load for a package, so
    # they could not unpickle the index functions and the pool would wait forever.
    # The same functions imported by package name are importable in every worker.
    # A file that is run by its path has no __spec__. Workers load that file, so it
    # keeps its own main, even when another copy of the package is installed.
    if __spec__ is not None:
        from climate_indices.__main__ import main  # ty: ignore[missing-module-member]

    main()
