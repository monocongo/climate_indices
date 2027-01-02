"""Xarray adapter layer for climate indices computation.

This module provides type detection and routing infrastructure to enable transparent
dispatch between NumPy array and xarray DataArray inputs. It implements Architecture
Decisions 1 (Wrapper Approach) and 2 (Decorator Pattern) from Epic 2.

The design philosophy:
- Existing NumPy functions in indices.py remain unchanged
- Type detection is purely classification—no coercion or data transformation
- Unsupported types receive clear, actionable error messages
- The adapter layer is isolated in this module for maintainability

References:
    Architecture Decision 1: Wrapper Approach (NumPy core + xarray adapter)
    Architecture Decision 2: Decorator Pattern (@xarray_adapter)

The xarray index API and the public adapter interface are stable from 3.1.0
(ADR-0012). Like the NumPy computation core, they introduce no breaking changes
in minor versions. The compound Dataset routes are separate and remain beta.
"""

from __future__ import annotations

import copy
import datetime
import functools
import inspect
import json
import warnings
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, NamedTuple, TypeVar, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import structlog.stdlib
import xarray as xr

from climate_indices import _distributions, compute, provenance, utils
from climate_indices._calibration_period import (
    FIT_POLICY,
    MIN_CALIBRATION_YEARS,
    CalibrationPeriod,
    kernel_calibration,
    resolve_calibration_period,
    resolve_unfolded_calibration_period,
)
from climate_indices.cf_metadata_registry import (
    CF_METADATA,
    _spi_zero_handling_attributes,
    declared_range,
    output_scale_key,
    registry_attributes,
)
from climate_indices.drought import eto, indices, palmer, pm_eto
from climate_indices.exceptions import (
    ClimateIndicesWarning,
    CoordinateValidationError,
    InputAlignmentWarning,
    InputTypeError,
    InsufficientDataError,
    PeriodicityError,
)
from climate_indices.logging_config import get_logger
from climate_indices.validation import (
    InputType,
    detect_input_type,
    validate_dask_chunks,
    validate_time_dimension,
    validate_time_monotonicity,
)


def _log() -> structlog.stdlib.BoundLogger:
    """Return a logger resolved at call time.

    Tests reset structlog globals between cases. Resolving lazily avoids
    holding a stale logger that bypasses stdlib handlers/capture after reset.
    """
    return get_logger(__name__)


# history attribute formatting
_HISTORY_SEPARATOR = "\n"
_HISTORY_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _infer_data_start_year(time_coord: xr.DataArray) -> int:
    """Extract the starting year from a time coordinate.

    Args:
        time_coord: xarray DataArray containing datetime values

    Returns:
        Year of the first timestamp in the coordinate

    Raises:
        CoordinateValidationError: If time coordinate is empty or not datetime-like
    """
    if len(time_coord) == 0:
        raise CoordinateValidationError(
            message="Time coordinate is empty - cannot infer data_start_year",
            coordinate_name="time",
            reason="empty coordinate",
        )

    try:
        first_timestamp = pd.Timestamp(time_coord.values[0])
        return int(first_timestamp.year)
    except (TypeError, ValueError) as e:
        raise CoordinateValidationError(
            message=f"Time coordinate must be datetime-like to infer data_start_year: {e}",
            coordinate_name="time",
            reason="not datetime-like",
        ) from e


def _match_supported_periodicity(time_coord: xr.DataArray) -> compute.Periodicity | None:
    """Recognize the supported calendar layouts without calling xr.infer_freq.

    xr.infer_freq accounts for roughly 97% of the calendar-contract check, which is
    charged on every xarray call, so the layouts the library actually supports are
    matched here with vectorized datetime64 arithmetic instead. Anything this does
    not recognize returns None so the caller can fall back to xr.infer_freq, whose
    exact frequency string is still wanted for error messages.

    Args:
        time_coord: xarray DataArray containing datetime values.

    Returns:
        Periodicity.monthly for consecutive month-start or month-end values,
        Periodicity.daily for consecutive calendar days, Periodicity.hourly for
        consecutive hours, else None.
    """
    values = np.asarray(time_coord.values)
    if not np.issubdtype(values.dtype, np.datetime64):
        return None

    # a supported coordinate lands exactly on hour boundaries; a sub-hourly step
    # (30 minutes, 15 minutes) must not be read as hourly
    hours = values.astype("datetime64[h]")
    if not np.array_equal(hours.astype(values.dtype), values):
        return None

    hour_offsets = hours.astype("int64")
    hour_deltas = np.diff(hour_offsets)
    if hour_deltas.size == 0:
        return None

    if np.all(hour_deltas == 1):
        return compute.Periodicity.hourly

    # a supported daily coordinate also lands exactly on day boundaries; anything
    # with a sub-daily component (12-hourly) must not be read as daily
    days = values.astype("datetime64[D]")
    if not np.array_equal(days.astype(values.dtype), values):
        return None

    day_offsets = days.astype("int64")
    deltas = np.diff(day_offsets)
    if deltas.size == 0:
        return None

    if np.all(deltas == 1):
        return compute.Periodicity.daily

    # month-length gaps alone are ambiguous, so require every value to sit on a
    # month start or every value to sit on a month end; combined with the gap
    # bound this rules out skipped months
    if not np.all((deltas >= 28) & (deltas <= 31)):
        return None

    months = days.astype("datetime64[M]")
    if np.all(days == months.astype("datetime64[D]")):
        return compute.Periodicity.monthly

    next_days = days + np.timedelta64(1, "D")
    if np.all(next_days.astype("datetime64[M]") != months):
        return compute.Periodicity.monthly

    return None


def _infer_periodicity(time_coord: xr.DataArray) -> compute.Periodicity:
    """Infer periodicity from time coordinate frequency.

    Args:
        time_coord: xarray DataArray containing datetime values

    Returns:
        Periodicity.monthly for month-start/end frequencies
        Periodicity.daily for daily frequency
        Periodicity.hourly for hourly frequency

    Raises:
        CoordinateValidationError: If frequency cannot be inferred or is unsupported
    """
    # xarray's infer_freq requires at least 3 values
    if len(time_coord) < 3:
        raise CoordinateValidationError(
            message="Time coordinate must have at least 3 values to infer periodicity",
            coordinate_name="time",
            reason="insufficient data points",
        )

    supported_periodicity = _match_supported_periodicity(time_coord)
    if supported_periodicity is not None:
        return supported_periodicity

    freq = xr.infer_freq(time_coord)

    if freq is None:
        raise CoordinateValidationError(
            message="Could not infer frequency from time coordinate - ensure regular spacing",
            coordinate_name="time",
            reason="irregular frequency",
        )

    # map pandas frequency strings to Periodicity
    # MS = month start, ME = month end, M = legacy month end
    if freq in ("MS", "ME", "M"):
        return compute.Periodicity.monthly
    elif freq == "D":
        return compute.Periodicity.daily
    elif freq in ("h", "H"):
        return compute.Periodicity.hourly
    else:
        raise CoordinateValidationError(
            message=(
                f"Unsupported frequency '{freq}' - only 'MS'/'ME'/'M' (monthly), 'D' (daily), "
                "and 'h' (hourly) supported"
            ),
            coordinate_name="time",
            reason=f"unsupported frequency: {freq}",
        )


def _resolve_periodicity(
    func: Callable[..., Any],
    modified_args: list[Any],
    modified_kwargs: dict[str, Any],
    inferred_params: dict[str, Any],
) -> compute.Periodicity | None:
    """Resolve a wrapped function's explicit or inferred Periodicity.

    Returns None only when the wrapped function does not declare a periodicity
    parameter. A declared periodicity that cannot be resolved raises instead of
    silently skipping daily calendar conversion (see #759).

    Raises:
        PeriodicityError: If the wrapped function declares a periodicity parameter
            but its value cannot be resolved from the inferred or bound arguments.
    """
    signature = inspect.signature(func)
    if "periodicity" not in signature.parameters:
        return None
    func_name: str = cast(Any, func).__name__

    periodicity = inferred_params.get("periodicity")
    if periodicity is None:
        try:
            bound = signature.bind_partial(*modified_args, **modified_kwargs)
            bound.apply_defaults()
        except TypeError as error:
            _log().error(
                "periodicity_resolution_failed",
                function_name=func_name,
                reason="argument_binding_failed",
            )
            raise PeriodicityError(
                message=(
                    f"Could not resolve the periodicity for {func_name}: its arguments do not bind to its "
                    "signature. Daily calendar conversion cannot be planned."
                ),
            ) from error
        periodicity = bound.arguments.get("periodicity")

    if not isinstance(periodicity, compute.Periodicity):
        _log().error(
            "periodicity_resolution_failed",
            function_name=func_name,
            reason="not_a_periodicity",
            periodicity_value=str(periodicity),
        )
        raise PeriodicityError(
            message=(
                f"Invalid periodicity argument: {periodicity}. "
                "Periodicity must be a Periodicity enum member. "
                "Supported values: monthly, daily, hourly. "
                "Use compute.Periodicity.monthly, compute.Periodicity.daily, or compute.Periodicity.hourly."
            ),
            periodicity_value=str(periodicity),
        )

    return periodicity


def _validate_supported_calendar(time_coord: xr.DataArray) -> None:
    """Reject calendar systems that the NumPy index core cannot represent."""
    coordinate_name = str(time_coord.name) if time_coord.name is not None else "time"
    # xarray records the calendar in .encoding on open_dataset and in .attrs on
    # hand-built coordinates, so consult both before falling back to the default
    calendar_name = time_coord.encoding.get("calendar", time_coord.attrs.get("calendar", "standard"))
    supported_calendars = {"standard", "gregorian", "proleptic_gregorian"}

    if not np.issubdtype(time_coord.dtype, np.datetime64) or calendar_name not in supported_calendars:
        raise CoordinateValidationError(
            message=(
                "Unsupported calendar: only standard, gregorian, and proleptic_gregorian datetime coordinates "
                "are supported; cftime calendars are not supported."
            ),
            coordinate_name=coordinate_name,
            reason="unsupported_calendar",
        )


def _build_calendar_plan(
    time_coord: xr.DataArray,
    periodicity: compute.Periodicity,
) -> utils.CalendarPlan | None:
    """Validate xarray calendar semantics and plan daily or hourly 366-day adaptation."""
    coordinate_name = str(time_coord.name) if time_coord.name is not None else "time"
    _validate_supported_calendar(time_coord)

    coordinate_periodicity = _infer_periodicity(time_coord)
    if coordinate_periodicity != periodicity:
        raise CoordinateValidationError(
            message=(
                f"Time coordinate has {coordinate_periodicity.name} periodicity, which does not match the "
                f"requested {periodicity.name} periodicity."
            ),
            coordinate_name=coordinate_name,
            reason="periodicity_mismatch",
        )

    first_timestamp = pd.Timestamp(time_coord.values[0])
    last_timestamp = pd.Timestamp(time_coord.values[-1])
    # NaT has no month, year or normalize(), so a missing bound cannot describe a calendar
    if not isinstance(first_timestamp, pd.Timestamp) or not isinstance(last_timestamp, pd.Timestamp):
        raise CoordinateValidationError(
            message="The time coordinate holds a missing value.",
            coordinate_name=coordinate_name,
            reason="unsupported_calendar",
        )
    if periodicity == compute.Periodicity.monthly:
        if first_timestamp.month != 1:
            raise CoordinateValidationError(
                message="Monthly input must begin in January to preserve calendar-month semantics.",
                coordinate_name=coordinate_name,
                reason="unsupported_start_date",
            )
        return None

    if first_timestamp.month != 1 or first_timestamp.day != 1:
        raise CoordinateValidationError(
            message=(
                f"{periodicity.name.capitalize()} input must begin on January 1 to preserve calendar-day semantics."
            ),
            coordinate_name=coordinate_name,
            reason="unsupported_start_date",
        )

    steps_per_day = 24 if periodicity == compute.Periodicity.hourly else 1
    if periodicity == compute.Periodicity.hourly and first_timestamp != first_timestamp.normalize():
        raise CoordinateValidationError(
            message="Hourly input must begin at 00:00 on January 1 to preserve calendar-hour semantics.",
            coordinate_name=coordinate_name,
            reason="unsupported_start_date",
        )
    return utils.CalendarPlan.from_year_span(
        first_timestamp.year,
        last_timestamp.year - first_timestamp.year + 1,
        len(time_coord),
        steps_per_day,
    )


def _resolve_calendar_plan(
    func: Callable[..., Any],
    input_da: xr.DataArray,
    modified_args: list[Any],
    modified_kwargs: dict[str, Any],
    inferred_params: dict[str, Any],
    time_dim: str,
) -> utils.CalendarPlan | None:
    """Return daily calendar adaptation when the wrapped computation needs it."""
    periodicity = _resolve_periodicity(func, modified_args, modified_kwargs, inferred_params)
    if periodicity is None or time_dim not in input_da.dims:
        return None

    return _build_calendar_plan(input_da[time_dim], periodicity)


def _validate_calendar_secondary_inputs(
    calendar_plan: utils.CalendarPlan | None,
    resolved_secondaries: dict[str, tuple[int | None, Any]],
    time_dim: str,
) -> None:
    """Validate calendar-bearing secondary inputs before shared computation."""
    for name, (_, secondary) in resolved_secondaries.items():
        if isinstance(secondary, xr.DataArray):
            if time_dim in secondary.dims:
                _validate_supported_calendar(secondary[time_dim])
        elif calendar_plan is not None:
            raise InputTypeError(
                message=(
                    f"Daily or hourly xarray input requires '{name}' to be an xarray.DataArray so its calendar "
                    "can be validated and adapted."
                ),
                expected_type=xr.DataArray,
                actual_type=type(secondary),
            )


_KernelResult = TypeVar("_KernelResult")


def _make_calendar_aware_numpy_wrapper(
    func: Callable[..., _KernelResult],
    valid_kwargs: dict[str, Any],
    calendar_plan: utils.CalendarPlan | None,
    core_axis_first: bool = False,
    *,
    time_series_count: int | None = None,
    output_core_dims: tuple[str | None, ...] = ("time",),
    time_dim: str = "time",
) -> Callable[..., _KernelResult]:
    """Build an apply_ufunc callable that restores Gregorian daily output.

    Args:
        core_axis_first: True when ``func`` is a spatial kernel that reads the core
            dimension first, packed as ``(time, *cells)``. apply_ufunc always hands
            the core dimension over last, so the arrays are transposed into the
            kernel's layout here, and the kernel is told that its input is a declared
            time-major block rather than a plain time series.
        time_series_count: Number of leading positional arguments that carry the core
            dimension. Static parameters after it are neither transposed nor converted.
            Defaults to every argument, the decorator's all-time-series contract.
        output_core_dims: Each output's core dimension, in kernel return order. Only an
            output whose core dimension is ``time_dim`` is restored to Gregorian.
        time_dim: Name of the core time dimension.
    """
    if core_axis_first:
        # a block whose first cell axis is a calendar period length is ambiguous with a
        # (years, periods, *cells) array, so the kernel is told which reading this is
        valid_kwargs = {**valid_kwargs, "spatial_time_major": True}

    def wrapper(*numpy_arrays: np.ndarray[Any, Any]) -> _KernelResult:
        count = len(numpy_arrays) if time_series_count is None else time_series_count
        adapted = tuple(
            np.moveaxis(array, -1, 0) if core_axis_first and position < count else array
            for position, array in enumerate(numpy_arrays)
        )
        result = _compute_with_calendar_plan(
            func,
            adapted,
            valid_kwargs,
            calendar_plan,
            set(range(count)),
            set(),
            output_time_axes=tuple(dim == time_dim for dim in output_core_dims),
        )
        if isinstance(result, tuple):
            return cast(
                _KernelResult,
                tuple(
                    np.moveaxis(array, 0, -1) if core_axis_first and dim is not None else array
                    for array, dim in zip(result, output_core_dims, strict=True)
                ),
            )
        if core_axis_first and output_core_dims[0] is not None:
            return cast(_KernelResult, np.moveaxis(cast(np.ndarray, result), 0, -1))
        return result

    return wrapper


def _compute_with_calendar_plan(
    func: Callable[..., _KernelResult],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    calendar_plan: utils.CalendarPlan | None,
    time_series_arg_positions: set[int],
    time_series_kwarg_names: set[str],
    *,
    output_time_axes: tuple[bool, ...] | None = None,
) -> _KernelResult:
    """Run a NumPy computation against 366-day values and restore Gregorian output."""
    if calendar_plan is None:
        return func(*args, **kwargs)

    adapted_args = list(args)
    for position in time_series_arg_positions:
        adapted_args[position] = calendar_plan.to_all_leap(adapted_args[position])

    adapted_kwargs = dict(kwargs)
    for name in time_series_kwarg_names:
        adapted_kwargs[name] = calendar_plan.to_all_leap(adapted_kwargs[name])

    all_leap_result = func(*adapted_args, **adapted_kwargs)
    # release the all-leap copies before the Gregorian restoration allocates its own,
    # so a spatial block does not hold both full-width sets of arrays at once
    del adapted_args, adapted_kwargs
    if isinstance(all_leap_result, tuple):
        restore = output_time_axes if output_time_axes is not None else (True,) * len(all_leap_result)
        return cast(
            _KernelResult,
            tuple(
                calendar_plan.to_gregorian(array) if is_time else array
                for array, is_time in zip(all_leap_result, restore, strict=True)
            ),
        )
    if output_time_axes is not None and not output_time_axes[0]:
        return all_leap_result
    return cast(_KernelResult, calendar_plan.to_gregorian(cast(np.ndarray, all_leap_result)))


def _infer_calibration_period(time_coord: xr.DataArray) -> tuple[int, int]:
    """Infer calibration period from time coordinate endpoints.

    Args:
        time_coord: xarray DataArray containing datetime values

    Returns:
        Tuple of (first_year, last_year) covering the full time range
    """
    return CalibrationPeriod.infer_years(time_coord.values)


def _effective_calibration_years(
    time_coord: xr.DataArray, initial: int, final: int, data_start_year: int | None = None
) -> tuple[int, int]:
    """Return the years a fit uses for a requested calibration window (#1050).

    A distribution fit clamps a window the record does not cover, so the requested
    years can differ from the fitted ones. The fit reads the record as starting in
    ``data_start_year``, which is the time coordinate's first year unless the caller
    set it otherwise. A reversed window is returned as given: a custom kernel may read the
    years in its own way, and on a grid without cells no library kernel runs to reject it.
    """
    if initial > final:
        return initial, final
    first_year, last_year = _infer_calibration_period(time_coord)
    start_year = first_year if data_start_year is None else data_start_year
    period = resolve_calibration_period(start_year, last_year - first_year + 1, initial, final, policy=FIT_POLICY)
    return period.start_year, period.end_year


def _supplies_complete_fit(valid_kwargs: dict[str, Any], func_name: str = "") -> bool:
    """True when ``fitting_params`` carries every parameter of the distribution.

    Nothing is fitted then, so no window of the record produced the parameters.
    """
    params = valid_kwargs.get("fitting_params")
    distribution = valid_kwargs.get("distribution")
    if not params or distribution is None:
        return False
    if func_name == "_spai":
        if distribution not in indices._SPAI_DISTRIBUTIONS:
            return False
        keys = _distributions.FAMILIES[distribution].continuous_keys
        return all(params.get(key) is not None for key in ("mean", *keys))
    # an empirical (rank-based) distribution has no parameter keys; the index rejects it.
    # A custom kernel's distribution need not be a library Distribution at all.
    if not isinstance(distribution, indices.Distribution) or distribution.value not in compute._PARAMETER_KEYS:
        return False
    altnames = dict(compute._FIT_ALTNAMES)
    return all(
        params.get(key) is not None or params.get(altnames.get(key, key)) is not None
        for key in compute._PARAMETER_KEYS[distribution.value]
    )


def _uses_no_calibration_sample(func: Callable[..., Any], valid_kwargs: dict[str, Any]) -> bool:
    """True when ``fitting_params`` supplies the whole fit, so that the library kernel ``func`` fits nothing (#2099).

    A custom kernel can fit the record whatever set it is given, so it always needs the sample.
    A family with a fallback (Pearson Type III) can discard a complete set and fit the record to gamma, so its
    set counts only when every calendar step has a usable fit.
    """
    if kernel_calibration(func) is None or not _supplies_complete_fit(valid_kwargs):
        return False
    entry = _distributions.FAMILIES[valid_kwargs["distribution"]]
    if not entry.has_fallback:
        return True
    supplied, altnames = valid_kwargs["fitting_params"], dict(compute._FIT_ALTNAMES)
    # compute._normalize_fitting_params would log each deprecated name here and again in the kernel
    params = {key: supplied[key if supplied.get(key) is not None else altnames[key]] for key in entry.keys}
    # a mask is a missing marker
    parameters = {key: np.ma.filled(np.ma.asarray(params[key], dtype=float), np.nan) for key in entry.keys}
    try:
        np.broadcast_shapes(*(parameter.shape for parameter in parameters.values()))
    except ValueError:
        return True  # the kernel rejects these shapes before it fits anything
    return entry.usable is not None and bool(np.all(entry.usable(parameters)))


def _validate_latitude_range(
    latitude: float | int | np.floating | np.integer | xr.DataArray,
) -> None:
    """Validate that latitude values are within [-90, 90].

    Args:
        latitude: Latitude value(s) as a scalar or xr.DataArray

    Raises:
        ValueError: If latitude is NaN, contains only NaNs, or has values outside [-90, 90]
    """
    if isinstance(latitude, xr.DataArray):
        lat_min = float(latitude.min(skipna=True).values)
        lat_max = float(latitude.max(skipna=True).values)

        if np.isnan(lat_min) or np.isnan(lat_max):
            raise ValueError(
                "latitude DataArray contains only NaN values. Provide valid latitude coordinates within [-90, 90]."
            )

        if lat_min < -90 or lat_max > 90:
            raise ValueError(
                f"latitude values must be within [-90, 90]. "
                f"Got range [{lat_min:.2f}, {lat_max:.2f}]. "
                "Check that latitude coordinates use decimal degrees, not radians."
            )
    else:
        lat_value = float(latitude)

        if np.isnan(lat_value):
            raise ValueError("latitude is NaN. Provide a valid latitude value within [-90, 90].")

        if lat_value < -90 or lat_value > 90:
            raise ValueError(
                f"latitude must be within [-90, 90]. Got {lat_value:.2f}. "
                "Check that latitude uses decimal degrees, not radians."
            )


def _build_latitude_attr(
    latitude: float | int | np.floating | np.integer | xr.DataArray,
) -> str | int | float | bool:
    """Serialize latitude for storage as a DataArray attribute.

    Args:
        latitude: Latitude value as a scalar or xr.DataArray

    Returns:
        Serialized latitude suitable for xarray attribute storage
    """
    if isinstance(latitude, xr.DataArray):
        lat_metadata = {
            "name": latitude.name,
            "dims": tuple(str(d) for d in latitude.dims),
            "shape": tuple(int(s) for s in latitude.shape),
            "min": float(latitude.min().values),
            "max": float(latitude.max().values),
        }
        return _serialize_attr_value(lat_metadata)
    else:
        return _serialize_attr_value(latitude)


def _validate_sufficient_data(
    time_coord: xr.DataArray,
    scale: int,
    calendar_plan: utils.CalendarPlan | None = None,
) -> None:
    """Validate that there is sufficient data for the given scale.

    Args:
        time_coord: Time coordinate DataArray
        scale: Scale parameter for the index calculation
        calendar_plan: Daily calendar adaptation, whose populated length is what the
            NumPy core can actually sum. Six complete Gregorian years (2000-2005)
            are 2192 observed days but fill all 2196 padded steps once their
            synthetic February 29 values are added, so the raw coordinate length
            would reject a scale of 2196 that the core can compute. A partial final
            year's padded NaN tail is excluded, since no window can sum through it.

    Raises:
        InsufficientDataError: If there are fewer time steps than the scale requires
    """
    n_timesteps = calendar_plan.populated_length if calendar_plan is not None else len(time_coord)
    if n_timesteps < scale:
        error_msg = (
            f"Insufficient data for scale={scale}: {n_timesteps} time steps available, but at least {scale} required."
        )
        _log().error(
            "insufficient_data_for_scale",
            scale=scale,
            available_timesteps=n_timesteps,
            required_timesteps=scale,
        )
        raise InsufficientDataError(
            message=error_msg,
            non_zero_count=n_timesteps,
            required_count=scale,
        )


def _assess_nan_density(data: xr.DataArray) -> dict[str, Any]:
    """Assess NaN density in input data for diagnostic logging.

    Pure diagnostic function that computes NaN metrics without side effects.
    The nan_positions mask is returned for reuse in propagation verification,
    avoiding redundant computation.

    Args:
        data: Input DataArray to assess

    Returns:
        Dictionary containing:
            - total_values: Total number of values in the array
            - nan_count: Number of NaN values
            - nan_ratio: Proportion of NaN values (0.0 to 1.0)
            - has_nan: Boolean indicating presence of any NaN values
            - nan_positions: Boolean numpy array mask (True where NaN, False otherwise)
    """
    values = data.values
    total_values = int(values.size)
    if values.dtype.kind not in "biufcmM":
        return {
            "total_values": total_values,
            "nan_count": 0,
            "nan_ratio": 0.0,
            "has_nan": False,
            "nan_positions": np.zeros(values.shape, dtype=bool),
        }
    nan_mask = np.isnan(values)
    nan_count = int(np.sum(nan_mask))

    return {
        "total_values": total_values,
        "nan_count": nan_count,
        "nan_ratio": nan_count / total_values if total_values > 0 else 0.0,
        "has_nan": nan_count > 0,
        "nan_positions": nan_mask,
    }


def _verify_nan_propagation(
    input_nan_mask: np.ndarray[Any, Any],
    output_values: np.ndarray[Any, Any],
) -> bool:
    """Verify that input NaN positions remain NaN in output.

    Checks the NaN propagation contract: every input NaN position must be NaN
    in the output. This is a one-directional check—output may have additional
    NaN values from convolution padding or boundary effects, which is expected
    and not considered a violation.

    Args:
        input_nan_mask: Boolean mask from input (True where NaN)
        output_values: Output array values to verify

    Returns:
        True if NaN propagation contract holds (all input NaN → output NaN),
        False if any input NaN position has a non-NaN output value
    """
    # get output NaN positions
    output_nan_mask = np.isnan(output_values)

    # check that all input NaN positions are still NaN in output
    # input_nan_mask[i] == True implies output_nan_mask[i] == True
    # equivalent to: NOT(input_nan AND NOT output_nan)
    contract_holds = np.all(~input_nan_mask | output_nan_mask)

    return bool(contract_holds)


def _validate_calibration_non_nan_sample_size(
    time_coord: xr.DataArray,
    values: np.ndarray[Any, Any],
    calibration_year_initial: int,
    calibration_year_final: int,
    min_years: int = MIN_CALIBRATION_YEARS,
    data_start_year: int | None = None,
) -> None:
    """Validate sufficient non-NaN data in calibration period for distribution fitting.

    Hard validation that raises an error when the calibration period has fewer than
    the minimum required years of non-NaN data. This prevents impossible-to-fit
    scenarios early in the pipeline, before expensive computation.

    This is distinct from compute.py's _check_calibration_data_quality warning:
    - This function: Hard error for <30 non-NaN years (fitting impossible)
    - compute.py warning: Soft warning for >20% NaN density (fitting marginal)

    Args:
        time_coord: Time coordinate DataArray with datetime values
        values: 1-D numpy array of data values to check
        calibration_year_initial: Start year of calibration period (inclusive)
        calibration_year_final: End year of calibration period (inclusive)
        min_years: Minimum required years of non-NaN data (default: 30)
        data_start_year: Year the fit numbers the record's first row as, when it is not
            the time coordinate's first year (default: None)

    Raises:
        InsufficientDataError: If calibration period has fewer than min_years
            of non-NaN data, making distribution fitting impossible
    """
    period = CalibrationPeriod(calibration_year_initial, calibration_year_final, 0)
    period.validate_non_nan_sample_size(time_coord.values, values, min_years, data_start_year=data_start_year)


def _resolve_secondary_inputs(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    additional_input_names: list[str],
) -> dict[str, tuple[int | None, Any]]:
    """Resolve secondary input parameters from function arguments.

    Uses function signature introspection to identify which parameters correspond
    to additional inputs (e.g., "pet" for SPEI), and resolves their values from
    the provided positional and keyword arguments.

    Args:
        func: The function being wrapped
        args: Positional arguments passed to the function
        kwargs: Keyword arguments passed to the function
        additional_input_names: List of parameter names to resolve (e.g., ["pet"])

    Returns:
        Dict mapping parameter name to (positional_index | None, value).
        positional_index is the position in args, or None if provided as kwarg.

    Examples:
        >>> def spei(precip, pet, scale): ...
        >>> _resolve_secondary_inputs(spei, (precip_da, pet_da, 3), {}, ["pet"])
        {"pet": (1, pet_da)}
        >>> _resolve_secondary_inputs(spei, (precip_da,), {"pet": pet_da, "scale": 3}, ["pet"])
        {"pet": (None, pet_da)}
    """
    if not additional_input_names:
        return {}

    sig = inspect.signature(func)
    param_names = list(sig.parameters.keys())

    resolved: dict[str, tuple[int | None, Any]] = {}

    for name in additional_input_names:
        if name not in sig.parameters:
            # parameter not in function signature, skip
            continue

        # check if provided as keyword argument
        if name in kwargs:
            resolved[name] = (None, kwargs[name])
            continue

        # check if provided as positional argument
        param_index = param_names.index(name)
        if param_index < len(args):
            resolved[name] = (param_index, args[param_index])

    return resolved


def _align_inputs(
    primary: xr.DataArray,
    secondaries: dict[str, xr.DataArray],
    time_dim: str = "time",
    *,
    warn_on_any_drop: bool = False,
    stacklevel: int = 3,
) -> tuple[xr.DataArray, dict[str, xr.DataArray]]:
    """Align primary and secondary DataArrays using inner join on coordinates.

    Ensures all input DataArrays share the same time coordinates by taking the
    intersection of their time ranges. This is essential for multi-input indices
    like SPEI where precipitation and PET must align.

    Args:
        primary: Primary input DataArray (e.g., precipitation)
        secondaries: Dict mapping parameter names to secondary DataArrays (e.g., {"pet": pet_da})
        time_dim: Name of the time dimension to align on (default: "time")
        warn_on_any_drop: Warn when any input loses time steps, not only the primary.
            For inputs of equal standing, such as the PET tmin/tmax pair.
        stacklevel: Frame depth the alignment warning is attributed to; the default is the
            caller of this function's caller.

    Returns:
        Tuple of (aligned_primary, dict_of_aligned_secondaries)

    Raises:
        CoordinateValidationError: If alignment results in empty intersection (no
            overlapping time steps), or if the inputs share a non-time dimension
            whose coordinates differ

    Warns:
        InputAlignmentWarning: If alignment drops time steps from the primary input,
            or from any input when ``warn_on_any_drop`` is set
    """
    if not secondaries:
        # no secondaries to align, return primary unchanged
        return primary, {}

    # collect all DataArrays for alignment
    all_arrays = [primary] + list(secondaries.values())

    # xr.align joins every shared dimension, not just the one named by time_dim: a
    # secondary on a different spatial grid would lose the cells the two grids do
    # not share, with no warning (only the time dimension is measured below). Time
    # overlap is expected and trimmed; a non-time dimension shared by more than one
    # input has to agree, order aside, before anything is aligned away.
    shared_dims = {dim for array in all_arrays for dim in array.dims} - {time_dim}
    for dim in sorted(shared_dims, key=str):
        arrays_with_dim = [array for array in all_arrays if dim in array.dims]
        # a dimension without a coordinate variable has no labels to compare; xr.align
        # matches it by position, so leave that case to xr.align
        if any(dim not in array.coords for array in arrays_with_dim):
            continue
        coordinate_indexes = [array[dim].to_index().sort_values() for array in arrays_with_dim]
        if len(coordinate_indexes) > 1 and any(
            not index.equals(coordinate_indexes[0]) for index in coordinate_indexes[1:]
        ):
            raise CoordinateValidationError(
                message=(
                    f"Inputs share the '{dim}' dimension but not its coordinates. "
                    f"Only the '{time_dim}' dimension may differ between inputs; matching "
                    f"cell coordinates are required, because intersecting the '{dim}' "
                    f"coordinates would silently drop cells from the result."
                ),
                coordinate_name=str(dim),
                reason="mismatched_non_time_coordinates",
            )

    # align using inner join (intersection of coordinates)
    aligned = xr.align(*all_arrays, join="inner")

    # extract aligned arrays
    aligned_primary = aligned[0]
    aligned_secondaries = {name: aligned[i + 1] for i, name in enumerate(secondaries.keys())}

    # check for empty intersection
    if time_dim in aligned_primary.dims:
        aligned_size = len(aligned_primary[time_dim])
        original_size = len(primary[time_dim])
        dropped_from = "primary input"
        if warn_on_any_drop:
            original_size = max(len(array[time_dim]) for array in all_arrays if time_dim in array.dims)
            dropped_from = "the longest input"

        if aligned_size == 0:
            raise CoordinateValidationError(
                message=(
                    f"Input alignment resulted in empty intersection on '{time_dim}' coordinate. "
                    f"Primary input and secondary inputs have no overlapping time steps. "
                    f"Check that your input time ranges overlap."
                ),
                coordinate_name=time_dim,
                reason="empty_intersection_after_alignment",
            )

        # emit warning if data was dropped
        if aligned_size < original_size:
            dropped_count = original_size - aligned_size
            warning_msg = (
                f"Input alignment dropped {dropped_count} time step(s) from {dropped_from}. "
                f"Original size: {original_size}, aligned size: {aligned_size}. "
                f"Computation will use only the intersection of input time ranges."
            )
            _log().warning(
                "input_alignment_dropped_data",
                original_size=original_size,
                aligned_size=aligned_size,
                dropped_count=dropped_count,
                time_dim=time_dim,
            )
            warnings.warn(
                InputAlignmentWarning(
                    message=warning_msg,
                    original_size=original_size,
                    aligned_size=aligned_size,
                    dropped_count=dropped_count,
                ),
                stacklevel=stacklevel,
            )

    return aligned_primary, aligned_secondaries


def _serialize_attr_value(value: Any) -> str | int | float | bool:
    """Serialize attribute values for xarray compatibility.

    Converts enum instances to their string name representation, serializes dicts
    to JSON strings, passes through native xarray-serializable types, and raises
    TypeError for non-serializable types.

    Args:
        value: Attribute value to serialize

    Returns:
        Serialized value: enum→name string, dict→JSON string, or passthrough
        for str/int/float/bool/numpy scalars

    Raises:
        TypeError: If value is not serializable (list, complex objects)

    Examples:
        >>> _serialize_attr_value(Distribution.gamma)
        'gamma'
        >>> _serialize_attr_value(42)
        42
        >>> _serialize_attr_value("monthly")
        'monthly'
        >>> _serialize_attr_value({"min": -5.0, "max": 45.0})
        '{"min": -5.0, "max": 45.0}'
        >>> _serialize_attr_value([1, 2])
        TypeError: ...
    """
    # enum → .name string
    if isinstance(value, Enum):
        return value.name

    # numpy scalar → python scalar
    if isinstance(value, np.integer | np.floating):
        return value.item()

    # passthrough native serializable types
    if isinstance(value, str | int | float | bool):
        return value

    # dict → JSON string
    if isinstance(value, dict):
        return json.dumps(value)

    # reject non-serializable types
    raise TypeError(
        f"Cannot serialize attribute value of type {type(value).__name__}. "
        f"Supported types: Enum, dict, str, int, float, bool, numpy scalars."
    )


def _build_history_entry(
    index_name: str,
    version: str,
    calculation_metadata: dict[str, Any] | None = None,
) -> str:
    """Build a CF-compliant history entry for a climate index calculation.

    Args:
        index_name: Display name of the climate index (e.g., "SPI")
        version: Library version string (e.g., "2.0.0")
        calculation_metadata: Optional dict containing calculation parameters
            (e.g., scale, distribution). Enum values are serialized via .name.

    Returns:
        Formatted history entry: "YYYY-MM-DDTHH:MM:SSZ: {description} (climate_indices v{version})"

    Examples:
        >>> _build_history_entry("SPI", "2.0.0", {"scale": 3, "distribution": Distribution.gamma})
        "2026-02-07T10:23:45Z: SPI-3 calculated using gamma distribution (climate_indices v2.0.0)"
        >>> _build_history_entry("SPI", "2.0.0", {"scale": 3})
        "2026-02-07T10:23:45Z: SPI-3 calculated (climate_indices v2.0.0)"
        >>> _build_history_entry("SPI", "2.0.0")
        "2026-02-07T10:23:45Z: SPI calculated (climate_indices v2.0.0)"
    """
    # generate UTC timestamp
    timestamp = datetime.datetime.now(datetime.UTC).strftime(_HISTORY_TIMESTAMP_FORMAT)

    # build description from metadata
    description_parts = [index_name]

    if calculation_metadata:
        # add scale if present
        scale = calculation_metadata.get("scale")
        if scale is not None:
            description_parts[0] = f"{index_name}-{scale}"

        # build calculation description
        distribution = calculation_metadata.get("distribution")
        if distribution is not None:
            # a Distribution carries the prose spelling ("log-logistic"); any other
            # enum falls back to its .name
            if isinstance(distribution, indices.Distribution):
                dist_name = distribution.display_name
            elif isinstance(distribution, Enum):
                dist_name = distribution.name
            else:
                dist_name = str(distribution)
            description = f"{description_parts[0]} calculated using {dist_name} distribution"
        elif scale is not None:
            description = f"{description_parts[0]} calculated"
        else:
            description = f"{index_name} calculated"
    else:
        description = f"{index_name} calculated"

    return f"{timestamp}: {description} (climate_indices v{version})"


def _append_history(
    existing_attrs: dict[str, Any],
    new_entry: str,
) -> str:
    """Append a new history entry to existing history attribute.

    Follows CF Convention newline-delimited format for multi-entry history logs.

    Args:
        existing_attrs: Current attribute dictionary (may contain existing history)
        new_entry: New history entry to append

    Returns:
        Updated history string with new entry appended

    Examples:
        >>> _append_history({}, "2026-02-07T10:00:00Z: SPI calculated")
        "2026-02-07T10:00:00Z: SPI calculated"
        >>> _append_history(
        ...     {"history": "2026-02-06T09:00:00Z: Data prepared"},
        ...     "2026-02-07T10:00:00Z: SPI calculated"
        ... )
        "2026-02-06T09:00:00Z: Data prepared\\n2026-02-07T10:00:00Z: SPI calculated"
    """
    existing = existing_attrs.get("history", "")

    # treat falsy, non-string, or whitespace-only values as no existing history
    if not existing or not isinstance(existing, str) or not existing.strip():
        return new_entry

    # append new entry with newline separator
    return f"{existing.rstrip()}{_HISTORY_SEPARATOR}{new_entry}"


def _infer_temporal_parameters(
    func: Callable[..., Any],
    input_da: xr.DataArray,
    modified_args: list[Any],
    modified_kwargs: dict[str, Any],
    time_dim: str,
) -> dict[str, Any]:
    """Infer missing temporal parameters from time coordinate metadata.

    Pure metadata-based inference—operates only on coordinate values, safe for
    Dask arrays. Does NOT include calibration NaN validation (requires .values).

    Args:
        func: The function being wrapped
        input_da: Input DataArray with time coordinate
        modified_args: Positional arguments (may be modified by alignment)
        modified_kwargs: Keyword arguments (may be modified by alignment)
        time_dim: Name of the time dimension

    Returns:
        Dictionary of inferred parameters (data_start_year, periodicity,
        calibration_year_initial, calibration_year_final). Only includes
        parameters that are in the function signature and not already provided,
        and is empty when the arguments do not bind to the signature.
    """
    # skip if time dimension doesn't exist
    if time_dim not in input_da.dims:
        return {}

    # use inspect to determine which parameters the function accepts
    sig = inspect.signature(func)

    # bind provided args/kwargs to see what's already specified
    try:
        # bind_partial allows missing parameters (we'll fill them)
        bound = sig.bind_partial(*modified_args, **modified_kwargs)
        bound.apply_defaults()
    except TypeError:
        # arguments do not bind (unknown keyword, duplicate argument, ...):
        # skip inference so fabricated values cannot override explicit ones
        return {}

    # a parameter is inferred when the function accepts it and the caller left it unbound
    missing = set(sig.parameters) - set(bound.arguments)
    time_coord = input_da[time_dim]
    inferred: dict[str, Any] = {}
    if "data_start_year" in missing:
        inferred["data_start_year"] = _infer_data_start_year(time_coord=time_coord)
    if "periodicity" in missing:
        inferred["periodicity"] = _infer_periodicity(time_coord=time_coord)

    # SPI/SPEI name the calibration period calibration_year_initial/final and PNP
    # calibration_start_year/end_year; either name of a pair triggers one inference
    for pair in (
        ("calibration_year_initial", "calibration_year_final"),
        ("calibration_start_year", "calibration_end_year"),
    ):
        if missing.intersection(pair):
            years = _infer_calibration_period(time_coord=time_coord)
            inferred.update({name: year for name, year in zip(pair, years, strict=True) if name in missing})

    return inferred


@dataclass(frozen=True)
class _OutputProvenance:
    """Keep the inputs, parameters, and implementation of one output together."""

    inputs: Mapping[str, Any] | None = None
    parameters: Mapping[str, Any] | None = None
    implementation: str | None = None


def _apply_calculation_metadata(output_attrs: dict[str, Any], calculation_metadata: dict[str, Any]) -> None:
    """Serialize calculation attributes and warn about unsupported values."""
    for key, value in calculation_metadata.items():
        try:
            output_attrs[key] = _serialize_attr_value(value)
        except TypeError as e:
            _log().warning(
                "calculation_metadata_serialization_failed",
                key=key,
                value_type=type(value).__name__,
                error=str(e),
            )


# an input's stored-byte packing describes the input, never a computed result: a CF-decoded
# read would re-apply it to different values and a different dtype
_STALE_INPUT_ATTRS = ("dtype", "_Unsigned", "scale_factor", "add_offset", "_FillValue", "missing_value")

# CF Range Omission: an input's valid range bounds the input quantity (rainfall, temperature),
# and CF readers may mask every output value outside it. An output carries a range only when
# its ``cf_metadata`` or adapter declares one.
_INPUT_RANGE_ATTRS = ("valid_min", "valid_max", "valid_range", "actual_range")


def build_output_attrs(
    input_da: xr.DataArray,
    cf_metadata: Mapping[str, Any] | None = None,
    calculation_metadata: dict[str, Any] | None = None,
    index_name: str | None = None,
    *,
    inputs: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
    implementation: str | None = None,
    interface: str = "python",
) -> dict[str, Any]:
    """Build output attributes with CF metadata, calculation metadata, version, provenance, and history.

    Pure attribute construction—centralizes the dict-building logic so every execution
    path applies identical metadata.

    Args:
        input_da: Original input DataArray with full coordinate metadata
        cf_metadata: Optional CF Convention metadata to apply to DataArray-level attributes
        calculation_metadata: Optional dict of calculation-specific metadata
            (e.g., scale, distribution). Enum values are automatically serialized to .name strings.
        index_name: Optional climate index display name for history tracking
            (e.g., "SPI"). If provided, appends a CF-compliant history entry.
        inputs: Every input by role (DataArray, NumPy value, or provenance snapshot),
            described in the provenance record. Defaults to ``input_da`` as ``"primary"``.
        parameters: The effective parameters for the provenance record. Defaults to
            ``calculation_metadata``.
        implementation: Qualified name of the computing function, for the provenance record.
        interface: ``"python"`` or ``"cli"``, for the provenance record.

    Returns:
        Dictionary of attributes to assign to output DataArray

    Notes:
        - Attribute layering: input attrs → CF metadata → calculation metadata → version
          and provenance → history
        - Provenance attributes an input carries are never inherited (see :doc:`provenance`)
        - Input valid ranges are never inherited; declare an output range through ``cf_metadata``
    """
    # deep-copy DA-level attrs for output (prevents mutation); an input's own
    # provenance describes the input, so the output records it as upstream instead
    output_attrs = copy.deepcopy(input_da.attrs)
    for key in provenance.OWN_ATTRS:
        output_attrs.pop(key, None)
    for key in (*_STALE_INPUT_ATTRS, *_INPUT_RANGE_ATTRS):
        output_attrs.pop(key, None)
    if parameters is None:
        parameters = calculation_metadata or {}
    if parameters.get("output_scale") is not None:
        # the input's scale would contradict the one this result records
        output_attrs.pop("output_scale", None)

    # apply CF metadata overrides to DA-level attrs only
    if cf_metadata is not None:
        output_attrs.update(cf_metadata)
        if "standard_name" not in cf_metadata:
            # CF Standard Name Omission: an index with no registered standard
            # name must not inherit the input's (e.g. air_temperature), which
            # would misdescribe the computed result. The same applies to the
            # units_metadata qualifier, which only a temperature difference
            # sets (e.g. a mm/month PET output must not stay "on_scale").
            output_attrs.pop("standard_name", None)
        if "units_metadata" not in cf_metadata:
            output_attrs.pop("units_metadata", None)

    # cell_methods describes how the input was aggregated (e.g. a time sum),
    # which no longer holds for a computed index; do not inherit it unless a
    # caller supplied one explicitly through cf_metadata.
    if "cell_methods" not in (cf_metadata or {}):
        output_attrs.pop("cell_methods", None)

    # add calculation metadata (e.g., scale, distribution)
    if calculation_metadata is not None:
        _apply_calculation_metadata(output_attrs, calculation_metadata)

    # add library version for provenance
    # deferred import to avoid circular dependency (__init__.py imports this module)
    from climate_indices import __version__

    output_attrs["climate_indices_version"] = __version__
    output_attrs.update(
        provenance.provenance_attributes(
            index=index_name,
            implementation=implementation,
            interface=interface,
            parameters=parameters,
            inputs=inputs if inputs is not None else {"primary": input_da},
        )
    )

    # add history entry for provenance tracking
    if index_name is not None:
        history_entry = _build_history_entry(index_name, __version__, calculation_metadata)
        output_attrs["history"] = _append_history(output_attrs, history_entry)

    return output_attrs


def _capture_calculation_metadata(
    calculation_metadata_keys: list[str] | tuple[str, ...] | None,
    valid_kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    """Collect configured calculation metadata from valid kwargs."""
    if calculation_metadata_keys is None:
        return None

    calc_metadata: dict[str, Any] = {}
    for key in calculation_metadata_keys:
        if key in valid_kwargs:
            calc_metadata[key] = valid_kwargs[key]
    return calc_metadata


def _report_effective_calibration_years(
    calc_metadata: dict[str, Any],
    input_da: xr.DataArray,
    valid_kwargs: dict[str, Any],
    time_dim: str,
    func_name: str = "",
) -> None:
    """Rewrite calibration years to those the fit actually used (#1050).

    A ufunc clamps a calibration window the record does not cover, so the
    requested years can differ from the fitted ones. A complete ``fitting_params``
    set is not fitted, so its window stays as the caller gave it.
    """
    if time_dim not in input_da.coords:
        return
    initial = calc_metadata.get("calibration_year_initial")
    final = calc_metadata.get("calibration_year_final")
    if initial is None or final is None or _supplies_complete_fit(valid_kwargs, func_name):
        return
    calc_metadata["calibration_year_initial"], calc_metadata["calibration_year_final"] = _effective_calibration_years(
        input_da[time_dim], initial, final, valid_kwargs.get("data_start_year")
    )


# set by the adapter for the kernel, so the bound value is not the one the kernel received
_INTERNAL_PARAMETERS = frozenset({"spatial_time_major"})


def _effective_parameters(
    signature: inspect.Signature,
    valid_kwargs: dict[str, Any],
    input_names: set[str],
    positional_args: tuple[Any, ...] = (),
) -> dict[str, Any]:
    """Every non-input parameter the kernel ran with: explicit, inferred, and default values."""
    known = {name: value for name, value in valid_kwargs.items() if name in signature.parameters}
    bound = signature.bind_partial(*positional_args, **known)
    bound.apply_defaults()
    return {
        name: value
        for name, value in bound.arguments.items()
        if name not in input_names
        and name not in _INTERNAL_PARAMETERS
        and signature.parameters[name].kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }


def _collect_input_dataarrays(
    input_da: xr.DataArray,
    additional_input_names: list[str] | None,
    resolved_secondaries: dict[str, tuple[int | None, Any]],
    modified_args: list[Any],
    modified_kwargs: dict[str, Any],
) -> list[xr.DataArray]:
    """Collect primary + aligned secondary DataArrays for apply_ufunc.

    Args:
        input_da: Primary input DataArray
        additional_input_names: Names of additional input parameters
        resolved_secondaries: Mapping of secondary input name to (position, value)
        modified_args: Modified positional arguments (with aligned secondaries)
        modified_kwargs: Modified keyword arguments (with aligned secondaries)

    Returns:
        List of DataArrays to pass to apply_ufunc (primary + secondaries in order)
    """
    input_dataarrays: list[xr.DataArray] = [input_da]
    if additional_input_names and resolved_secondaries:
        for name in additional_input_names:
            if name not in resolved_secondaries:
                continue
            pos_index, original_value = resolved_secondaries[name]
            if not isinstance(original_value, xr.DataArray):
                continue
            # pull the aligned DataArray from modified_args or modified_kwargs
            if pos_index is not None:
                input_dataarrays.append(modified_args[pos_index])
            else:
                input_dataarrays.append(modified_kwargs[name])
    return input_dataarrays


def _resolve_cf_metadata(
    cf_metadata: Mapping[str, Any] | None,
    cf_metadata_variants: Mapping[str, Mapping[str, Any]] | None,
    valid_kwargs: dict[str, Any],
    metadata_variant_parameter: str | None = None,
) -> Mapping[str, Any] | None:
    """Select the CF metadata for the requested output scale, layering it over the base entry.

    A variant is keyed by the value of the wrapped function's ``output_scale``
    keyword (e.g. "probability"); an omitted or unregistered scale keeps the
    base metadata, and a variant overrides only the keys it sets.
    """
    if not cf_metadata_variants:
        return cf_metadata
    variant = cf_metadata_variants.get(
        valid_kwargs.get(metadata_variant_parameter, "normal") if metadata_variant_parameter else "normal"
    )
    if variant is None:
        return cf_metadata
    return {**(cf_metadata or {}), **variant}


def _apply_output_range_attributes(
    output_attrs: dict[str, Any], registry_key: str | None, valid_kwargs: dict[str, Any]
) -> None:
    """Declare the kernel's Declared Output Range, unless the caller's ``cf_metadata`` declared one.

    ``build_output_attrs`` has already dropped every input range, so a range found here is the caller's
    and wins; CF forbids ``valid_min``/``valid_max`` beside ``valid_range`` in any case.
    """
    if registry_key is None:
        return
    # reject a bad scale here, so a registration without validators fails at call time on Dask input too
    output_scale = valid_kwargs.get("output_scale", "normal")
    compute.validate_output_scale(output_scale)
    if {"valid_min", "valid_max", "valid_range"} & output_attrs.keys():
        return
    output_attrs.update(declared_range(output_scale_key(registry_key, output_scale)))


def _finalize_ufunc_result(
    result: np.ndarray[Any, Any] | xr.DataArray,
    input_da: xr.DataArray,
    valid_kwargs: dict[str, Any],
    *,
    cf_metadata: Mapping[str, Any] | None,
    cf_metadata_variants: Mapping[str, Mapping[str, Any]] | None = None,
    metadata_variant_parameter: str | None = None,
    calculation_metadata_keys: list[str] | tuple[str, ...] | None,
    index_display_name: str | None,
    func_name: str,
    registry_key: str | None = None,
    time_dim: str = "time",
    output_provenance: _OutputProvenance = _OutputProvenance(),
) -> xr.DataArray:
    """Rewrap a computation result with the input's coords, dims, attrs, and name.

    Single finalizer for every execution path: NumPy results are wrapped using the
    input's coords/dims; DataArray results from apply_ufunc (whose core dims were moved
    to the end) are transposed back. Both then receive identical attributes and
    deep-copied coordinate attrs.

    Args:
        result: NumPy result array, or DataArray from apply_ufunc
        input_da: Original input DataArray
        valid_kwargs: Filtered kwargs passed to the wrapped function
        cf_metadata: CF convention metadata for the output
        cf_metadata_variants: Optional CF metadata keyed by ``output_scale`` value,
            overriding ``cf_metadata`` for the requested scale
        calculation_metadata_keys: Keys to extract from valid_kwargs for metadata
        index_display_name: Display name for the index (or None to use func_name.upper())
        func_name: Name of the wrapped function
        registry_key: The ``CF_METADATA`` key whose Declared Output Range the output carries,
            or None when the kernel declares none beyond its caller's ``cf_metadata``
        time_dim: Name of the input's time dimension, read to report the calibration
            years a clamped window actually used
        output_provenance: Inputs by parameter name, effective parameters, and the
            qualified implementation name for the provenance record

    Returns:
        Finalized DataArray with restored dimensions, metadata, and coordinate attributes
    """
    if isinstance(result, xr.DataArray):
        result_da = result
        # restore dimension order (apply_ufunc moves core dims to end)
        if result_da.dims != input_da.dims:
            result_da = result_da.transpose(*input_da.dims)
    else:
        result_da = xr.DataArray(
            result,
            coords=input_da.coords,
            dims=input_da.dims,
        )

    # A ufunc can return input coordinate variables by reference; detach their
    # metadata without copying large result data before writing output attrs.
    result_da = result_da.copy(deep=False)
    # apply metadata using build_output_attrs
    calc_metadata = _capture_calculation_metadata(calculation_metadata_keys, valid_kwargs)
    if calc_metadata is not None:
        # report the years the fit used, not the ones requested (#1050)
        _report_effective_calibration_years(calc_metadata, input_da, valid_kwargs, time_dim, func_name)
    resolved_index_name = index_display_name if index_display_name is not None else func_name.upper()
    resolved_cf_metadata = _resolve_cf_metadata(
        cf_metadata, cf_metadata_variants, valid_kwargs, metadata_variant_parameter
    )
    parameters = None
    if output_provenance.parameters is not None:
        parameters = dict(output_provenance.parameters)
        _report_effective_calibration_years(parameters, input_da, parameters, time_dim, func_name)
    output_attrs = build_output_attrs(
        input_da,
        resolved_cf_metadata,
        calc_metadata,
        index_name=resolved_index_name,
        inputs=output_provenance.inputs,
        parameters=parameters,
        implementation=output_provenance.implementation,
    )
    _apply_output_range_attributes(output_attrs, registry_key, valid_kwargs)
    if registry_key == "spi":
        _apply_spi_output_attributes(output_attrs, valid_kwargs, resolved_cf_metadata)
    result_da.attrs = output_attrs

    # deep-copy coordinate attrs to prevent mutation bleed-through
    # (xarray currently preserves coord attrs through DataArray(coords=...),
    # but we defensively copy to ensure isolation)
    for coord_name in result_da.coords:
        if coord_name in input_da.coords:
            result_da.coords[coord_name].attrs = copy.deepcopy(input_da.coords[coord_name].attrs)

    # preserve .name
    result_da.name = input_da.name

    return result_da


def _apply_spi_output_attributes(
    output_attrs: dict[str, Any], valid_kwargs: dict[str, Any], cf_metadata: Mapping[str, Any] | None
) -> None:
    """Apply SPI's zero handling and references without discarding a caller's distinct reference."""
    spi_attrs = _spi_zero_handling_attributes(valid_kwargs.get("zero_handling", "classic"))
    caller_references = (cf_metadata or {}).get("references")
    spi_references = spi_attrs["references"]
    if caller_references and caller_references not in spi_references:
        spi_attrs["references"] = f"{caller_references}; {spi_references}"
    output_attrs.update(spi_attrs)


# Registration-level coordinate inference; call sites select only the values their kernel accepts.
INFER_TIME_PARAMETERS: dict[str, Callable[[xr.DataArray], Any]] = {
    "data_start_year": _infer_data_start_year,
    "periodicity": _infer_periodicity,
    "calibration_year_initial": lambda time: _infer_calibration_period(time)[0],
    "calibration_year_final": lambda time: _infer_calibration_period(time)[1],
}


# The kernels whose output carries a Declared Output Range, by function identity. A caller's own
# ``cf_metadata`` range wins; a kernel absent here declares only what its caller's ``cf_metadata`` does.
_KERNEL_REGISTRY_KEYS: dict[Callable[..., Any], str] = {
    indices.spi: "spi",
    indices.spei: "spei",
    indices._spai: "spai",
}


@dataclass(frozen=True)
class _AdapterSpec:
    """One ``xarray_adapter`` registration: its declared options bound to the wrapped function."""

    func: Callable[..., np.ndarray[Any, Any]]
    signature: inspect.Signature
    calendar: compute.Periodicity | str | None
    inferred_parameters: dict[str, Callable[[xr.DataArray], Any]] | None
    argument_validators: tuple[Callable[[dict[str, Any]], None], ...]
    deprecated_aliases: Callable[[dict[str, Any]], dict[str, Any]] | None
    timescale_parameter: str | None
    metadata_variant_parameter: str | None
    cf_metadata: Mapping[str, Any] | None
    cf_metadata_variants: Mapping[str, Mapping[str, Any]] | None
    time_dim: str
    infer_params: bool
    calculation_metadata_keys: list[str] | tuple[str, ...] | None
    index_display_name: str | None
    additional_input_names: list[str] | None
    skipna: bool
    spatial_kernel: bool
    validate_calibration_sample: bool

    def __post_init__(self) -> None:
        """Reject a registration the wrapped function cannot satisfy, at decoration time."""
        # read both once, here: a callable without __name__/__qualname__ fails at decoration, and a later
        # rename of the function leaves the names the wrapper copied at decoration unchanged
        _ = (self.func_name, self.implementation)
        declared = set(self.signature.parameters)
        if isinstance(self.calendar, str) and self.calendar not in declared:
            raise ValueError(f"Calendar parameter {self.calendar!r} is not accepted by {self.func_name}")
        unknown_inferences = set(self.inferred_parameters or {}) - declared
        if unknown_inferences:
            raise ValueError(f"Inferred parameters not accepted by {self.func_name}: {sorted(unknown_inferences)}")
        for contract_name in (self.timescale_parameter, self.metadata_variant_parameter):
            if contract_name is not None and contract_name not in declared:
                raise ValueError(f"Declared parameter {contract_name!r} is not accepted by {self.func_name}")
        if self.cf_metadata_variants and self.metadata_variant_parameter is None:
            raise ValueError(
                f"{self.func_name} declares cf_metadata_variants but no metadata_variant_parameter to select one"
            )

    @functools.cached_property
    def func_name(self) -> str:
        """The wrapped function's name at decoration (Callable declares neither ``__name__`` nor ``__qualname__``)."""
        name: str = cast(Any, self.func).__name__
        return name

    @functools.cached_property
    def implementation(self) -> str:
        """The wrapped function's qualified name at decoration, for the provenance record."""
        return f"{self.func.__module__}.{cast(Any, self.func).__qualname__}"

    @functools.cached_property
    def registry_key(self) -> str | None:
        """The ``CF_METADATA`` key whose Declared Output Range the wrapped kernel's output carries, if any."""
        return next((key for kernel, key in _KERNEL_REGISTRY_KEYS.items() if self.func is kernel), None)

    @property
    def data_parameter(self) -> str:
        """The name of the primary data parameter, the wrapped function's first."""
        return next(iter(self.signature.parameters), "values")


class _AlignedInputs(NamedTuple):
    """The call's arguments once secondary DataArrays are aligned to the primary input."""

    input_da: xr.DataArray
    args: list[Any]
    kwargs: dict[str, Any]
    secondaries: dict[str, tuple[int | None, Any]]


@dataclass(frozen=True)
class _PreparedCall:
    """A validated xarray call, ready for the Dask, gridded or single-series execution path."""

    input_da: xr.DataArray
    args: list[Any]
    kwargs: dict[str, Any]
    secondaries: dict[str, tuple[int | None, Any]]
    dataarrays: list[xr.DataArray]
    is_dask: bool  # whether any input is Dask-backed, decided before the argument validators can load one
    call_kwargs: dict[str, Any]
    calendar_plan: utils.CalendarPlan | None
    provenance: _OutputProvenance


def _validate_bound_arguments(spec: _AdapterSpec, *, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    """Run the declared argument validators over the call as the wrapped function binds it."""
    try:
        bound = spec.signature.bind(*args, **kwargs)
    except TypeError:
        return  # Keep the wrapped function's existing binding error.
    bound.apply_defaults()
    for validator in spec.argument_validators:
        validator(bound.arguments)


def _call_adapted(
    spec: _AdapterSpec, *, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> np.ndarray[Any, Any] | xr.DataArray:
    """Route a call to the NumPy passthrough or the xarray path."""
    # first positional argument is always the data
    if not args:
        raise ValueError(f"{spec.func_name} requires at least one positional argument (data)")

    if spec.deprecated_aliases is not None:
        kwargs = spec.deprecated_aliases(kwargs)

    # Run the same declared argument contract before NumPy dispatch or lazy graph creation.
    if detect_input_type(data=args[0]) == InputType.NUMPY:
        _validate_bound_arguments(spec=spec, args=args, kwargs=kwargs)
        return spec.func(*args, **kwargs)

    return _adapt_xarray(spec=spec, args=args, kwargs=kwargs)


def _adapt_xarray(spec: _AdapterSpec, *, args: tuple[Any, ...], kwargs: dict[str, Any]) -> xr.DataArray:
    """Run the xarray path: [resolve → align] → validate → infer → compute → rewrap → log."""
    if spec.skipna:
        raise NotImplementedError(
            "skipna=True not yet implemented (FR-INPUT-004). NaN values are propagated through calculations by default."
        )

    aligned = _align_secondary_inputs(spec=spec, args=args, kwargs=kwargs)
    if spec.infer_params:
        _validate_time_coordinate(spec=spec, input_da=aligned.input_da)

    # every input as the kernel consumes it (aligned), by parameter name, for the provenance record
    provenance_inputs = _provenance_inputs(spec=spec, aligned=aligned)

    dataarrays = _collect_input_dataarrays(
        input_da=aligned.input_da,
        additional_input_names=spec.additional_input_names,
        resolved_secondaries=aligned.secondaries,
        modified_args=aligned.args,
        modified_kwargs=aligned.kwargs,
    )
    # validate chunking constraints for every Dask-backed time series
    dask_backed = [dataarray for dataarray in dataarrays if dataarray.chunks is not None]
    for dataarray in dask_backed:
        validate_dask_chunks(data=dataarray, dim=spec.time_dim)

    call_kwargs = {**aligned.kwargs, **_infer_declared_parameters(spec=spec, aligned=aligned)}
    _validate_bound_arguments(spec=spec, args=tuple(aligned.args), kwargs=call_kwargs)
    calendar_plan = _plan_calendar(spec=spec, aligned=aligned, call_kwargs=call_kwargs)
    _validate_timescale_length(spec=spec, aligned=aligned, call_kwargs=call_kwargs, calendar_plan=calendar_plan)

    # Validate before removing secondary arguments for apply_ufunc. Partial
    # binding leaves missing-argument handling to the wrapped function.
    spec.signature.bind_partial(*aligned.args, **call_kwargs)
    prepared = _PreparedCall(
        input_da=aligned.input_da,
        args=aligned.args,
        kwargs=aligned.kwargs,
        secondaries=aligned.secondaries,
        dataarrays=dataarrays,
        is_dask=bool(dask_backed),
        call_kwargs=call_kwargs,
        calendar_plan=calendar_plan,
        provenance=_OutputProvenance(
            inputs=provenance_inputs,
            parameters=_effective_parameters(
                signature=spec.signature,
                valid_kwargs=call_kwargs,
                input_names=set(provenance_inputs),
                positional_args=tuple(aligned.args),
            ),
            implementation=spec.implementation,
        ),
    )
    if prepared.is_dask:
        return _run_dask(spec=spec, prepared=prepared)
    return _run_in_memory(spec=spec, prepared=prepared)


def _validate_calendars(*, time_dim: str, dataarrays: tuple[xr.DataArray, ...]) -> None:
    """Reject an input whose time coordinate uses a calendar the NumPy core cannot represent."""
    for dataarray in dataarrays:
        if time_dim in dataarray.dims:
            _validate_supported_calendar(time_coord=dataarray[time_dim])


def _write_back_aligned(
    *,
    aligned_secondaries: dict[str, xr.DataArray],
    secondaries: dict[str, tuple[int | None, Any]],
    modified_args: list[Any],
    modified_kwargs: dict[str, Any],
) -> None:
    """Replace each secondary argument, positional or keyword, with its aligned DataArray."""
    for name, (pos_index, _) in secondaries.items():
        if name not in aligned_secondaries:
            continue
        if pos_index is not None:
            modified_args[pos_index] = aligned_secondaries[name]
        else:
            modified_kwargs[name] = aligned_secondaries[name]


def _align_secondary_inputs(spec: _AdapterSpec, *, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _AlignedInputs:
    """Resolve secondary inputs and align their DataArrays to the primary on an inner join."""
    input_da = args[0]
    modified_args = list(args)
    modified_kwargs = dict(kwargs)
    if not spec.additional_input_names:
        return _AlignedInputs(input_da=input_da, args=modified_args, kwargs=modified_kwargs, secondaries={})

    # resolve secondary inputs from args/kwargs
    secondaries = _resolve_secondary_inputs(
        func=spec.func, args=args, kwargs=kwargs, additional_input_names=spec.additional_input_names
    )
    # numpy secondaries pass through unchanged
    dataarray_secondaries = {name: value for name, (_, value) in secondaries.items() if isinstance(value, xr.DataArray)}
    if not dataarray_secondaries:
        return _AlignedInputs(input_da=input_da, args=modified_args, kwargs=modified_kwargs, secondaries=secondaries)

    if spec.calendar is not None:
        _validate_calendars(time_dim=spec.time_dim, dataarrays=(input_da, *dataarray_secondaries.values()))

    # 6 reaches the caller of the decorated function, past _align_inputs, this function,
    # _adapt_xarray, _call_adapted and the wrapper
    aligned_primary, aligned_secondaries = _align_inputs(
        primary=input_da, secondaries=dataarray_secondaries, time_dim=spec.time_dim, stacklevel=6
    )
    modified_args[0] = aligned_primary
    _write_back_aligned(
        aligned_secondaries=aligned_secondaries,
        secondaries=secondaries,
        modified_args=modified_args,
        modified_kwargs=modified_kwargs,
    )
    return _AlignedInputs(input_da=aligned_primary, args=modified_args, kwargs=modified_kwargs, secondaries=secondaries)


def _validate_time_coordinate(spec: _AdapterSpec, *, input_da: xr.DataArray) -> None:
    """Check the time dimension exists, is a supported calendar, and is monotonic."""
    validate_time_dimension(data=input_da, time_dim=spec.time_dim)
    time_coord = input_da[spec.time_dim]
    if spec.calendar is not None:
        _validate_supported_calendar(time_coord=time_coord)
    validate_time_monotonicity(time_coord=time_coord)


def _provenance_inputs(spec: _AdapterSpec, *, aligned: _AlignedInputs) -> dict[str, Any]:
    """Every input by parameter name, with DataArray secondaries as the kernel consumes them (aligned)."""
    inputs: dict[str, Any] = {spec.data_parameter: aligned.input_da}
    for name, (pos_index, value) in aligned.secondaries.items():
        if isinstance(value, xr.DataArray):
            value = aligned.args[pos_index] if pos_index is not None else aligned.kwargs[name]
        inputs[name] = value
    return inputs


def _infer_declared_parameters(spec: _AdapterSpec, *, aligned: _AlignedInputs) -> dict[str, Any]:
    """Infer the registration's missing parameters from the time coordinate; explicit values win."""
    if not spec.infer_params:
        return {}
    inferred: dict[str, Any] = {}
    if spec.time_dim in aligned.input_da.dims:
        try:
            bound = spec.signature.bind_partial(*aligned.args, **aligned.kwargs)
            bound.apply_defaults()
            inferred = {
                name: infer(aligned.input_da[spec.time_dim])
                for name, infer in (spec.inferred_parameters or {}).items()
                if name not in bound.arguments
            }
        except TypeError:
            pass  # Preserve the wrapped function's binding error.
    # log which parameters were inferred and their values
    if inferred:
        _log().info(
            "parameters_inferred",
            function_name=spec.func_name,
            **{name: str(value) for name, value in inferred.items()},
        )
    return inferred


def _calendar_periodicity(spec: _AdapterSpec, *, args: list[Any], call_kwargs: dict[str, Any]) -> compute.Periodicity:
    """Resolve the periodicity that drives daily or hourly calendar adaptation."""
    calendar = spec.calendar
    if not isinstance(calendar, str):
        return cast(compute.Periodicity, calendar)
    try:
        bound = spec.signature.bind_partial(*args, **call_kwargs)
        bound.apply_defaults()
    except TypeError as error:
        raise PeriodicityError(
            message=(
                f"Could not resolve the periodicity for {spec.func_name}: its arguments do not bind "
                f"to its signature: {error}. Daily calendar conversion cannot be planned."
            )
        ) from error
    periodicity = bound.arguments.get(calendar)
    if not isinstance(periodicity, compute.Periodicity):
        raise PeriodicityError(
            message=f"Invalid periodicity argument: {periodicity}. Periodicity must be a Periodicity enum member. Supported values: monthly, daily, hourly. Use compute.Periodicity.monthly, compute.Periodicity.daily, or compute.Periodicity.hourly.",
            periodicity_value=str(periodicity),
        )
    return periodicity


def _plan_calendar(
    spec: _AdapterSpec, *, aligned: _AlignedInputs, call_kwargs: dict[str, Any]
) -> utils.CalendarPlan | None:
    """Validate the calendar and plan the daily or hourly 366-day adaptation, if one applies."""
    if not (spec.infer_params and spec.calendar is not None and spec.time_dim in aligned.input_da.dims):
        return None
    periodicity = _calendar_periodicity(spec=spec, args=aligned.args, call_kwargs=call_kwargs)
    calendar_plan = _build_calendar_plan(time_coord=aligned.input_da[spec.time_dim], periodicity=periodicity)
    _validate_calendar_secondary_inputs(
        calendar_plan=calendar_plan, resolved_secondaries=aligned.secondaries, time_dim=spec.time_dim
    )
    return calendar_plan


def _validate_timescale_length(
    spec: _AdapterSpec,
    *,
    aligned: _AlignedInputs,
    call_kwargs: dict[str, Any],
    calendar_plan: utils.CalendarPlan | None,
) -> None:
    """Check the record is long enough for the requested timescale, when the registration declares one."""
    if not (spec.infer_params and spec.timescale_parameter is not None and spec.time_dim in aligned.input_da.dims):
        return
    try:
        bound = spec.signature.bind_partial(*aligned.args, **call_kwargs)
        if spec.timescale_parameter in bound.arguments:
            _validate_sufficient_data(
                time_coord=aligned.input_da[spec.time_dim],
                scale=bound.arguments[spec.timescale_parameter],
                calendar_plan=calendar_plan,
            )
    except TypeError:
        pass  # Preserve the wrapped function's binding error.


def _uses_spatial_kernel(spec: _AdapterSpec, *, input_da: xr.DataArray) -> bool:
    """Whether the kernel takes the packed ``(time, *cells)`` block.

    Spatial kernels read the core dimension first, with the cell dimensions ahead of it, so
    apply_ufunc makes one call per non-core block instead of one call per cell. A 2-D input
    has only a single dimension to broadcast over, which stays on the per-cell path.
    """
    return spec.spatial_kernel and input_da.ndim > 2


def _finalize_result(
    spec: _AdapterSpec,
    *,
    result: np.ndarray[Any, Any] | xr.DataArray,
    prepared: _PreparedCall,
    valid_kwargs: dict[str, Any],
) -> xr.DataArray:
    """Restore dims, attach metadata and copy coordinate attrs on a computed result."""
    return _finalize_ufunc_result(
        result=result,
        input_da=prepared.input_da,
        valid_kwargs=valid_kwargs,
        cf_metadata=spec.cf_metadata,
        cf_metadata_variants=spec.cf_metadata_variants,
        metadata_variant_parameter=spec.metadata_variant_parameter,
        calculation_metadata_keys=spec.calculation_metadata_keys,
        index_display_name=spec.index_display_name,
        func_name=spec.func_name,
        registry_key=spec.registry_key,
        time_dim=spec.time_dim,
        output_provenance=prepared.provenance,
    )


def _log_completion(
    spec: _AdapterSpec,
    *,
    input_da: xr.DataArray,
    result_da: xr.DataArray,
    nan_assessment: dict[str, Any] | None = None,
    **fields: Any,
) -> None:
    """Log ``xarray_adapter_completed``; NaN metrics are omitted when no assessment is given (Dask)."""
    log_fields: dict[str, Any] = {
        "function_name": spec.func_name,
        "input_shape": input_da.shape,
        "output_shape": result_da.shape,
        "inferred_params": spec.infer_params,
        **fields,
    }
    if nan_assessment is not None and nan_assessment["has_nan"]:
        log_fields["input_nan_count"] = nan_assessment["nan_count"]
        log_fields["input_nan_ratio"] = round(nan_assessment["nan_ratio"], 4)
    _log().info("xarray_adapter_completed", **log_fields)


def _kernel_kwargs(prepared: _PreparedCall) -> dict[str, Any]:
    """The kernel keywords for the ``apply_ufunc`` paths, without the DataArray secondaries it passes positionally."""
    # DataArray secondaries are dropped here because apply_ufunc passes them positionally
    # alongside the primary, and _in_caller_slots puts each back where the caller gave it;
    # numpy secondaries stay in call_kwargs, or in the positional template there. The
    # single-series path re-adds the DataArray ones as NumPy values (see _series_arguments).
    positional_secondaries = {
        name for name, (_, value) in prepared.secondaries.items() if isinstance(value, xr.DataArray)
    }
    return {name: value for name, value in prepared.call_kwargs.items() if name not in positional_secondaries}


def _in_caller_slots(func: Callable[..., _KernelResult], *, prepared: _PreparedCall) -> Callable[..., _KernelResult]:
    """Wrap the kernel so each array apply_ufunc passes goes back in the slot the caller gave its input.

    apply_ufunc hands the kernel the primary and then the DataArray secondaries positionally, in
    collection order, so a keyword DataArray would otherwise take the first free positional slot.
    """
    # the DataArray slots stay empty so that the Dask graph never holds the DataArrays themselves
    template = [None if isinstance(arg, xr.DataArray) else arg for arg in prepared.args]
    # the same order as _collect_input_dataarrays, which also walks the secondaries by name
    slots = [
        name if pos_index is None else pos_index
        for name, (pos_index, value) in prepared.secondaries.items()
        if isinstance(value, xr.DataArray)
    ]

    def call(primary: np.ndarray[Any, Any], *secondaries: np.ndarray[Any, Any], **kwargs: Any) -> _KernelResult:
        args = list(template)
        args[0] = primary
        for slot, array in zip(slots, secondaries, strict=True):
            if isinstance(slot, int):
                args[slot] = array
            else:
                kwargs[slot] = array
        return func(*args, **kwargs)

    return call


def _apply_kernel(
    spec: _AdapterSpec,
    *,
    prepared: _PreparedCall,
    valid_kwargs: dict[str, Any],
    parallel_dask: bool,
) -> xr.DataArray:
    """Broadcast the calendar-aware kernel over the input's cells with apply_ufunc, then finalize."""
    use_spatial_kernel = _uses_spatial_kernel(spec=spec, input_da=prepared.input_da)
    numpy_func_wrapper = _make_calendar_aware_numpy_wrapper(
        func=_in_caller_slots(func=spec.func, prepared=prepared),
        valid_kwargs=valid_kwargs,
        calendar_plan=prepared.calendar_plan,
        core_axis_first=use_spatial_kernel,
    )
    result_da: xr.DataArray = xr.apply_ufunc(
        numpy_func_wrapper,
        *prepared.dataarrays,
        input_core_dims=[[spec.time_dim]] * len(prepared.dataarrays),
        output_core_dims=[[spec.time_dim]],
        dask="parallelized" if parallel_dask else "forbidden",
        vectorize=not use_spatial_kernel,
        output_dtypes=[float],
    )
    return _finalize_result(spec=spec, result=result_da, prepared=prepared, valid_kwargs=valid_kwargs)


def _window_check_kind(func: Callable[..., Any]) -> Literal["stated", "edi", "flood_index"] | None:
    """Classify a kernel whose Calibration Period is checked at the call on lazy input."""
    if kernel_calibration(func) is not None:
        return "stated"
    # deferred import to avoid circular dependency (flood._xarray imports this module)
    from climate_indices.flood import _edi as flood_edi
    from climate_indices.flood import _if as flood_if

    if func is flood_edi.edi:
        return "edi"
    if func is flood_if.flood_index:
        return "flood_index"
    return None


def _validate_edi_lazy_window(
    parameters: Mapping[str, Any],
    input_da: xr.DataArray,
    *,
    n_steps: int,
    check_dtype: bool,
) -> None:
    """Validate flood.edi() duration, optional dtype, and Calibration Period on lazy input."""
    names = ("data_start_year", "calibration_year_initial", "calibration_year_final", "duration")
    if any(name not in parameters for name in names):
        return  # the kernel reports a missing argument
    from climate_indices.flood import _common as flood_common
    from climate_indices.flood import _edi as flood_edi

    data_start_year, initial, final, duration = (parameters[name] for name in names)
    flood_edi._validate_duration(duration)
    if check_dtype:
        flood_common._validate_daily_dtype(input_da.dtype, "pe")
    flood_edi._validate_calibration_period(n_steps, data_start_year, initial, final)


def _validate_flood_index_lazy_window(
    parameters: Mapping[str, Any],
    input_da: xr.DataArray,
    *,
    n_steps: int,
    check_dtype: bool,
) -> None:
    """Validate flood.flood_index() year_start_month, optional dtype, and Calibration Period on lazy input."""
    names = ("data_start_year", "calibration_year_initial", "calibration_year_final", "year_start_month")
    if any(name not in parameters for name in names):
        return  # the kernel reports a missing argument
    from climate_indices.flood import _common as flood_common
    from climate_indices.flood import _if as flood_if

    data_start_year, initial, final, year_start_month = (parameters[name] for name in names)
    month = flood_if._validate_year_start_month(year_start_month)
    if check_dtype:
        flood_common._validate_daily_dtype(input_da.dtype, "pe")
    flood_if._validate_calibration_period(n_steps, data_start_year, initial, final, month)


def _validate_fit_options(parameters: Mapping[str, Any]) -> None:
    """Validate the options a fitting kernel declares, in its order, once scale and distribution are known good."""
    scale, periodicity, distribution = (parameters[name] for name in ("scale", "periodicity", "distribution"))
    indices._validate_hourly_distribution(periodicity, distribution)
    if "output_scale" in parameters:
        compute.validate_output_scale(parameters["output_scale"])
    if "zero_handling" in parameters:
        compute._validate_zero_handling(parameters["zero_handling"])
    if "pool_window_days" in parameters:
        compute._validate_pool_window_days(parameters["pool_window_days"], periodicity, distribution, scale=scale)
    compute._validate_empirical_fitting_params(distribution, parameters.get("fitting_params"))
    if "aggregation" in parameters:
        compute._validate_aggregation(parameters["aggregation"])


def _validate_stated_window(func: Callable[..., Any], parameters: Mapping[str, Any], *, n_steps: int) -> None:
    """Validate a stated kernel's Calibration Period before it runs, after the arguments it checks first."""
    stated = kernel_calibration(func)
    if stated is None:
        return
    names = ("scale", "periodicity", "data_start_year", "calibration_year_initial", "calibration_year_final")
    if any(name not in parameters for name in (*names, *(("distribution",) if stated.distributions else ()))):
        return  # the kernel reports a missing argument
    scale, periodicity, data_start_year, initial, final = (parameters[name] for name in names)
    # the kernel checks these before its window, and a custom registration may not have
    allow_hourly = indices.Distribution.empirical in stated.distributions
    indices._validate_periodicity(periodicity, allow_hourly=allow_hourly)
    indices._validate_scale(scale, periodicity)
    if stated.distributions:
        indices._validate_distribution(parameters["distribution"], stated.distributions)
        _validate_fit_options(parameters)
        compute._validate_record_length(n_steps, scale)
    resolve_unfolded_calibration_period(
        data_start_year, n_steps, periodicity.period_length, initial, final, policy=stated.policy
    )


def _reject_lazy_window(
    kernel: Callable[..., Any],
    input_da: xr.DataArray,
    *secondaries: xr.DataArray | None,
    parameters: Mapping[str, Any],
    calendar_plan: utils.CalendarPlan | None,
    time_dim: str,
) -> None:
    """Raise the kernel's Calibration Period error at the call on Dask input, for a Dataset route (#1975).

    In-memory input is left to the kernel, which runs within the call.
    """
    if all(array is None or array.chunks is None for array in (input_da, *secondaries)):
        return
    if input_da.ndim == 2 and input_da.size == 0:
        return  # the kernel runs once per cell, so without a cell nothing rejects the window
    n_steps = calendar_plan.all_leap_length if calendar_plan is not None else input_da.sizes[time_dim]
    _validate_stated_window(kernel, parameters, n_steps=n_steps)


def _reject_uncovered_window(spec: _AdapterSpec, *, prepared: _PreparedCall) -> None:
    """Raise a kernel's Calibration Period error before its lazy graph is built (#1969, #1975, #1976).

    The kernel checks its window only when a block runs, so the call would otherwise return output
    labelled with years that were never used. The check needs the length of the time axis, not a value.
    The flood kernels check their input before the window. The value check reads data, so it stays at compute,
    and a Dask call with both faults raises the window error first; without calendar conversion, the dtype
    check needs no compute and still runs before the window check.
    """
    kind = _window_check_kind(spec.func)
    if kind is None:
        return
    input_da = prepared.input_da
    if spec.time_dim not in input_da.dims:
        return  # apply_ufunc raises for the missing core dimension
    no_cells = any(size == 0 for dim, size in input_da.sizes.items() if dim != spec.time_dim)
    if no_cells and not _uses_spatial_kernel(spec=spec, input_da=input_da):
        return  # the kernel runs once per cell, so without a cell nothing rejects the window
    bound = spec.signature.bind_partial(*prepared.args, **prepared.call_kwargs)
    bound.apply_defaults()
    parameters = bound.arguments
    if len(parameters) < len(spec.signature.parameters):
        return  # the kernel reports a missing argument
    plan = prepared.calendar_plan
    n_steps = plan.all_leap_length if plan is not None else input_da.sizes[spec.time_dim]
    if kind == "edi":
        _validate_edi_lazy_window(parameters, input_da, n_steps=n_steps, check_dtype=plan is None)
    elif kind == "flood_index":
        _validate_flood_index_lazy_window(parameters, input_da, n_steps=n_steps, check_dtype=plan is None)
    else:
        _validate_stated_window(spec.func, parameters, n_steps=n_steps)


def _run_dask(spec: _AdapterSpec, *, prepared: _PreparedCall) -> xr.DataArray:
    """Dask execution: lazy ``apply_ufunc`` with the same kernel keywords as the in-memory path."""
    _reject_uncovered_window(spec=spec, prepared=prepared)
    result_da = _apply_kernel(spec=spec, prepared=prepared, valid_kwargs=_kernel_kwargs(prepared), parallel_dask=True)
    # NaN metrics are omitted for Dask: they would trigger a compute
    _log_completion(spec=spec, input_da=prepared.input_da, result_da=result_da, dask_backed=True)
    return result_da


def _run_in_memory(spec: _AdapterSpec, *, prepared: _PreparedCall) -> xr.DataArray:
    """In-memory execution: gridded inputs go through apply_ufunc, a single series straight to the kernel."""
    input_da = prepared.input_da
    nan_assessment = _assess_nan_density(data=input_da)
    if nan_assessment["has_nan"]:
        _log().info(
            "nan_detected_in_input",
            function_name=spec.func_name,
            nan_count=nan_assessment["nan_count"],
            nan_ratio=round(nan_assessment["nan_ratio"], 4),
            total_values=nan_assessment["total_values"],
        )

    valid_kwargs = _kernel_kwargs(prepared)

    # a time dimension is required for apply_ufunc with input_core_dims
    if input_da.ndim > 1 and spec.time_dim in input_da.dims:
        # No whole-grid calibration preflight here (see #1156): a single
        # sample cell can't stand in for a grid. Like Dask, this path
        # does not enforce a per-cell 30-year non-NaN minimum.
        result_da = _apply_kernel(spec=spec, prepared=prepared, valid_kwargs=valid_kwargs, parallel_dask=False)
        use_spatial_kernel = _uses_spatial_kernel(spec=spec, input_da=input_da)
        _log_completion(
            spec=spec,
            input_da=input_da,
            result_da=result_da,
            nan_assessment=nan_assessment,
            vectorized=not use_spatial_kernel,
            spatial_kernel=use_spatial_kernel,
        )
        return result_da

    return _run_series(spec=spec, prepared=prepared, valid_kwargs=valid_kwargs, nan_assessment=nan_assessment)


def _series_arguments(
    prepared: _PreparedCall, *, valid_kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], set[int], set[str]]:
    """Extract NumPy values from the primary and any DataArray secondaries of a single series.

    Keyword secondaries are written into ``valid_kwargs`` in place, as the kernel's keyword
    inputs. Returns the positional arguments, plus the positions and keyword names that hold
    time series, so a calendar plan converts exactly those.
    """
    numpy_args = list(prepared.args)
    numpy_args[0] = prepared.input_da.values
    time_series_arg_positions = {0}
    time_series_kwarg_names: set[str] = set()
    for name, (pos_index, value) in prepared.secondaries.items():
        if not isinstance(value, xr.DataArray):
            continue
        # extract .values from the aligned DataArray
        if pos_index is not None:
            # read the aligned DataArray, not numpy_args: position 0 already holds the primary's values
            numpy_args[pos_index] = prepared.args[pos_index].values
            time_series_arg_positions.add(pos_index)
        else:
            valid_kwargs[name] = prepared.kwargs[name].values
            time_series_kwarg_names.add(name)
    return tuple(numpy_args), time_series_arg_positions, time_series_kwarg_names


def _warning_caller_stacklevel() -> int:
    """Stacklevel of the first frame outside this package, so a warning names the caller's own line.

    The count starts at the warning site: this helper's frame has already returned when ``warnings.warn`` reads
    the level.
    """
    frame = inspect.currentframe()
    level = 1
    while frame is not None and frame.f_globals.get("__name__", "").startswith("climate_indices"):
        level += 1
        frame = frame.f_back
    return max(level - 1, 2)


def _warn_if_no_observed_february_29(
    time_coord: xr.DataArray,
    values: np.ndarray[Any, Any],
    *,
    initial: int,
    final: int,
    data_start_year: int | None,
) -> None:
    """Warn when daily or hourly input has no February 29 value in the Calibration Period (#760).

    The calendar conversion interpolates February 29 in common years, so most of that day's sample is interpolated
    in every record, which is not worth a warning. A period with no observed value at all leaves nothing else.
    ``initial`` and ``final`` are the requested years, which the fit reads as years counted from ``data_start_year``.
    """
    initial, final = _effective_calibration_years(
        time_coord=time_coord, initial=initial, final=final, data_start_year=data_start_year
    )
    time = pd.DatetimeIndex(time_coord.values)
    # the fit numbers the record's years from data_start_year, so select the rows it calibrates on by those years
    years = time.year if data_start_year is None else time.year - time.year[0] + data_start_year
    leap_days = (years >= initial) & (years <= final) & (time.month == 2) & (time.day == 29)
    if np.all(np.isnan(values[leap_days])):
        warnings.warn(
            f"Calibration period ({initial}-{final}) has no observed February 29, so the fit's common-year "
            "February 29 values are interpolated between February 28 and March 1 and its leap-year "
            "February 29 values are missing.",
            ClimateIndicesWarning,
            stacklevel=_warning_caller_stacklevel(),
        )


def _check_calibration_sample(
    input_da: xr.DataArray,
    *,
    func: Callable[..., Any],
    values: np.ndarray[Any, Any],
    call_kwargs: dict[str, Any],
    time_dim: str,
    converted_calendar: bool,
) -> None:
    """Require enough non-NaN data in the calibration period, when its years are inferred or provided.

    A call that fits nothing has no sample to check.
    """
    cal_initial = call_kwargs.get("calibration_year_initial")
    cal_final = call_kwargs.get("calibration_year_final")
    if cal_initial is None or cal_final is None or _uses_no_calibration_sample(func, call_kwargs):
        return
    time_coord = input_da[time_dim]
    data_start_year = call_kwargs.get("data_start_year")
    # the fit clamps a window the record does not cover, so check its years (#1050)
    cal_initial, cal_final = _effective_calibration_years(
        time_coord=time_coord, initial=cal_initial, final=cal_final, data_start_year=data_start_year
    )
    _validate_calibration_non_nan_sample_size(
        time_coord=time_coord,
        values=values,
        calibration_year_initial=cal_initial,
        calibration_year_final=cal_final,
        data_start_year=data_start_year,
    )
    # monthly data is never converted, and its leap-year Februaries can be stamped on the 29th;
    # a complete fitting_params set fits nothing, unless a Pearson Type III one falls back to gamma, which the
    # kernel logs; a positive pool_window_days only exists on the hourly empirical path
    # (compute._validate_pool_window_days), which holds all of February 29 out of the sample
    if (
        converted_calendar
        and not _supplies_complete_fit(valid_kwargs=call_kwargs)
        and not call_kwargs.get("pool_window_days")
    ):
        _warn_if_no_observed_february_29(
            time_coord=time_coord,
            values=values,
            initial=call_kwargs["calibration_year_initial"],
            final=call_kwargs["calibration_year_final"],
            data_start_year=data_start_year,
        )


def _run_series(
    spec: _AdapterSpec,
    *,
    prepared: _PreparedCall,
    valid_kwargs: dict[str, Any],
    nan_assessment: dict[str, Any],
) -> xr.DataArray:
    """Single-series execution: call the kernel on NumPy values, then rewrap the result."""
    input_da = prepared.input_da
    numpy_args, time_series_arg_positions, time_series_kwarg_names = _series_arguments(
        prepared=prepared, valid_kwargs=valid_kwargs
    )

    # the calibration check requires .values, so it only runs in the in-memory path
    if (
        nan_assessment["has_nan"]
        and spec.infer_params
        and spec.validate_calibration_sample
        and spec.time_dim in input_da.dims
    ):
        # a directly decorated kernel can take distribution or data_start_year by position, or by default, both of
        # which call_kwargs omits; call_kwargs stays on top so a **kwargs kernel's keywords are not nested under its
        # var-keyword name
        bound = spec.signature.bind_partial(*prepared.args, **prepared.call_kwargs)
        bound.apply_defaults()
        # a library kernel reports a missing argument itself; a custom wrapper can supply one that its signature lists
        complete = len(bound.arguments) == len(spec.signature.parameters)
        if complete or kernel_calibration(spec.func) is None:
            parameters = {**bound.arguments, **prepared.call_kwargs}
            plan = prepared.calendar_plan
            # a window the kernel rejects has no sample to count, so raise the kernel's own error for it (#1975)
            n_steps = plan.all_leap_length if plan is not None else input_da.sizes[spec.time_dim]
            _validate_stated_window(spec.func, parameters, n_steps=n_steps)
            _check_calibration_sample(
                input_da=input_da,
                func=spec.func,
                values=numpy_args[0],
                call_kwargs=parameters,
                time_dim=spec.time_dim,
                converted_calendar=plan is not None,
            )

    result_values = _compute_with_calendar_plan(
        func=spec.func,
        args=numpy_args,
        kwargs=valid_kwargs,
        calendar_plan=prepared.calendar_plan,
        time_series_arg_positions=time_series_arg_positions,
        time_series_kwarg_names=time_series_kwarg_names,
    )

    # verify NaN propagation contract
    if nan_assessment["has_nan"] and not _verify_nan_propagation(
        input_nan_mask=nan_assessment["nan_positions"], output_values=result_values
    ):
        _log().warning(
            "nan_propagation_violation",
            function_name=spec.func_name,
            message="Output missing NaN values present in input",
        )

    result_da = _finalize_result(spec=spec, result=result_values, prepared=prepared, valid_kwargs=valid_kwargs)
    _log_completion(spec=spec, input_da=input_da, result_da=result_da, nan_assessment=nan_assessment)
    return result_da


def xarray_adapter(
    *,  # NOSONAR (S107) the public decorator API declares each contract parameter explicitly
    calendar: compute.Periodicity | str | None = None,
    inferred_parameters: dict[str, Callable[[xr.DataArray], Any]] | None = None,
    argument_validators: tuple[Callable[[dict[str, Any]], None], ...] = (),
    deprecated_aliases: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    timescale_parameter: str | None = None,
    metadata_variant_parameter: str | None = None,
    cf_metadata: Mapping[str, Any] | None = None,
    cf_metadata_variants: Mapping[str, Mapping[str, Any]] | None = None,
    time_dim: str = "time",
    infer_params: bool = True,
    calculation_metadata_keys: list[str] | tuple[str, ...] | None = None,
    index_display_name: str | None = None,
    additional_input_names: list[str] | None = None,
    skipna: bool = False,
    spatial_kernel: bool = False,
    validate_calibration_sample: bool = True,
) -> Callable[[Callable[..., np.ndarray[Any, Any]]], Callable[..., np.ndarray[Any, Any] | xr.DataArray]]:
    """Decorator factory that adapts NumPy index functions to accept xarray DataArrays.

    This decorator implements the adapter contract: detect → [resolve → align] → extract → infer → compute → rewrap → log.
    It transparently handles both NumPy arrays (passthrough) and xarray DataArrays (extract,
    compute with NumPy function, rewrap result). For multi-input functions, it aligns DataArrays
    using inner join before computation.

    The public decorator interface and NumPy passthrough behavior are stable
    from 3.1.0 (ADR-0012).

    A Dask-backed call to a library index that fits a distribution, to ``indices.eddi`` or to
    ``indices.percentage_of_normal`` raises ``CalibrationPeriodError`` for a reversed Calibration
    Period before the graph is built (unless a per-cell grid has no cells to run on). The last two
    also raise it there for a period the record does not cover, which a fit clamps. For
    ``flood._edi.edi`` and ``flood._if.flood_index`` (backing ``flood.edi`` and
    ``flood.flood_index``), a Dask-backed call likewise validates ``duration`` or
    ``year_start_month`` and the Calibration Period (integer type, span, and coverage of
    the padded all-leap or raw time length) before the graph is built, raising
    ``InvalidArgumentError``; value-level PE checks stay at compute, so a Dask call with
    both faults raises the parameter or window error at the call. The lookup is by function
    identity, so a wrapper around one of them raises it only at compute.

    Args:
        calendar: Fixed periodicity, the parameter name holding an inferred/explicit
            periodicity, or None for no calendar conversion.
        inferred_parameters: Parameter names mapped to coordinate-based inference functions.
        argument_validators: Checks on bound arguments, run for NumPy and xarray before dispatch.
        deprecated_aliases: Translate deprecated keyword aliases before argument binding.
        timescale_parameter: Name of the timescale argument for the data-length check.
        metadata_variant_parameter: Name of the argument selecting the CF metadata
            variant. Required whenever ``cf_metadata_variants`` is given.
        cf_metadata: Optional mapping of CF Convention metadata to apply to output DataArray.
            Keys should be CF attribute names (e.g., 'standard_name', 'long_name', 'units').
            These override conflicting attributes from the input DataArray. The outputs of
            ``indices.spi``, ``indices.spei`` and ``indices._spai`` also carry their
            Declared Output Range for the requested output scale, unless this
            mapping sets ``valid_min``, ``valid_max`` or ``valid_range``; the two are never merged.
            The lookup is by function identity, so a wrapper around one of them carries none.
        cf_metadata_variants: Optional mapping from an ``output_scale`` value
            (e.g. "probability") to the CF metadata for that output convention,
            overriding ``cf_metadata`` when that scale is requested.
        time_dim: Name of the time dimension in the input DataArray (default: "time").
            Used for parameter inference and alignment.
        infer_params: If True, infer the missing parameters declared in
            ``inferred_parameters`` from the time coordinate. Explicit parameter values
            always override inferred values; a registration that declares no
            ``inferred_parameters`` infers nothing.
        calculation_metadata_keys: Optional sequence of parameter names to capture as
            output metadata attributes. For example, ["scale", "distribution"] will
            add these kwargs to the output DataArray.attrs. Enum values are automatically
            serialized to their .name string representation.
        index_display_name: Optional display name for the climate index (e.g., "SPI")
            to include in the CF-compliant history attribute. If None, defaults to
            the uppercase function name.
        additional_input_names: Optional list of parameter names for secondary inputs
            (e.g., ["pet"] for SPEI). When provided, these inputs will be aligned with
            the primary input using xr.align(join='inner') before computation. Only
            DataArray secondaries are aligned; numpy secondaries pass through unchanged.
        skipna: If False (default), NaN values are propagated through calculations
            (NaN in → NaN out). If True, implements pairwise deletion for NaN handling
            (FR-INPUT-004). Currently only skipna=False is implemented; skipna=True
            raises NotImplementedError.
        validate_calibration_sample: Enforce the fitting-based indices' 30-year
            non-NaN minimum. Disable for indices with their own calibration contract.
            Only checked for an in-memory 1-D (single time series) input. Gridded
            inputs skip this preflight check, as Dask inputs do; no per-cell
            30-year non-NaN minimum is enforced (see #1156). A call to a library index
            whose ``fitting_params`` supply the whole fit skips it too, because nothing
            is fitted. A Pearson Type III set with any calendar step that has no usable
            fit keeps it, and so does a custom kernel (see #2099).
        spatial_kernel: If True, the wrapped function accepts the core ``time_dim``
            dimension alongside any number of cell dimensions, packed as
            ``(time, *cells)``, so ``apply_ufunc`` makes one call per non-core block
            instead of one call per grid cell. Only inputs with more than one non-core
            dimension are packed this way; a 2-D input keeps the per-cell path. The
            kernel is told the block is time-major through a ``spatial_time_major``
            keyword, which it must accept. Indices whose kernels still loop over cells
            leave this False (see #940).

    Returns:
        Decorator function that wraps index computation functions

    Example:
        .. code-block:: python

            from climate_indices.xarray_adapter import INFER_TIME_PARAMETERS

            @xarray_adapter(
                calendar="periodicity",
                inferred_parameters=INFER_TIME_PARAMETERS,
                cf_metadata={'standard_name': 'spi', 'units': '1'},
                calculation_metadata_keys=['scale', 'distribution']
            )
            def spi(values, scale, distribution, periodicity, data_start_year, ...):
                # existing NumPy implementation
                return numpy_result

            # Works with both NumPy arrays and xarray DataArrays
            result_numpy = spi(np.array([...]), scale=3, ...)
            result_xarray = spi(precip_da, scale=3, distribution=Distribution.gamma)
            # result_xarray.attrs now includes: scale=3, distribution="gamma", climate_indices_version="x.y.z"

        A custom adapter rejects misspelled keywords instead of silently ignoring
        them. The same validation applies to eager and Dask-backed DataArrays:

        .. code-block:: python

            import numpy as np
            import xarray as xr
            from climate_indices.xarray_adapter import xarray_adapter

            @xarray_adapter()
            def multiply(values, factor=1):
                return values * factor

            data = xr.DataArray(
                np.arange(12.0),
                dims="time",
                coords={"time": xr.date_range("2000-01-01", periods=12, freq="MS")},
            )
            result = multiply(data, factor=2)

            # Raises TypeError naming 'fator'; the function is not called.
            multiply(data, fator=2)

    Notes:
        - NumPy inputs: Passed through unchanged to the wrapped function
        - xarray inputs: Values extracted, parameters inferred, result rewrapped with coords
        - 1D and multi-dimensional DataArrays supported; parameter inference requires the configured
          ``time_dim``, and Dask-backed inputs must keep that dimension in a single chunk
          (see :doc:`xarray_migration`)
        - With ``spatial_kernel=True``, spatial DataArrays (more than one non-core
          dimension) reach the wrapped function as one ``(time, *cells)`` block, flagged
          through its ``spatial_time_major`` keyword, instead of one time series per cell
        - Unknown keyword arguments are rejected before computation or lazy graph
          construction; functions declaring ``**kwargs`` receive those extra keywords
        - Uses inspect.signature() for generic parameter mapping (works with any function)
    """

    def decorator(func: Callable[..., np.ndarray[Any, Any]]) -> Callable[..., np.ndarray[Any, Any] | xr.DataArray]:
        spec = _AdapterSpec(
            func=func,
            signature=inspect.signature(func),
            calendar=calendar,
            inferred_parameters=inferred_parameters,
            argument_validators=argument_validators,
            deprecated_aliases=deprecated_aliases,
            timescale_parameter=timescale_parameter,
            metadata_variant_parameter=metadata_variant_parameter,
            cf_metadata=cf_metadata,
            cf_metadata_variants=cf_metadata_variants,
            time_dim=time_dim,
            infer_params=infer_params,
            calculation_metadata_keys=calculation_metadata_keys,
            index_display_name=index_display_name,
            additional_input_names=additional_input_names,
            skipna=skipna,
            spatial_kernel=spatial_kernel,
            validate_calibration_sample=validate_calibration_sample,
        )

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> np.ndarray[Any, Any] | xr.DataArray:
            return _call_adapted(spec=spec, args=args, kwargs=kwargs)

        return wrapper

    return decorator


@dataclass(frozen=True)
class _SpatialOutput:
    """Declare a kernel output's core dimension, coordinate, and metadata."""

    core_dim: str | None
    cf_metadata: Mapping[str, Any]
    index_name: str
    coordinate: np.ndarray | None = None
    transform: Callable[[xr.DataArray], xr.DataArray] | None = None
    drop_attrs: tuple[str, ...] = ()


def _spatial_kernel_call(
    kernel: Callable[..., Any],
    inputs: tuple[xr.DataArray, ...],
    *,
    spatial_kernel: bool,
    outputs: tuple[_SpatialOutput, ...],
    calculation_metadata: dict[str, Any],
    completion_event: str,
    cell_params: tuple[Any, ...] = (),
    kernel_kwargs: dict[str, Any] | None = None,
    calendar_plan: utils.CalendarPlan | None = None,
    time_dim: str = "time",
    completion_fields: dict[str, Any] | None = None,
    output_provenance: _OutputProvenance = _OutputProvenance(),
) -> tuple[xr.DataArray, ...]:
    """Pack manual adapters through the decorator's calendar and transpose policy.

    Time-series inputs precede static cell parameters. Kernels return time-first
    arrays on the Spatial Kernel path, and core-last arrays on the Per-Cell Path.
    Only outputs that retain the time dimension receive Gregorian restoration.
    Validation and cell-parameter normalization stay with the caller.
    """
    primary = inputs[0]
    wrapped = _make_calendar_aware_numpy_wrapper(
        kernel,
        kernel_kwargs or {},
        calendar_plan,
        core_axis_first=spatial_kernel,
        time_series_count=len(inputs),
        output_core_dims=tuple(output.core_dim for output in outputs),
        time_dim=time_dim,
    )
    output_sizes = {
        output.core_dim: len(output.coordinate)
        for output in outputs
        if output.core_dim is not None and output.coordinate is not None
    }
    result = xr.apply_ufunc(
        wrapped,
        *inputs,
        *cell_params,
        input_core_dims=[[time_dim]] * len(inputs) + [[] for _ in cell_params],
        output_core_dims=[[output.core_dim] if output.core_dim is not None else [] for output in outputs],
        vectorize=not spatial_kernel,
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True, "output_sizes": output_sizes},
        output_dtypes=[float] * len(outputs),
    )
    arrays = result if isinstance(result, tuple) else (result,)
    finalized = [
        _finalize_spatial_output(
            array,
            output,
            primary,
            calculation_metadata,
            time_dim,
            provenance_inputs=output_provenance.inputs,
            provenance_parameters=output_provenance.parameters,
            implementation=output_provenance.implementation,
        )
        for array, output in zip(arrays, outputs, strict=True)
    ]
    _log().info(
        completion_event,
        input_shape=primary.shape,
        output_shape=finalized[0].shape,
        **(completion_fields or {}),
    )
    return tuple(finalized)


def _finalize_spatial_output(
    array: xr.DataArray,
    output: _SpatialOutput,
    primary: xr.DataArray,
    calculation_metadata: dict[str, Any],
    time_dim: str,
    *,
    provenance_inputs: Mapping[str, Any] | None = None,
    provenance_parameters: Mapping[str, Any] | None = None,
    implementation: str | None = None,
) -> xr.DataArray:
    """Transform, transpose, label, and attribute one packed kernel output."""
    if output.transform is not None:
        array = output.transform(array)
    if output.core_dim is not None and output.core_dim != time_dim:
        dims = [output.core_dim] + [dim for dim in array.dims if dim != output.core_dim]
    else:
        dims = [dim for dim in primary.dims if dim in array.dims]
        dims += [dim for dim in array.dims if dim not in dims]
    variable: xr.DataArray = array.transpose(*dims)
    if output.coordinate is not None:
        variable = variable.assign_coords({output.core_dim: output.coordinate})
    variable.attrs = build_output_attrs(
        primary,
        output.cf_metadata,
        calculation_metadata,
        output.index_name,
        inputs=provenance_inputs,
        parameters=provenance_parameters,
        implementation=implementation,
    )
    for attribute in output.drop_attrs:
        variable.attrs.pop(attribute, None)
    return variable


_CellParam = TypeVar("_CellParam")


def _wrap_spatial(
    value: npt.ArrayLike | xr.DataArray,
    spatial_shape: tuple[int, ...],
    spatial_dims: tuple[Hashable, ...],
    *,
    chunks: dict[str, tuple[int, ...]] | None = None,
) -> xr.DataArray:
    """Broadcast a scalar/array/DataArray to a DataArray on ``spatial_dims``.

    Giving Dask/apply_ufunc real dimension names is what lets it slice this
    secondary input per spatial chunk instead of broadcasting the whole
    un-chunked array into every chunk's call. A DataArray is passed through
    unchanged so its own coordinates and chunking survive. ``chunks``
    partitions a wrapped array to a Dask-backed caller's spatial blocks, so a
    worker receives only its own tile instead of the whole grid.
    """
    if isinstance(value, xr.DataArray):
        return value
    array = np.asarray(value)
    data = xr.DataArray(np.broadcast_to(array, spatial_shape), dims=spatial_dims)
    return data.chunk(chunks) if chunks else data


def _spatial_kernel_cell_param(
    data: xr.DataArray,
    value: _CellParam,
    time_dim: str,
) -> tuple[bool, _CellParam]:
    """Decide whether ``data`` reaches a spatial (per-block) kernel, and with which per-cell parameter.

    Used by the broadcast inputs that are not time series: PET's latitude and Palmer's
    available water capacity (AWC). Returns ``(use_spatial_kernel, value_to_pass)``. The
    block path is skipped, and the value returned unchanged, when the input has a single
    non-core dimension (only one dimension to broadcast over) or when the value carries a
    dimension the input does not (so it cannot be read as a per-cell value at all).

    A DataArray value is transposed into the block's cell-dimension order, so the kernel
    reads its axes in that order; apply_ufunc appends a leading cell dimension it does not
    carry as a length-1 axis, and leaves a length-1 axis to numpy's right-aligned
    broadcasting, which the kernel matches.
    """
    if data.ndim <= 2:
        return False, value

    cell_dims = [dim for dim in data.dims if dim != time_dim]
    if not isinstance(value, xr.DataArray):
        return True, value
    if not set(value.dims) <= set(cell_dims):
        return False, value

    return True, value.transpose(*[dim for dim in cell_dims if dim in value.dims])


def pet_thornthwaite(
    temperature: np.ndarray | xr.DataArray,
    latitude: float | np.floating | xr.DataArray,
    data_start_year: int | None = None,
    time_dim: str = "time",
) -> np.ndarray | xr.DataArray:
    """Compute potential evapotranspiration using Thornthwaite method.

    This function provides xarray DataArray support for the Thornthwaite PET calculation.
    Unlike the @xarray_adapter decorator (designed for time-series inputs aligned along
    a time dimension), this function uses xr.apply_ufunc to handle spatial broadcasting
    of the latitude parameter across gridded temperature data.

    Args:
        temperature: Monthly average temperature values in degrees Celsius.
            For numpy: 1-D array of monthly temperatures
            For xarray: DataArray with time dimension (may have additional spatial dims)
        latitude: Latitude in degrees north (range: -90 to 90).
            For numpy: scalar float
            For xarray: scalar float or DataArray(lat,) for spatial broadcasting
        data_start_year: Initial year of the input dataset. If None and temperature
            is a DataArray with datetime coordinate, will be inferred from the first timestamp.
        time_dim: Name of the time dimension in the input DataArray (default: "time").
            Only used for xarray inputs.

    Returns:
        PET values in mm/month, same shape and type as input temperature:
        - numpy input → numpy array output
        - xarray input → xarray DataArray output with CF metadata and provenance

    Raises:
        InputTypeError: If temperature is not numpy-coercible or xr.DataArray
        CoordinateValidationError: If time dimension missing/invalid (xarray path)
        ValueError: If latitude is out of range [-90, 90]

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> import xarray as xr
        >>> from climate_indices import pet_thornthwaite
        >>> # NumPy path: 40 years of monthly temps at single location
        >>> temps = np.random.uniform(10, 25, 480)
        >>> pet = pet_thornthwaite(temps, latitude=40.0, data_start_year=1980)
        >>> pet.shape
        (480,)

        >>> # xarray path: 1-D time series
        >>> temp_da = xr.DataArray(
        ...     temps,
        ...     coords={'time': pd.date_range('1980-01', periods=480, freq='MS')},
        ...     dims=['time']
        ... )
        >>> pet_da = pet_thornthwaite(temp_da, latitude=40.0)
        >>> pet_da.attrs['long_name']
        'Potential Evapotranspiration (Thornthwaite method)'

        >>> # xarray path: gridded data with spatial broadcasting
        >>> temp_grid = xr.DataArray(
        ...     np.random.uniform(10, 25, (480, 4, 3)),
        ...     coords={
        ...         'time': pd.date_range('1980-01', periods=480, freq='MS'),
        ...         'lat': [30, 35, 40, 45],
        ...         'lon': [-120, -110, -100]
        ...     },
        ...     dims=['time', 'lat', 'lon']
        ... )
        >>> lat_array = xr.DataArray([30, 35, 40, 45], dims=['lat'])
        >>> pet_grid = pet_thornthwaite(temp_grid, lat_array)
        >>> pet_grid.shape
        (480, 4, 3)

    Notes:
        - The underlying indices.pet() function expects 1-D temperature arrays and
          scalar latitude. For gridded inputs, a (time, ``*cells``) block reaches it with
          the per-cell latitude array, so a 3-D or higher input costs one call per
          block rather than one xr.apply_ufunc call per grid cell.
        - Dask-backed DataArrays remain lazy (dask="parallelized")
        - CF Convention metadata and provenance history are automatically applied
          to xarray outputs
        - NaN values in temperature are propagated through the calculation
    """
    # detect input type for routing
    input_type = detect_input_type(temperature)

    # validate latitude range for all paths
    _validate_latitude_range(latitude)

    # numpy passthrough
    if input_type == InputType.NUMPY:
        # validate latitude is scalar when temperature is numpy
        if isinstance(latitude, xr.DataArray):
            raise TypeError(
                "latitude must be a scalar (float, int, or numpy scalar) when "
                "temperature is a numpy array. "
                f"Got xr.DataArray with dims={latitude.dims}. "
                "Use a scalar latitude or convert temperature to xr.DataArray "
                "for spatial broadcasting."
            )
        # convert latitude to float if it's a numpy scalar
        lat_float = float(latitude) if isinstance(latitude, np.floating) else latitude
        # delegate to indices.pet with explicit data_start_year requirement
        if data_start_year is None:
            raise ValueError("data_start_year is required for numpy inputs")
        # narrow type for the type checker
        assert isinstance(temperature, np.ndarray)
        return indices.pet(temperature, lat_float, data_start_year)

    # xarray path: validate → infer → compute → rewrap
    # at this point temperature must be an xr.DataArray (numpy path returned above)
    assert isinstance(temperature, xr.DataArray)
    temp_da = temperature

    # validate time dimension
    validate_time_dimension(temp_da, time_dim)
    time_coord = temp_da.coords[time_dim]
    validate_time_monotonicity(time_coord)

    # enforce the shared calendar contract: Thornthwaite groups values into calendar
    # months from a January origin, so validate before the start year is inferred.
    # monthly input needs no conversion, so the returned plan is always None here.
    _ = _build_calendar_plan(time_coord, compute.Periodicity.monthly)

    # infer data_start_year if not provided
    if data_start_year is None:
        data_start_year = _infer_data_start_year(time_coord)
        _log().debug(
            "pet_data_start_year_inferred",
            inferred_year=data_start_year,
            time_coord_first=str(time_coord.values[0]),
        )

    # normalize latitude for xr.apply_ufunc: a gridded input reaches indices.pet as one
    # time-major block with the latitude per cell, instead of one call per grid cell; the
    # latitude is aligned with the temperature's cell axes so the kernel reads them in the
    # block's order
    use_spatial_kernel, lat_for_ufunc = _spatial_kernel_cell_param(temp_da, latitude, time_dim)

    return _spatial_kernel_call(
        indices.pet,
        (temp_da,),
        cell_params=(lat_for_ufunc,),
        kernel_kwargs={"data_start_year": data_start_year},
        spatial_kernel=use_spatial_kernel,
        outputs=(_SpatialOutput(time_dim, registry_attributes("pet_thornthwaite"), "PET Thornthwaite"),),
        calculation_metadata={"latitude": _build_latitude_attr(lat_for_ufunc), "data_start_year": data_start_year},
        output_provenance=_OutputProvenance(
            inputs={"temperature": temp_da, "latitude": latitude},
            implementation="climate_indices.drought.indices.pet",
        ),
        completion_event="pet_thornthwaite_completed",
        completion_fields={
            "data_start_year": data_start_year,
            "latitude": f"DataArray(dims={latitude.dims})"
            if isinstance(latitude, xr.DataArray)
            else str(lat_for_ufunc),
        },
        time_dim=time_dim,
    )[0]


def pet_hargreaves(
    daily_tmin_celsius: np.ndarray | xr.DataArray,
    daily_tmax_celsius: np.ndarray | xr.DataArray,
    latitude: float | np.floating | xr.DataArray,
    time_dim: str = "time",
) -> np.ndarray | xr.DataArray:
    """Compute potential evapotranspiration using Hargreaves method.

    This function provides xarray DataArray support for the Hargreaves PET calculation.
    Unlike Thornthwaite (monthly), Hargreaves uses daily min/max temperature data.
    The mean temperature is automatically derived as (tmin + tmax) / 2.

    Args:
        daily_tmin_celsius: Daily minimum temperature values in degrees Celsius.
            For numpy: 1-D array of daily temperatures
            For xarray: DataArray with time dimension (may have additional spatial dims)
        daily_tmax_celsius: Daily maximum temperature values in degrees Celsius.
            Must align with daily_tmin_celsius for xarray inputs.
            For numpy: 1-D array of daily temperatures
            For xarray: DataArray with time dimension (may have additional spatial dims)
        latitude: Latitude in degrees north (range: -90 to 90).
            For numpy: scalar float
            For xarray: scalar float or DataArray(lat,) for spatial broadcasting
        time_dim: Name of the time dimension in the input DataArray (default: "time").
            Only used for xarray inputs.

    Returns:
        PET values in mm/day, same shape and type as input temperature:
        - numpy input → numpy array output
        - xarray input → xarray DataArray output with CF metadata and provenance

    Raises:
        InputTypeError: If temperature inputs are not numpy-coercible or xr.DataArray
        CoordinateValidationError: If time dimension missing/invalid, tmin/tmax share no time
            steps, or they share a cell dimension with differing coordinates
        InputAlignmentWarning: If either input loses time steps to the shared time range (auto-aligned)
        ValueError: If latitude is out of range [-90, 90]

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> import xarray as xr
        >>> from climate_indices import pet_hargreaves
        >>> # NumPy path: 5 years of daily temps at single location
        >>> tmin = np.random.uniform(5, 15, 1825)
        >>> tmax = np.random.uniform(15, 30, 1825)
        >>> pet = pet_hargreaves(tmin, tmax, latitude=40.0)
        >>> pet.shape
        (1825,)

        >>> # xarray path: 1-D time series
        >>> tmin_da = xr.DataArray(
        ...     tmin,
        ...     coords={'time': pd.date_range('2015-01-01', periods=1825, freq='D')},
        ...     dims=['time']
        ... )
        >>> tmax_da = xr.DataArray(
        ...     tmax,
        ...     coords={'time': pd.date_range('2015-01-01', periods=1825, freq='D')},
        ...     dims=['time']
        ... )
        >>> pet_da = pet_hargreaves(tmin_da, tmax_da, latitude=40.0)
        >>> pet_da.attrs['long_name']
        'Potential Evapotranspiration (Hargreaves method)'

        >>> # xarray path: gridded data with spatial broadcasting
        >>> tmin_grid = xr.DataArray(
        ...     np.random.uniform(5, 15, (1825, 4, 3)),
        ...     coords={
        ...         'time': pd.date_range('2015-01-01', periods=1825, freq='D'),
        ...         'lat': [30, 35, 40, 45],
        ...         'lon': [-120, -110, -100]
        ...     },
        ...     dims=['time', 'lat', 'lon']
        ... )
        >>> tmax_grid = xr.DataArray(
        ...     np.random.uniform(15, 30, (1825, 4, 3)),
        ...     coords={
        ...         'time': pd.date_range('2015-01-01', periods=1825, freq='D'),
        ...         'lat': [30, 35, 40, 45],
        ...         'lon': [-120, -110, -100]
        ...     },
        ...     dims=['time', 'lat', 'lon']
        ... )
        >>> lat_array = xr.DataArray([30, 35, 40, 45], dims=['lat'])
        >>> pet_grid = pet_hargreaves(tmin_grid, tmax_grid, lat_array)
        >>> pet_grid.shape
        (1825, 4, 3)

    Notes:
        - The underlying eto.eto_hargreaves() expects 1-D arrays and scalar latitude.
          For gridded inputs, a (time, ``*cells``) block reaches it with the per-cell
          latitude array, so a 3-D or higher input costs one call per block rather
          than one xr.apply_ufunc call per grid cell.
        - For xarray inputs, only the time dimension is trimmed to the shared range, and
          InputAlignmentWarning is emitted if either input loses timesteps. A cell
          dimension with differing coordinates raises CoordinateValidationError rather
          than being intersected.
        - Mean temperature is auto-derived: tmean = (tmin + tmax) / 2
        - Dask-backed DataArrays remain lazy (dask="parallelized")
        - CF Convention metadata and provenance history are automatically applied
        - NaN values in temperature are propagated through the calculation
    """
    # detect input type for routing
    input_type = detect_input_type(daily_tmin_celsius)

    # validate tmin and tmax are same input type (Fix 2)
    tmax_input_type = detect_input_type(daily_tmax_celsius)
    if input_type != tmax_input_type:
        raise TypeError(
            "daily_tmin_celsius and daily_tmax_celsius must be the same type. "
            f"Got tmin={input_type.name}, tmax={tmax_input_type.name}. "
            "Convert both to the same type (both numpy arrays or both xr.DataArray)."
        )

    # validate latitude range for all paths (Fix 3)
    _validate_latitude_range(latitude)

    # numpy passthrough
    if input_type == InputType.NUMPY:
        # validate latitude is scalar when temperature inputs are numpy
        if isinstance(latitude, xr.DataArray):
            raise TypeError(
                "latitude must be a scalar (float, int, or numpy scalar) when "
                "temperature inputs are numpy arrays. "
                f"Got xr.DataArray with dims={latitude.dims}. "
                "Use a scalar latitude or convert temperature inputs to xr.DataArray "
                "for spatial broadcasting."
            )
        # convert latitude to float if it's a numpy scalar
        lat_float = float(latitude) if isinstance(latitude, np.floating) else latitude
        # auto-derive tmean as per Hargreaves standard approach
        # narrow types for the type checker
        assert isinstance(daily_tmin_celsius, np.ndarray)
        assert isinstance(daily_tmax_celsius, np.ndarray)
        tmean = (daily_tmin_celsius + daily_tmax_celsius) / 2.0
        # delegate to eto.eto_hargreaves
        return eto.eto_hargreaves(daily_tmin_celsius, daily_tmax_celsius, tmean, lat_float)

    # xarray path: validate → align → compute → rewrap
    # at this point both inputs must be xr.DataArray (numpy path returned above)
    assert isinstance(daily_tmin_celsius, xr.DataArray)
    assert isinstance(daily_tmax_celsius, xr.DataArray)
    tmin_da = daily_tmin_celsius
    tmax_da = daily_tmax_celsius

    # validate time dimension on both inputs
    validate_time_dimension(tmin_da, time_dim)
    validate_time_dimension(tmax_da, time_dim)
    tmin_time_coord = tmin_da.coords[time_dim]
    tmax_time_coord = tmax_da.coords[time_dim]
    validate_time_monotonicity(tmin_time_coord)
    validate_time_monotonicity(tmax_time_coord)

    # trim tmin and tmax to their shared time steps (warning when steps are dropped);
    # mismatched cell coordinates are rejected rather than silently intersected
    tmin_aligned, aligned_secondaries = _align_inputs(tmin_da, {"tmax": tmax_da}, time_dim, warn_on_any_drop=True)
    tmax_aligned = aligned_secondaries["tmax"]

    # enforce the shared calendar contract and plan the 366-day adaptation that
    # eto.eto_hargreaves assumes; built from the aligned coordinate, not the inputs
    calendar_plan = _build_calendar_plan(tmin_aligned.coords[time_dim], compute.Periodicity.daily)

    # derive tmean
    tmean_da = (tmin_aligned + tmax_aligned) / 2.0

    # normalize latitude for xr.apply_ufunc: a gridded input reaches eto.eto_hargreaves as
    # one time-major block with the latitude per cell, instead of one call per grid cell;
    # the latitude is aligned with the temperature's cell axes so the kernel reads them in
    # the block's order
    use_spatial_kernel, lat_for_ufunc = _spatial_kernel_cell_param(tmin_aligned, latitude, time_dim)

    def _hargreaves_kernel(
        tmin: np.ndarray, tmax: np.ndarray, tmean: np.ndarray, lat: Any, *, spatial_time_major: bool = False
    ) -> np.ndarray:
        """Keep per-cell views writable without copying Spatial Blocks."""
        if not spatial_time_major:
            tmin, tmax, tmean = tmin.copy(), tmax.copy(), tmean.copy()
        return eto.eto_hargreaves(tmin, tmax, tmean, lat, spatial_time_major=spatial_time_major)

    return _spatial_kernel_call(
        _hargreaves_kernel,
        (tmin_aligned, tmax_aligned, tmean_da),
        cell_params=(lat_for_ufunc,),
        spatial_kernel=use_spatial_kernel,
        calendar_plan=calendar_plan,
        outputs=(_SpatialOutput(time_dim, CF_METADATA["pet_hargreaves"], "PET Hargreaves"),),
        calculation_metadata={"latitude": _build_latitude_attr(lat_for_ufunc)},
        output_provenance=_OutputProvenance(
            inputs={
                "daily_tmin_celsius": tmin_aligned,
                "daily_tmax_celsius": tmax_aligned,
                "latitude": latitude,
            },
            implementation="climate_indices.drought.eto.eto_hargreaves",
        ),
        completion_event="pet_hargreaves_completed",
        completion_fields={
            "latitude": f"DataArray(dims={latitude.dims})"
            if isinstance(latitude, xr.DataArray)
            else str(lat_for_ufunc),
        },
        time_dim=time_dim,
    )[0]


def _align_penman_monteith_inputs(
    tmin: xr.DataArray,
    tmax: xr.DataArray,
    optional_inputs: dict[str, Any],
    time_dim: str,
) -> tuple[xr.DataArray, xr.DataArray, dict[str, Any]]:
    """Align meteorological inputs and infer days on the shared daily calendar."""
    time_bearing = [
        (name, value)
        for name, value in optional_inputs.items()
        if isinstance(value, xr.DataArray) and time_dim in value.dims
    ]
    # the shared alignment policy trims to the common time steps (warning when steps are
    # dropped) and rejects mismatched cell coordinates rather than silently intersecting
    tmin_aligned, aligned_secondaries = _align_inputs(
        tmin, {"tmax": tmax, **dict(time_bearing)}, time_dim, warn_on_any_drop=True
    )
    tmax_aligned = aligned_secondaries.pop("tmax")
    optional_inputs = {**optional_inputs, **aligned_secondaries}

    # enforce the shared January-start daily calendar contract used by the PET family
    _ = _build_calendar_plan(tmin_aligned.coords[time_dim], compute.Periodicity.daily)
    if optional_inputs["day_of_year"] is None:
        optional_inputs["day_of_year"] = tmin_aligned[time_dim].dt.dayofyear
    return tmin_aligned, tmax_aligned, optional_inputs


def _penman_monteith_kernel_input(value: Any, time_dim: str) -> tuple[Any, list[str]]:
    """Return an apply_ufunc input and core dims, encoding absent inputs as NaN."""
    if value is None:
        return np.float64(np.nan), []
    if isinstance(value, xr.DataArray):
        return value, [time_dim] if time_dim in value.dims else []
    return value, []


def _finalize_penman_monteith_result(
    result: xr.DataArray,
    tmin_aligned: xr.DataArray,
    latitude: float | np.floating | xr.DataArray,
    *,
    inputs: Mapping[str, Any],
    parameters: Mapping[str, Any],
) -> xr.DataArray:
    """Restore dimension order and stamp CF, version, provenance, history, and latitude attrs."""
    desired_dims = list(tmin_aligned.dims) + [dim for dim in result.dims if dim not in tmin_aligned.dims]
    result = result.transpose(*desired_dims)
    calculation_metadata = {"latitude": _build_latitude_attr(latitude)}
    result.attrs = build_output_attrs(
        tmin_aligned,
        CF_METADATA["pet_penman_monteith"],
        calculation_metadata,
        "PET Penman-Monteith",
        inputs=inputs,
        parameters={**calculation_metadata, **parameters},
        implementation="climate_indices.drought.pm_eto.penman_monteith_eto",
    )
    if isinstance(latitude, xr.DataArray):
        lat_desc = f"DataArray(dims={latitude.dims})"
    else:
        lat_desc = str(latitude)

    _log().info(
        "pet_penman_monteith_completed",
        input_shape=tmin_aligned.shape,
        output_shape=result.shape,
        latitude=lat_desc,
    )
    return result


def pet_penman_monteith(
    daily_tmin_celsius: np.ndarray | xr.DataArray,
    daily_tmax_celsius: np.ndarray | xr.DataArray,
    latitude: float | np.floating | xr.DataArray,
    elevation_m: float | np.floating | xr.DataArray,
    wind_speed_m_s: np.ndarray | xr.DataArray | float,
    day_of_year: np.ndarray | xr.DataArray | None = None,
    wind_speed_height_m: float = 2.0,
    humidity: pm_eto.HumidityInputs | None = None,
    radiation: pm_eto.RadiationInputs | None = None,
    soil_heat_flux_mj_m2_day: np.ndarray | xr.DataArray | float = 0.0,
    albedo: float = pm_eto.REFERENCE_ALBEDO,
    time_dim: str = "time",
) -> np.ndarray | xr.DataArray:
    """Compute potential evapotranspiration using FAO-56 Penman-Monteith.

    Provides NumPy and xarray DataArray support for the full FAO-56 Penman-Monteith
    reference-evapotranspiration equation. The FAO-56 intermediate variables are
    derived internally from the supplied meteorology: atmospheric pressure and the
    psychrometric constant from elevation, saturation vapour pressure and its slope
    from temperature, actual vapour pressure from the best available humidity
    pathway, wind speed at the 2 m standard height, and net radiation from solar
    and clear-sky radiation.

    Humidity pathway precedence is dewpoint, RHmin/RHmax, RHmax, RHmean, then the
    arid-region ``e0(Tmin - 2)`` estimate. Radiation precedence is supplied solar
    radiation, sunshine hours, then the temperature-range estimate. For daily steps
    the soil heat flux defaults to zero.

    Args:
        daily_tmin_celsius: Daily minimum air temperature in degrees Celsius.
            For numpy: 1-D array of daily temperatures.
            For xarray: DataArray with a daily time dimension (may have spatial dims).
        daily_tmax_celsius: Daily maximum air temperature in degrees Celsius.
            For xarray: DataArray aligned with ``daily_tmin_celsius``.
        latitude: Latitude in degrees north (range: -90 to 90).
            For numpy: scalar float.
            For xarray: scalar float or DataArray(lat,) for spatial broadcasting.
        elevation_m: Station elevation above sea level in metres. A scalar, or a
            DataArray whose dimensions are a subset of the temperature's cell dims.
        wind_speed_m_s: Wind speed measured at ``wind_speed_height_m`` [m s-1].
            A scalar or a time-series array/DataArray.
        day_of_year: Day of the year, 1-365 (366 in a leap year). Required for
            NumPy input; inferred from the time coordinate for xarray input.
        wind_speed_height_m: Height at which the wind speed was measured [m].
        humidity: Optional actual-vapour-pressure inputs, in pathway precedence
            order; see :class:`climate_indices.drought.pm_eto.HumidityInputs`.
        radiation: Optional solar-radiation inputs, in pathway precedence order;
            see :class:`climate_indices.drought.pm_eto.RadiationInputs`.
        soil_heat_flux_mj_m2_day: Soil heat flux density [MJ m-2 day-1]; use 0 for
            daily steps.
        albedo: Canopy reflection coefficient (0.23 for the grass reference).
        time_dim: Name of the time dimension in the input DataArrays.

    Returns:
        PET values in mm/day as ``numpy.ndarray`` or ``xarray.DataArray``.

    Raises:
        InputTypeError: If the temperature inputs are neither numpy-coercible nor
            ``xr.DataArray``.
        TypeError: If the two temperature inputs are different types.
        ValueError: If ``day_of_year`` is omitted for NumPy input, or latitude is
            outside [-90, 90].
        InvalidArgumentError: If ``rh_min`` is given without ``rh_max``, or the
            wind measurement height is not positive.
        CoordinateValidationError: If the xarray time dimension is missing,
            non-monotonic, or not a January-start daily coordinate, or if the
            temperature and time-series inputs share a cell dimension with differing
            coordinates.
    """
    input_type = detect_input_type(daily_tmin_celsius)
    tmax_input_type = detect_input_type(daily_tmax_celsius)
    if input_type != tmax_input_type:
        raise TypeError(
            "daily_tmin_celsius and daily_tmax_celsius must be the same type. "
            f"Got tmin={input_type.name}, tmax={tmax_input_type.name}. "
            "Convert both to the same type (both numpy arrays or both xr.DataArray)."
        )

    _validate_latitude_range(latitude)
    humidity = humidity or pm_eto.HumidityInputs()
    radiation = radiation or pm_eto.RadiationInputs()

    if input_type == InputType.NUMPY:
        if isinstance(day_of_year, xr.DataArray) or day_of_year is None:
            raise ValueError("day_of_year is required for numpy inputs")
        if isinstance(latitude, xr.DataArray):
            raise TypeError(
                "latitude must be a scalar (float, int, or numpy scalar) when the "
                "temperature inputs are numpy arrays. "
                f"Got xr.DataArray with dims={latitude.dims}."
            )
        assert isinstance(daily_tmin_celsius, np.ndarray)
        assert isinstance(daily_tmax_celsius, np.ndarray)
        return np.asarray(
            pm_eto.penman_monteith_eto(
                daily_tmin_celsius,
                daily_tmax_celsius,
                latitude,
                elevation_m,
                wind_speed_m_s,
                day_of_year,
                wind_speed_height_m=wind_speed_height_m,
                humidity=humidity,
                radiation=radiation,
                soil_heat_flux_mj_m2_day=soil_heat_flux_mj_m2_day,
                albedo=albedo,
            )
        )

    # xarray path: validate → align → compute → rewrap
    assert isinstance(daily_tmin_celsius, xr.DataArray)
    assert isinstance(daily_tmax_celsius, xr.DataArray)
    tmin_da = daily_tmin_celsius
    tmax_da = daily_tmax_celsius

    validate_time_dimension(tmin_da, time_dim)
    validate_time_dimension(tmax_da, time_dim)
    validate_time_monotonicity(tmin_da.coords[time_dim])
    validate_time_monotonicity(tmax_da.coords[time_dim])

    # align every time-bearing DataArray (tmin, tmax, and the optional humidity,
    # radiation, and wind series) along the time dimension before computing
    optional_inputs: dict[str, Any] = {
        "day_of_year": day_of_year,
        "wind_speed_m_s": wind_speed_m_s,
        "elevation_m": elevation_m,
        "tdew_celsius": humidity.tdew_celsius,
        "rh_min": humidity.rh_min,
        "rh_max": humidity.rh_max,
        "rh_mean": humidity.rh_mean,
        "solar_radiation_mj_m2_day": radiation.solar_radiation_mj_m2_day,
        "sunshine_hours": radiation.sunshine_hours,
        "soil_heat_flux_mj_m2_day": soil_heat_flux_mj_m2_day,
    }
    tmin_aligned, tmax_aligned, optional_inputs = _align_penman_monteith_inputs(
        tmin_da, tmax_da, optional_inputs, time_dim
    )

    kernel_inputs = [
        tmin_aligned,
        tmax_aligned,
        latitude,
        optional_inputs["elevation_m"],
        optional_inputs["wind_speed_m_s"],
        optional_inputs["day_of_year"],
        optional_inputs["tdew_celsius"],
        optional_inputs["rh_min"],
        optional_inputs["rh_max"],
        optional_inputs["rh_mean"],
        optional_inputs["solar_radiation_mj_m2_day"],
        optional_inputs["sunshine_hours"],
        optional_inputs["soil_heat_flux_mj_m2_day"],
    ]
    core_dims: list[list[str]] = []
    ufunc_inputs: list[Any] = []
    for value in kernel_inputs:
        ufunc_value, dims = _penman_monteith_kernel_input(value, time_dim)
        ufunc_inputs.append(ufunc_value)
        core_dims.append(dims)

    # absence is recorded here, from the caller's arguments, so a real NaN scalar
    # reaching the kernel still propagates rather than reading as an omitted input
    absent_optionals = {
        name
        for name in (
            "tdew_celsius",
            "rh_min",
            "rh_max",
            "rh_mean",
            "solar_radiation_mj_m2_day",
            "sunshine_hours",
        )
        if optional_inputs[name] is None
    }

    def _optional(value: Any, name: str) -> Any:
        """Return ``None`` only for an input the caller actually omitted."""
        return None if name in absent_optionals else value

    def _penman_monteith_kernel(
        tmin: np.ndarray,
        tmax: np.ndarray,
        lat: Any,
        elevation: Any,
        wind: Any,
        day: Any,
        tdew: Any,
        rh_min_value: Any,
        rh_max_value: Any,
        rh_mean_value: Any,
        solar: Any,
        sunshine: Any,
        soil: Any,
    ) -> Any:
        return pm_eto.penman_monteith_eto(
            tmin,
            tmax,
            lat,
            elevation,
            wind,
            day,
            humidity=pm_eto.HumidityInputs(
                tdew_celsius=_optional(tdew, "tdew_celsius"),
                rh_min=_optional(rh_min_value, "rh_min"),
                rh_max=_optional(rh_max_value, "rh_max"),
                rh_mean=_optional(rh_mean_value, "rh_mean"),
            ),
            radiation=pm_eto.RadiationInputs(
                solar_radiation_mj_m2_day=_optional(solar, "solar_radiation_mj_m2_day"),
                sunshine_hours=_optional(sunshine, "sunshine_hours"),
                coastal=radiation.coastal,
            ),
            soil_heat_flux_mj_m2_day=soil,
            wind_speed_height_m=wind_speed_height_m,
            albedo=albedo,
        )

    result = xr.apply_ufunc(
        _penman_monteith_kernel,
        *ufunc_inputs,
        input_core_dims=core_dims,
        output_core_dims=[[time_dim]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[float],
    )

    return _finalize_penman_monteith_result(
        result,
        tmin_aligned,
        latitude,
        inputs={
            "daily_tmin_celsius": tmin_aligned,
            "daily_tmax_celsius": tmax_aligned,
            "latitude": latitude,
            **{name: value for name, value in optional_inputs.items() if value is not None},
        },
        parameters={"wind_speed_height_m": wind_speed_height_m, "albedo": albedo, "coastal": radiation.coastal},
    )


def _pdsi_numpy_passthrough(
    precips: np.ndarray | xr.DataArray,
    pet: np.ndarray | xr.DataArray,
    awc: float | np.ndarray | xr.DataArray,
    data_start_year: int | None,
    calibration_year_initial: int | None,
    calibration_year_final: int | None,
    fitting_params: dict[str, Any] | None,
    spatial_time_major: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Route a NumPy-coercible ``palmer.pdsi`` call through its stable contract."""
    if isinstance(pet, xr.DataArray):
        raise TypeError(
            "pet must be a numpy array when precips is a numpy array. Convert both to xr.DataArray for the xarray path."
        )
    if isinstance(awc, xr.DataArray):
        raise TypeError(
            "awc must be a scalar or numpy array when precips is a numpy array. "
            f"Got xr.DataArray with dims={awc.dims}. Use a scalar awc or convert "
            "precips and pet to xr.DataArray for spatial broadcasting."
        )
    if data_start_year is None or calibration_year_initial is None or calibration_year_final is None:
        raise ValueError(
            "data_start_year, calibration_year_initial, and calibration_year_final are required for numpy inputs"
        )
    # detect_input_type() routes list, tuple, and scalar input here as
    # NumPy-coercible, and the kernel coerces too; coerce rather than assert,
    # which -O strips and which otherwise reports a bare AssertionError. Using
    # asanyarray rather than asarray keeps a masked array's mask.
    return palmer.pdsi(
        np.asanyarray(precips),
        np.asanyarray(pet),
        awc,
        data_start_year,
        calibration_year_initial,
        calibration_year_final,
        fitting_params,
        spatial_time_major=spatial_time_major,
    )


def _infer_pdsi_temporal_parameters(
    precips: xr.DataArray,
    pet: xr.DataArray,
    awc: float | np.ndarray | xr.DataArray,
    provided: dict[str, Any],
    time_dim: str,
) -> dict[str, Any]:
    """Default to the last complete year when the calibration can cover it."""
    inferred = _infer_temporal_parameters(palmer.pdsi, precips, [precips, pet, awc], provided, time_dim)
    if "calibration_year_final" in inferred and int(precips[time_dim].dt.month[-1]) != 12:
        initial = {**inferred, **provided}["calibration_year_initial"]
        if inferred["calibration_year_final"] > initial:
            inferred["calibration_year_final"] -= 1
    return inferred


def _pdsi_kernel_for(
    precips: xr.DataArray,
    pet: xr.DataArray,
    awc: float | np.ndarray | xr.DataArray,
    spatial_kernel: bool,
) -> Callable[..., tuple[np.ndarray, ...]]:
    """Use singleton blocks to isolate failures on the per-cell path."""
    has_cells = precips.ndim > 1 or pet.ndim > 1 or (isinstance(awc, xr.DataArray) and awc.ndim > 0)
    singleton_block = has_cells and not spatial_kernel

    def kernel(
        precips_series: np.ndarray, pet_series: np.ndarray, awc_value: Any, **kwargs: Any
    ) -> tuple[np.ndarray, ...]:
        if singleton_block:
            result = palmer.pdsi(
                precips_series[:, None, None],
                pet_series[:, None, None],
                awc_value,
                spatial_time_major=True,
                **kwargs,
            )
            return tuple(np.asarray(output, dtype=float).reshape(-1) for output in result[:4])
        result = palmer.pdsi(precips_series, pet_series, awc_value, **kwargs)
        return tuple(np.asarray(output, dtype=float) for output in result[:4])

    return kernel


def palmer_pdsi(
    precips: np.ndarray | xr.DataArray,
    pet: np.ndarray | xr.DataArray,
    awc: float | np.ndarray | xr.DataArray,
    data_start_year: int | None = None,
    calibration_year_initial: int | None = None,
    calibration_year_final: int | None = None,
    fitting_params: dict[str, Any] | None = None,
    spatial_time_major: bool = False,
    time_dim: str = "time",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None] | xr.Dataset:
    """Compute the standard Palmer drought indices, with xarray/Dask support.

    This function provides xarray DataArray support for the standard PDSI family
    (PDSI, PHDI, PMDI, and Z-Index). Like the PET entry points, it uses
    ``xr.apply_ufunc`` directly rather than the ``@xarray_adapter`` decorator: AWC
    is a per-cell soil constant with no time axis (the same shape problem PET's
    latitude solves), and the kernel returns four outputs rather than one. AWC is
    broadcast the way latitude is -- a scalar for a single location, or a DataArray
    whose dimensions are a subset of the precipitation's cell dimensions.

    Args:
        precips: Monthly precipitation values in inches.
            For numpy: 1-D array, ``(years, 12)`` array, or a 3-D time-major
            ``(time, *cells)`` block -- an ambiguous block whose first cell axis is a
            calendar period length (12 or 366) requires ``spatial_time_major=True``.
            List and tuple input is converted with ``np.asanyarray``.
            For xarray: DataArray with a monthly time dimension starting in January
            (may have additional cell dimensions).
        pet: Monthly potential evapotranspiration values in inches, matching
            ``precips``.
        awc: Available water capacity (soil constant) in inches. A scalar, or a
            DataArray whose cell coordinates match the precipitation grid (its
            dimensions may be a subset of the precipitation's cell dimensions).
            A masked, NaN, or negative value means the AWC is missing; a value from
            0 to 1 acts as 1 inch, the surface layer's capacity.
        data_start_year: Initial year of the input dataset. Required for NumPy
            inputs; inferred from the first time coordinate for xarray inputs.
        calibration_year_initial: Initial year of the calibration period. Required
            for NumPy inputs; inferred from the time range for xarray inputs.
        calibration_year_final: Final year of the calibration period. Required for
            NumPy inputs; inferred from the time range for xarray inputs.
        fitting_params: Optional dict of pre-computed Palmer fitting parameters.
        spatial_time_major: Declares an ambiguous 3+-D numpy ``precips``/``pet`` as a
            time-major ``(time, *cells)`` block (per ADR-0009). Only used for numpy
            inputs; the xarray path reads its dimensions from the coordinate labels.
        time_dim: Name of the time dimension in the input DataArrays (default:
            ``"time"``). Only used for xarray inputs.

    Returns:
        For NumPy input, the five-item tuple ``palmer.pdsi()`` returns: PDSI, PHDI,
        PMDI, Z-Index, and the fitted parameters (``None`` for all-missing input).
        For xarray input, an ``xr.Dataset`` with one variable per index -- ``pdsi``,
        ``phdi``, ``pmdi``, and ``z_index`` -- each carrying its own CF metadata and
        provenance, and each matching the input's shape and coordinates.

    Raises:
        InputTypeError: If ``precips`` is neither numpy-coercible nor an
            ``xr.DataArray``.
        TypeError: If ``pet`` or ``awc`` mixes numpy and xarray with ``precips``, or
            if ``awc`` carries the time dimension.
        CoordinateValidationError: If the xarray time dimension is missing,
            non-monotonic, not monthly, or does not begin in January, or if
            ``precips`` and ``pet`` share a cell dimension with differing coordinates.
        ValueError: If a NumPy call omits a required temporal parameter, or the
            precipitation and PET shapes are incompatible.
        ConvergenceError: If a single series cannot be calibrated (for example,
            its AWC is missing), or a duration-factor override is unusable (see
            ``palmer.pdsi()``). An xarray input with a cell dimension on any
            input does not raise for calibration: the affected cells are NaN.

    Notes:
        - A 3-D or higher xarray input normally reaches ``palmer.pdsi()`` as one
          ``(time, *cells)`` block per Dask spatial block. A 1-D or 2-D input keeps
          the per-cell path.
        - If the caller omits ``calibration_year_final``, calibration ends at the
          last December in the record. If the requested period has no December,
          it cannot be calibrated.
        - ``MissingDataWarning`` counts are per ``palmer.pdsi()`` call, which for
          a ``(time, station)`` input is one station, and Python's default filter
          shows a repeated message once.
        - Dask-backed DataArrays stay lazy, but the time dimension must be a single
          chunk (the recursion spans the whole record); see
          :doc:`xarray_migration`.
        - ``palmer.scpdsi()`` deliberately has no xarray entry point: its
          per-location duration-factor fit and recursion are not a bulk
          array operation (see ADR-0011). Compute it from NumPy values and rewrap
          the outputs when an xarray result is needed.
        - The Z-Index variable is named ``z_index``, matching the CF registry entry;
          the CLI NetCDF writer uses ``zindex`` for the same output.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> import xarray as xr
        >>> from climate_indices import pdsi
        >>> time = pd.date_range("1980-01-01", periods=480, freq="MS")
        >>> precips = xr.DataArray(
        ...     np.random.default_rng(0).gamma(2.0, 2.0, (480, 2, 2)) / 25.4,
        ...     coords={"time": time, "lat": [35.0, 40.0], "lon": [-100.0, -95.0]},
        ...     dims=["time", "lat", "lon"],
        ... )
        >>> pet = xr.full_like(precips, 1.5)
        >>> awc = xr.DataArray([[5.0, 5.0], [6.0, 6.0]], dims=["lat", "lon"])
        >>> result = pdsi(precips, pet, awc, calibration_year_initial=1981, calibration_year_final=2010)
        >>> list(result.data_vars)
        ['pdsi', 'phdi', 'pmdi', 'z_index']
    """
    input_type = detect_input_type(precips)

    # numpy passthrough: the stable palmer.pdsi() contract, including its
    # spatial_time_major handling for a directly-declared 3-D block
    if input_type == InputType.NUMPY:
        return _pdsi_numpy_passthrough(
            precips,
            pet,
            awc,
            data_start_year,
            calibration_year_initial,
            calibration_year_final,
            fitting_params,
            spatial_time_major,
        )

    # xarray path: validate → align → infer → compute → rewrap
    assert isinstance(precips, xr.DataArray)
    if not isinstance(pet, xr.DataArray):
        raise TypeError(
            "precips and pet must both be xr.DataArray or both numpy arrays. "
            f"Got precips={input_type.name}, pet={detect_input_type(pet).name}."
        )
    precips_da = precips
    pet_da = pet

    validate_time_dimension(precips_da, time_dim)
    validate_time_dimension(pet_da, time_dim)
    validate_time_monotonicity(precips_da[time_dim])
    validate_time_monotonicity(pet_da[time_dim])

    # the Palmer recursion is monthly and indexes calendar months from January
    _build_calendar_plan(precips_da[time_dim], compute.Periodicity.monthly)
    _build_calendar_plan(pet_da[time_dim], compute.Periodicity.monthly)

    aligned_precips, aligned_secondaries = _align_inputs(precips_da, {"pet": pet_da}, time_dim)
    precips_da = aligned_precips
    pet_da = aligned_secondaries["pet"]

    for dataarray in (precips_da, pet_da):
        if dataarray.chunks is not None:
            validate_dask_chunks(dataarray, time_dim)

    # infer any temporal parameter the caller left out; AWC is excluded because it
    # is a broadcast value rather than a time series
    provided: dict[str, Any] = {
        key: value
        for key, value in {
            "data_start_year": data_start_year,
            "calibration_year_initial": calibration_year_initial,
            "calibration_year_final": calibration_year_final,
            "fitting_params": fitting_params,
        }.items()
        if value is not None
    }
    provided.update(_infer_pdsi_temporal_parameters(precips_da, pet_da, awc, provided, time_dim))

    # normalize AWC for xr.apply_ufunc: a gridded input reaches palmer.pdsi as one
    # time-major block with the AWC per cell, instead of one call per grid cell. An
    # AWC carrying the time dimension is neither a scalar nor a cell field, and
    # apply_ufunc would only report it as an unexpected core dimension.
    if isinstance(awc, xr.DataArray) and time_dim in awc.dims:
        raise TypeError(
            f"awc must not carry the time dimension '{time_dim}': it is a per-cell soil "
            "constant, not a time series. Use a scalar or a DataArray over the "
            "precipitation's cell dimensions."
        )
    use_spatial_kernel, awc_for_ufunc = _spatial_kernel_cell_param(precips_da, awc, time_dim)
    if isinstance(awc_for_ufunc, np.ndarray):
        # np.vectorize, on the per-cell path, drops the mask of a scalar AWC
        awc_for_ufunc = palmer._missing_awc_as_nan(awc_for_ufunc)
    kernel = _pdsi_kernel_for(precips_da, pet_da, awc, use_spatial_kernel)

    calculation_metadata: dict[str, Any] = {
        key: provided[key]
        for key in ("data_start_year", "calibration_year_initial", "calibration_year_final")
        if key in provided
    }

    # record the broadcast input the way the PET wrappers record latitude
    if isinstance(awc, xr.DataArray):
        calculation_metadata["awc"] = f"DataArray(dims={awc.dims})"
    elif np.ndim(awc) > 0:
        calculation_metadata["awc"] = f"ndarray(shape={np.shape(awc)})"
    else:
        calculation_metadata["awc"] = str(awc)
    if fitting_params:
        calculation_metadata["fitting_params"] = f"dict(keys={','.join(sorted(fitting_params))})"

    display_names = {"pdsi": "PDSI", "phdi": "PHDI", "pmdi": "PMDI", "z_index": "Z-Index"}
    arrays = _spatial_kernel_call(
        kernel,
        (precips_da, pet_da),
        cell_params=(awc_for_ufunc,),
        kernel_kwargs=provided,
        spatial_kernel=use_spatial_kernel,
        outputs=tuple(
            _SpatialOutput(time_dim, CF_METADATA[name], display_name) for name, display_name in display_names.items()
        ),
        calculation_metadata=calculation_metadata,
        output_provenance=_OutputProvenance(
            inputs={"precips": precips_da, "pet": pet_da, "awc": awc},
            parameters={**calculation_metadata, "fitting_params": fitting_params},
            implementation="climate_indices.drought.palmer.pdsi",
        ),
        completion_event="palmer_pdsi_completed",
        completion_fields={
            "spatial_kernel": use_spatial_kernel,
            **{key: str(value) for key, value in calculation_metadata.items()},
        },
        time_dim=time_dim,
    )
    return xr.Dataset(dict(zip(display_names, arrays, strict=True)))


#: Per-variable CF metadata for the fit-diagnostics Dataset. Diagnostics are an audit
#: surface rather than an index, so they carry their own CF metadata here instead of
#: a CF_METADATA entry; provenance is added by ``build_output_attrs`` per variable.
_FIT_DIAGNOSTICS_THOM_1958 = (
    "Thom, H. C. S. (1958). A note on the gamma distribution. "
    "Monthly Weather Review, 86(4), 117-122. "
    "https://doi.org/10.1175/1520-0493(1958)086<0117:ANOTGD>2.0.CO;2"
)
_FIT_DIAGNOSTICS_STAGGE_2015 = (
    "Stagge, J. H., Tallaksen, L. M., Gudmundsson, L., Van Loon, A. F., & Stahl, K. (2015). "
    "Candidate distributions for climatological drought indices (SPI and SPEI). "
    "International Journal of Climatology, 35(13), 4027-4040. https://doi.org/10.1002/joc.4267"
)
_FIT_DIAGNOSTICS_ADR_0015 = (
    "climate_indices ADR-0015, decision 10: zero handling in standardized indices "
    "(docs/adr/0015-zero-handling-in-standardized-indices.md)."
)
_FIT_DIAGNOSTICS_MASSEY_1951 = (
    "Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit. "
    "Journal of the American Statistical Association, 46(253), 68-78. "
    "https://doi.org/10.1080/01621459.1951.10500769"
)
#: Fitted parameters expressed in the fitted sample's units; every other fitted parameter
#: is dimensionless. ponytail: keyed by name, so the beta *family*'s dimensionless "beta"
#: would need a (family, name) key if a route ever exposes that family.
_DIMENSIONAL_PARAMETERS = frozenset({"beta", "loc", "scale"})


def _fitted_parameter_units(name: str, *samples: xr.DataArray) -> str | None:
    """Return a fitted parameter's ``units``: ``"1"``, the samples' shared units, or ``None`` if unknown.

    A dimensional parameter is known only when every sample carries the same ``units``
    string, which is reused as given for both aggregations; a missing or conflicting
    string is unknown, never guessed.
    """
    if name not in _DIMENSIONAL_PARAMETERS:
        return "1"
    units = [sample.attrs.get("units") for sample in samples]
    # a non-string attribute (a list or array read back from NetCDF) is unknown, not an error
    if all(isinstance(value, str) for value in units) and len(set(units)) == 1:
        return str(units[0])
    return None


def _fitted_parameter_output(
    name: str, base: dict[str, str], samples: tuple[xr.DataArray, ...], **kwargs: Any
) -> _SpatialOutput:
    """Declare a fitted-parameter output whose ``units`` follows :func:`_fitted_parameter_units`."""
    units = _fitted_parameter_units(name, *samples)
    # the output would otherwise inherit the input's units (build_output_attrs copies them)
    metadata = {key: value for key, value in base.items() if key != "units"}
    if units is None:
        return _SpatialOutput(cf_metadata=metadata, drop_attrs=("units",), **kwargs)
    return _SpatialOutput(cf_metadata={**metadata, "units": units}, **kwargs)


_FIT_DIAGNOSTICS_CF_METADATA: dict[str, dict[str, str]] = {
    "alpha": {
        "long_name": "Gamma shape parameter",
        "units": "1",
        "description": "Fitted gamma shape parameter, per calendar step and cell.",
        "references": _FIT_DIAGNOSTICS_THOM_1958,
    },
    "beta": {
        "long_name": "Gamma scale parameter",
        "description": "Fitted gamma scale parameter, per calendar step and cell.",
        "references": _FIT_DIAGNOSTICS_THOM_1958,
    },
    "loc": {
        "long_name": "Pearson Type III location parameter",
        "description": "Fitted Pearson Type III location parameter, per calendar step and cell.",
        "references": _FIT_DIAGNOSTICS_STAGGE_2015,
    },
    "scale": {
        "long_name": "Pearson Type III scale parameter",
        "description": "Fitted Pearson Type III scale parameter, per calendar step and cell.",
        "references": _FIT_DIAGNOSTICS_STAGGE_2015,
    },
    "skew": {
        "long_name": "Pearson Type III skewness parameter",
        "units": "1",
        "description": "Fitted Pearson Type III skewness parameter, per calendar step and cell.",
        "references": _FIT_DIAGNOSTICS_STAGGE_2015,
    },
    "prob_zero": {
        "long_name": "Probability of zero accumulation",
        "units": "1",
        "description": (
            "Probability of a zero accumulation: the share of the calibration sample's finite values that are "
            "exact zeros, or the prob_zero supplied in fitting_params. For Pearson Type III the classic transform "
            "scores a zero at the higher zero_mass, except at a support limit; center_of_mass and mean_zero score "
            "it at half of zero_mass on the probability scale."
        ),
        "references": _FIT_DIAGNOSTICS_STAGGE_2015,
    },
    "zero_mass": {
        "long_name": "Zero mass including the fitted mass below zero",
        "units": "1",
        "description": (
            "Fitted mixed-CDF mass of a zero accumulation: prob_zero plus (1 - prob_zero) times, for Pearson "
            "Type III, the fitted mass below zero. It equals prob_zero for gamma, where the fitted Pearson "
            "Type III support starts at or above zero, and where there is no usable fit. The classic transform "
            "scores a zero there, except at a support limit, where it pins the zero to the limit, and for an "
            "all-zero gamma step, which reports 1 here and scores 0."
        ),
        "references": _FIT_DIAGNOSTICS_ADR_0015,
    },
    "n_valid": {
        "long_name": "Valid calibration sample count",
        "units": "1",
        "description": "Non-missing, non-zero calibration values entering the Kolmogorov-Smirnov test.",
        "references": _FIT_DIAGNOSTICS_MASSEY_1951,
    },
    "ks_statistic": {
        "long_name": "Kolmogorov-Smirnov D statistic",
        "units": "1",
        "description": "Maximum distance between the fitted CDF and the calibration sample's empirical CDF.",
        "references": _FIT_DIAGNOSTICS_MASSEY_1951,
    },
    "ks_p_value": {
        "long_name": "Kolmogorov-Smirnov exact p-value",
        "units": "1",
        "description": "Exact Kolmogorov-Smirnov p-value of the fitted distribution.",
        "references": _FIT_DIAGNOSTICS_MASSEY_1951,
    },
    "distribution_used": {
        "long_name": "Distribution used after any fall back",
        "description": "Distribution actually used, after any Pearson Type III fall back to gamma.",
        "references": _FIT_DIAGNOSTICS_STAGGE_2015,
    },
}

#: The fitted-parameter variables each distribution reports. A Pearson Type III
#: request also carries the gamma slots, because a failed fit falls back to gamma
#: block by block and the inapplicable family is then NaN.
_FIT_DIAGNOSTICS_GAMMA_SLOTS: tuple[str, ...] = ("alpha", "beta")
_FIT_DIAGNOSTICS_PEARSON_SLOTS: tuple[str, ...] = ("loc", "scale", "skew")
_FIT_DIAGNOSTICS_FIELDS: tuple[str, ...] = ("prob_zero", "zero_mass", "n_valid", "ks_statistic", "ks_p_value")


def _validate_diagnostics_fitting_params(
    input_da: xr.DataArray, fitting_params: dict[str, Any] | None, time_dim: str
) -> None:
    """Reject parameter layouts that the xarray path cannot align to cells."""
    # a 1-D or 2-D input takes the per-cell path, which cannot slice a parameter
    # array per cell, so cell-shaped parameters fail early instead of deep inside
    # the NumPy core's boolean checks
    cell_shaped = sorted(name for name, value in (fitting_params or {}).items() if np.ndim(value) > 1)
    if cell_shaped and input_da.ndim <= 2:
        raise ValueError(
            "fitting_params must carry one value per calendar step for a 1-D or 2-D input; "
            f"cell-shaped parameters ({', '.join(cell_shaped)}) are only supported for a "
            "3-D or higher time-major block"
        )
    # every Dask block receives the whole grid's parameters through apply_ufunc's
    # kwargs, so a cell dimension split across chunks would hand a block parameters
    # for cells it does not hold; fail here rather than when the graph computes
    if cell_shaped and input_da.chunks is not None:
        split_dims = [
            str(dim)
            for dim, dim_chunks in zip(input_da.dims, input_da.chunks, strict=True)
            if dim != time_dim and len(dim_chunks) > 1
        ]
        if split_dims:
            rechunk = ", ".join(f"'{dim}': -1" for dim in split_dims)
            raise ValueError(
                f"cell-shaped fitting_params ({', '.join(cell_shaped)}) require each cell dimension "
                f"in a single Dask chunk (split: {', '.join(split_dims)}); pass one value per "
                f"calendar step, or rechunk using: data = data.chunk({{{rechunk}}})"
            )


def _diagnostics_block(
    block: np.ndarray,
    *,
    parameter_slots: tuple[str, ...],
    **kwargs: Any,
) -> tuple[np.ndarray, ...]:
    """Return fitted arrays and a categorical distribution for one declared block."""
    diagnostics = indices.fit_diagnostics(block, **kwargs)
    # a parameter that does not apply to the fitted distribution is NaN, so the
    # Dataset schema stays fixed whichever way a block-level fall back goes
    reference = next(iter(diagnostics.parameters.values()))
    fitted: list[np.ndarray] = []
    for name in parameter_slots:
        parameter = diagnostics.parameters.get(name)
        fitted.append(np.asarray(parameter, dtype=float) if parameter is not None else np.full_like(reference, np.nan))
    for name in _FIT_DIAGNOSTICS_FIELDS:
        fitted.append(np.asarray(getattr(diagnostics, name), dtype=float))
    # Numeric codes keep apply_ufunc's vectorized and Dask paths consistent.
    code = np.full(block.shape[1:], float(diagnostics.distribution.value == "pearson"))
    return (*fitted, code)


def _numpy_fit_diagnostics(
    values: np.ndarray,
    scale: int,
    distribution: indices.Distribution,
    data_start_year: int | None,
    calibration_year_initial: int | None,
    calibration_year_final: int | None,
    periodicity: compute.Periodicity | None,
    fitting_params: dict[str, Any] | None,
    spatial_time_major: bool,
    aggregation: compute.Aggregation,
) -> compute.FitDiagnostics:
    """Preserve the NumPy core's required temporal parameters and layout."""
    if (
        data_start_year is None
        or calibration_year_initial is None
        or calibration_year_final is None
        or periodicity is None
    ):
        raise ValueError(
            "data_start_year, calibration_year_initial, calibration_year_final, and periodicity "
            "are required for numpy inputs"
        )
    return indices.fit_diagnostics(
        values,
        scale,
        distribution,
        data_start_year,
        calibration_year_initial,
        calibration_year_final,
        periodicity,
        fitting_params,
        spatial_time_major=spatial_time_major,
        aggregation=aggregation,
    )


def fit_diagnostics(
    values: np.ndarray | xr.DataArray,
    scale: int,
    distribution: indices.Distribution,
    data_start_year: int | None = None,
    calibration_year_initial: int | None = None,
    calibration_year_final: int | None = None,
    periodicity: compute.Periodicity | None = None,
    fitting_params: dict[str, Any] | None = None,
    spatial_time_major: bool = False,
    time_dim: str = "time",
    *,
    aggregation: compute.Aggregation = "sum",
) -> compute.FitDiagnostics | xr.Dataset:
    """Fit a distribution and return per-calendar-step diagnostics, with xarray/Dask support.

    This is the audit surface of :func:`climate_indices.drought.indices.fit_diagnostics` as a
    CF-annotated ``xr.Dataset``: one variable per fitted parameter plus ``prob_zero``,
    ``zero_mass``, ``n_valid``, ``ks_statistic``, ``ks_p_value``, and ``distribution_used``, each over
    a calendar-step dimension (``month`` or ``dayofyear``) and the input's cell
    dimensions. It uses ``xr.apply_ufunc`` directly rather than the ``@xarray_adapter``
    decorator because a Dataset of variables, not the input shape, is the result.

    Args:
        values: NumPy array or xarray DataArray of non-negative values. The NumPy
            layouts are the ones :func:`climate_indices.drought.indices.fit_diagnostics`
            accepts; the xarray layout is read from its dimensions, with the core
            time dimension plus any number of cell dimensions.
        scale: Number of time steps accumulated before fitting.
        distribution: Distribution to fit, gamma or Pearson Type III. A failed
            Pearson Type III fit falls back to gamma, as it does for the indices.
        data_start_year: Initial year of the input values. Required for NumPy
            inputs; inferred from the first time coordinate for xarray inputs.
        calibration_year_initial: Initial year of the calibration period. Required
            for NumPy inputs; inferred from the time range for xarray inputs.
        calibration_year_final: Final year of the calibration period. Required for
            NumPy inputs; inferred from the time range for xarray inputs.
        periodicity: Monthly or daily time steps. Required for NumPy inputs;
            inferred from the time coordinate for xarray inputs.
        fitting_params: Optional pre-computed fitting parameters; deprecated
            aliases are normalized by the NumPy core. One value per calendar step
            for a 1-D or 2-D input; a 3-D input also accepts cell-shaped arrays,
            provided a Dask-backed input keeps each cell dimension in a single chunk.
        spatial_time_major: Declares a three-or-more-dimensional NumPy ``values`` as
            a time-major ``(time, *cells)`` block (per ADR-0009). Only used for NumPy
            inputs; the xarray path reads its dimensions from the coordinate labels.
        time_dim: Name of the time dimension in the input DataArray (default:
            ``"time"``). Only used for xarray inputs.
        aggregation: How each window is combined, "sum" (default) or "mean".
            Both inputs support it, and the xarray Dataset records the value
            behind the fit in each variable's calculation metadata.

    Returns:
        For NumPy input, the :class:`climate_indices.compute.FitDiagnostics` that
        :func:`climate_indices.drought.indices.fit_diagnostics` returns. For xarray input, an
        ``xr.Dataset`` whose variables are reduced over time only: a calendar-step
        dimension (``month`` for monthly data, ``dayofyear`` for daily data) plus the
        input's cell dimensions, each variable carrying CF attributes and provenance
        (scale, distribution, calibration period, version, and history). The
        calibration years are the ones the diagnostics read, not the ones requested;
        with a complete ``fitting_params`` set, no ``CalibrationPeriodClampedWarning``
        reports a difference between them, unless a Pearson Type III set is unusable
        for most values and falls back to a gamma fit. The
        dimensional parameters (``beta``, ``loc``, ``scale``) carry the input's ``units``
        string unchanged for both aggregations, so a ``sum`` of rate samples is their
        unweighted sum, not a time-integrated total;
        they have no ``units`` when the input has none. The shape-like parameters,
        ``prob_zero`` and ``zero_mass`` are ``"1"``. ``zero_mass`` is ``prob_zero`` for
        gamma, and for Pearson Type III it adds ``(1 - prob_zero)`` times the fitted
        mass below zero (ADR-0015,
        decision 10). A Pearson
        Type III request keeps both parameter families: the one that does not apply
        to a fitted block (its fit fell back to gamma) is NaN there, and
        ``distribution_used`` names the family that does apply. ``distribution_used``
        does not carry the calendar-step dimension, so its value is constant over
        each calendar step; the fitted-parameter variables keep it. For chunked
        input the fall back is decided per chunk, as in the index adapters, so
        chunking can change it.

    Raises:
        ValueError: If a NumPy call omits a required temporal parameter, an xarray
            call requests an aggregation other than "sum" or "mean", or
            ``fitting_params`` carries cell-shaped arrays for a 1-D or 2-D input or
            for a Dask-backed input with a cell dimension split across chunks.
        CoordinateValidationError: If the xarray time dimension is missing,
            non-monotonic, unsupported (cftime), does not begin in January, or its
            periodicity does not match the requested ``periodicity``.
        InsufficientDataError: If the series is shorter than ``scale``.
    """
    # numpy passthrough: the stable indices.fit_diagnostics() contract
    if detect_input_type(values) == InputType.NUMPY:
        return _numpy_fit_diagnostics(
            np.asanyarray(values),
            scale,
            distribution,
            data_start_year,
            calibration_year_initial,
            calibration_year_final,
            periodicity,
            fitting_params,
            spatial_time_major,
            aggregation,
        )

    # xarray path: validate → infer → compute per block → rewrap as a Dataset
    assert isinstance(values, xr.DataArray)
    compute._validate_aggregation(aggregation)
    input_da = values
    validate_time_dimension(input_da, time_dim)
    validate_time_monotonicity(input_da[time_dim])
    if input_da.chunks is not None:
        validate_dask_chunks(input_da, time_dim)

    provided: dict[str, Any] = {
        key: value
        for key, value in {
            "scale": scale,
            "distribution": distribution,
            "data_start_year": data_start_year,
            "calibration_year_initial": calibration_year_initial,
            "calibration_year_final": calibration_year_final,
            "periodicity": periodicity,
            "fitting_params": fitting_params,
            "aggregation": aggregation,
        }.items()
        if value is not None
    }
    _validate_diagnostics_fitting_params(input_da, fitting_params, time_dim)
    # inference is metadata-only, so it stays safe for Dask-backed input
    provided.update(_infer_temporal_parameters(indices.fit_diagnostics, input_da, [input_da], provided, time_dim))
    # the diagnostics surface fits parametric families only, so hourly data is rejected
    # here rather than inside a Dask graph whose result would be read much later
    indices._validate_periodicity(provided["periodicity"])
    calendar_plan = _resolve_calendar_plan(indices.fit_diagnostics, input_da, [input_da], {}, provided, time_dim)
    _validate_sufficient_data(input_da[time_dim], scale, calendar_plan)
    # scale before distribution, as in the kernel, and both before the distribution's name is read for the log
    indices._validate_scale(scale, provided["periodicity"])
    indices._validate_distribution(distribution)
    _reject_lazy_window(
        indices.fit_diagnostics, input_da, parameters=provided, calendar_plan=calendar_plan, time_dim=time_dim
    )

    resolved_periodicity = provided["periodicity"]
    period_dim = "month" if resolved_periodicity is compute.Periodicity.monthly else "dayofyear"
    period_length = 12 if resolved_periodicity is compute.Periodicity.monthly else 366

    # a Pearson Type III request keeps the gamma parameter slots too: the fit can
    # fall back block by block, and the family that did not apply is NaN there
    if distribution is indices.Distribution.pearson:
        parameter_slots = (*_FIT_DIAGNOSTICS_PEARSON_SLOTS, *_FIT_DIAGNOSTICS_GAMMA_SLOTS)
    else:
        parameter_slots = _FIT_DIAGNOSTICS_GAMMA_SLOTS
    variable_names = (*parameter_slots, *_FIT_DIAGNOSTICS_FIELDS)

    calculation_metadata = {key: value for key, value in provided.items() if key != "fitting_params"}
    # report the years the diagnostics read, not the ones requested (#1050). That holds for a
    # complete fitting_params set too: nothing is fitted, but it is scored on the window's values.
    calculation_metadata["calibration_year_initial"], calculation_metadata["calibration_year_final"] = (
        _effective_calibration_years(
            input_da[time_dim],
            provided["calibration_year_initial"],
            provided["calibration_year_final"],
            provided["data_start_year"],
        )
    )
    if fitting_params:
        calculation_metadata["fitting_params"] = f"dict(keys={','.join(sorted(fitting_params))})"
    outputs = tuple(
        _fitted_parameter_output(
            name,
            _FIT_DIAGNOSTICS_CF_METADATA[name],
            (input_da,),
            core_dim=period_dim,
            index_name="Fit diagnostics",
            coordinate=np.arange(1, period_length + 1),
        )
        for name in variable_names
    ) + (
        _SpatialOutput(
            None,
            _FIT_DIAGNOSTICS_CF_METADATA["distribution_used"],
            "Fit diagnostics",
            transform=lambda code: xr.where(code > 0, "pearson", "gamma"),
            drop_attrs=("units",),
        ),
    )
    arrays = _spatial_kernel_call(
        functools.partial(_diagnostics_block, parameter_slots=parameter_slots),
        (input_da,),
        kernel_kwargs=provided,
        # A single cell axis keeps the legacy per-cell interpretation.
        spatial_kernel=input_da.ndim != 2,
        calendar_plan=calendar_plan,
        outputs=outputs,
        calculation_metadata=calculation_metadata,
        output_provenance=_OutputProvenance(
            inputs={"values": input_da},
            parameters=calculation_metadata,
            implementation="climate_indices.drought.indices.fit_diagnostics",
        ),
        completion_event="fit_diagnostics_completed",
        completion_fields={"period_dim": period_dim, "distribution": distribution.value},
        time_dim=time_dim,
    )
    return xr.Dataset(dict(zip((*variable_names, "distribution_used"), arrays, strict=True)))
