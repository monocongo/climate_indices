"""CF units-attribute handling shared by the xarray adapters and the CLI."""

from __future__ import annotations

from typing import Literal

import numpy as np
import xarray as xr

from climate_indices.exceptions import CoordinateValidationError, InvalidArgumentError

# CF units-attribute spellings this module recognizes; every consumer accepts
# the same list, plus the CF flux unit the NetCDF/Zarr ecosystem commonly uses
# for precipitation rate.
_PRECIP_UNITS_MM = frozenset({"mm", "millimeters", "millimeter"})
# a per-month depth is the monthly-periodicity spelling of the millimeter total
_PRECIP_UNITS_MM_PER_MONTH = frozenset({"mm/month", "mm/mo", "mm month-1", "mm mo-1"})
_PRECIP_UNITS_MM_PER_DAY = frozenset({"mm/dy", "mm day-1", "mm/day"})
_PRECIP_UNITS_MM_PER_YEAR = frozenset({"mm/year", "mm/yr", "mm year-1", "mm yr-1"})
_PRECIP_UNITS_INCH = frozenset({"inch", "inches"})
_PRECIP_UNITS_INCH_PER_YEAR = frozenset(
    {"in/year", "in/yr", "inch/year", "inch/yr", "inches/year", "inches/yr", "inch year-1", "inch yr-1"}
)
_PRECIP_UNITS_FLUX = frozenset({"kg m-2 s-1", "kg/m2/s", "kg m^-2 s^-1", "kg.m-2.s-1", "kg/m^2/s"})
_SECONDS_PER_DAY = 86400.0

_TEMP_UNITS_CELSIUS = frozenset({"c", "celsius", "degree_celsius", "degrees_celsius", "degc"})
_TEMP_UNITS_FAHRENHEIT = frozenset({"f", "fahrenheit", "degree_fahrenheit", "degrees_fahrenheit", "degf"})
_TEMP_UNITS_KELVIN = frozenset({"k", "kelvin"})
_KELVIN_OFFSET_CELSIUS = 273.15


def _units_attribute(data: xr.DataArray, argument_name: str) -> str | None:
    """Return the raw CF ``units`` string, ``None`` when absent; any other type is rejected."""
    raw_units = data.attrs.get("units")
    if raw_units is not None and not isinstance(raw_units, str):
        raise InvalidArgumentError(
            f"Unsupported {argument_name}: {raw_units!r} is not a CF units string.",
            argument_name=argument_name,
            argument_value=repr(raw_units),
            valid_values="A CF units string, or no units attribute at all",
        )
    return raw_units


def _reject_precipitation_rate(raw_units: str, argument_name: str, *, annual: bool, monthly: bool) -> None:
    """Reject a per-day or flux rate where the caller declared an annual or monthly depth."""
    if annual:
        raise InvalidArgumentError(
            f"mean_annual_precipitation cannot use precipitation rate units: {raw_units!r}.",
            argument_name=argument_name,
            argument_value=str(raw_units),
            valid_values="An annual total (mm, inch) or a per-year rate (mm year-1, inch year-1)",
        )
    if monthly:
        raise InvalidArgumentError(
            f"{argument_name} is a per-day rate, not a monthly depth: {raw_units!r}.",
            argument_name=argument_name,
            argument_value=str(raw_units),
            valid_values="A monthly depth (mm, inch, mm month-1)",
        )


def _precipitation_depth_source(
    normalized: str, raw_units: str, argument_name: str, *, annual: bool, monthly: bool
) -> Literal["mm", "inch"]:
    """Return the depth unit a non-rate ``normalized`` spelling denotes, or reject it."""
    if (
        normalized in _PRECIP_UNITS_MM
        or (annual and normalized in _PRECIP_UNITS_MM_PER_YEAR)
        or (monthly and normalized in _PRECIP_UNITS_MM_PER_MONTH)
    ):
        return "mm"
    if normalized in _PRECIP_UNITS_INCH or (annual and normalized in _PRECIP_UNITS_INCH_PER_YEAR):
        return "inch"
    if annual:
        valid_values = "An annual total (mm, inch) or a per-year rate (mm year-1, inch year-1)"
    elif monthly:
        valid_values = "mm / mm month-1, inch(es)"
    else:
        valid_values = "mm / mm day-1, inch(es), or kg m-2 s-1"
    raise InvalidArgumentError(
        f"Unsupported precipitation units attribute: {raw_units!r}.",
        argument_name=argument_name,
        argument_value=str(raw_units),
        valid_values=valid_values,
    )


def _convert_precipitation_units(
    data: xr.DataArray,
    target: Literal["mm", "inch"],
    *,
    argument_name: str = "precipitation.attrs['units']",
    annual: bool = False,
    monthly: bool = False,
) -> xr.DataArray:
    """Convert a precipitation DataArray to ``target`` from its CF ``units`` attribute.

    An absent ``units`` attribute is assumed to already match ``target`` -- the
    caller's ``units=`` scale is trusted, never silently overridden. An
    unrecognized attribute raises ``InvalidArgumentError`` rather than guessing.
    ``annual=True`` declares a mean annual climatology: per-day and flux rate
    units are rejected, and per-year spellings are accepted in addition to the
    annual totals (``mm``, ``inch``). ``monthly=True`` declares a monthly depth:
    per-day and flux rate units are rejected (a rate is not a depth) and per-month
    spellings are accepted. Conversion is xarray arithmetic, so Dask-backed input
    stays lazy.
    """
    raw_units = _units_attribute(data, argument_name)
    if raw_units is None:
        return data
    normalized = raw_units.strip().lower()
    if normalized in _PRECIP_UNITS_FLUX or normalized in _PRECIP_UNITS_MM_PER_DAY:
        _reject_precipitation_rate(raw_units, argument_name, annual=annual, monthly=monthly)
        if normalized in _PRECIP_UNITS_FLUX:
            data = data * _SECONDS_PER_DAY
        source: Literal["mm", "inch"] = "mm"
    else:
        source = _precipitation_depth_source(normalized, raw_units, argument_name, annual=annual, monthly=monthly)
    if source == target:
        return data
    converted: xr.DataArray = data / 25.4 if target == "inch" else data * 25.4
    return converted


def _convert_temperature_units(
    data: xr.DataArray,
    target: Literal["celsius", "fahrenheit"],
    *,
    argument_name: str = "maximum_temperature.attrs['units']",
) -> xr.DataArray:
    """Convert a temperature DataArray to ``target`` from its CF ``units`` attribute.

    An absent ``units`` attribute is assumed to already match ``target``; an
    unrecognized one raises ``InvalidArgumentError`` rather than guessing.
    Conversion is xarray arithmetic, so Dask-backed input stays lazy.
    """
    raw_units = _units_attribute(data, argument_name)
    if raw_units is None:
        return data
    normalized = raw_units.strip().lower()
    if normalized in _TEMP_UNITS_KELVIN:
        data = data - _KELVIN_OFFSET_CELSIUS
        source: Literal["celsius", "fahrenheit"] = "celsius"
    elif normalized in _TEMP_UNITS_CELSIUS:
        source = "celsius"
    elif normalized in _TEMP_UNITS_FAHRENHEIT:
        source = "fahrenheit"
    else:
        raise InvalidArgumentError(
            f"Unsupported temperature units attribute: {raw_units!r}.",
            argument_name=argument_name,
            argument_value=str(raw_units),
            valid_values="K, kelvin, C/celsius, or F/fahrenheit",
        )
    if source == target:
        return data
    converted: xr.DataArray = data * 9.0 / 5.0 + 32.0 if target == "fahrenheit" else (data - 32.0) * 5.0 / 9.0
    return converted


def _validate_daily_time_coordinate(data: xr.DataArray, time_dim: str) -> None:
    """Require consecutive daily samples for stateful recurrences.

    Called only when the time coordinate is attached; a dimension-only time
    axis has no cadence metadata to check.

    Raises:
        CoordinateValidationError: If the time steps are not exactly one day apart.
    """
    values = data.coords[time_dim].values
    if values.size < 2:
        return
    try:
        deltas = np.diff(values.astype("datetime64[ns]"))
    except (TypeError, ValueError) as exc:
        raise CoordinateValidationError(
            message=f"Cannot verify daily cadence for '{time_dim}': unsupported datetime type.",
            coordinate_name=time_dim,
            reason="unsupported_datetime_type",
        ) from exc
    if np.any(deltas != np.timedelta64(1, "D")):
        raise CoordinateValidationError(
            message=(
                f"Stateful indices require consecutive daily '{time_dim}' steps, but '{time_dim}' is not daily. "
                "Aggregate the observations to consecutive daily steps before calling."
            ),
            coordinate_name=time_dim,
            reason="not_daily",
        )
