"""xclim adapter: SPI, SPEI and PET under the method positions xclim supports (REFIMPL-12, issue 1614).

Runs in its own locked environment, never the repository's:
``uv run --locked --project intercomparison/adapters/xclim python intercomparison/adapters/xclim/adapter.py
run <request.json> <out_dir>``. mapping.py turns the positions into arguments and the effective method;
README.md has the table. Positions that are arguments of the call are reported from the values passed
(the calibration period from the window xclim says it applied); the others are fixed inside xclim 1.0.0
and are literals in mapping.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import xarray as xr
import xclim
from xclim.compute import (
    potential_evapotranspiration,
    standardized_precipitation_evapotranspiration_index,
    standardized_precipitation_index,
)
from xclim.core.units import convert_units_to, rate2amount

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import mapping  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

Inputs = dict[str, tuple[list[str], list[float]]]
Series = tuple[list[str], list[float]]


def _time_axis(times: list[str]) -> tuple[pd.DatetimeIndex, bool]:
    """The index of consecutive ``YYYY-MM-DD`` (daily) or ``YYYY-MM`` (monthly) labels, and whether daily."""
    if len(times[0]) == len("YYYY-MM-DD"):
        try:
            index = pd.date_range(times[0], periods=len(times), freq="D")
        except ValueError as error:
            raise contract.ContractError(f"times do not start with a date: {times[0]!r}") from error
        if list(index.strftime("%Y-%m-%d")) != times:
            raise contract.ContractError("times are not consecutive days of the standard calendar")
        return index, True
    contract.require_consecutive_months(times)
    return pd.date_range(f"{times[0]}-01", periods=len(times), freq="MS"), False


def _same_times(inputs: Inputs) -> list[str]:
    first, *others = inputs.values()
    if any(times != first[0] for times, _ in others):
        raise contract.ContractError("the input series do not share one time axis")
    return first[0]


def _array(values: Any, index: pd.DatetimeIndex, units: str) -> xr.DataArray:
    return xr.DataArray(np.asarray(values), dims="time", coords={"time": index}, attrs={"units": units})


def _standardized(request: dict[str, Any], inputs: Inputs) -> tuple[Series, dict[str, Any]]:
    name = request["index"]
    needed = ("precip",) if name == "spi" else ("precip", "pet")
    if sorted(inputs) != sorted(needed):
        raise contract.ContractError(f"{name} takes the inputs {needed}, not {sorted(inputs)}")
    kwargs, effective = mapping.standardized_call(name, request["positions"])
    times = _same_times(inputs)
    index, daily = _time_axis(times)
    if daily:
        raise contract.ContractError(f"{name}: the adapter takes monthly totals, not daily data")
    values = np.asarray(inputs["precip"][1])
    if name == "spei":
        units = [request["inputs"][series].get("units") for series in needed]
        if units[0] is None or units[0] != units[1]:
            raise contract.ContractError(f"spei: precip and pet must declare the same units, not {units}")
        values = values - np.asarray(inputs["pet"][1])  # the water budget xclim takes
    # Monthly totals go in under a rate label, whatever their declared unit. xclim then neither
    # resamples nor converts, and the index is unchanged by a constant factor. A true rate
    # (amount2rate) would divide each month by its own length before the rolling mean, which
    # reweights the months in a window and each leap February: a different index.
    function = (
        standardized_precipitation_index if name == "spi" else standardized_precipitation_evapotranspiration_index
    )
    result = function(_array(values, index, "mm/d"), **kwargs)
    start, end = result.attrs["calibration_period"]  # the first and last step xclim calibrated on
    effective["calibration_period"] = f"{start[:4]}/{end[:4]}"
    return (times, [float(v) for v in result.to_numpy()]), effective


def _pet(request: dict[str, Any], inputs: Inputs) -> tuple[Series, dict[str, Any], list[str]]:
    times = _same_times(inputs)
    index, daily = _time_axis(times)
    kwargs, effective = mapping.pet_call(request["positions"], list(inputs), daily=daily)
    arrays = {}
    for name, (_, values) in inputs.items():
        units = request["inputs"][name].get("units")
        if not isinstance(units, str):
            raise contract.ContractError(f"pet: input {name!r} declares no units")
        arrays[name] = _array(values, index, units)
    latitude = xr.DataArray(effective["latitude"], attrs={"units": "degrees_north"})
    rate = potential_evapotranspiration(**arrays, lat=latitude, **kwargs)
    # xclim returns a mass flux. The amount per time step in mm of water is the flux times the
    # length of each step (a calendar month is not 30 days); `hydro` supplies the water density.
    amount = convert_units_to(rate2amount(rate), "mm", context="hydro")
    # TW48 and DA02 return months whatever the input step
    if amount.sizes["time"] != len(times):
        times = [str(label) for label in amount.time.dt.strftime("%Y-%m").to_numpy()]
    notes = []
    whole_years = (index[0].month, index[0].day) == (1, 1) and (index[-1] + index.freq).day_of_year == 1
    if effective["pet_method"] in ("TW48", "thornthwaite48") and not whole_years:
        notes.append("TW48: xclim sums the heat index per calendar year, so a partial year gets a partial heat index")
    return (times, [float(v) for v in amount.to_numpy()]), effective, notes


def compute(request: dict[str, Any], inputs: Inputs) -> dict[str, Any]:
    notes: list[str] = []
    if request["index"] == "pet":
        series, effective, notes = _pet(request, inputs)
    else:
        series, effective = _standardized(request, inputs)
    return {
        "version": xclim.__version__,
        "effective_method": effective,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "xarray": xr.__version__,
        },
        "warnings": notes,
        "series": {request["index"]: series},
    }


if __name__ == "__main__":
    raise SystemExit(contract.run_adapter("xclim", compute, sys.argv[1:], index=("spi", "spei", "pet")))
