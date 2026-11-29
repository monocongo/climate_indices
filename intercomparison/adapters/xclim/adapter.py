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


def _time_axis(times: list[str], daily: bool) -> pd.DatetimeIndex:
    """The index of labels that mapping.is_daily has checked."""
    return pd.date_range(times[0] if daily else f"{times[0]}-01", periods=len(times), freq="D" if daily else "MS")


def _same_times(inputs: Inputs) -> list[str]:
    first, *others = inputs.values()
    if any(times != first[0] for times, _ in others):
        raise contract.ContractError("the input series do not share one time axis")
    return first[0]


def _array(values: Any, index: pd.DatetimeIndex, units: str) -> xr.DataArray:
    return xr.DataArray(np.asarray(values), dims="time", coords={"time": index}, attrs={"units": units})


def _standardized(request: dict[str, Any], inputs: Inputs) -> tuple[Series, dict[str, Any], list[str]]:
    name = request["index"]
    kwargs, effective = mapping.standardized_call(name, request["positions"])
    times = _same_times(inputs)
    units = {series: request["inputs"][series].get("units") for series in inputs}
    mapping.check_standardized_inputs(name, times, units)
    values = np.asarray(inputs["precip"][1])
    if name == "spei":
        values = values - np.asarray(inputs["pet"][1])  # the water budget xclim takes
    notes = mapping.standardized_notes(name, kwargs, times, values.tolist(), units["precip"])
    # Monthly totals go in under a rate label, whatever their declared unit, so that xclim neither
    # resamples nor converts: the fit sees the declared numbers. A constant factor leaves APP and
    # gamma ML with floc=0 unchanged, but not ML with a fitted location (README.md). A true rate (amount2rate)
    # would divide each month by its own length before the rolling mean, which reweights the months
    # in a window and each leap February: a different index.
    function = (
        standardized_precipitation_index if name == "spi" else standardized_precipitation_evapotranspiration_index
    )
    result = function(_array(values, _time_axis(times, False), "mm/d"), **kwargs)
    # the first and last time step of the slice xclim passed to the fit, NaN steps included
    effective["calibration_period"] = mapping.applied_period(*result.attrs["calibration_period"])
    return (times, [float(v) for v in result.to_numpy()]), effective, notes


def _pet(request: dict[str, Any], inputs: Inputs) -> tuple[Series, dict[str, Any], list[str]]:
    times = _same_times(inputs)
    daily = mapping.is_daily(times)
    kwargs, effective = mapping.pet_call(request["positions"], list(inputs), daily=daily)
    index = _time_axis(times, daily)
    notes = mapping.pet_notes(effective["pet_method"], times, daily=daily)
    arrays = {}
    for name, (_, values) in inputs.items():
        units = request["inputs"][name].get("units")
        if not isinstance(units, str):
            raise contract.ContractError(f"pet: input {name!r} declares no units")
        arrays[name] = _array(values, index, units)
    latitude = xr.DataArray(float(effective["latitude"]), attrs={"units": "degrees_north"})
    rate = potential_evapotranspiration(**arrays, lat=latitude, **kwargs)
    # xclim returns a mass flux. The amount per time step in mm of water is the flux times the
    # length of each step (a calendar month is not 30 days); `hydro` supplies the water density.
    amount = convert_units_to(rate2amount(rate), "mm", context="hydro")
    # TW48 and DA02 return months whatever the input step; pet_notes requires 3 output steps, so
    # months from daily input are always fewer than the days
    if amount.sizes["time"] != len(times):
        times = [str(label) for label in amount.time.dt.strftime("%Y-%m").to_numpy()]
    return (times, [float(v) for v in amount.to_numpy()]), effective, notes


def compute(request: dict[str, Any], inputs: Inputs) -> dict[str, Any]:
    run = _pet if request["index"] == "pet" else _standardized
    series, effective, notes = run(request, inputs)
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
