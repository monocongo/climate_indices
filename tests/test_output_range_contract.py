"""Contract: a computed output never carries its input's valid range (CF Range Omission).

An input's ``valid_min``/``valid_max``/``valid_range``/``actual_range`` bound the input
quantity (precipitation, temperature). Copied onto an index they misdescribe it, and CF
readers may mask every value outside the copied bounds, such as every negative SPEI.
``build_output_attrs`` is the one place every adapter's attributes pass through, so the
guard lives there; the builder is checked directly, and one public entry point per
adapter family is checked here so a caller that builds its attributes some other way
cannot regress unnoticed. The energy, flood, Haines and HDW adapters rely on the builder
check alone.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indices import eddi, fire, pdsi, pet_hargreaves, pet_penman_monteith, pet_thornthwaite, spei
from climate_indices.indices import Distribution
from climate_indices.xarray_adapter import build_output_attrs

# values no registry entry would declare, so a match can only be an inherited input range
SOURCE_RANGE: dict[str, Any] = {
    "valid_min": -123.5,
    "valid_max": 1234.5,
    "valid_range": [-123.5, 1234.5],
    "actual_range": [1.5, 99.5],
}

_MONTHS = 12 * 30
_DAYS = 150


def _series(values: np.ndarray, *, start: str, freq: str, ranged: bool) -> xr.DataArray:
    time = pd.date_range(start, periods=len(values), freq=freq)
    attrs = copy.deepcopy(SOURCE_RANGE) if ranged else {}
    return xr.DataArray(values, dims="time", coords={"time": time}, attrs=attrs)


def _monthly(values: np.ndarray, *, ranged: bool) -> xr.DataArray:
    return _series(values, start="1980-01-01", freq="MS", ranged=ranged)


def _daily(values: np.ndarray, *, ranged: bool) -> xr.DataArray:
    return _series(values, start="2000-01-01", freq="D", ranged=ranged)


def _seasonal_gamma(seed: int, *, shape: float, scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.gamma(shape, scale, _MONTHS) * (1 + 0.5 * np.sin(2 * np.pi * np.arange(_MONTHS) / 12))


def _rainy_days(rng: np.random.Generator) -> np.ndarray:
    return np.where(rng.random(_DAYS) < 0.3, rng.gamma(2.0, 3.0, _DAYS), 0.0)


def _spei(*, ranged: bool) -> xr.DataArray:
    return spei(
        _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0), ranged=ranged),
        _monthly(_seasonal_gamma(2, shape=4.0, scale=20.0), ranged=ranged),
        scale=3,
        distribution=Distribution.gamma,
    )


def _eddi(*, ranged: bool) -> xr.DataArray:
    return eddi(_monthly(_seasonal_gamma(2, shape=4.0, scale=20.0), ranged=ranged), scale=3)


def _kbdi(*, ranged: bool) -> xr.DataArray:
    rng = np.random.default_rng(3)
    return fire.kbdi(
        _daily(_rainy_days(rng), ranged=ranged),
        _daily(rng.uniform(15.0, 35.0, _DAYS), ranged=ranged),
        xr.DataArray(900.0),
    )


def _cffwis(*, ranged: bool) -> xr.Dataset:
    rng = np.random.default_rng(4)
    return fire.cffwis(
        _daily(rng.uniform(5.0, 30.0, _DAYS), ranged=ranged),
        _daily(rng.uniform(20.0, 90.0, _DAYS), ranged=ranged),
        _daily(rng.uniform(1.0, 20.0, _DAYS), ranged=ranged),
        _daily(_rainy_days(rng), ranged=ranged),
        latitude_degrees_north=45.0,
    )


def _penman_monteith(*, ranged: bool) -> xr.DataArray:
    rng = np.random.default_rng(5)
    return pet_penman_monteith(
        _daily(rng.uniform(5.0, 15.0, _DAYS), ranged=ranged),
        _daily(rng.uniform(18.0, 32.0, _DAYS), ranged=ranged),
        latitude=45.0,
        elevation_m=100.0,
        wind_speed_m_s=2.0,
    )


def _hargreaves(*, ranged: bool) -> xr.DataArray:
    rng = np.random.default_rng(5)
    return pet_hargreaves(
        _daily(rng.uniform(5.0, 15.0, _DAYS), ranged=ranged),
        _daily(rng.uniform(18.0, 32.0, _DAYS), ranged=ranged),
        latitude=45.0,
    )


def _thornthwaite(*, ranged: bool) -> xr.DataArray:
    temperature = 10.0 + 12.0 * np.sin(2 * np.pi * (np.arange(_MONTHS) - 3) / 12)
    return pet_thornthwaite(_monthly(temperature, ranged=ranged), latitude=45.0, data_start_year=1980)


def _palmer(*, ranged: bool) -> xr.Dataset:
    return pdsi(
        _monthly(_seasonal_gamma(6, shape=2.0, scale=40.0), ranged=ranged),
        _monthly(_seasonal_gamma(7, shape=4.0, scale=20.0), ranged=ranged),
        awc=5.0,
    )


ENTRY_POINTS: dict[str, Callable[..., xr.DataArray | xr.Dataset]] = {
    "spei": _spei,
    "eddi": _eddi,
    "kbdi": _kbdi,
    "cffwis": _cffwis,
    "pet_penman_monteith": _penman_monteith,
    "pet_hargreaves": _hargreaves,
    "pet_thornthwaite": _thornthwaite,
    "pdsi": _palmer,
}


def _attribute_sets(result: xr.DataArray | xr.Dataset) -> dict[str, dict[str, Any]]:
    if isinstance(result, xr.Dataset):
        return {"dataset": result.attrs, **{str(name): variable.attrs for name, variable in result.data_vars.items()}}
    return {str(result.name): result.attrs}


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_output_never_inherits_the_inputs_valid_range(entry_point: str) -> None:
    attribute_sets = _attribute_sets(ENTRY_POINTS[entry_point](ranged=True))

    inherited = {
        name: sorted(
            key for key, value in attrs.items() if key in SOURCE_RANGE and np.array_equal(value, SOURCE_RANGE[key])
        )
        for name, attrs in attribute_sets.items()
    }
    assert {name: keys for name, keys in inherited.items() if keys} == {}


@pytest.mark.parametrize(
    "cf_metadata", [None, {"long_name": "Test index", "units": "1"}], ids=["no_registry", "registry"]
)
def test_builder_never_inherits_an_input_range(cf_metadata: dict[str, str] | None) -> None:
    source = _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0), ranged=True)

    attrs = build_output_attrs(source, cf_metadata)

    assert set(SOURCE_RANGE) & attrs.keys() == set()


def test_builder_keeps_a_range_the_caller_declares() -> None:
    source = _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0), ranged=True)

    attrs = build_output_attrs(source, {"long_name": "Test index", "valid_min": -3.09, "valid_max": 3.09})

    assert (attrs["valid_min"], attrs["valid_max"]) == (-3.09, 3.09)
    assert "valid_range" not in attrs
    assert "actual_range" not in attrs
