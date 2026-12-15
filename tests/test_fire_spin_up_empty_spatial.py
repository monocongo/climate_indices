"""KBDI and the CFFWIS codes accept a narrow-integer spin_up and an empty spatial axis (#1929)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import xarray as xr

from climate_indices import fire
from climate_indices.exceptions import InvalidArgumentError


def _call(name: str, shape: tuple[int, ...], **kwargs: object) -> Any:
    temperature, humidity, wind, precipitation = (np.full(shape, value) for value in (20.0, 40.0, 3.0, 0.0))
    latitude = np.full(shape[1:], 45.0)
    calls: dict[str, Callable[..., Any]] = {
        "ffmc": lambda **kw: fire.ffmc(temperature, humidity, wind, precipitation, **kw),
        "duff_moisture_code": lambda **kw: fire.duff_moisture_code(temperature, humidity, precipitation, 45.0, 6, **kw),
        "drought_code": lambda **kw: fire.drought_code(temperature, precipitation, latitude, 6, **kw),
        "cffwis": lambda **kw: fire.cffwis(temperature, humidity, wind, precipitation, latitude, 6, **kw),
        "kbdi": lambda **kw: fire.kbdi(precipitation, temperature, 800.0, **kw),
    }
    return calls[name](**kwargs)


def _histories(result: Any) -> list[np.ndarray]:
    """Every daily output a call returned, with or without ``return_state``."""
    if isinstance(result, np.ndarray):
        return [result]
    if isinstance(result, fire.CFFWISResult):
        return [getattr(result, field) for field in ("ffmc", "dmc", "dc", "isi", "bui", "fwi", "dsr")]
    return [result.values]


_STATE_ARRAYS: dict[str, Callable[[Any], tuple[np.ndarray, ...]]] = {
    "ffmc": lambda state: (state.ffmc,),
    "duff_moisture_code": lambda state: (state.dmc,),
    "drought_code": lambda state: (state.dc,),
    "cffwis": lambda state: (state.ffmc.ffmc, state.dmc.dmc, state.dc.dc),
    "kbdi": lambda state: (state.kbdi, state.wet_spell_precipitation),
}

_FUNCTIONS = list(_STATE_ARRAYS)


@pytest.mark.parametrize("name", _FUNCTIONS)
@pytest.mark.parametrize("width", [np.int8, np.uint8, np.uint64])
def test_numpy_integer_spin_up_of_any_width(name: str, width: type[np.integer]) -> None:
    np.testing.assert_array_equal(
        _histories(_call(name, (200,), spin_up=width(3))),
        _histories(_call(name, (200,), spin_up=3)),
    )
    assert all(history.shape == (0,) for history in _histories(_call(name, (5,), spin_up=width(10))))


@pytest.mark.parametrize("name", _FUNCTIONS)
@pytest.mark.parametrize("shape", [(10, 0), (10, 3, 0), (10, 0, 3)])
def test_empty_spatial_axis_returns_empty_result(name: str, shape: tuple[int, ...]) -> None:
    for history in _histories(_call(name, shape)):
        assert history.shape == shape
    for history in _histories(_call(name, shape, spin_up=3)):
        assert history.shape == (7, *shape[1:])
    result = _call(name, shape, return_state=True)
    for history in _histories(result):
        assert history.shape == shape
    for array in _STATE_ARRAYS[name](result.state):
        assert array.shape == shape[1:]


def _grid(shape: tuple[int, ...], value: float) -> xr.DataArray:
    """A ``(time, lat, lon)`` block with the coordinates the xarray routes read."""
    days, lats, lons = shape
    coords = {
        "time": xr.date_range("2000-06-01", periods=days, freq="D"),
        "lat": np.linspace(40.0, 45.0, lats),
        "lon": np.linspace(-100.0, -95.0, lons),
    }
    return xr.DataArray(np.full(shape, value), dims=("time", "lat", "lon"), coords=coords)


@pytest.mark.parametrize("shape", [(10, 3, 0), (10, 0, 0)])
def test_empty_dask_grid_with_a_latitude_only_operand(shape: tuple[int, ...]) -> None:
    # cffwis reads latitude from the "lat" coordinate, so that operand has no "lon" dimension
    temperature, humidity, wind, precipitation = (
        _grid(shape, value).chunk({"time": -1, "lat": 1}) for value in (20.0, 40.0, 3.0, 0.0)
    )
    codes = fire.cffwis(temperature, humidity, wind, precipitation, return_state=True)
    assert codes.fwi.chunks is not None
    assert codes.fwi.compute().shape == shape
    assert codes.state.dc.dc.shape == shape[1:]

    annual = precipitation.lat * 0 + 800.0
    lazy = fire.kbdi(precipitation, temperature, annual)
    assert lazy.chunks is not None
    assert lazy.compute().shape == shape
    kbdi = fire.kbdi(precipitation, temperature, annual, return_state=True)
    assert kbdi.values.shape == shape
    assert kbdi.state.kbdi.shape == shape[1:]


@pytest.mark.parametrize("chunks", [None, {"time": -1, "lat": 1}], ids=["eager", "dask"])
@pytest.mark.parametrize("shape", [(200, 2, 2), (200, 0, 3), (200, 3, 0)])
def test_xarray_routes_accept_a_narrow_spin_up(shape: tuple[int, ...], chunks: dict[str, int] | None) -> None:
    temperature, humidity, wind, precipitation = (_grid(shape, value) for value in (20.0, 40.0, 3.0, 0.0))
    if chunks:
        temperature, humidity, wind, precipitation = (
            data.chunk(chunks) for data in (temperature, humidity, wind, precipitation)
        )

    codes = fire.cffwis(temperature, humidity, wind, precipitation, spin_up=np.int8(1))
    assert codes.fwi.shape == (199, *shape[1:])
    xr.testing.assert_equal(codes, fire.cffwis(temperature, humidity, wind, precipitation, spin_up=1))

    kbdi = fire.kbdi(precipitation, temperature, 800.0, spin_up=np.int8(1))
    assert kbdi.shape == (199, *shape[1:])
    xr.testing.assert_equal(kbdi, fire.kbdi(precipitation, temperature, 800.0, spin_up=1))


@pytest.mark.parametrize("name", _FUNCTIONS)
@pytest.mark.parametrize("spin_up", [True, 3.0, np.float64(3.5)])
def test_non_integer_spin_up_is_still_rejected(name: str, spin_up: object) -> None:
    # int() follows validation; ahead of it these would be silently accepted
    with pytest.raises(InvalidArgumentError, match="spin_up"):
        _call(name, (5,), spin_up=spin_up)


@pytest.mark.parametrize("chunks", [None, {"time": -1, "lat": 1}], ids=["eager", "dask"])
def test_empty_grid_accepts_an_operand_with_a_scalar_coordinate(chunks: dict[str, int] | None) -> None:
    precipitation, temperature = _grid((10, 3, 0), 0.0), _grid((10, 3, 0), 20.0)
    if chunks:
        precipitation, temperature = precipitation.chunk(chunks), temperature.chunk(chunks)

    # selecting one longitude leaves a scalar "lon" coordinate on the operand
    annual = xr.DataArray(800.0, coords={"lon": -100.0})
    for operand in (annual, precipitation.lat * 0 + annual):
        assert fire.kbdi(precipitation, temperature, operand).compute().shape == (10, 3, 0)
