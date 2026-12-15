"""KBDI and the CFFWIS codes accept a narrow-integer spin_up and an empty spatial axis (#1929)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from climate_indices import fire

_Result = np.ndarray | object


def _call(name: str, shape: tuple[int, ...], **kwargs: object) -> _Result:
    temperature, humidity, wind, precipitation = (np.full(shape, value) for value in (20.0, 40.0, 3.0, 0.0))
    latitude = np.full(shape[1:], 45.0)
    calls: dict[str, Callable[..., _Result]] = {
        "ffmc": lambda **kw: fire.ffmc(temperature, humidity, wind, precipitation, **kw),
        "duff_moisture_code": lambda **kw: fire.duff_moisture_code(temperature, humidity, precipitation, 45.0, 6, **kw),
        "drought_code": lambda **kw: fire.drought_code(temperature, precipitation, latitude, 6, **kw),
        "cffwis": lambda **kw: fire.cffwis(temperature, humidity, wind, precipitation, latitude, 6, **kw),
        "kbdi": lambda **kw: fire.kbdi(precipitation, temperature, 800.0, **kw),
    }
    return calls[name](**kwargs)


def _values(result: _Result) -> np.ndarray:
    if isinstance(result, np.ndarray):
        return result
    for attribute in ("values", "ffmc"):
        values = getattr(result, attribute, None)
        if isinstance(values, np.ndarray):
            return values
    raise AssertionError(f"no values in {type(result).__name__}")


_FUNCTIONS = ["ffmc", "duff_moisture_code", "drought_code", "cffwis", "kbdi"]


@pytest.mark.parametrize("name", _FUNCTIONS)
@pytest.mark.parametrize("width", [np.int8, np.uint8, np.uint64])
def test_numpy_integer_spin_up_of_any_width(name: str, width: type[np.integer]) -> None:
    np.testing.assert_array_equal(
        _values(_call(name, (200,), spin_up=width(3))),
        _values(_call(name, (200,), spin_up=3)),
    )
    assert _values(_call(name, (5,), spin_up=width(10))).shape == (0,)


@pytest.mark.parametrize("name", _FUNCTIONS)
@pytest.mark.parametrize("shape", [(10, 0), (10, 3, 0), (10, 0, 3)])
def test_empty_spatial_axis_returns_empty_result(name: str, shape: tuple[int, ...]) -> None:
    assert _values(_call(name, shape)).shape == shape
    assert _values(_call(name, shape, spin_up=3)).shape == (7, *shape[1:])
    state = _call(name, shape, return_state=True)
    assert _values(state).shape == shape
