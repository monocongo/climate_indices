"""Contract: an output's Declared Output Range is declared once, and never inherited from its input.

An input's ``valid_min``/``valid_max``/``valid_range``/``actual_range`` bound the input
quantity (precipitation, temperature). Copied onto an index they misdescribe it, and CF
readers may mask every value outside the copied bounds, such as every negative SPEI.
These tests check the shared ``build_output_attrs`` guard directly and through
selected public entry points.

An output carries a range only when the Declared Output Range table
(``cf_metadata_registry._DECLARED_RANGES``) holds one for its registry key, and the table
holds only bounds the kernel guarantees: no Palmer range, because NCEI's own values pass
the old +/-10. ``EXPECTED_RANGES`` restates the table, so changing a declared bound
(which changes what a CF reader masks) means changing it here too.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indices import (
    eddi,
    fire,
    pdsi,
    percentage_of_normal,
    pet_hargreaves,
    pet_penman_monteith,
    pet_thornthwaite,
    spai,
    spei,
    spi,
)
from climate_indices.drought import indices
from climate_indices.drought.indices import Distribution
from climate_indices.exceptions import BetaFeatureWarning
from climate_indices.vocabulary import OutputScale
from climate_indices.xarray_adapter import INFER_TIME_PARAMETERS, build_output_attrs, xarray_adapter

# values no registry entry would declare, so a match can only be an inherited input range
SOURCE_RANGE: dict[str, Any] = {
    "valid_min": -123.5,
    "valid_max": 1234.5,
    "valid_range": [-123.5, 1234.5],
    "actual_range": [1.5, 99.5],
}

_MONTHS = 12 * 30
_DAYS = 150


def _series(values: np.ndarray, *, start: str, freq: str) -> xr.DataArray:
    time = pd.date_range(start, periods=len(values), freq=freq)
    return xr.DataArray(values, dims="time", coords={"time": time}, attrs=copy.deepcopy(SOURCE_RANGE))


def _monthly(values: np.ndarray) -> xr.DataArray:
    return _series(values, start="1980-01-01", freq="MS")


def _daily(values: np.ndarray) -> xr.DataArray:
    return _series(values, start="2000-01-01", freq="D")


def _seasonal_gamma(seed: int, *, shape: float, scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.gamma(shape, scale, _MONTHS) * (1 + 0.5 * np.sin(2 * np.pi * np.arange(_MONTHS) / 12))


def _rainy_days(rng: np.random.Generator) -> np.ndarray:
    return np.where(rng.random(_DAYS) < 0.3, rng.gamma(2.0, 3.0, _DAYS), 0.0)


def _spei(output_scale: OutputScale = "normal") -> xr.DataArray:
    return spei(
        _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0)),
        _monthly(_seasonal_gamma(2, shape=4.0, scale=20.0)),
        scale=3,
        distribution=Distribution.gamma,
        output_scale=output_scale,
    )


def _spi(output_scale: OutputScale = "normal") -> xr.DataArray:
    return spi(
        _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0)),
        scale=3,
        distribution=Distribution.gamma,
        output_scale=output_scale,
    )


def _spai(output_scale: OutputScale = "normal") -> xr.DataArray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BetaFeatureWarning)
        return spai(
            _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0)),
            scale=3,
            distribution=Distribution.normal,
            output_scale=output_scale,
        )


def _pnp() -> xr.DataArray:
    return percentage_of_normal(_monthly(_seasonal_gamma(1, shape=2.0, scale=40.0)), scale=3)


def _eddi() -> xr.DataArray:
    return eddi(_monthly(_seasonal_gamma(2, shape=4.0, scale=20.0)), scale=3)


def _kbdi() -> xr.DataArray:
    rng = np.random.default_rng(3)
    result = fire.kbdi(
        _daily(_rainy_days(rng)),
        _daily(rng.uniform(15.0, 35.0, _DAYS)),
        xr.DataArray(900.0),
    )
    assert isinstance(result, xr.DataArray)
    return result


def _cffwis() -> xr.Dataset:
    def noon(values: np.ndarray) -> xr.DataArray:
        return _series(values, start="2000-01-01T12:00", freq="D")

    rng = np.random.default_rng(4)
    result = fire.cffwis(
        noon(rng.uniform(5.0, 30.0, _DAYS)),
        noon(rng.uniform(20.0, 90.0, _DAYS)),
        noon(rng.uniform(1.0, 20.0, _DAYS)),
        noon(_rainy_days(rng)),
        latitude_degrees_north=45.0,
    )
    assert isinstance(result, xr.Dataset)
    return result


def _penman_monteith() -> xr.DataArray:
    rng = np.random.default_rng(5)
    return pet_penman_monteith(
        _daily(rng.uniform(5.0, 15.0, _DAYS)),
        _daily(rng.uniform(18.0, 32.0, _DAYS)),
        latitude=45.0,
        elevation_m=100.0,
        wind_speed_m_s=2.0,
    )


def _hargreaves() -> xr.DataArray:
    rng = np.random.default_rng(5)
    return pet_hargreaves(
        _daily(rng.uniform(5.0, 15.0, _DAYS)),
        _daily(rng.uniform(18.0, 32.0, _DAYS)),
        latitude=45.0,
    )


def _thornthwaite() -> xr.DataArray:
    temperature = 10.0 + 12.0 * np.sin(2 * np.pi * (np.arange(_MONTHS) - 3) / 12)
    return pet_thornthwaite(_monthly(temperature), latitude=45.0, data_start_year=1980)


def _palmer() -> xr.Dataset:
    return pdsi(
        _monthly(_seasonal_gamma(6, shape=2.0, scale=40.0)),
        _monthly(_seasonal_gamma(7, shape=4.0, scale=20.0)),
        awc=5.0,
    )


ENTRY_POINTS: dict[str, Callable[[], xr.DataArray | xr.Dataset]] = {
    "spi": _spi,
    "spei": _spei,
    "spai": _spai,
    "pnp": _pnp,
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
    attribute_sets = _attribute_sets(ENTRY_POINTS[entry_point]())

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
    source = _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0))

    attrs = build_output_attrs(source, cf_metadata)

    assert set(SOURCE_RANGE) & attrs.keys() == set()


def test_builder_keeps_a_range_the_caller_declares() -> None:
    source = _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0))

    attrs = build_output_attrs(source, {"long_name": "Test index", "valid_min": -3.09, "valid_max": 3.09})

    assert (attrs["valid_min"], attrs["valid_max"]) == (-3.09, 3.09)
    assert "valid_range" not in attrs
    assert "actual_range" not in attrs


# --- Declared Output Range -------------------------------------------------------------

_RANGE_ATTRS = ("valid_min", "valid_max", "valid_range", "actual_range")
_STANDARDIZED = {"valid_min": -3.09, "valid_max": 3.09}
_PROBABILITY = {"valid_min": 0.0, "valid_max": 1.0}
_BOUNDED = {"valid_min": -1.0, "valid_max": 1.0}
_NONNEGATIVE = {"valid_min": 0.0}

# every bound a registry key declares; a key absent here declares none
EXPECTED_RANGES: dict[str, dict[str, float]] = {
    "spi": _STANDARDIZED,
    "spi_probability": _PROBABILITY,
    "spi_bounded": _BOUNDED,
    "spei": _STANDARDIZED,
    "spei_probability": _PROBABILITY,
    "spei_bounded": _BOUNDED,
    "spai": _STANDARDIZED,
    "spai_probability": _PROBABILITY,
    "spai_bounded": _BOUNDED,
    "pet_thornthwaite": _NONNEGATIVE,
    "compound_marginal_probability": _PROBABILITY,
    "compound_joint_probability": _PROBABILITY,
    "compound_independent_probability": _PROBABILITY,
    "compound_likelihood_multiplication_factor": _NONNEGATIVE,
    "compound_conditional_probability": _PROBABILITY,
    "compound_response_window_probability": _PROBABILITY,
}

# the registry key an entry point's output is declared under; the others declare no range
ENTRY_POINT_KEYS = {
    "spi": "spi",
    "spei": "spei",
    "spai": "spai",
    "pet_thornthwaite": "pet_thornthwaite",
}

_SCALED: dict[str, Callable[[OutputScale], xr.DataArray]] = {"spi": _spi, "spei": _spei, "spai": _spai}
_SCALE_SUFFIX: dict[OutputScale, str] = {"normal": "", "probability": "_probability", "bounded": "_bounded"}


def _range_attributes(variable: xr.DataArray) -> dict[str, Any]:
    return {key: variable.attrs[key] for key in _RANGE_ATTRS if key in variable.attrs}


def _variables(result: xr.DataArray | xr.Dataset) -> dict[str, xr.DataArray]:
    if isinstance(result, xr.Dataset):
        return {str(name): variable for name, variable in result.data_vars.items()}
    return {str(result.name): result}


def _assert_values_inside(variable: xr.DataArray, declared: dict[str, float]) -> None:
    finite = variable.values[np.isfinite(variable.values)]
    assert finite.size, "the output has no finite value to check"
    assert finite.min() >= declared.get("valid_min", -np.inf)
    assert finite.max() <= declared.get("valid_max", np.inf)


def test_declared_ranges_are_pinned_and_well_formed() -> None:
    from climate_indices.cf_metadata_registry import _DECLARED_RANGES, CF_METADATA, declared_range

    assert _DECLARED_RANGES == EXPECTED_RANGES
    for key, declared in _DECLARED_RANGES.items():
        assert key in CF_METADATA
        assert "valid_range" not in declared
        assert declared.get("valid_min", -np.inf) <= declared.get("valid_max", np.inf)
        assert declared_range(key) == declared
    assert declared_range("pdsi") == {}


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_xarray_output_declares_the_registry_range(entry_point: str) -> None:
    declared = EXPECTED_RANGES.get(ENTRY_POINT_KEYS.get(entry_point, ""), {})

    for variable in _variables(ENTRY_POINTS[entry_point]()).values():
        assert _range_attributes(variable) == declared
        if declared:
            _assert_values_inside(variable, declared)


@pytest.mark.parametrize("output_scale", _SCALE_SUFFIX)
@pytest.mark.parametrize("index", _SCALED)
def test_xarray_output_scale_declares_its_own_range(index: str, output_scale: OutputScale) -> None:
    declared = EXPECTED_RANGES[index + _SCALE_SUFFIX[output_scale]]

    result = _SCALED[index](output_scale)

    assert _range_attributes(result) == declared
    _assert_values_inside(result, declared)


@pytest.mark.parametrize("output_scale", ["normal", "probability"])
@pytest.mark.parametrize(
    "declared",
    [{"valid_min": -5.0}, {"valid_max": 5.0}, {"valid_range": [-5.0, 5.0]}],
    ids=["valid_min", "valid_max", "valid_range"],
)
@pytest.mark.parametrize("index", ["spi", "spei"])
def test_a_range_a_caller_declares_replaces_the_kernel_default_whole(
    index: str, declared: dict[str, Any], output_scale: str
) -> None:
    precipitation = _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0))
    registration: dict[str, Any] = {
        "calendar": "periodicity",
        "inferred_parameters": INFER_TIME_PARAMETERS,
        "cf_metadata": {"long_name": "Own index", **declared},
    }
    if index == "spi":
        wrapped = xarray_adapter(**registration)(indices.spi)
        arguments = (precipitation,)
    else:
        wrapped = xarray_adapter(additional_input_names=["pet_mm"], **registration)(indices.spei)
        arguments = (precipitation, _monthly(_seasonal_gamma(2, shape=4.0, scale=20.0)))

    result = wrapped(*arguments, scale=3, distribution=Distribution.gamma, output_scale=output_scale)

    assert isinstance(result, xr.DataArray)
    # the caller's own bound or range, never merged with the kernel default
    assert _range_attributes(result) == declared


def test_an_unhashable_kernel_wraps_and_declares_no_range() -> None:
    @dataclasses.dataclass
    class Doubler:
        def __call__(self, values: np.ndarray) -> np.ndarray:
            return values * 2.0

    def doubler(values: np.ndarray) -> np.ndarray:
        return values * 2.0

    # an eq=True dataclass has no __hash__, and update_wrapper gives it the name and signature the adapter reads
    kernel = functools.update_wrapper(Doubler(), doubler)
    with pytest.raises(TypeError):
        hash(kernel)
    precipitation = _monthly(_seasonal_gamma(1, shape=2.0, scale=40.0))

    result = xarray_adapter()(kernel)(precipitation)

    assert isinstance(result, xr.DataArray)
    np.testing.assert_array_equal(result.values, precipitation.values * 2.0)
    assert _range_attributes(result) == {}
